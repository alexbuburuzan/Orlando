"""Probe heads over frozen DiT features: linear and attentive, per latent frame or per clip."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FeatureNorm(nn.Module):
    """Per-channel standardisation with running statistics, fit on the first batches (DiT massive activations)."""

    def __init__(self, dim: int, warmup_batches: int = 50) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.warmup_batches = warmup_batches

    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.count < self.warmup_batches:
            flat = x.detach().float().reshape(-1, x.shape[-1])
            n = self.count + 1
            self.mean.mul_((n - 1) / n).add_(flat.mean(0) / n)
            self.var.mul_((n - 1) / n).add_(flat.var(0) / n)
            self.count.fill_(n)
        return (x.float() - self.mean) / (self.var + 1e-6).sqrt()


class LinearFrameProbe(nn.Module):
    """Mean-pool the H'W' tokens of each latent frame, one linear layer to the targets."""

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = FeatureNorm(dim)
        self.fc = nn.Linear(dim, out_dim)

    def forward(self, feats: Tensor) -> Tensor:  # [B, F, H, W, D] -> [B, F, out]
        return self.fc(self.norm(feats).mean(dim=(2, 3)))


class AttentiveFrameProbe(nn.Module):
    """Learned queries cross-attend to one latent frame's tokens (V-JEPA-style attentive probe), MLP to targets."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        num_queries: int = 1,
        width: int = 512,
        heads: int = 8,
        token_norm: bool = True,
        frame_tokens: int = 16 * 16,
    ) -> None:
        super().__init__()
        # Per-token LayerNorm after the channel standardisation: outlier tokens otherwise become attention sinks.
        self.norm = nn.Sequential(
            FeatureNorm(dim), nn.LayerNorm(dim, elementwise_affine=False) if token_norm else nn.Identity()
        )
        self.proj = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.zeros(1, frame_tokens, width))  # per-frame token positions
        self.queries = nn.Parameter(torch.randn(num_queries, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, out_dim // num_queries)
        )
        self.num_queries = num_queries
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, feats: Tensor) -> Tensor:  # [B, F, H, W, D] -> [B, F, out]
        b, f, h, w, _ = feats.shape
        x = self.proj(self.norm(feats)).reshape(b * f, h * w, -1)
        x = x + self.pos[:, : h * w]
        q = self.queries.unsqueeze(0).expand(b * f, -1, -1)
        out, _ = self.attn(q, x, x, need_weights=False)
        return self.mlp(out).reshape(b, f, -1)


class TemporalAttentiveProbe(AttentiveFrameProbe):
    """Attentive probe whose queries see the whole clip's tokens with a learned frame embedding."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        num_queries: int = 1,
        width: int = 512,
        heads: int = 8,
        max_frames: int = 16,
        token_norm: bool = True,
        frame_tokens: int = 16 * 16,
    ) -> None:
        super().__init__(dim, out_dim, num_queries, width, heads, token_norm, frame_tokens)
        self.frame_pos = nn.Parameter(torch.zeros(1, max_frames, 1, width))
        nn.init.trunc_normal_(self.frame_pos, std=0.02)

    def forward(self, feats: Tensor) -> Tensor:  # [B, F, H, W, D] -> [B, out]
        b, f, h, w, _ = feats.shape
        x = self.proj(self.norm(feats)).reshape(b, f, h * w, -1)
        x = (x + self.pos.unsqueeze(1)[:, :, : h * w] + self.frame_pos[:, :f]).reshape(b, f * h * w, -1)
        q = self.queries.unsqueeze(0).expand(b, -1, -1)
        out, _ = self.attn(q, x, x, need_weights=False)
        return self.mlp(out).reshape(b, -1)


class MultiBlockAttentiveProbe(nn.Module):
    """Attentive probe over the tokens of several blocks at once, one input projection per block.

    ``attend``: one query over every block's tokens plus a learned block embedding. ``mix``: a softmax-weighted sum
    of the projected blocks, then the query over that one token set (the weights say which blocks the probe reads).
    ``mix_norm`` layer-normalises each block's projected tokens first, so only the weights set a block's share;
    ``mix_shared`` additionally uses one projection for every block.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int,
        num_blocks: int,
        mode: str = "attend",
        width: int = 512,
        heads: int = 8,
        max_frames: int = 8,
        frame_tokens: int = 16,
    ) -> None:
        super().__init__()
        if mode not in ("attend", "mix", "mix_norm", "mix_shared"):
            raise ValueError(mode)
        self.mode = mode
        self.norm = FeatureNorm(dim * num_blocks)  # one running statistic per (block, channel)
        n_proj = 1 if mode == "mix_shared" else num_blocks
        self.proj = nn.Parameter(torch.randn(n_proj, dim, width) * dim**-0.5)
        self.proj_bias = nn.Parameter(torch.zeros(n_proj, 1, width))
        self.block_emb = nn.Parameter(torch.zeros(num_blocks, 1, width))
        self.block_logits = nn.Parameter(torch.zeros(num_blocks))
        self.pos = nn.Parameter(torch.zeros(1, 1, frame_tokens, width))
        self.frame_pos = nn.Parameter(torch.zeros(1, max_frames, 1, width))
        self.queries = nn.Parameter(torch.randn(1, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, out_dim))
        for p in (self.pos, self.frame_pos, self.block_emb):
            nn.init.trunc_normal_(p, std=0.02)

    def block_weights(self) -> Tensor:
        return self.block_logits.softmax(0)

    def forward(self, feats: Tensor) -> Tensor:  # [B, L, F, H, W, D] -> [B, out]
        b, n, f, h, w, d = feats.shape
        x = self.norm(feats.permute(0, 2, 3, 4, 1, 5).reshape(b, f, h, w, n * d)).reshape(b, f * h * w, n, d)
        proj = self.proj.expand(n, -1, -1) if self.proj.shape[0] == 1 else self.proj
        x = torch.einsum("btnd,ndw->ntbw", x, proj).reshape(n, f * h * w * b, -1) + self.proj_bias
        if self.mode in ("mix_norm", "mix_shared"):
            x = F.layer_norm(x, x.shape[-1:])
        x = x.reshape(n, f, h * w, b, -1).permute(3, 0, 1, 2, 4)  # [B, L, F, HW, W]
        x = x + self.pos.unsqueeze(1) + self.frame_pos[:, :f].unsqueeze(1)
        if self.mode.startswith("mix"):
            x = (x * self.block_weights().view(1, n, 1, 1, 1)).sum(1).reshape(b, f * h * w, -1)
        else:
            x = (x + self.block_emb.view(1, n, 1, 1, -1)).reshape(b, n * f * h * w, -1)
        q = self.queries.unsqueeze(0).expand(b, -1, -1)
        out, _ = self.attn(q, x, x, need_weights=False)
        return self.mlp(out).reshape(b, -1)


class MLPFrameProbe(nn.Module):
    """Mean-pool the frame's tokens, two-layer MLP: tests whether non-linearity alone stalls the optimisation."""

    def __init__(self, dim: int, out_dim: int, width: int = 512) -> None:
        super().__init__()
        self.norm = FeatureNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, out_dim))

    def forward(self, feats: Tensor) -> Tensor:  # [B, F, H, W, D] -> [B, F, out]
        return self.mlp(self.norm(feats).mean(dim=(2, 3)))


class HybridFrameProbe(AttentiveFrameProbe):
    """Linear read of the mean-pooled frame plus a zero-initialised attentive residual: starts as the linear probe."""

    def __init__(self, dim: int, out_dim: int, **kw) -> None:
        super().__init__(dim, out_dim, **kw)
        self.fc = nn.Linear(dim, out_dim)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feats: Tensor) -> Tensor:  # [B, F, H, W, D] -> [B, F, out]
        return self.fc(self.norm(feats).mean(dim=(2, 3))) + super().forward(feats)


class ClipMeanProbe(nn.Module):
    """Mean over every token of the clip, then a linear layer (width 0) or a two-layer MLP: the capacity floor."""

    def __init__(self, dim: int, out_dim: int, width: int = 0) -> None:
        super().__init__()
        self.norm = FeatureNorm(dim)
        self.head: nn.Module = (
            nn.Linear(dim, out_dim)
            if not width
            else nn.Sequential(nn.Linear(dim, width), nn.GELU(), nn.Linear(width, out_dim))
        )

    def forward(self, feats: Tensor) -> Tensor:  # [B, F, H, W, D] -> [B, out]
        return self.head(self.norm(feats).mean(dim=(1, 2, 3)))


def build_probe(kind: str, dim: int, out_dim: int, **kw) -> nn.Module:  # noqa: PLR0911
    if kind == "linear":
        return LinearFrameProbe(dim, out_dim)
    if kind == "mlp":
        return MLPFrameProbe(dim, out_dim, **kw)
    if kind == "hybrid":
        return HybridFrameProbe(dim, out_dim, **kw)
    if kind == "attentive":
        return AttentiveFrameProbe(dim, out_dim, **kw)
    if kind == "attentive_raw":
        return AttentiveFrameProbe(dim, out_dim, token_norm=False, **kw)
    if kind == "temporal":
        return TemporalAttentiveProbe(dim, out_dim, **kw)
    if kind == "linear_clip":
        return ClipMeanProbe(dim, out_dim)
    if kind == "mlp_clip":
        return ClipMeanProbe(dim, out_dim, width=512)
    raise ValueError(f"unknown probe kind {kind!r}")
