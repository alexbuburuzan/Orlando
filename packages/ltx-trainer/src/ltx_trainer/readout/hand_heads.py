"""Readout heads that turn T token-frames into T*k dense output frames (k pixel frames per token-frame)."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ltx_trainer.readout.probes import FeatureNorm

MAX_TOKENS = 1024


class TokenNorm(nn.Module):
    """Channel standardisation (massive activations) followed by a per-token LayerNorm (attention sinks)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.feat = FeatureNorm(dim)
        self.ln = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.ln(self.feat(x))


class LinearUnfold(nn.Module):
    """Mean over the frame's tokens, one linear layer to k output frames: the capacity floor."""

    def __init__(self, dim: int, out_dim: int, k: int, **_: object) -> None:
        super().__init__()
        self.norm = FeatureNorm(dim)
        self.fc = nn.Linear(dim, k * out_dim)
        self.k, self.out_dim = k, out_dim

    def forward(self, feats: Tensor) -> Tensor:  # [B, T, H, W, D] -> [B, T, k, out]
        b, t = feats.shape[:2]
        return self.fc(self.norm(feats).mean(dim=(2, 3))).reshape(b, t, self.k, self.out_dim)


class UnfoldAttentive(nn.Module):
    """k learned queries cross-attend to one token-frame's tokens; query s reads pixel sub-frame s."""

    def __init__(self, dim: int, out_dim: int, k: int, width: int = 512, heads: int = 8, **_: object) -> None:
        super().__init__()
        self.norm = TokenNorm(dim)
        self.proj = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.zeros(1, MAX_TOKENS, width))
        self.queries = nn.Parameter(torch.randn(k, width) * 0.02)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_attn = nn.TransformerEncoderLayer(
            width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True
        )
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, out_dim))
        self.k, self.out_dim = k, out_dim
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, feats: Tensor) -> Tensor:  # [B, T, H, W, D] -> [B, T, k, out]
        b, t, h, w, _ = feats.shape
        x = self.proj(self.norm(feats)).reshape(b * t, h * w, -1) + self.pos[:, : h * w]
        q = self.queries.unsqueeze(0).expand(b * t, -1, -1)
        out, _ = self.attn(q, x, x, need_weights=False)
        out = self.self_attn(q + out)
        return self.mlp(out).reshape(b, t, self.k, self.out_dim)


class UnfoldTemporal(UnfoldAttentive):
    """UnfoldAttentive whose T*k per-frame readouts then attend to each other across the clip (learned time + slot
    embeddings, a small transformer encoder), so every output frame sees its neighbours' token-frames."""

    def __init__(
        self, dim: int, out_dim: int, k: int, width: int = 512, heads: int = 8, layers: int = 2, max_frames: int = 96, **kw: object
    ) -> None:
        super().__init__(dim, out_dim, k, width=width, heads=heads, **kw)
        self.time = nn.Parameter(torch.zeros(1, max_frames, 1, width))
        self.slot = nn.Parameter(torch.zeros(1, 1, k, width))
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, layers)
        nn.init.trunc_normal_(self.time, std=0.02)
        nn.init.trunc_normal_(self.slot, std=0.02)

    def forward(self, feats: Tensor) -> Tensor:  # [B, T, H, W, D] -> [B, T, k, out]
        b, t, h, w, _ = feats.shape
        x = self.proj(self.norm(feats)).reshape(b * t, h * w, -1) + self.pos[:, : h * w]
        q = self.queries.unsqueeze(0).expand(b * t, -1, -1)
        out, _ = self.attn(q, x, x, need_weights=False)
        out = self.self_attn(q + out).reshape(b, t, self.k, -1) + self.time[:, :t] + self.slot
        out = self.temporal(out.reshape(b, t * self.k, -1))
        return self.mlp(out).reshape(b, t, self.k, self.out_dim)


class KinematicHands(nn.Module):
    """Wraps a head so each hand group is read as 20 bone vectors: unit directions per frame, one length per bone
    per clip (a person's bones do not change length within a clip), integrated along the kinematic tree into
    wrist-relative joints and re-standardised, so the loss and metrics stay those of the position heads."""

    def __init__(self, head: nn.Module, groups: list[tuple[int, int]], scale: float = 0.03) -> None:
        super().__init__()
        from ltx_trainer.readout.hand_targets import bone_matrix  # noqa: PLC0415

        self.head, self.groups, self.scale = head, groups, scale
        self.register_buffer("tree", bone_matrix())
        self.register_buffer("mean", torch.zeros(len(groups), 60))
        self.register_buffer("std", torch.ones(len(groups), 60))

    def set_stats(self, mean: Tensor, std: Tensor) -> None:
        """Per-dimension standardisation of the full target vector (HandTargetStore.mean / std)."""
        for i, (start, stop) in enumerate(self.groups):
            self.mean[i], self.std[i] = mean[start:stop].to(self.mean), std[start:stop].to(self.std)

    def forward(self, feats: Tensor) -> Tensor:  # [B, T, H, W, D] -> [B, T, k, out]
        raw = self.head(feats)
        out = raw.clone()
        for i, (start, stop) in enumerate(self.groups):
            v = raw[..., start:stop].reshape(*raw.shape[:-1], 20, 3)
            n = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            length = n.mean(dim=(1, 2), keepdim=True) * self.scale  # [B, 1, 1, 20, 1] metres, constant over the clip
            joints = torch.einsum("jb,...bc->...jc", self.tree, v / n * length)
            out[..., start:stop] = (joints.reshape(*raw.shape[:-1], 60) - self.mean[i]) / self.std[i]
        return out


class QueryDecoder(nn.Module):
    """T*k frame queries (time + sub-frame embeddings) decode from every token of the clip through a small
    transformer decoder, so each output frame can read its neighbours' token-frames too."""

    def __init__(
        self,
        dim: int,
        out_dim: int,
        k: int,
        width: int = 512,
        heads: int = 8,
        layers: int = 2,
        max_frames: int = 96,
        **_: object,
    ) -> None:
        super().__init__()
        self.norm = TokenNorm(dim)
        self.proj = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.zeros(1, MAX_TOKENS, width))
        self.time = nn.Parameter(torch.zeros(1, max_frames, width))
        self.slot = nn.Parameter(torch.zeros(1, k, width))
        self.q_time = nn.Parameter(torch.zeros(1, max_frames, width))
        layer = nn.TransformerDecoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, out_dim))
        self.k, self.out_dim = k, out_dim
        for p in (self.pos, self.time, self.slot, self.q_time):
            nn.init.trunc_normal_(p, std=0.02)

    def forward(self, feats: Tensor) -> Tensor:  # [B, T, H, W, D] -> [B, T, k, out]
        b, t, h, w, _ = feats.shape
        mem = self.proj(self.norm(feats)).reshape(b, t, h * w, -1)
        mem = (mem + self.pos[:, None, : h * w] + self.time[:, :t, None]).reshape(b, t * h * w, -1)
        q = (self.q_time[:, :t, None] + self.slot[:, None]).reshape(1, t * self.k, -1).expand(b, -1, -1)
        out = self.decoder(q, mem)
        return self.mlp(out).reshape(b, t, self.k, self.out_dim)


def sinusoid(n: int, width: int) -> Tensor:
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    freq = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    out = torch.zeros(n, width)
    out[:, 0::2], out[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return out


class QueryDecoder2(QueryDecoder):
    """QueryDecoder whose cross-attention is windowed: query (t, slot) sees token-frames |t' - t| <= window, so it
    need not discover its own time slice (DETR-slow) but still reads its neighbours."""

    def __init__(self, dim: int, out_dim: int, k: int, width: int = 512, window: int = 1, **kw: object) -> None:
        super().__init__(dim, out_dim, k, width=width, **kw)
        self.window = window
        nn.init.normal_(self.pos, std=0.5)
        nn.init.normal_(self.slot, std=0.5)
        nn.init.normal_(self.time, std=0.5)
        nn.init.normal_(self.q_time, std=0.5)
        self._masks: dict[tuple[int, int], Tensor] = {}

    def memory_mask(self, t: int, hw: int, device: torch.device) -> Tensor:
        key = (t, hw)
        if key not in self._masks:
            tq = torch.arange(t).repeat_interleave(self.k)
            tm = torch.arange(t).repeat_interleave(hw)
            self._masks[key] = ((tq[:, None] - tm[None]).abs() > self.window).to(device)
        return self._masks[key]

    def forward(self, feats: Tensor) -> Tensor:  # [B, T, H, W, D] -> [B, T, k, out]
        b, t, h, w, _ = feats.shape
        mem = self.proj(self.norm(feats)).reshape(b, t, h * w, -1)
        mem = (mem + self.pos[:, None, : h * w] + self.time[:, :t, None]).reshape(b, t * h * w, -1)
        q = (self.q_time[:, :t, None] + self.slot[:, None]).reshape(1, t * self.k, -1).expand(b, -1, -1)
        out = self.decoder(q, mem, memory_mask=self.memory_mask(t, h * w, feats.device))
        return self.mlp(out).reshape(b, t, self.k, self.out_dim)


class AceHands(nn.Module):
    """ACE-Ego-Hand-style MANO readout (arXiv 2608.20308, released inference code): every output frame owns query
    tokens (one per hand, 21 joint tokens per hand, 4 registers, one body token) that in each of `rounds` rounds
    attend within the frame and cross-attend to their latent frame's token grid, then attend over time to the same
    token of the other 80 frames. Hand tokens give 6D rotations (global orient + 15 joints, identity-initialised) and,
    averaged over the clip, 10 MANO betas; joint tokens give direct 3D and 2D joints; the body token the body.

    forward -> dict: std [B, 81, out_dim] (direct joints / 2D / body, standardised), rot [B, 81, 2, 16, 3, 3],
    betas [B, 2, 10], joints [B, 81, 2, 21, 3] MANO joints in metres (left hand mirrored back), verts likewise.

    `nbr` > 0 lets each frame's cross-attention also read the `nbr` latent frames on either side of its own (with a
    learned offset embedding; latents outside the clip are masked), so motion across latent boundaries is visible."""

    TOKENS = 2 + 42 + 4 + 1

    def __init__(self, dim: int, out_dim: int, k: int, width: int = 384, heads: int = 8, rounds: int = 4,
                 groups: dict[str, tuple[int, int]] | None = None, num_frames: int = 81, nbr: int = 0,
                 **_: object) -> None:  # fmt: skip
        super().__init__()
        from ltx_trainer.readout.mano import ManoLayer  # noqa: PLC0415

        self.nbr = nbr
        # latent offset -nbr..nbr from the frame's own; absent at nbr 0 so older checkpoints still load
        self.offset = nn.Parameter(torch.zeros(2 * nbr + 1, 1, width)) if nbr else None

        self.norm = TokenNorm(dim)
        self.proj = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.randn(1, MAX_TOKENS, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(self.TOKENS, width) * 0.02)
        self.slot = nn.Parameter(torch.randn(k, 1, width) * 0.02)
        self.time = nn.Parameter(torch.randn(num_frames, 1, width) * 0.02)
        self.frame_layers = nn.ModuleList(
            nn.TransformerDecoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(rounds)
        )
        self.time_layers = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(rounds)
        )
        self.out_norm = nn.LayerNorm(width)
        self.rot_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 16 * 6))
        self.beta_head = nn.Linear(width, 10)
        self.joint_head = nn.Linear(width, 5)  # 3D + 2D per joint token
        self.body_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 48))
        for lin in (self.rot_head[-1], self.beta_head):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.register_buffer("eye6", torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(16), persistent=False)
        self.mano = ManoLayer()
        self.groups, self.k, self.out_dim, self.num_frames = groups or {}, k, out_dim, num_frames

    def forward(self, feats: Tensor) -> dict[str, Tensor]:
        from ltx_trainer.readout.mano import MIRROR, rot6d_to_rotmat  # noqa: PLC0415

        b, t, h, w, _ = feats.shape
        f = self.num_frames
        t_idx, s_idx = (x.to(feats.device) for x in frame_index(t, self.k, f))
        mem = self.proj(self.norm(feats)).reshape(b, t, h * w, -1) + self.pos[:, None, : h * w]
        offs = torch.arange(-self.nbr, self.nbr + 1, device=feats.device)
        lat = t_idx[:, None] + offs[None]  # [F, 2n+1] latent frames each output frame reads (its own at the centre)
        pad = ((lat < 0) | (lat >= t))[None].expand(b, -1, -1)  # [B, F, 2n+1]
        mem = mem[:, lat.clamp(0, t - 1)]  # [B, F, 2n+1, HW, W]
        if self.offset is not None:
            mem = mem + self.offset[None, None]
        mem = mem.reshape(b * f, -1, mem.shape[-1])
        pad = pad[..., None].expand(-1, -1, -1, h * w).reshape(b * f, -1) if self.nbr else None
        x = (self.queries[None] + self.slot[s_idx] + self.time[:f]).unsqueeze(0).expand(b, -1, -1, -1)
        x = x.reshape(b * f, self.TOKENS, -1)
        for frame_layer, time_layer in zip(self.frame_layers, self.time_layers, strict=True):
            x = frame_layer(x, mem, memory_key_padding_mask=pad)
            x = x.reshape(b, f, self.TOKENS, -1).transpose(1, 2).reshape(b * self.TOKENS, f, -1)
            x = time_layer(x)
            x = x.reshape(b, self.TOKENS, f, -1).transpose(1, 2).reshape(b * f, self.TOKENS, -1)
        x = self.out_norm(x).reshape(b, f, self.TOKENS, -1)
        hand, joint, body = x[:, :, :2], x[:, :, 2:44].reshape(b, f, 2, 21, -1), x[:, :, 48]
        rot = rot6d_to_rotmat((self.rot_head(hand) + self.eye6).reshape(b, f, 2, 16, 6))
        betas = self.beta_head(hand.mean(1))  # [B, 2, 10], one shape per hand per clip
        joints, verts = self.mano(rot.reshape(-1, 16, 3, 3), betas[:, None].expand(b, f, 2, 10).reshape(-1, 10))
        mirror = torch.stack([MIRROR, torch.ones(3)]).to(feats.device)[None, None, :, None]  # left hand mirrored back
        joints = joints.reshape(b, f, 2, 21, 3) * mirror
        jt = self.joint_head(joint)  # [B, F, 2, 21, 5]
        std = feats.new_zeros(b, f, self.out_dim)
        for i, side in enumerate(("left", "right")):
            a, z = self.groups[f"{side}3d"]
            std[..., a:z] = jt[:, :, i, 1:, :3].reshape(b, f, -1)
            a, z = self.groups[f"{side}2d"]
            std[..., a:z] = jt[:, :, i, :, 3:].reshape(b, f, -1)
        a, z = self.groups["body3d"]
        std[..., a:z] = self.body_head(body)
        return {"std": std, "rot": rot, "betas": betas, "joints": joints,
                "verts": verts.reshape(b, f, 2, 778, 3) * mirror}  # fmt: skip


def build_head(kind: str, dim: int, out_dim: int, k: int, **kw) -> nn.Module:
    if kind == "linear":
        return LinearUnfold(dim, out_dim, k, **kw)
    if kind == "unfold":
        return UnfoldAttentive(dim, out_dim, k, **kw)
    if kind == "unfold_t":
        return UnfoldTemporal(dim, out_dim, k, **kw)
    if kind == "decoder":
        return QueryDecoder(dim, out_dim, k, **kw)
    if kind == "decoder2":
        return QueryDecoder2(dim, out_dim, k, **kw)
    if kind == "ace":
        return AceHands(dim, out_dim, k, **kw)
    raise ValueError(f"unknown head {kind!r}")


def frame_index(num_tokens: int, k: int, num_frames: int = 81) -> tuple[Tensor, Tensor]:
    """(token-frame, slot) that predicts each pixel frame. k=8: latent t>=1 covers 8t-7..8t, latent 0 frame 0;
    k=2 (V-JEPA tubelets over frames 1..80): tubelet j covers 2j+1, 2j+2; k=1: identity."""
    t_idx, s_idx = torch.zeros(num_frames, dtype=torch.long), torch.zeros(num_frames, dtype=torch.long)
    for f in range(num_frames):
        if k == 1:
            t, s = f, 0
        elif f == 0:
            t, s = 0, k - 1
        else:
            t, s = (f - 1) // k + 1, (f - 1) % k
            if k == 2:  # V-JEPA layout has no separate frame-0 tubelet
                t -= 1
        t_idx[f], s_idx[f] = min(t, num_tokens - 1), s
    return t_idx, s_idx


def unfold(pred: Tensor, t_idx: Tensor, s_idx: Tensor) -> Tensor:
    """[B, T, k, out] -> [B, 81, out]."""
    return pred[:, t_idx, s_idx]
