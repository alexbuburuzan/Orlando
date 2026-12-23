"""CleanDIFT for the fine-tuned DiT: a second LoRA learns to produce, from clean latents, the block features the
frozen model computes on noised latents (Stracke et al., CVPR 2025; reference github.com/CompVis/cleandift).

Teacher = base + fine-tune LoRA on latents noised at a teacher sigma; student = the same weights plus the trainable
`clean` adapter, fed the clean latents. Per clip, 3 sigmas are drawn stratified over (0, 1) with independent noise,
one student forward serves them all, and sigma-conditioned point-wise projection heads (stacked FFNs, AdaRMS-modulated
by a Fourier/MLP embedding of sigma) map the student's block features onto each teacher's; the loss is the negative
cosine similarity; the student's own timestep conditioning is a learned scalar (paper init t=261/999). The heads are
discarded at extraction: the raw student features are read with
`extract_features.py --extra-lora ... --sigmas 0 --cond-sigma auto`. With `--bottleneck N` the heads read the student
through a learned linear map to N channels, which is kept (`down.<block>` in heads.pt) as the compressed readout
(native_gloss_probe.py --projector). With `--standardise-teacher` the cosine is taken after standardising teacher and
prediction with per-channel teacher statistics (fit on the first train clips, saved as teacher_stats.pt): the raw
cosine is dominated by the few massive-activation channels shared by every clip, which a 1024-channel code can match
while dropping the clip-specific content (the first b1024 projector probed at chance on gloss200).

With `--student-latent-root` the student reads other latents of the same clips than the teacher: raw source frames
(encode_windows.py --input raw, 4 latents) against the teacher's BiT + matte cutout (8 latents), the teacher's tokens
averaged over each pair of latents onto the student's grid, so the adapter has to absorb the preprocessing as well.

Deviations from the reference, forced by the 22B int8 model: a rank-64 LoRA instead of full fine-tuning (lr 1e-4
instead of 1e-5, AdamW without weight decay, 50-step warmup + cosine to 0.1 and grad clip 1.0 instead of a constant lr
after 2000 warmup steps), batch 1 clip x accum 2 instead of 8 images, head FFN expansion 0.25 instead of 1, and the
learned timestep at 10x the adapter lr (the reference's Adam step on t in [0, 999] leaves it effectively fixed). The
single-sigma MSE recipe of the first run (bsl1000_25k_r64) was dropped after this one matched or beat it.

With `--contrastive L` an InfoNCE term (weight L) is added at one fixed teacher sigma: each foreground 4 x 4 cell of
the projected student must pick its own teacher cell among the same cell at the clip's other latents and in queued
teacher clips by the same signer (frozen teacher, so a queue is as good as a batch; same-signer only, since negatives
from other signers would reward encoding identity).

With `--cf-pairs` (build_cf_windows.py) the training clips are spot-centred windows and a cross-signer InfoNCE term
(weight `--cf-weight`) is added: the projected student's span vector (per-cell foreground means over the sign's latents,
teacher-standardised) must pick the teacher's span vector of a counterfactual partner (same group, other signer) among
queued teacher spans of other groups, half of them by the anchor's own signer, so identity cannot carry the match.

With `--captions` (partial_captions.py store) teacher and student read the window under its own partial captions
instead of the one generic caption: each step takes two consecutive cuts of the window (one readout step apart), both
are aligned, and `--delta-weight` adds the relative error of the projected student's change between the two against
the teacher's (same noise for both), so the caption's effect is distilled and not only the shared content.

The adapter is saved as safetensors with rank/alpha/targets/student_sigma metadata.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate.utils import send_to_device
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset, default_collate

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ltx_trainer import logger
from ltx_trainer.bg_tokens import SamplingDropConfig, block_scores, foreground_mask
from ltx_trainer.datasets import PrecomputedDataset, SafeItems, collate_safe
from ltx_trainer.readout.dit_source import DEFAULT_CAPTION_CACHE
from ltx_trainer.readout.features import DEFAULT_CAPTION, DiTFeatureExtractor
from ltx_trainer.training_strategies.keyframe_conditioning import FixedDraw


def parse_skip(text: str | None) -> list[int]:
    """``1,2,3`` or ``@<json>:<key>`` (block_influence.py output, ``sets/<key>/blocks``)."""
    text = str(text or "")
    if text.startswith("@"):
        path, key = text[1:].rsplit(":", 1)
        return [int(v) for v in json.loads(Path(path).read_text())["sets"][key]["blocks"]]
    return [int(v) for v in text.split(",") if v.strip()]


def parse_blocks(text: str) -> list[int]:
    """``24,28,32,36`` or ranges, ``0-47``."""
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def read_clip_list(path: Path) -> list[str]:
    return [line.split("\t")[0].strip() for line in path.read_text().splitlines() if line.strip()]


class PairedLatents(torch.utils.data.Dataset):
    """The teacher's sample plus the same clip's student latents (``student_latents``), matched by clip path."""

    def __init__(self, teacher: PrecomputedDataset, student: PrecomputedDataset) -> None:
        self.teacher, self.student = teacher, student
        index = {student.rel_path(i): i for i in range(len(student))}
        names = [teacher.rel_path(i) for i in range(len(teacher))]
        missing = [n for n in names if n not in index]
        if missing:
            raise FileNotFoundError(f"{len(missing)} clips have no student latents, e.g. {missing[:3]}")
        self.map = [index[n] for n in names]

    def __len__(self) -> int:
        return len(self.teacher)

    def rel_path(self, i: int) -> str:
        return self.teacher.rel_path(i)

    def __getitem__(self, i: int) -> dict:
        return {**self.teacher[i], "student_latents": self.student[self.map[i]]["latents"]}


class StoredCaption:
    """One partial caption of the store (trimmed pre-connector features), re-padded on the left to its width."""

    def __init__(self, entry: dict) -> None:
        self.feats, self.width, self.text = entry["feats"], entry["width"], entry["text"]

    def conditions(self, batch_size: int, device: torch.device) -> dict:
        pad = self.width - self.feats.shape[0]
        feats = torch.cat([self.feats.new_zeros(pad, self.feats.shape[1]), self.feats]).to(device)
        mask = torch.cat([torch.zeros(pad, dtype=torch.long), torch.ones(self.feats.shape[0], dtype=torch.long)])
        return {
            "video_prompt_embeds": feats.unsqueeze(0).expand(batch_size, -1, -1),
            "prompt_attention_mask": mask.to(device).unsqueeze(0).expand(batch_size, -1),
            "prompt": [self.text] * batch_size,
        }


def load_captions(root: Path, clips: list[str]) -> dict[str, list[dict]]:
    """path -> the window's cuts in readout order, from every `shard_*.pt` of a partial_captions.py store."""
    store: dict[str, list[dict]] = {}
    for p in sorted(root.glob("shard_*of*.pt")):
        store.update(torch.load(p, map_location="cpu", weights_only=False))
    missing = [c for c in clips if c not in store]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips have no partial captions in {root}, e.g. {missing[:3]}")
    return store


def delta_error(sp: Tensor, sc: Tensor, tp: Tensor, tc: Tensor, floor: float = 0.02) -> Tensor:
    """|(sc - sp) - (tc - tp)|^2 / (|tc - tp|^2 + floor^2 |tc|^2) over every token: ~1 = no caption change shown.
    The floor (a share of the feature norm) keeps cuts the teacher barely notices from dominating."""
    dt = tc.float() - tp.float()
    den = dt.square().sum() + floor**2 * tc.float().square().sum()
    return ((sc.float() - sp.float()) - dt).square().sum() / den


def student_view(batch: dict) -> dict:
    """The student's input: the clip's own student latents (--student-latent-root) when present, else the teacher's."""
    return {**batch, "latents": batch["student_latents"]} if "student_latents" in batch else batch


def pool_to_student(feats: dict[int, Tensor], batch: dict) -> dict[int, Tensor]:
    """Teacher window tokens averaged in time onto the student's latent grid: latent 0 (the repeated first frame) onto
    latent 0, then each run of r = (Ft-1)/(Fs-1) teacher latents onto one student latent (cutout 8 -> raw 4: pairs).
    Tokens are frame-major ([B, F*H*W, D]); identity when the student has the teacher's grid."""
    if "student_latents" not in batch:
        return feats
    ft, fs = int(batch["latents"]["num_frames"][0]), int(batch["student_latents"]["num_frames"][0])
    if ft == fs:
        return feats
    if fs < 2 or (ft - 1) % (fs - 1):
        raise ValueError(f"teacher {ft} latents do not pool onto the student's {fs}")
    r = (ft - 1) // (fs - 1)
    hw = int(batch["latents"]["height"][0]) * int(batch["latents"]["width"][0])
    out = {}
    for i, x in feats.items():
        b, _, d = x.shape
        x = x.reshape(b, ft, hw, d)
        rest = x[:, 1:].float().reshape(b, fs - 1, r, hw, d).mean(2).to(x.dtype)
        out[i] = torch.cat([x[:, :1], rest], 1).reshape(b, fs * hw, d)
    return out


class Distiller:
    def __init__(self, ex: DiTFeatureExtractor, blocks: list[int], rank: int, alpha: int, student_sigma: float) -> None:
        self.ex = ex
        ex._ensure_loaded()
        ex.close()  # its hooks detach; ours must keep the graph
        self.peft = ex.transformer
        targets = ex.config["lora"]["target_modules"]
        self.peft.add_adapter("clean", LoraConfig(r=rank, lora_alpha=alpha, target_modules=targets, lora_dropout=0.0))
        self.lora_model = self.peft.base_model
        self.model = ex.model
        self.blocks = blocks
        self.captured: dict[int, Tensor] = {}
        self.params = [p for n, p in self.peft.named_parameters() if ".clean." in n]
        self.student_sigma = nn.Parameter(torch.tensor(float(student_sigma), device=ex.device))
        for i in blocks:

            def hook(_m, _a, _k, output, idx=i) -> None:
                self.captured[idx] = output[0].x

            self.model.transformer_blocks[i].register_forward_hook(hook, with_kwargs=True)
        # Nothing past the deepest distilled block is needed by either pass.
        self.model.transformer_blocks = self.model.transformer_blocks[: max(blocks) + 1]
        self.meta = {"rank": str(rank), "alpha": str(alpha), "targets": ",".join(targets)}
        n = sum(p.numel() for p in self.params)
        logger.info(f"clean adapter: rank {rank}, {n / 1e6:.1f} M params on {len(targets)} module types")

    def set_student(self, student: bool) -> None:
        self.lora_model.set_adapter(["default", "clean"] if student else "default")
        self.ex.set_skips_active(student)  # a pruned student (--student-skip-blocks) against the full-depth teacher
        for n, p in self.peft.named_parameters():
            p.requires_grad_(student and ".clean." in n)

    def forward(self, batch: dict, sigma: float, noise: Tensor, cond_sigma: Tensor | None = None) -> dict[int, Tensor]:
        """Hooked window-token features [B, seq, D] of one forward on latents noised at `sigma` (no keyframe path).
        `cond_sigma` replaces the timestep conditioning (the student: clean latents, learned conditioning)."""
        ex = self.ex
        latents = batch["latents"]["latents"]
        b = latents.shape[0]
        fixed = FixedDraw(sigma=torch.full((b,), float(sigma)), noise=noise, cond_idx=0)
        batch = {**batch, "conditions": ex._conditions(batch, b)}
        inputs = ex.strategy.prepare_training_inputs(batch, ex._sampler, fixed=fixed)
        if cond_sigma is not None:
            video = inputs.video
            inputs.video = dataclasses.replace(
                video,
                timesteps=torch.ones_like(video.timesteps) * cond_sigma.to(video.timesteps.dtype),
                sigma=torch.ones_like(video.sigma) * cond_sigma.to(video.sigma.dtype),
            )
        self.captured.clear()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            self.model(video=inputs.video, audio=None, perturbations=None)
        seq = inputs.video.latent.shape[1]
        out = {i: x[:, :seq] for i, x in self.captured.items()}
        self.captured.clear()
        return out

    def student(self, batch: dict) -> dict[int, Tensor]:
        """Clean student latents (sigma 0, so the noise is never mixed in) with the learned conditioning."""
        self.set_student(True)
        batch = student_view(batch)
        return self.forward(batch, 0.0, torch.zeros_like(batch["latents"]["latents"]), cond_sigma=self.student_sigma)

    def teacher(self, batch: dict, sigma: float, noise: Tensor) -> dict[int, Tensor]:
        """Teacher tokens on the teacher's latents at `sigma`, pooled onto the student's latent grid."""
        with torch.no_grad():
            self.set_student(False)
            return {i: x.detach() for i, x in pool_to_student(self.forward(batch, sigma, noise), batch).items()}

    def save(self, path: Path) -> None:
        sd = {
            k: v.detach().to("cpu", torch.bfloat16).contiguous()
            for k, v in get_peft_model_state_dict(self.peft, adapter_name="clean").items()
            if ".block." not in k  # adapters inside pruned (_SkipBlock-wrapped) blocks are never used
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, path, metadata={**self.meta, "student_sigma": f"{self.student_sigma.item():.6f}"})


# --- sigma-conditioned projection heads, after the reference's src/layers.py (RMSNorm/AdaRMSNorm, SwiGLU FFN with
# zero-initialised output, Fourier sigma embedding through a small mapping MLP) --------------------------------------


def rms_norm(x: Tensor, scale: Tensor, eps: float = 1e-6) -> Tensor:
    xf = x.float()
    return (xf * scale.float() * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


class AdaRMSNorm(nn.Module):
    def __init__(self, dim: int, cond: int) -> None:
        super().__init__()
        self.linear = nn.Linear(cond, dim, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        return rms_norm(x, self.linear(cond)[:, None, :] + 1)


class FFBlock(nn.Module):
    """x + down(swiglu(up(adarms(x, cond)))); down is zero-initialised so the head starts as the identity."""

    def __init__(self, dim: int, d_ff: int, cond: int) -> None:
        super().__init__()
        self.norm = AdaRMSNorm(dim, cond)
        self.up = nn.Linear(dim, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, dim, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h, gate = self.up(self.norm(x, cond)).chunk(2, dim=-1)
        return x + self.down(h * F.silu(gate))


class FFBlockPlain(nn.Module):
    def __init__(self, dim: int, d_ff: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.up = nn.Linear(dim, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, dim, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: Tensor) -> Tensor:
        h, gate = self.up(rms_norm(x, self.scale)).chunk(2, dim=-1)
        return x + self.down(h * F.silu(gate))


class Mapping(nn.Module):
    """Fourier features of sigma -> linear -> two FFNs -> RMS-normalised conditioning vector."""

    def __init__(self, width: int = 256, d_ff: int = 768, depth: int = 2) -> None:
        super().__init__()
        self.register_buffer("freq", torch.randn(width // 2, 1))
        self.proj = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList([FFBlockPlain(width, d_ff) for _ in range(depth)])
        self.scale_in = nn.Parameter(torch.ones(width))
        self.scale_out = nn.Parameter(torch.ones(width))

    def forward(self, sigma: Tensor) -> Tensor:  # [B] -> [B, width]
        f = 2 * math.pi * sigma[:, None].float() @ self.freq.T
        x = rms_norm(self.proj(torch.cat([f.cos(), f.sin()], dim=-1)), self.scale_in)
        for b in self.blocks:
            x = b(x)
        return rms_norm(x, self.scale_out)


class Heads(nn.Module):
    """One stack of `depth` sigma-conditioned FFNs per distilled block. With `bottleneck` the student's features first
    pass a per-block linear `down` to that width (the readout features: sigma-free, kept after training) and a linear
    `up` back, so every teacher sigma must be predicted from the narrow code."""

    def __init__(self, blocks: list[int], dim: int, depth: int, expansion: float, bottleneck: int = 0) -> None:
        super().__init__()
        self.mapping = Mapping()
        self.stacks = nn.ModuleDict(
            {str(i): nn.ModuleList([FFBlock(dim, int(dim * expansion), 256) for _ in range(depth)]) for i in blocks}
        )
        self.bottleneck = bottleneck
        if bottleneck:
            self.down = nn.ModuleDict({str(i): nn.Linear(dim, bottleneck) for i in blocks})
            self.up = nn.ModuleDict({str(i): nn.Linear(bottleneck, dim) for i in blocks})

    def forward(self, feats: dict[int, Tensor], sigma: Tensor) -> dict[int, Tensor]:
        return {i: self.block(i, x, sigma) for i, x in feats.items()}

    def block(self, i: int, x: Tensor, sigma: Tensor) -> Tensor:
        """Head `i` on the heads' device; the result goes back to x's device."""
        dev, hdev = x.device, self.mapping.freq.device
        x = x.to(hdev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):  # features arrive in bf16, weights are fp32
            cond = self.mapping(sigma.to(hdev))
            if self.bottleneck:
                x = self.up[str(i)](self.down[str(i)](x))
            for layer in self.stacks[str(i)]:
                x = layer(x, cond)
        return x.to(dev)


def cos(a: Tensor, b: Tensor) -> Tensor:
    return F.cosine_similarity(a.float(), b.float(), dim=-1).mean()


def feature_loss(
    student: dict[int, Tensor], teacher: dict[int, Tensor], stats: dict[int, tuple[Tensor, Tensor]] | None = None
) -> tuple[Tensor, dict[int, float]]:
    def z(i: int, x: Tensor) -> Tensor:
        return x if stats is None else (x.float() - stats[i][0]) / stats[i][1]

    per_block = {i: -cos(z(i, student[i]), z(i, t)) for i, t in teacher.items()}
    total = sum(per_block.values()) / len(per_block)
    return total, {i: v.item() for i, v in per_block.items()}


SIGNERS = Path("data/BOBSL/identities/episode2signer_verified.txt")


def load_signers(path: Path) -> dict[str, str]:
    return dict(line.strip().split(":") for line in path.read_text().splitlines() if ":" in line)


def latent_grid(batch: dict) -> tuple[int, int, int]:
    lat = batch["latents"]
    return int(lat["num_frames"][0]), int(lat["height"][0]), int(lat["width"][0])


def cells(x: Tensor, grid: tuple[int, int, int], g: int) -> Tensor:
    """Window tokens [1, F*H*W, D] -> [F, g*g, D], the mean over each cell of a g x g grid per latent."""
    f, h, w = grid
    return x.float().reshape(f, g, h // g, g, w // g, x.shape[-1]).mean((2, 4)).reshape(f, g * g, -1)


def foreground_cells(latents: Tensor, g: int, min_frac: float) -> Tensor:
    """Clean latents [1, C, F, H, W] -> [F, g*g] bool: cells with at least `min_frac` latent-rule foreground tokens."""
    _, c, f, h, w = latents.shape
    tokens = latents.float().permute(0, 2, 3, 4, 1).reshape(1, f * h * w, c)
    fg = foreground_mask(block_scores(tokens, (f, h, w)), (f, h, w), SamplingDropConfig())
    return fg.float().reshape(f, g, h // g, g, w // g).mean((2, 4)).reshape(f, g * g) >= min_frac


def foreground_tokens(latents: Tensor) -> Tensor:
    """Clean latents [1, C, F, H, W] -> [F*H*W] bool latent-rule foreground."""
    _, c, f, h, w = latents.shape
    tokens = latents.float().permute(0, 2, 3, 4, 1).reshape(1, f * h * w, c)
    return foreground_mask(block_scores(tokens, (f, h, w)), (f, h, w), SamplingDropConfig())[0]


def span_vector(
    x: Tensor, fg: Tensor, grid: tuple[int, int, int], span: list[int], g: int, stats: tuple[Tensor, Tensor]
) -> Tensor | None:
    """Tokens [1, F*H*W, D] -> unit [g*g*D]: standardised foreground means per cell over latents span[0]..span[1]
    (cells without foreground are 0). None when the span has no foreground."""
    f, h, w = grid
    j0, j1 = span
    z = ((x[0].float() - stats[0]) / stats[1]).reshape(f, h, w, -1)[j0 : j1 + 1]
    m = fg.reshape(f, h, w)[j0 : j1 + 1].float()
    if not m.any():
        return None
    n = z.shape[0]
    sums = (z * m[..., None]).reshape(n, g, h // g, g, w // g, -1).sum((0, 2, 4))
    counts = m.reshape(n, g, h // g, g, w // g).sum((0, 2, 4))
    return F.normalize((sums / counts.clamp_min(1)[..., None]).flatten(), dim=0)


def unit(x: Tensor, stats: tuple[Tensor, Tensor]) -> Tensor:
    return F.normalize((x.float() - stats[0]) / stats[1], dim=-1)


def info_nce(anchor: Tensor, own: Tensor, queue: Tensor | None, fg: Tensor, tau: float) -> tuple[Tensor, Tensor]:
    """Anchor / own teacher cells [F, G, D] and queued teacher clips [M, F, G, D], unit vectors: each foreground anchor
    (t, c) must pick own[t, c] among own[:, c] and queue[:, :, c]. Returns the loss and the top-1 accuracy."""
    t_idx, c_idx = fg.nonzero(as_tuple=True)
    a = anchor[t_idx, c_idx]
    n = torch.arange(len(t_idx), device=a.device)
    logits = torch.einsum("nd,fgd->ngf", a, own.to(a.dtype))[n, c_idx]
    if queue is not None and len(queue):
        q = queue.to(a.device, a.dtype).permute(2, 0, 1, 3).flatten(1, 2)
        logits = torch.cat([logits, torch.einsum("nd,gkd->ngk", a, q)[n, c_idx]], 1)
    loss = F.cross_entropy(logits / tau, t_idx)
    return loss, (logits.argmax(1) == t_idx).float().mean()


def draw_sigmas(bins: int, rng: random.Random) -> list[float]:
    """One draw per bin of (0, 1)."""
    return [min(0.99, max(0.01, (i + rng.random()) / bins)) for i in range(bins)]


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--lora", required=True)
    ap.add_argument("--latent-root", required=True)
    ap.add_argument(
        "--student-latent-root", type=Path, default=None,
        help="the student's own latents of the same clips (encode_windows.py --input raw); the teacher's tokens are "
             "averaged in time onto the student's latents. Default: the student sees the teacher's clean latents",
    )  # fmt: skip
    ap.add_argument("--train-list", type=Path, required=True)
    ap.add_argument("--heldout-list", type=Path, required=True)
    ap.add_argument("--blocks", default="24,28,32,36", help="distilled blocks, e.g. 24,28,32,36 or 0-47")
    ap.add_argument("--sigma-bins", type=int, default=3, help="teacher sigmas per clip, one per stratum of (0, 1)")
    ap.add_argument("--eval-sigmas", default="0.25,0.5,0.75", help="teacher sigmas the held-out match is reported at")
    ap.add_argument("--heads-depth", type=int, default=3, help="FFNs per projection head")
    ap.add_argument("--heads-expansion", type=float, default=0.25)
    ap.add_argument("--bottleneck", type=int, default=0, help="learned linear readout width before the heads (0: none)")
    ap.add_argument(
        "--student-sigma", type=float, default=0.26, help="init of the student's learned timestep (input stays clean)"
    )
    ap.add_argument("--standardise-teacher", action="store_true", help="cosine on per-channel standardised features")
    ap.add_argument("--stats-clips", type=int, default=32, help="train clips the teacher statistics are fit on")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--heads-lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=1500, help="optimizer steps")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--heads-device", default=None, help="e.g. cuda:1: the heads and their optimizer on a 2nd GPU")
    ap.add_argument(
        "--student-skip-blocks",
        default="",
        help="blocks the student skips (identity), '1,2' or '@sets.json:key'; teacher runs all",
    )
    ap.add_argument("--contrastive", type=float, default=0.0, help="weight of the InfoNCE term (0: off)")
    ap.add_argument("--contrastive-sigma", type=float, default=0.5, help="teacher sigma of the InfoNCE term")
    ap.add_argument("--contrastive-tau", type=float, default=0.1)
    ap.add_argument("--contrastive-queue", type=int, default=32, help="queued teacher clips per signer")
    ap.add_argument("--contrastive-grid", type=int, default=4, help="cells per side of each latent")
    ap.add_argument("--contrastive-min-fg", type=float, default=0.25, help="anchor cells: foreground share")
    ap.add_argument("--cf-pairs", type=Path, default=None, help="pairs.json of build_cf_windows.py")
    ap.add_argument("--cf-weight", type=float, default=0.1)
    ap.add_argument("--cf-tau", type=float, default=0.1)
    ap.add_argument("--cf-queue-signer", type=int, default=64, help="queued teacher spans per signer")
    ap.add_argument("--cf-queue", type=int, default=256, help="queued teacher spans over all signers")
    ap.add_argument(
        "--captions", type=Path, default=None, help="partial_captions.py store: per-window partial captions"
    )
    ap.add_argument("--delta-weight", type=float, default=1.0, help="weight of the caption-change term (--captions)")
    ap.add_argument("--delta-raw-weight", type=float, default=0.0,
                    help="weight of the caption-change term on the raw student features, before the heads")  # fmt: skip
    ap.add_argument("--eval-limit", type=int, default=0, help="held-out clips evaluated (0: all)")
    ap.add_argument("--resume", action="store_true", help="continue from <out-dir>/state.pt when it exists")
    ap.add_argument("--max-minutes", type=float, default=0, help="save the state and exit 0 after this long (0: off)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    t_start = time.time()

    if args.heads_device and (args.standardise_teacher or args.contrastive > 0 or args.cf_pairs is not None):
        ap.error("--heads-device supports the plain alignment loss only")
    if args.captions and (
        args.standardise_teacher or args.contrastive > 0 or args.cf_pairs or args.student_latent_root
    ):
        ap.error("--captions supports the plain alignment loss only")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    blocks = parse_blocks(args.blocks)
    eval_sigmas = [float(x) for x in args.eval_sigmas.split(",")]
    skip = parse_skip(args.student_skip_blocks)
    ex = DiTFeatureExtractor(
        args.config, lora_path=args.lora, layers=blocks, quantization=args.quantization, device=device,
        latent_root=args.latent_root, keyframe=False, skip_blocks=skip,
    )  # fmt: skip
    if skip:
        logger.info(f"student skips blocks {skip}; teacher keeps the full depth")
    ex.encode_caption(DEFAULT_CAPTION, cache=DEFAULT_CAPTION_CACHE)
    dist = Distiller(ex, blocks, args.rank, args.alpha, args.student_sigma)
    if args.student_latent_root is not None:
        dist.meta["student_input"] = str(args.student_latent_root)
        logger.info(f"student reads {args.student_latent_root}; teacher reads {args.latent_root}")
    dist.model.set_gradient_checkpointing(True)
    dim = dist.model.transformer_blocks[0].attn1.to_q.in_features
    hdev = torch.device(args.heads_device or "cuda")
    heads = Heads(blocks, dim, args.heads_depth, args.heads_expansion, args.bottleneck).to(hdev)
    groups = [
        {"params": dist.params, "lr": args.lr},
        {"params": [dist.student_sigma], "lr": args.lr * 10},
        {"params": list(heads.parameters()), "lr": args.heads_lr},
    ]
    logger.info(f"projection heads: {sum(p.numel() for p in heads.parameters()) / 1e6:.1f} M params (dim {dim})")
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.99))

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        p = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))

    datasets: dict[str, object] = {}

    def loader(clips: list[str], shuffle_seed: int | None, start: int = 0) -> DataLoader:
        key = str(len(clips))
        if key not in datasets:
            datasets[key] = ex.dataset(clips)
            if args.student_latent_root is not None:
                student = PrecomputedDataset(str(args.student_latent_root), data_sources=["latents"], clip_list=clips)
                datasets[key] = PairedLatents(datasets[key], student)
        ds = datasets[key]
        order = list(range(len(ds)))
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(order)
        order = order[start:]
        dl = DataLoader(
            Subset(SafeItems(ds), order), batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_safe,
            pin_memory=False,
        )  # fmt: skip
        return dl, [ds.rel_path(i) for i in order]

    def safe_batches(clips: list[str], shuffle_seed: int | None):  # noqa: ANN202
        """(name, batch) over the clips; an unusable clip is skipped and a dead worker rebuilds the loader past it."""
        dl, names = loader(clips, shuffle_seed)
        it, pos, bad_run, rebuilds = iter(dl), 0, 0, 0
        while pos < len(names):
            try:
                batch = next(it)
            except StopIteration:
                break
            except Exception as e:
                rebuilds += 1
                if rebuilds > 3:
                    raise
                logger.warning(f"DataLoader failed at {names[pos]} ({type(e).__name__}: {e}); skipping it, rebuilding")
                dl, _ = loader(clips, shuffle_seed, start=pos + 1)
                it, pos = iter(dl), pos + 1
                continue
            name, pos = names[pos], pos + 1
            if batch is None:
                bad_run += 1
                logger.warning(f"skipping unusable clip {name}")
                if bad_run >= 50:
                    raise RuntimeError("50 unusable clips in a row: the data is broken")
                continue
            bad_run, rebuilds = 0, 0
            yield name, batch

    held = read_clip_list(args.heldout_list)
    train_clips = read_clip_list(args.train_list)
    if args.eval_limit:
        held = held[: args.eval_limit]
    caps = load_captions(args.captions, train_clips + held) if args.captions else None
    if caps is not None:
        dist.meta["captions"] = str(args.captions)
        logger.info(f"partial captions: {sum(len(caps[c]) for c in train_clips)} for {len(train_clips)} train clips")

    def cut_pair(name: str, r: random.Random) -> tuple[dict, dict]:
        """Two consecutive cuts of the window: the caption before and after one readout step."""
        cuts = caps[name]
        c = r.randrange(1, len(cuts))
        return cuts[c - 1], cuts[c]

    def caption_step(name: str, batch: dict) -> tuple[dict, list[Tensor], list[Tensor]]:
        """Teacher and student under both cuts (the same noise per sigma for both), alignment of each plus the
        caption-change term, backpropagated one (sigma, block) head at a time as in the plain recipe."""
        pair = cut_pair(name, rng)
        sigmas = draw_sigmas(args.sigma_bins, rng)
        noises = [torch.randn_like(batch["latents"]["latents"]) for _ in sigmas]
        dist.model.eval()
        tch = []
        for e in pair:
            ex.caption = StoredCaption(e)
            tch.append(
                [
                    {i: v.to(hdev) for i, v in dist.teacher(batch, s, z).items()}
                    for s, z in zip(sigmas, noises, strict=True)
                ]
            )
        dist.model.train()
        stu = []
        for e in pair:
            ex.caption = StoredCaption(e)
            stu.append(dist.student(batch))
        det = [{i: x.detach().to(hdev).requires_grad_() for i, x in s.items()} for s in stu]
        per_block: dict = {}
        dsum = rsum = 0.0
        for si, s in enumerate(sigmas):
            sig = torch.full((1,), s, device=hdev)
            for i in blocks:
                hp, hc = heads.block(i, det[0][i], sig), heads.block(i, det[1][i], sig)
                tp, tc = tch[0][si][i], tch[1][si][i]
                align = -(cos(hp, tp) + cos(hc, tc)) / 2
                de = delta_error(hp, hc, tp, tc)
                loss = align + args.delta_weight * de
                if args.delta_raw_weight:  # the same change error on the raw student (the readout's features)
                    de_raw = delta_error(det[0][i], det[1][i], tp, tc)
                    loss = loss + args.delta_raw_weight * de_raw
                    rsum += de_raw.item()
                (loss / (len(sigmas) * len(blocks) * args.accum)).backward()
                per_block[i] = per_block.get(i, 0.0) + align.item() / len(sigmas)
                dsum += de.item()
        per_block["delta"] = dsum / (len(sigmas) * len(blocks))
        if args.delta_raw_weight:
            per_block["delta_raw"] = rsum / (len(sigmas) * len(blocks))
        outs = [x[i] for x in stu for i in blocks]
        grads = [d[i].grad.to(x[i]) for x, d in zip(stu, det, strict=True) for i in blocks]
        return per_block, outs, grads

    @torch.no_grad()
    def teacher_stats(clips: list[str]) -> dict[int, tuple[Tensor, Tensor]]:
        """Per-block, per-channel mean and std of the teacher's tokens, pooled over the stratified sigmas."""
        dist.model.eval()
        n, s1, s2 = 0, {}, {}
        for _, batch in safe_batches(clips, None):
            batch = send_to_device(batch, device)
            for s in draw_sigmas(args.sigma_bins, rng):
                teacher = dist.teacher(batch, s, torch.randn_like(batch["latents"]["latents"]))
                for i, t in teacher.items():
                    f = t.double().reshape(-1, t.shape[-1])
                    s1[i], s2[i] = s1.get(i, 0.0) + f.sum(0), s2.get(i, 0.0) + (f * f).sum(0)
                n += f.shape[0]
        out = {i: ((s1[i] / n).float(), (s2[i] / n - (s1[i] / n) ** 2).clamp_min(1e-6).sqrt().float()) for i in blocks}
        summary = [
            f"b{i} |mu| max {m.abs().max():.1f} sd max {d.max():.1f} med {d.median():.2f}" for i, (m, d) in out.items()
        ]
        logger.info(f"teacher stats on {len(clips)} clips: {', '.join(summary)}")
        dist.model.train()
        return out

    def partner_batch(key: str) -> dict:
        return send_to_device(default_collate([partner_ds[partner_idx[key]]]), device)

    def span_vectors(feats: dict[int, Tensor], batch: dict, key: str) -> dict[int, Tensor] | None:
        win = cf["windows"][key]
        fg = foreground_tokens(batch["latents"]["latents"])
        out = {i: span_vector(x, fg, latent_grid(batch), win["span"], args.contrastive_grid, zstats[i])
               for i, x in feats.items()}  # fmt: skip
        return None if any(v is None for v in out.values()) else out

    def cf_negatives(signer: str, group: int) -> list[dict]:
        seen, out = set(), []
        for e in [*cf_by_signer.get(signer, ()), *cf_all]:
            if e["group"] != group and id(e) not in seen:
                seen.add(id(e))
                out.append(e)
        return out

    def cf_nce(anchor: Tensor, positive: Tensor, negatives: list[Tensor], tau: float) -> tuple[Tensor, Tensor]:
        keys = torch.stack([positive, *[n.to(positive.device, positive.dtype) for n in negatives]])
        logits = (keys @ anchor.to(keys.dtype)) / tau
        return F.cross_entropy(
            logits[None], torch.zeros(1, dtype=torch.long, device=logits.device)
        ), logits.argmax() == 0

    def contrastive_cells(
        batch: dict, student: dict[int, Tensor], teacher: dict[int, Tensor]
    ) -> tuple[dict, dict, Tensor]:
        """Unit-norm cells of the projected student and of the teacher (run at the contrastive sigma before the student:
        a teacher pass between the student's forward and backward breaks checkpoint recomputation), plus anchors."""
        grid, g = latent_grid(batch), args.contrastive_grid
        proj = heads(student, torch.full((1,), args.contrastive_sigma, device=device))
        own = {i: unit(cells(t, grid, g), zstats[i]) for i, t in teacher.items()}
        anchor = {i: unit(cells(proj[i], grid, g), zstats[i]) for i in blocks}
        return anchor, own, foreground_cells(batch["latents"]["latents"], g, args.contrastive_min_fg)

    def nce_views(batch: dict, noise: Tensor, before: dict[int, Tensor], student: dict[int, Tensor]) -> dict:
        grid, g = latent_grid(batch), args.contrastive_grid
        proj, own, fg = contrastive_cells(batch, student, dist.teacher(batch, args.contrastive_sigma, noise))
        cpu = lambda d: {i: v.to("cpu", torch.bfloat16) for i, v in d.items()}  # noqa: E731
        return {
            "own": cpu(own), "projected": cpu(proj), "fg": fg.cpu(),
            "before": cpu({i: unit(cells(before[i], grid, g), zstats[i]) for i in blocks}),
            "student": cpu({i: unit(cells(student[i], grid, g), zstats[i]) for i in blocks}),
        }  # fmt: skip

    def cf_views(key: str, batch: dict, noise: Tensor, before: dict, student: dict) -> dict:
        """Span vectors of a held-out anchor and its first partner under every view, on the CPU."""
        s = args.contrastive_sigma
        pk = cf["anchors"][key]["partners"][0]
        pb = partner_batch(pk)
        dist.set_student(False)
        p_before = dist.forward(pb, 0.0, torch.zeros_like(pb["latents"]["latents"]))
        p_student = dist.student(pb)
        sig = torch.full((1,), s, device=device)
        feats = {
            "a": {"before": before, "student": student, "projected": heads(student, sig),
                  "teacher": dist.teacher(batch, s, noise)},
            "p": {"before": p_before, "student": p_student, "projected": heads(p_student, sig),
                  "teacher": dist.teacher(pb, s, torch.randn_like(pb["latents"]["latents"]))},
        }  # fmt: skip
        row = {
            "group": cf["windows"][key]["group"],
            "signer": (cf["windows"][key]["signer"], cf["windows"][pk]["signer"]),
        }
        for side, b, k in (("a", batch, key), ("p", pb, pk)):
            for view, f in feats[side].items():
                v = span_vectors(f, b, k)
                row[(side, view)] = None if v is None else {i: x.to("cpu", torch.bfloat16) for i, x in v.items()}
        return row

    def cf_metrics(rows: list[dict]) -> dict[str, dict[int, float]]:
        """Per view, over the held-out anchors and their partners: how often an anchor's nearest neighbour (same view,
        itself excluded) is its partner (same group, other signer) or a clip by its own signer of another group;
        `cf_acc_*` ranks the partner's teacher vector first among every other row's teacher vectors."""
        rows = [r for r in rows if all(v is not None for k, v in r.items() if isinstance(k, tuple))]
        out: dict[str, dict[int, float]] = {}
        if len(rows) < 2:
            return out
        for view in ("before", "student", "projected", "teacher"):
            for i in blocks:
                items = [
                    (r[(s, view)][i].float(), r["group"], r["signer"][j]) for r in rows for j, s in enumerate("ap")
                ]
                x = torch.stack([v for v, _, _ in items])
                sim = x @ x.T
                sim.fill_diagonal_(-2)
                g_hit = s_hit = 0
                for a in range(0, len(items), 2):
                    nn = int(sim[a].argmax())
                    g_hit += items[nn][1] == items[a][1]
                    s_hit += items[nn][1] != items[a][1] and items[nn][2] == items[a][2]
                out.setdefault(f"cf_nn_partner_{view}", {})[i] = g_hit / len(rows)
                out.setdefault(f"cf_nn_signer_{view}", {})[i] = s_hit / len(rows)
                if view != "teacher":
                    t = torch.stack([r[("p", "teacher")][i].float() for r in rows])
                    a = torch.stack([r[("a", view)][i].float() for r in rows])
                    out.setdefault(f"cf_acc_{view}", {})[i] = (
                        ((a @ t.T).argmax(1) == torch.arange(len(rows))).float().mean().item()
                    )
        out["cf_rows"] = {0: float(len(rows))}
        return out

    @torch.no_grad()
    def evaluate(tag: str) -> dict:
        """Held-out cosine match of the raw and the projected student to the teacher at each eval sigma; `before` is
        the un-adapted model fed clean latents at sigma 0, the pre-training reference."""
        dist.model.eval()
        acc: dict[str, dict[int, float]] = {}

        def add(key: str, vals: dict[int, float]) -> None:
            d = acc.setdefault(key, {})
            for i, v in vals.items():
                d[i] = d.get(i, 0.0) + v / len(held)

        nce_clips: list[dict] = []
        cf_rows: list[dict] = []
        for name, batch in safe_batches(held, None):
            batch = send_to_device(batch, device)
            noise = torch.randn_like(batch["latents"]["latents"])
            if caps is not None:  # a fixed pair of consecutive cuts per held-out window; cosine under the later one
                pair = cut_pair(name, random.Random(f"{args.seed}/{name}"))
                before, stu = [], []
                for e in pair:
                    ex.caption = StoredCaption(e)
                    dist.set_student(False)
                    before.append(dist.forward(batch, 0.0, torch.zeros_like(batch["latents"]["latents"])))
                    stu.append(dist.student(batch))
                before = [{i: v.to(hdev) for i, v in x.items()} for x in before]
                stu = [{i: v.to(hdev) for i, v in x.items()} for x in stu]
                for s in eval_sigmas:  # everything after the forwards sits on the heads' device
                    tch = []
                    for e in pair:
                        ex.caption = StoredCaption(e)
                        tch.append({i: v.to(hdev) for i, v in dist.teacher(batch, s, noise).items()})
                    sig = torch.full((1,), s, device=hdev)
                    proj = [heads(x, sig) for x in stu]
                    for view, (a, b) in (("before", before), ("student", stu), ("projected", proj)):
                        add(f"cos_{view}@{s:g}", {i: cos(b[i], tch[1][i]).item() for i in blocks})
                        add(f"delta_{view}@{s:g}", {i: delta_error(a[i], b[i], tch[0][i], tch[1][i]).item()
                                                    for i in blocks})  # fmt: skip
                continue
            dist.set_student(False)
            sv = student_view(batch)
            clean_before = dist.forward(sv, 0.0, torch.zeros_like(sv["latents"]["latents"]))
            student = dist.student(batch)
            if args.contrastive > 0:
                nce_clips.append(nce_views(batch, noise, clean_before, student))
            if cf is not None:
                cf_rows.append(cf_views(name, batch, noise, clean_before, student))
            for s in eval_sigmas:
                teacher = dist.teacher(batch, s, noise)
                add(f"cos_before@{s:g}", {i: cos(clean_before[i], t).item() for i, t in teacher.items()})
                add(f"cos_student@{s:g}", {i: cos(student[i], t).item() for i, t in teacher.items()})
                proj = heads(student, torch.full((1,), s, device=device))
                add(f"cos_projected@{s:g}", {i: cos(proj[i], t).item() for i, t in teacher.items()})
                if stats:
                    zc = {i: -v for i, v in feature_loss(proj, teacher, stats)[1].items()}
                    add(f"zcos_projected@{s:g}", zc)
        for view in ("before", "student", "projected"):
            for k, clip in enumerate(nce_clips):
                others = [c for j, c in enumerate(nce_clips) if j != k]
                add(f"nce_acc_{view}", {
                    i: info_nce(clip[view][i].to(device), clip["own"][i].to(device),
                                torch.stack([c["own"][i] for c in others]) if others else None,
                                clip["fg"].to(device), args.contrastive_tau)[1].item()
                    for i in blocks
                })  # fmt: skip
        if cf_rows:
            acc.update(cf_metrics(cf_rows))
        acc["student_sigma"] = {0: dist.student_sigma.item()}
        logger.info(
            f"[{tag}] heldout: {json.dumps({k: {i: round(v, 4) for i, v in d.items()} for k, d in acc.items()})}"
        )
        dist.model.train()
        return acc

    stats = zstats = None
    if args.standardise_teacher or args.contrastive > 0 or args.cf_pairs is not None:
        zstats = teacher_stats(train_clips[: args.stats_clips])
        torch.save({str(i): torch.stack(v) for i, v in zstats.items()}, args.out_dir / "teacher_stats.pt")
        stats = zstats if args.standardise_teacher else None
    signers = load_signers(SIGNERS) if args.contrastive > 0 else {}
    queues: dict[str, deque] = {}
    if signers:
        unknown = {c.split("/")[0] for c in train_clips} - signers.keys()
        if unknown:
            raise ValueError(f"{len(unknown)} train videos have no verified signer, e.g. {sorted(unknown)[:3]}")
    cf = json.loads(args.cf_pairs.read_text()) if args.cf_pairs is not None else None
    if cf is not None:
        dist.meta["cf_pairs"] = str(args.cf_pairs)
        missing = [c for c in train_clips + held if c not in cf["anchors"]]
        if missing:
            raise ValueError(f"{len(missing)} clips are not anchors of {args.cf_pairs}, e.g. {missing[:3]}")
        pkeys = sorted({k for c in train_clips + held for k in cf["anchors"][c]["partners"]})
        partner_ds = ex.dataset(pkeys)
        partner_idx = {partner_ds.rel_path(i): i for i in range(len(partner_ds))}
        cf_by_signer: dict[str, deque] = {}
        cf_all: deque = deque(maxlen=args.cf_queue)
        logger.info(
            f"counterfactual pairs: {len(train_clips)} train / {len(held)} held-out anchors, {len(pkeys)} partners"
        )

    state_path = args.out_dir / "state.pt"
    if args.resume and state_path.is_file():  # adapter, heads, optimizer, schedule and counters of the last save
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(dist.peft, st["clean"], adapter_name="clean")
        with torch.no_grad():
            dist.student_sigma.fill_(st["student_sigma"])
        heads.load_state_dict(st["heads"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step, micro, epoch, history, run = st["step"], st["micro"], st["epoch"] + 1, st["history"], st["run"]
        rng.setstate(st["rng"])
        del st
        logger.info(f"resumed from {state_path} at step {step}")
    else:
        history = [{"step": 0, "eval": evaluate("init")}]
        step, micro, epoch = 0, 0, 0
        run: dict[int, float] = {}
    dist.model.train()
    t0, micro0 = time.time(), micro
    while step < args.steps:
        for name, batch in safe_batches(train_clips, args.seed + epoch):
            batch = send_to_device(batch, device)
            if caps is not None:
                per_block, outs, grads = caption_step(name, batch)
            else:
                teachers = []
                for s in draw_sigmas(args.sigma_bins, rng):
                    noise = torch.randn_like(batch["latents"]["latents"])
                    dist.model.eval()
                    teachers.append((s, {i: v.to(hdev) for i, v in dist.teacher(batch, s, noise).items()}))
                if args.contrastive > 0 or cf is not None:
                    noise = torch.randn_like(batch["latents"]["latents"])
                    nce_teacher = dist.teacher(batch, args.contrastive_sigma, noise)
                if cf is not None:
                    pk = rng.choice(cf["anchors"][name]["partners"])
                    p_batch = partner_batch(pk)
                    p_teacher = dist.teacher(
                        p_batch, args.contrastive_sigma, torch.randn_like(p_batch["latents"]["latents"])
                    )
                dist.model.train()
                student = dist.student(batch)
                # The alignment loss is backpropagated one (sigma, block) head at a time into detached copies of the
                # student's features, then once through the student: same gradients, one head's activations at a time.
                detached = {i: x.detach().to(hdev, torch.float32).requires_grad_() for i, x in student.items()}
                per_block: dict[int, float] = {}
                for s, teacher in teachers:
                    sig = torch.full((1,), s, device=hdev)
                    for i, t in teacher.items():
                        part = feature_loss({i: heads.block(i, detached[i].to(student[i].dtype), sig)}, {i: t}, stats)[
                            0
                        ]
                        (part / (len(teachers) * len(teacher) * args.accum)).backward()
                        per_block[i] = per_block.get(i, 0.0) + part.item() / len(teachers)
                loss = 0.0
                if args.contrastive > 0:
                    anchor, own, fg = contrastive_cells(batch, student, nce_teacher)
                    queue = queues.setdefault(signers[name.split("/")[0]], deque(maxlen=args.contrastive_queue))
                    if fg.any():
                        nce = [info_nce(anchor[i], own[i], torch.stack([q[i] for q in queue]) if queue else None,
                                        fg, args.contrastive_tau) for i in blocks]  # fmt: skip
                        nce_loss = sum(x[0] for x in nce) / len(nce)
                        loss = loss + args.contrastive * nce_loss
                        per_block["nce"] = nce_loss.item()
                        per_block["nce_acc"] = sum(x[1].item() for x in nce) / len(nce)
                        per_block["nce_queue"] = len(queue)
                    queue.append({i: v.to("cpu", torch.bfloat16) for i, v in own.items()})
                if cf is not None:
                    win = cf["windows"][name]
                    sig = torch.full((1,), args.contrastive_sigma, device=device)
                    a_vec = span_vectors(heads(student, sig), batch, name)
                    with torch.no_grad():
                        own_vec, p_vec = span_vectors(nce_teacher, batch, name), span_vectors(p_teacher, p_batch, pk)
                    negs = cf_negatives(win["signer"], win["group"])
                    if a_vec is not None and p_vec is not None and negs:
                        terms = [cf_nce(a_vec[i], p_vec[i], [e["vec"][i] for e in negs], args.cf_tau) for i in blocks]
                        cf_loss = sum(t[0] for t in terms) / len(terms)
                        loss = loss + args.cf_weight * cf_loss
                        per_block["cf"] = cf_loss.item()
                        per_block["cf_acc"] = sum(float(t[1]) for t in terms) / len(terms)
                        per_block["cf_negs"] = len(negs)
                    for vec, k in ((own_vec, name), (p_vec, pk)):
                        if vec is not None:
                            w = cf["windows"][k]
                            e = {"group": w["group"], "vec": {i: v.to("cpu", torch.bfloat16) for i, v in vec.items()}}
                            cf_by_signer.setdefault(w["signer"], deque(maxlen=args.cf_queue_signer)).append(e)
                            cf_all.append(e)
                outs, grads = [student[i] for i in blocks], [detached[i].grad.to(student[i]) for i in blocks]
                if torch.is_tensor(loss):
                    outs.append(loss / args.accum)
                    grads.append(torch.ones_like(loss))
            torch.autograd.backward(outs, grads)
            for i, v in per_block.items():
                run[i] = run.get(i, 0.0) + v
            micro += 1
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                mean = {i: round(v / micro, 4) for i, v in run.items()}
                mem = torch.cuda.max_memory_allocated() / 2**30
                logger.info(
                    f"step {step}/{args.steps} {(time.time() - t0) / max(1, micro - micro0):.1f}s/micro "
                    f"lr {sched.get_last_lr()[0]:.2e} "
                    f"student_sigma {dist.student_sigma.item():.4f} peak {mem:.1f} GB loss {mean}"
                )
            if step % args.eval_every == 0 or step == args.steps:
                history.append(
                    {"step": step, "train": {i: v / micro for i, v in run.items()}, "eval": evaluate(f"step {step}")}
                )
                (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))
            stop = args.max_minutes > 0 and time.time() - t_start > args.max_minutes * 60
            if step % args.save_every == 0 or step == args.steps or stop:
                dist.save(args.out_dir / "clean_lora.safetensors")
                dist.save(args.out_dir / f"clean_lora_step{step:05d}.safetensors")
                torch.save(heads.state_dict(), args.out_dir / "heads.pt")
                if args.resume:
                    st = {"clean": get_peft_model_state_dict(dist.peft, adapter_name="clean"),
                          "student_sigma": dist.student_sigma.item(), "heads": heads.state_dict(),
                          "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "micro": micro,
                          "epoch": epoch, "history": history, "run": run, "rng": rng.getstate()}  # fmt: skip
                    torch.save(st, state_path.with_suffix(".tmp"))
                    state_path.with_suffix(".tmp").rename(state_path)
                    del st
            if stop and step < args.steps:
                logger.info(f"TIME_BUDGET_REACHED at step {step}: state saved, the next job resumes")
                return
            if step >= args.steps:
                break
        epoch += 1
    logger.info("CLEANDIFT_DONE")


if __name__ == "__main__":
    main()
