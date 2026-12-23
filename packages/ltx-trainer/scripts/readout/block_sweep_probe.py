"""Gloss probes on every DiT block and on the text cross-attention path, from one forward per clip.

The native-window protocol of native_gloss_probe.py (64 cutout frames, VAE-encoded alone, tokens of latents 1..8)
with every block of the DiT hooked at once at one (input noise `--sigma`, AdaLN conditioning `--cond-sigma`) pair.
Per block three taps: `out` the block output, `xq` the video tokens' text cross-attention queries, `xo` the
cross-attention output. Tokens are grid-pooled (`--grid 4`; 16 keeps every token) and reduced by a per-(tap, block)
PCA fit on the first train clips, so all 48 blocks of a 6.6k-clip set fit in RAM, or on a local disk with
`--store-dir` (full tokens at PCA-1024 are ~200 MB per clip). Probes trained side by side: one temporal attentive
probe per block and tap, MultiBlockAttentiveProbe over every block (`attend`: one query over all blocks' tokens,
`mix`: learned softmax block weights) and over named subsets. `--candidates` adds a zero-shot test of the caption
path: every vocabulary word is written into the training caption template, Gemma-encoded, and its cross-attention
keys at every block are matched against each clip's queries (max over the window's tokens, per head); the scores
are ranked untrained and through a learned (block, head) weighting.
`--backbone vjepa21` runs the same sweep and probes on V-JEPA 2.1 ViT-L/16 (384, every block) instead of the DiT.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_gloss_probe import LTXBackbone, window_frames
from signmatch_eval import near_duplicate_clusters
from train_gloss_probe import DEFAULT_PAIRS, rank_metrics, read_clip_list, warmup_cosine

from ltx_trainer import logger
from ltx_trainer.readout.features import DEFAULT_CAPTION, DiTFeatureExtractor, load_run_config, resolve_path
from ltx_trainer.readout.gloss_targets import GlossStore, LabelIndex
from ltx_trainer.readout.probes import MultiBlockAttentiveProbe, TemporalAttentiveProbe
from ltx_trainer.readout.sources import SIGNFUSE_SRC, find_cutout, load_cutout, load_raw_window

ABLATION_FRAMES = Path("data/readout/ablation_frames")  # bit/ and matte/ <clip>.mkv

TAPS = ("out", "xq", "xo")
SUBSETS = {"late": (20, 24, 28, 32, 36, 40), "top4": (24, 28, 32, 36), "pair": (28, 32)}
VJEPA21_SUBSETS = {"hier": (5, 11, 17, 23)}  # the four normed hierarchical layers the official frozen probe reads
VJEPA21_REPO = Path("checkpoints/vjepa2/vjepa2_repo")
VJEPA21_HOME = Path("checkpoints/vjepa2/torch_home")
CANDIDATE_TEMPLATE = (
    DEFAULT_CAPTION.split("\n")[0]
    + ' Between frames 8 and 56, the interpreter performs the gloss "{word}".\n'
    + "\n".join(DEFAULT_CAPTION.split("\n")[1:])
)


def caption_word(label: str) -> str:
    if str(SIGNFUSE_SRC) not in sys.path:
        sys.path.insert(0, str(SIGNFUSE_SRC))
    from signfuse.data.prompts import strip_variant  # noqa: PLC0415

    return strip_variant(label)


def grid_pool(x: Tensor, cells: int = 4) -> Tensor:
    """[B, F, H, W, D] -> [B, F, cells, cells, D] by averaging."""
    b, f, h, w, d = x.shape
    return x.reshape(b, f, cells, h // cells, cells, w // cells, d).mean((3, 5))


@torch.no_grad()
def fit_pca(x: Tensor, dim: int) -> tuple[Tensor, Tensor, Tensor, float]:
    """Standardised channels, then the top `dim` principal components of tokens [N, D]; returns (mu, sd, V, kept)."""
    x = x.double()
    mu = x.mean(0)
    xc = x - mu
    sd = xc.pow(2).mean(0).clamp_min(1e-12).sqrt()
    xc = xc / sd
    ev, vec = torch.linalg.eigh(xc.T @ xc / x.shape[0])
    kept = (ev[-dim:].sum() / ev.sum()).item()
    return mu.float(), sd.float(), vec[:, -dim:].flip(1).float().contiguous(), kept


class BlockBackbone:
    """VAE + DiT with every block hooked; grid4 tokens per tap and block, and the zero-shot caption-key scores."""

    def __init__(self, args: argparse.Namespace, labels: LabelIndex, device: torch.device) -> None:
        from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415

        cfg = load_run_config(args.config)
        self.vae = load_video_vae_encoder(resolve_path(cfg["model"]["video_vae_path"]), device=device)
        self.device, self.blocks, self.taps, self.grid = device, args.blocks, args.taps, args.grid
        taps = (*self.taps, "xk") if args.candidates else self.taps
        self.dit = DiTFeatureExtractor(
            args.config, lora_path=args.lora, layers=self.blocks, quantization=args.quantization, device=device,
            keyframe=False, taps=taps, extra_lora_path=args.extra_lora, skip_blocks=args.skip_blocks,
        )  # fmt: skip
        self.sigma, self.cond_sigma = args.sigma, args.cond_sigma
        self.dit.encode_caption(cache=args.caption_cache)
        if self.cond_sigma is None:  # the CleanDIFT student's learned conditioning
            self.dit._ensure_loaded()
            self.cond_sigma = float(self.dit.extra_lora_meta["student_sigma"])
        self.generic = self.dit.caption
        self.keys: Tensor | None = None  # [L, C, n, H, dh] candidate word keys per block
        self.key_mask: Tensor | None = None  # [C, n] True where a word token exists
        self.heads = None
        self.word_captions: list | None = None  # the training caption with each vocabulary word
        self.empty_caption = None
        self.dit_seconds, self.n_clips = 0.0, 0
        self.labels = labels
        logger.info(
            f"blocks {self.blocks[0]}..{self.blocks[-1]} ({len(self.blocks)}), taps {taps}, sigma {self.sigma}, "
            f"cond sigma {self.cond_sigma}, lora {args.lora}, candidates {args.candidates}"
        )

    latents = LTXBackbone.latents

    @staticmethod
    def _prep(frames: Tensor) -> Tensor:
        """First frame repeated: 64 window frames -> 65 = 8n+1, latent 0 holds the repeat and is dropped later."""
        return torch.cat([frames[:, :1], frames], dim=1)

    def _batch(self, lat: Tensor) -> dict:
        b, _, f, h, w = lat.shape
        full = lambda v: torch.full((b,), v)  # noqa: E731
        meta = {"num_frames": full(f), "height": full(h), "width": full(w), "fps": full(25.0)}
        return {"latents": {"latents": lat, **meta}}

    @torch.inference_mode()
    def build_candidates(self, frames: Tensor, template: str) -> dict:
        """Gemma-encode one caption per vocabulary word; keep each word's cross-attention keys at every block."""
        words = [caption_word(label) for label in self.labels.labels]
        texts = [template.format(word=w) for w in words]
        t0 = time.time()
        embs = self.dit.encode_captions(texts)
        logger.info(f"encoded {len(texts)} candidate captions in {time.time() - t0:.0f}s")
        positions = []
        for text, word, emb in zip(texts, words, embs, strict=True):
            start = text.index(f'"{word}"') + 1
            pos = emb.word_positions(start, start + len(word))
            if not pos:
                raise RuntimeError(f"no tokens found for {word!r}")
            positions.append(pos)
        n = max(len(p) for p in positions)
        batch = self._batch(self.latents(self._prep(frames[:1])))
        self.dit.active_taps = {"xk"}
        keys, t0 = [], time.time()
        for c, emb in enumerate(embs):
            self.dit.caption = emb
            feats = self.dit.extract(batch, self.sigma, names=["cand"], cond_sigma=self.cond_sigma)
            per_block = torch.stack([feats.context[f"{i}xk"][0, positions[c]] for i in self.blocks])  # [L, n_c, D]
            keys.append(F.pad(per_block, (0, 0, 0, n - per_block.shape[1])))
        self.dit.caption, self.dit.active_taps = self.generic, set(self.dit.taps)
        k = torch.stack(keys, dim=1)  # [L, C, n, D]
        self.heads = self.dit.model.transformer_blocks[0].attn2.heads
        self.keys = k.reshape(*k.shape[:3], self.heads, -1).contiguous()
        self.key_mask = torch.tensor([[j < len(p) for j in range(n)] for p in positions], device=self.device)
        logger.info(f"candidate keys {tuple(self.keys.shape)} in {time.time() - t0:.0f}s; word tokens up to {n}")
        return {"words": words, "positions": positions, "template": template}

    def build_captions(self, template: str, empty: bool) -> list[str]:
        """Gemma-encode the training caption with every vocabulary word, plus the empty caption if asked."""
        words = [caption_word(label) for label in self.labels.labels]
        texts = [template.format(word=w) for w in words] + ([""] if empty else [])
        embs = self.dit.encode_captions(texts)
        self.word_captions = embs[: len(words)]
        self.empty_caption = embs[-1] if empty else None
        logger.info(f"encoded {len(texts)} per-clip captions")
        return words

    @torch.inference_mode()
    def zero_shot(self, feats_window: dict, b: int) -> tuple[Tensor, Tensor]:
        """Per block and head, the best and the mean query-key logit over the window's tokens: 2 x [B, L, H, C]."""
        best, mean = [], []
        for li, i in enumerate(self.blocks):
            q = feats_window[f"{i}xq"][:, 1:].reshape(b, -1, self.heads, self.keys.shape[-1]).float()  # [B, T, H, dh]
            logits = torch.einsum("bthd,cnhd->bhtcn", q, self.keys[li].float()) * self.keys.shape[-1] ** -0.5
            logits = logits.masked_fill(~self.key_mask.view(1, 1, 1, *self.key_mask.shape), float("-inf")).amax(-1)
            best.append(logits.amax(2))
            mean.append(logits.mean(2))
        return torch.stack(best, 1), torch.stack(mean, 1)

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor, caps: list | None = None) -> dict[str, Tensor]:
        """[B, 64, H, W, 3] window frames -> {tap: [B, L, 8, 4, 4, D] fp16, zs_*: [B, L, H, C] fp16}."""
        lat = self.latents(self._prep(frames))
        b = lat.shape[0]
        self.dit.caption = self.generic if caps is None else _BatchCaptions(caps)
        feats = self.dit.extract(self._batch(lat), self.sigma, names=names, cond_sigma=self.cond_sigma)
        self.dit.caption = self.generic
        self.dit_seconds += feats.seconds
        self.n_clips += b
        out = {}
        for tap in self.taps:
            key = (lambda i: i) if tap == "out" else (lambda i, t=tap: f"{i}{t}")
            out[tap] = (
                torch.stack([grid_pool(feats.window[key(i)][:, 1:].float(), self.grid) for i in self.blocks], 1)
                .half()
                .cpu()
            )
        if self.keys is not None:
            zs_max, zs_mean = self.zero_shot(feats.window, b)
            out["zs_max"], out["zs_mean"] = zs_max.half().cpu(), zs_mean.half().cpu()
        return out

    def timing(self) -> dict[str, float | str | int]:
        return {
            "gpu": torch.cuda.get_device_name(self.device),
            "clips": self.n_clips,
            "dit_s_per_clip": self.dit_seconds / max(self.n_clips, 1),
        }


class VJepa21Backbone:
    """V-JEPA 2.1 on the 64 window frames: every block's tokens regrouped to the 8 latent frames and grid-pooled."""

    def __init__(self, args: argparse.Namespace, labels: LabelIndex, device: torch.device) -> None:
        os.environ.setdefault("TORCH_HOME", str(VJEPA21_HOME))
        enc, _ = torch.hub.load(str(VJEPA21_REPO), args.vjepa21_model, source="local", pretrained=True)
        self.enc = enc.to(device).eval()  # fp32 weights under bf16 autocast, as the official frozen eval runs it
        self.device, self.blocks, self.taps, self.grid = device, args.blocks, ("out",), args.grid
        self.size, self.patch, self.tubelet = enc.img_height, enc.patch_size, enc.tubelet_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)
        self.generic = self.empty_caption = self.word_captions = self.heads = None
        self.dit_seconds, self.n_clips = 0.0, 0
        self.labels = labels
        logger.info(f"{args.vjepa21_model}: {len(enc.blocks)} blocks, {self.size} px, read {self.blocks}")

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor, caps: list | None = None) -> dict[str, Tensor]:  # noqa: ARG002
        """[B, 64, H, W, 3] window frames -> {"out": [B, L, 8, G, G, D] fp16}."""
        b, t = frames.shape[:2]
        x = frames.to(self.device).permute(0, 1, 4, 2, 3).flatten(0, 1).float() / 255.0  # [B*T, 3, H, W]
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True)
        x = x.reshape(b, t, 3, self.size, self.size).transpose(1, 2)  # [B, 3, T, S, S]
        x = (x - self.mean) / self.std
        torch.cuda.synchronize()
        t0 = time.time()
        enc = self.enc
        h = enc.patch_embed(x) + enc.video_mod_embed
        nt, g = t // self.tubelet, self.size // self.patch
        out = []
        for i, blk in enumerate(enc.blocks):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = blk(h, mask=None, T=nt, H_patches=g, W_patches=g, return_attn=False, mode="video")
            if i in self.blocks:
                y = h.float().reshape(b, 8, nt // 8, g, g, -1).mean(2)  # 8 latent frames of 4 tubelets
                y = F.adaptive_avg_pool2d(y.flatten(0, 1).permute(0, 3, 1, 2), self.grid).permute(0, 2, 3, 1)
                out.append(y.reshape(b, 8, self.grid, self.grid, -1).half().cpu())
            if i >= max(self.blocks):
                break
        torch.cuda.synchronize()
        self.dit_seconds += time.time() - t0
        self.n_clips += b
        return {"out": torch.stack(out, 1)}

    timing = BlockBackbone.timing


class DiskStore:
    """fp16 rows in one memmap file with the dict interface of the RAM store (for features too large for RAM)."""

    def __init__(self, path: Path, n: int, shape: tuple[int, ...]) -> None:
        self.index: dict[str, int] = {}
        self.mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, *shape))

    def update(self, pairs: Iterable[tuple[str, Tensor]]) -> None:
        for name, x in pairs:
            self.mm[self.index.setdefault(name, len(self.index))] = x.numpy()

    def __getitem__(self, name: str) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.mm[self.index[name]]))

    def __len__(self) -> int:
        return len(self.index)


class ZeroShotHead(nn.Module):
    """A learned (block, head) weighting of the per-candidate zero-shot scores, standardised per (block, head)."""

    def __init__(self, num_blocks: int, heads: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.full((num_blocks, heads), 1.0 / (num_blocks * heads)))
        self.scale = nn.Parameter(torch.ones(()))

    def forward(self, z: Tensor) -> Tensor:  # [B, L, H, C] -> [B, C]
        z = (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True).clamp_min(1e-6)
        return torch.einsum("blhc,lh->bc", z, self.w) * self.scale


class SubsetProbe(nn.Module):
    """MultiBlockAttentiveProbe over a subset of the stored blocks."""

    def __init__(self, probe: MultiBlockAttentiveProbe, index: list[int]) -> None:
        super().__init__()
        self.probe = probe
        self.register_buffer("index", torch.tensor(index))

    def forward(self, feats: Tensor) -> Tensor:
        return self.probe(feats[:, self.index])


class _BatchCaptions:
    """Per-clip Gemma captions stacked for one batch; stands in for the extractor's single caption."""

    def __init__(self, caps: list) -> None:
        self.caps = caps

    def conditions(self, batch_size: int, device: torch.device) -> dict:
        if batch_size != len(self.caps):
            raise ValueError(f"{batch_size} clips, {len(self.caps)} captions")
        return {
            "video_prompt_embeds": torch.stack([c.feats for c in self.caps]).to(device),
            "prompt_attention_mask": torch.stack([c.mask for c in self.caps]).to(device),
            "prompt": [c.text for c in self.caps],
        }


def zero_shot_tables(z: Tensor, y: Tensor, clusters: list[int]) -> dict:
    """Untrained rankings: per block (mean over heads), per (block, head), and all blocks and heads averaged."""
    zc = (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True).clamp_min(1e-6)
    per_block = [rank_metrics(zc[:, li].mean(1), y, clusters)["top1"] for li in range(z.shape[1])]
    per_head = [
        [rank_metrics(zc[:, li, h], y, clusters)["top1"] for h in range(z.shape[2])] for li in range(z.shape[1])
    ]
    return {"all": rank_metrics(zc.mean((1, 2)), y, clusters), "per_block_top1": per_block, "per_head_top1": per_head}


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backbone", default="ltx", choices=("ltx", "vjepa21"))
    ap.add_argument("--vjepa21-model", default="vjepa2_1_vit_large_384", help="torch.hub entry in the vjepa2 repo")
    ap.add_argument("--config", type=Path, default=None, help="training run config (ltx)")
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--extra-lora", type=Path, default=None, help="CleanDIFT adapter stacked on --lora")
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--sigma", type=float, default=0.5, help="input noise level")
    ap.add_argument("--cond-sigma", type=float, default=None, help="AdaLN conditioning sigma (default: --sigma)")
    ap.add_argument(
        "--input", default="cutout", choices=("cutout", "raw", "bit", "matte", "cutout_real"),
        help="raw: the window's 32 raw source frames (no slow motion, no matte; 4 latents), as the raw-to-cutout "
             "CleanDIFT student reads them (sources.load_raw_window); bit / matte: the preprocessing ablation "
             "(BiT 2x without matte, 8 latents; matte without BiT, the raw window's 32 frames, 4 latents) from "
             "ABLATION_FRAMES",
    )  # fmt: skip
    ap.add_argument("--blocks", default="0-47", help="blocks read, 'a-b' or a comma list")
    ap.add_argument("--taps", default=",".join(TAPS))
    ap.add_argument("--pca-out", type=int, default=512, help="PCA channels kept for the block outputs")
    ap.add_argument("--pca-tap", type=int, default=256, help="PCA channels kept for the cross-attention taps")
    ap.add_argument("--pca-fit-clips", type=int, default=160)
    ap.add_argument("--grid", type=int, default=4, help="tokens pooled to grid x grid per frame; 16 keeps them all")
    ap.add_argument("--store-dir", type=Path, default=None, help="memmap the features here instead of RAM")
    ap.add_argument("--tap-stride", type=int, default=2, help="per-block probes on xq / xo every k-th block")
    ap.add_argument("--candidates", action="store_true", help="zero-shot caption-key test over the vocabulary")
    ap.add_argument("--mix-lr-mult", type=float, default=1.0, help="adds *_fast mixes: block logits at lr x this")
    ap.add_argument("--mix-init", default="", help="adds *_init mixes: these blocks ('a-b') start at logit +2")
    ap.add_argument(
        "--mix-only", action="store_true",
        help="train only the all-block mix_norm_fast (and *_init with --mix-init): no per-block, subset or attend probes",
    )  # fmt: skip
    ap.add_argument(
        "--caption-mode", default="generic", choices=("generic", "true", "wrong", "empty"),
        help="caption per clip; 'true' also scores val under a wrong word and under the generic caption",
    )  # fmt: skip
    ap.add_argument(
        "--skip-blocks", default="",
        help="pruned DiT: these blocks ('5-17,40') are identities and not read (removed from --blocks)",
    )  # fmt: skip
    ap.add_argument(
        "--mix-upto", default="",
        help="adds upto<u>_mix_norm_fast over the read blocks <= u, e.g. '36,42' (an early exit after u)",
    )  # fmt: skip
    ap.add_argument("--candidate-template", default=CANDIDATE_TEMPLATE)
    ap.add_argument("--caption-cache", type=Path, default=Path("outputs/readout/caption_generic.pt"))
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--meta-cache", type=Path, required=True)
    ap.add_argument("--latent-root", type=Path, required=True)
    ap.add_argument("--train-list", type=Path, required=True)
    ap.add_argument("--val-list", type=Path, required=True)
    ap.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--encode-batch", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--cache-dir", type=Path, default=None,
        help="encode checkpoints (default $READOUT_CACHE_ROOT or data/g200_cache, "
             "/<out-dir name>): a preempted / requeued job reloads them and encodes only the rest",
    )  # fmt: skip
    ap.add_argument("--cache-every", type=int, default=400, help="clips per encode checkpoint")
    ap.add_argument("--no-cache", action="store_true", help="no encode checkpoints (always off with --store-dir)")
    ap.add_argument("--drop-cache", action="store_true", help="delete the encode checkpoints after the probes")
    ap.add_argument(
        "--probe-seeds", default="",
        help="train the probes once per seed on the same features ('0,1,2'; outputs in <out-dir>/seed<k>/); the data "
             "split and the PCA keep --seed. The seed equal to --seed continues the RNG as a single run does",
    )  # fmt: skip
    args = ap.parse_args()
    if args.cond_sigma is None and args.extra_lora is None:
        args.cond_sigma = args.sigma
    args.taps = tuple(args.taps.split(","))
    if args.backbone != "ltx":
        args.taps, args.candidates = ("out",), False
        if args.input not in ("cutout", "cutout_real"):
            raise SystemExit("--input raw / bit / matte are wired for the ltx backbone only")
    elif args.input == "cutout_real":
        raise SystemExit("--input cutout_real is wired for vjepa21 only (the DiT reads the interpolated frames)")
    if "-" in args.blocks:
        a, b = (int(v) for v in args.blocks.split("-"))
        args.blocks = list(range(a, b + 1))
    else:
        args.blocks = [int(v) for v in args.blocks.split(",")]
    args.skip_blocks = sorted({b for part in args.skip_blocks.split(",") if part
                               for b in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)})  # fmt: skip
    args.blocks = [b for b in args.blocks if b not in args.skip_blocks]
    args.mix_upto = [int(u) for u in args.mix_upto.split(",") if u]
    if args.candidates and "xq" not in args.taps:
        raise SystemExit("--candidates needs the xq tap")
    if args.mix_only and args.mix_lr_mult == 1 and not args.mix_init:
        raise SystemExit("--mix-only trains the *_fast / *_init mixes: set --mix-lr-mult (50) or --mix-init")
    mix_init: list[int] = []
    if args.mix_init:
        a, b = (int(v) for v in args.mix_init.split("-"))
        mix_init = [args.blocks.index(i) for i in range(a, b + 1) if i in args.blocks]

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    labels = LabelIndex(args.vocab)
    clusters = near_duplicate_clusters(labels.labels, args.pairs_csv)
    store = GlossStore(args.latent_root, args.meta_cache)
    train = store.usable(sorted(set(read_clip_list(args.train_list))))
    random.Random(args.seed).shuffle(train)
    train = train[: args.limit_train] if args.limit_train else train
    val = [c for c in store.usable(sorted(set(read_clip_list(args.val_list)))) if c not in set(train)]
    val = val[: args.limit_val] if args.limit_val else val
    logger.info(f"train {len(train)} / val {len(val)} clips, {len(labels)} labels")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(
        json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2)
    )

    backbone = (BlockBackbone if args.backbone == "ltx" else VJepa21Backbone)(args, labels, device)
    subsets = SUBSETS if args.backbone == "ltx" else VJEPA21_SUBSETS
    all_clips = train + val
    y_of = {c: labels[store[c].label] for c in all_clips}

    def frames_of(c: str) -> Tensor:
        m = store[c]
        if args.input == "raw":
            return torch.from_numpy(load_raw_window(c, window_frames(m.centre, m.num_latent)[0]))
        if args.input in ("bit", "matte") and str(SIGNFUSE_SRC) not in sys.path:  # load_cutout imports signfuse
            sys.path.insert(0, str(SIGNFUSE_SRC))
        if args.input == "bit":  # BiT 2x of the 41 source frames, no matte: 81 frames like the cutout
            arr = load_cutout(ABLATION_FRAMES / "bit" / c.replace(".pt", ".mkv"), num_frames=8 * (m.num_latent - 1) + 1)
            return torch.from_numpy(arr[window_frames(m.centre, m.num_latent)])
        if args.input == "matte":  # matte of the 41 source frames, no BiT: the raw window's 32 frames
            arr = load_cutout(ABLATION_FRAMES / "matte" / c.replace(".pt", ".mkv"), num_frames=41)
            first = (int(window_frames(m.centre, m.num_latent)[0]) + 1) // 2
            return torch.from_numpy(arr[first : first + 32])
        arr = load_cutout(find_cutout(c), num_frames=8 * (m.num_latent - 1) + 1)
        if args.input == "cutout_real":  # the cut-out at real speed: its source frames (even indices), the window's 32
            first = (int(window_frames(m.centre, m.num_latent)[0]) + 1) // 2
            return torch.from_numpy(arr[::2][first : first + 32])
        return torch.from_numpy(arr[window_frames(m.centre, m.num_latent)])

    if args.candidates:
        info = backbone.build_candidates(frames_of(train[0]).unsqueeze(0), args.candidate_template)
        (args.out_dir / "candidates.json").write_text(json.dumps(info, indent=1))

    # ---- caption per clip: train under the mode's caption; 'true' also stores val under a wrong word and generic
    tags = {"generic": ["generic"], "true": ["true", "wrong", "generic"], "wrong": ["wrong"], "empty": ["empty"]}
    tags = tags[args.caption_mode]
    rng = random.Random(args.seed)
    wrong_of = {c: rng.choice([i for i in range(len(labels)) if i != y_of[c]]) for c in all_clips}
    if args.caption_mode != "generic":
        words = backbone.build_captions(args.candidate_template, empty=args.caption_mode == "empty")
        caps_info = {"mode": args.caption_mode, "words": words, "wrong": {c: words[i] for c, i in wrong_of.items()}}
        (args.out_dir / "captions.json").write_text(json.dumps(caps_info, indent=1))

    def key_of(c: str, tag: str) -> str:
        return c if tag == tags[0] else f"{c}@{tag}"

    generic_cap, empty_cap, word_caps = backbone.generic, backbone.empty_caption, backbone.word_captions

    def caption_of(c: str, tag: str):  # noqa: ANN202
        if tag == "generic":
            return generic_cap
        if tag == "empty":
            return empty_cap
        return word_caps[y_of[c] if tag == "true" else wrong_of[c]]

    items = [(c, tags[0]) for c in all_clips] + [(c, t) for t in tags[1:] for c in val]
    for c, t in items:
        y_of[key_of(c, t)] = y_of[c]
    val_sets = {("val" if t == tags[0] else f"val_{t}"): [key_of(c, t) for c in val] for t in tags}

    # ---- encode: the first `pca_fit_clips` train clips are buffered at full width, fit the per-(tap, block) PCA,
    # then every clip is stored projected, fp16, in RAM: mem[tap][clip] = [L, 8, 4, 4, d]
    dims = {tap: (args.pca_out if tap == "out" else args.pca_tap) for tap in args.taps}
    pca: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
    mem: dict[str, dict[str, Tensor] | DiskStore] = {k: {} for k in (*args.taps, "zs_max", "zs_mean")}
    if args.store_dir is not None:
        args.store_dir.mkdir(parents=True, exist_ok=True)
        for tap in args.taps:
            shape = (len(args.blocks), 4 if args.input in ("raw", "matte") else 8, args.grid, args.grid, dims[tap])
            mem[tap] = DiskStore(args.store_dir / f"{tap}.npy", len(items), shape)
    buffer: dict[str, dict[str, Tensor]] = {tap: {} for tap in args.taps}
    n_fit = min(args.pca_fit_clips, len(train))

    # ---- encode checkpoints: projected features of every `cache_every` clips go to <cache>/chunk_*.pt, the PCA to
    # <cache>/pca.pt; a restarted job with the same settings reloads them and encodes only what is missing
    cache: Path | None = None
    if not args.no_cache and args.store_dir is None:
        root = Path(os.environ.get("READOUT_CACHE_ROOT", "data/g200_cache"))
        cache = args.cache_dir or root / args.out_dir.name
    saved: set[str] = set()  # item keys whose features are in a chunk on disk
    if cache is not None:
        same = ("backbone", "vjepa21_model", "config", "lora", "extra_lora", "quantization", "sigma", "cond_sigma",
                "blocks", "skip_blocks", "taps", "pca_out", "pca_tap", "pca_fit_clips", "grid", "input",
                "caption_mode", "candidates", "candidate_template", "caption_cache", "vocab", "meta_cache",
                "latent_root", "train_list", "val_list", "limit_train", "limit_val", "seed")  # fmt: skip
        meta = {k: str(getattr(args, k, None)) for k in same}
        meta.update(items=len(items), first=key_of(*items[0]), last=key_of(*items[-1]),
                    model=os.environ.get("READOUT_MODEL_PATH", ""))  # fmt: skip
        for k in ("lora", "extra_lora"):  # a retrained adapter at the same path is another model
            path = getattr(args, k, None)
            if path and Path(path).is_file():
                st = Path(path).stat()
                meta[f"{k}_stat"] = f"{st.st_size}:{int(st.st_mtime)}"
        cache.mkdir(parents=True, exist_ok=True)
        meta_path = cache / "meta.json"
        old = json.loads(meta_path.read_text()) if meta_path.is_file() else None
        if old != meta:
            stale = sorted(cache.glob("chunk_*.pt")) + sorted(cache.glob("pca.pt"))
            if stale:
                logger.warning(f"{cache}: settings differ from the cached encode, removing {len(stale)} files")
            for f in stale:
                f.unlink()
            meta_path.write_text(json.dumps(meta, indent=1))
        elif (cache / "pca.pt").is_file():
            fitted = torch.load(cache / "pca.pt", map_location="cpu")
            if list(fitted["blocks"]) != list(args.blocks):
                raise ValueError(f"{cache}/pca.pt blocks differ from --blocks")
            for tap in args.taps:
                pca[tap] = tuple(t.to(device) for t in fitted[tap])
            if not (args.out_dir / "pca.pt").is_file():
                torch.save(fitted, args.out_dir / "pca.pt")
            for f in sorted(cache.glob("chunk_*.pt")):
                try:
                    chunk = torch.load(f, map_location="cpu")
                except Exception as e:  # a write cut by the preemption: encode those clips again
                    logger.warning(f"unreadable {f} ({e!r}), its clips are encoded again")
                    f.unlink()
                    continue
                for k, t in chunk["feats"].items():
                    mem[k].update(zip(chunk["ids"], t, strict=True))
                saved.update(chunk["ids"])
        logger.info(f"encode checkpoints in {cache}: {len(saved)} of {len(items)} clips already encoded")
    resumed = len(saved)

    def save_chunk(final: bool) -> None:
        if cache is None or not pca:
            return
        new = [k for k in mem[args.taps[0]] if k not in saved]
        if not new or (len(new) < args.cache_every and not final):
            return
        feats = {name: torch.stack([m[k] for k in new]) for name, m in mem.items() if m and new[0] in m}
        path = cache / f"chunk_{len(saved):05d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save({"ids": new, "feats": feats}, tmp)
        tmp.replace(path)
        saved.update(new)

    def project(tap: str, x: Tensor) -> Tensor:  # [B, L, 8, G, G, D] -> [B, L, 8, G, G, d], two clips at a time
        mu, sd, v = pca[tap]
        out = []
        for chunk in x.split(2):
            xb = chunk.to(device).float() - mu.view(1, -1, 1, 1, 1, *mu.shape[1:])
            xb = xb / sd.view(1, -1, 1, 1, 1, *sd.shape[1:])
            out.append(torch.einsum("blfhwd,lde->blfhwe", xb, v).half().cpu())
        return torch.cat(out)

    def fit_all() -> None:
        kept = {}
        for tap in args.taps:
            mus, sds, vs = [], [], []
            for li in range(len(args.blocks)):
                x = torch.stack([buffer[tap][c][li] for c in train[:n_fit]])  # [N, 8, G, G, D]
                mu, sd, v, k = fit_pca(x.reshape(-1, x.shape[-1]).to(device), dims[tap])
                mus.append(mu), sds.append(sd), vs.append(v)
                kept[f"{tap}/b{args.blocks[li]}"] = k
            pca[tap] = (torch.stack(mus), torch.stack(sds), torch.stack(vs))
            buffered = list(buffer[tap])  # every clip encoded so far, not only the fit clips
            for s in range(0, len(buffered), 2):
                ids = buffered[s : s + 2]
                proj = project(tap, torch.stack([buffer[tap][c] for c in ids]))
                mem[tap].update(zip(ids, proj, strict=True))
            buffer[tap].clear()
        (args.out_dir / "pca.json").write_text(json.dumps(kept, indent=1))
        # the projection itself, so other data (ASL-Citizen) can be read through these probes
        fitted = {"blocks": args.blocks, **{tap: tuple(t.cpu() for t in p) for tap, p in pca.items()}}
        torch.save(fitted, args.out_dir / "pca.pt")
        if cache is not None:
            torch.save(fitted, cache / "pca.tmp")
            (cache / "pca.tmp").replace(cache / "pca.pt")
        logger.info(f"PCA fit on {n_fit} clips; variance kept, e.g. {dict(list(kept.items())[:3])}")

    batches = [items[i : i + args.encode_batch] for i in range(0, len(items), args.encode_batch)]
    batches = [its for its in batches if not all(key_of(c, t) in saved for c, t in its)]
    load = lambda its: torch.stack([frames_of(c) for c, _ in its])  # noqa: E731
    t0, done = time.time(), 0
    with ThreadPoolExecutor(8) as pool:
        ahead = [pool.submit(load, its) for its in batches[:16]]
        for n, its in enumerate(batches):
            frames = ahead.pop(0).result()
            if n + 16 < len(batches):
                ahead.append(pool.submit(load, batches[n + 16]))
            ids = [key_of(c, t) for c, t in its]
            caps = None if args.caption_mode == "generic" else [caption_of(c, t) for c, t in its]
            feats = backbone(ids, frames, caps)
            for k in ("zs_max", "zs_mean"):
                if k in feats:
                    mem[k].update(zip(ids, feats[k], strict=True))
            for tap in args.taps:
                if tap in pca:
                    mem[tap].update(zip(ids, project(tap, feats[tap]), strict=True))
                else:
                    buffer[tap].update(zip(ids, feats[tap], strict=True))
            done += len(ids)
            if not pca and done >= n_fit:
                fit_all()
            save_chunk(final=n == len(batches) - 1)
            if n == 0:
                shapes = {k: tuple(v.shape[1:]) for k, v in feats.items()}
                logger.info(f"window frames {tuple(frames.shape)} -> {shapes}")
            if n % 200 == 0:
                logger.info(f"encoded {resumed + done}/{len(items)} {(time.time() - t0) / done:.2f}s/clip")
    wall = time.time() - t0
    timing = {"wall_s_per_clip": wall / max(done, 1), "encode_hours": wall / 3600, "resumed_clips": resumed,
              **backbone.timing()}  # fmt: skip
    (args.out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    logger.info(f"TIMING {json.dumps(timing)}")
    for m in mem.values():
        if isinstance(m, DiskStore):
            m.mm.flush()
    heads = backbone.heads
    del backbone
    torch.cuda.empty_cache()

    y_val = torch.tensor([y_of[c] for c in val])
    if args.candidates:
        zs = {
            k: zero_shot_tables(torch.stack([mem[k][c] for c in val]).float(), y_val, clusters)
            for k in ("zs_max", "zs_mean")
        }
        (args.out_dir / "zero_shot.json").write_text(json.dumps(zs, indent=1))
        logger.info(
            "zero-shot top-1, all blocks x heads: max %.4f mean %.4f; best block (max) %.4f"
            % (zs["zs_max"]["all"]["top1"], zs["zs_mean"]["all"]["top1"], max(zs["zs_max"]["per_block_top1"]))
        )

    # ---- probes, all trained side by side on the same batches
    n_cls, num_blocks = len(labels), len(args.blocks)
    loader = ThreadPoolExecutor(2)
    seeds = [int(v) for v in args.probe_seeds.split(",") if v.strip()] or [args.seed]
    for seed in seeds:
        out = args.out_dir if seeds == [args.seed] else args.out_dir / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        if seed != args.seed:
            torch.manual_seed(seed)
        logger.info(f"probe seed {seed} -> {out}")
        probes: dict[str, nn.Module] = {}
        for tap in args.taps:
            d = dims[tap]
            for li, i in enumerate(args.blocks):
                if tap == "out" or li % args.tap_stride == 0:
                    probes[f"{tap}/b{i}"] = TemporalAttentiveProbe(
                        d, n_cls, max_frames=8, frame_tokens=args.grid**2, token_norm=False
                    )

            def multi(n: int, mode: str = "attend", d: int = d) -> MultiBlockAttentiveProbe:
                return MultiBlockAttentiveProbe(d, n_cls, n, mode=mode, frame_tokens=args.grid**2)

            for mode in ("attend", "mix", "mix_norm", "mix_shared"):
                probes[f"{tap}/all_{mode}"] = multi(num_blocks, mode)
            for mode in ("mix_norm", "mix_shared"):
                if args.mix_lr_mult != 1:
                    probe = multi(num_blocks, mode)
                    probe.logit_lr_mult = args.mix_lr_mult
                    probes[f"{tap}/all_{mode}_fast"] = probe
                if mix_init:
                    probe = multi(num_blocks, mode)
                    with torch.no_grad():
                        probe.block_logits[mix_init] = 2.0
                    probes[f"{tap}/all_{mode}_init"] = probe
            if tap == "out":
                for name, blocks in subsets.items():
                    index = [args.blocks.index(b) for b in blocks if b in args.blocks]
                    if len(index) > 1:
                        probes[f"{tap}/{name}_attend"] = SubsetProbe(multi(len(index)), index)
                        if args.mix_lr_mult != 1:
                            probe = multi(len(index), "mix_norm")
                            probe.logit_lr_mult = args.mix_lr_mult
                            probes[f"{tap}/{name}_mix_norm_fast"] = SubsetProbe(probe, index)
                for u in args.mix_upto:  # an early exit after block u: the mix over the read blocks <= u
                    index = [li for li, b in enumerate(args.blocks) if b <= u]
                    probe = multi(len(index), "mix_norm")
                    probe.logit_lr_mult = args.mix_lr_mult
                    probes[f"{tap}/upto{u}_mix_norm_fast"] = SubsetProbe(probe, index)
        if args.mix_only:
            keep = ("all_mix_norm_fast", "all_mix_norm_init")
            probes = {k: v for k, v in probes.items() if k.split("/")[1] in keep or k.split("/")[1].startswith("upto")}
        if args.candidates:
            for k in ("zs_max", "zs_mean"):
                probes[f"{k}/heads"] = ZeroShotHead(num_blocks, heads)
        total_steps = args.epochs * math.ceil(len(train) / args.batch_size)
        opts, scheds = {}, {}
        for name, probe in probes.items():
            probes[name] = probe.to(device)
            mult = getattr(getattr(probe, "probe", probe), "logit_lr_mult", 1.0)
            fast = [p for n, p in probe.named_parameters() if n.endswith("block_logits") and mult != 1]
            groups = [{"params": [p for n, p in probe.named_parameters() if not (n.endswith("block_logits") and fast)]}]
            if fast:
                groups.append({"params": fast, "lr": args.lr * mult, "weight_decay": 0.0})
            opts[name] = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
            scheds[name] = warmup_cosine(opts[name], args.warmup_steps, total_steps)
        logger.info(f"{len(probes)} probes, {sum(p.numel() for m in probes.values() for p in m.parameters()):,} parameters")
        criterion = nn.CrossEntropyLoss()

        def view(name: str, xs: dict[str, Tensor]) -> Tensor:
            tap, kind = name.split("/")
            x = xs[tap]
            return x[:, args.blocks.index(int(kind[1:]))] if kind.startswith("b") and kind[1:].isdigit() else x

        def load(sub: list[str]) -> dict[str, Tensor]:
            return {k: torch.stack([m[c] for c in sub]) for k, m in mem.items() if len(m)}

        def micro_batches(ids: list[str]) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
            subs = [ids[i : i + args.micro_batch] for i in range(0, len(ids), args.micro_batch)]
            ahead = [loader.submit(load, sub) for sub in subs[:2]]
            for i, sub in enumerate(subs):
                xs = {k: v.to(device, non_blocking=True).float() for k, v in ahead.pop(0).result().items()}
                if i + 2 < len(subs):
                    ahead.append(loader.submit(load, subs[i + 2]))
                yield xs, torch.tensor([y_of[c] for c in sub], device=device)

        history = []
        for epoch in range(args.epochs):
            order = train[:]
            random.Random(seed + epoch).shuffle(order)
            t0, run_loss = time.time(), dict.fromkeys(probes, 0.0)
            for p in probes.values():
                p.train()
            for s in range(0, len(order), args.batch_size):
                ids = order[s : s + args.batch_size]
                for xs, y in micro_batches(ids):
                    for name, probe in probes.items():
                        loss = criterion(probe(view(name, xs)), y)
                        (loss * len(y) / len(ids)).backward()
                        run_loss[name] += loss.item() * len(y)
                for name, probe in probes.items():
                    nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                    opts[name].step()
                    scheds[name].step()
                    opts[name].zero_grad(set_to_none=True)
            row = {
                "epoch": epoch,
                "seconds": time.time() - t0,
                "train_loss": {k: v / len(order) for k, v in run_loss.items()},
            }
            with torch.no_grad():
                for p in probes.values():
                    p.eval()
                for set_name, ids in val_sets.items():
                    logits: dict[str, list[Tensor]] = {n: [] for n in probes}
                    for xs, _y in micro_batches(ids):
                        for name, probe in probes.items():
                            logits[name].append(probe(view(name, xs)).float().cpu())
                    row[set_name] = {k: rank_metrics(torch.cat(v), y_val, clusters) for k, v in logits.items()}
                    if epoch == args.epochs - 1 and set_name == "val":  # per-clip logits: rescore any val subset later
                        torch.save(
                            {"clips": ids, "labels": y_val.cpu(), "logits": {k: torch.cat(v) for k, v in logits.items()}},
                            out / "val_logits.pt",
                        )
            history.append(row)
            best = sorted(((v["top1"], k) for k, v in row["val"].items()), reverse=True)[:5]
            logger.info(
                json.dumps({"epoch": epoch, "s": round(row["seconds"]), "best": [(k, round(t, 4)) for t, k in best]})
            )
            (out / "history.json").write_text(json.dumps(history, indent=1))
        final = history[-1]["val"]
        summary = {
            "final_top1": {k: v["top1"] for k, v in final.items()},
            "final": final,
            "final_extra": {s: history[-1][s] for s in val_sets if s != "val"},
            "caption_mode": args.caption_mode,
            "per_block": {
                tap: {str(i): final[f"{tap}/b{i}"]["top1"] for i in args.blocks if f"{tap}/b{i}" in final}
                for tap in args.taps
            },
            "mix_weights": {
                k: dict(zip(map(str, args.blocks), m.block_weights().tolist(), strict=True))
                for k, m in probes.items()
                if isinstance(m, MultiBlockAttentiveProbe) and m.mode.startswith("mix")
            },
            "zs_head_weights": {k: m.w.detach().cpu().tolist() for k, m in probes.items() if isinstance(m, ZeroShotHead)},
            "timing": timing,
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        torch.save({k: p.state_dict() for k, p in probes.items()}, out / "probes.pt")
        logger.info(f"BLOCKS_DONE -> {out}")
    if cache is not None and args.drop_cache:
        shutil.rmtree(cache, ignore_errors=True)
        logger.info(f"removed the encode checkpoints {cache}")


if __name__ == "__main__":
    main()
