"""Gloss probes on each backbone's own tokens over the sign window alone, with no shared latent grid.

Every backbone sees exactly the 64 pixel frames (32 native frames, 2x slow motion) of the 8-latent SignMatch window
that train_gloss_probe.py's `--frames span` reads, and nothing outside it:
  ltx     the window frames, the first repeated once as the causal VAE's single-frame latent 0, VAE-encoded to 9
          latents; DiT forward over those alone, tokens of latents 1..8 -> [8, 16, 16, 4096]. One forward per
          `--sigmas` level (fixed per-clip noise); `--keep` names the feature sets probed: single levels and/or `mean`,
          the average over all levels. `--projector` (a CleanDIFT --bottleneck heads.pt) maps them to its width
  vae     the same 9 VAE latents, latents 1..8 -> [8, 16, 16, 128]
  vjepa2  the 64 frames (its training clip length) -> its 32 tubelets, [32, 16, 16, 1024]
  dinov3  all 64 frames at 512 px -> [64, 32, 32, 1024]; `--spatial-pool 2` gives [64, 16, 16, 1024], the 32-px
          token footprint the other two have
Tokens are encoded once per clip and held in RAM (nothing is written to disk). The temporal attentive probe and its
recipe are train_gloss_probe.py's, with position tables sized to the backbone's grid; `--probes linear` adds
train_gloss_probe.py's linear_clip probe (window mean -> linear), and `--pca-dim` repeats every probe on a train-fit
PCA of the tokens. `attentive_noln` is the attentive probe without its per-token LayerNorm: on raw 4096-channel LTX
tokens (low-rank, token scale varying ~9x) the LayerNorm left it at chance or memorising (vanilla at every sigma, 25k
at sigma 0), while without it the same features probe normally.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from signmatch_eval import near_duplicate_clusters
from train_gloss_probe import DEFAULT_PAIRS, rank_metrics, read_clip_list, warmup_cosine

from ltx_trainer import logger
from ltx_trainer.readout.gloss_targets import TEMPORAL, GlossStore, LabelIndex, window_latents
from ltx_trainer.readout.probes import ClipMeanProbe, TemporalAttentiveProbe
from ltx_trainer.readout.sources import find_cutout, load_cutout

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def window_frames(centre: float, num_latent: int = 11) -> list[int]:
    """Pixel frames of the 8-latent window: latent k >= 1 covers pixels 8(k-1)+1 .. 8k."""
    lat = window_latents(centre, num_latent)
    return list(range(TEMPORAL * (lat[0] - 1) + 1, TEMPORAL * lat[-1] + 1))


class LTXBackbone:
    """VAE encoder + DiT extractor on the window frames only; the extractor's noise, caption and LoRA settings."""

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415
        from ltx_trainer.readout.features import DiTFeatureExtractor, load_run_config, resolve_path  # noqa: PLC0415

        cfg = load_run_config(args.config)
        self.vae = load_video_vae_encoder(resolve_path(cfg["model"]["video_vae_path"]), device=device)
        # Efficiency study knobs (all default to the plain protocol): extra read blocks from the same forward, an
        # early exit after the last read block, pruned blocks, real-speed frames, a smaller input, background tokens
        # dropped from the DiT input (features are zero there).
        self.extra_layers = parse_ints(getattr(args, "extra_layers", ""))
        layers = sorted({args.layer, *self.extra_layers})
        stop = getattr(args, "stop_after", "none")
        self.stop_after = None if stop in ("none", None) else (max(layers) if stop == "auto" else int(stop))
        self.skip_blocks = parse_skip(getattr(args, "skip_blocks", ""))
        self.frame_stride = int(getattr(args, "frame_stride", 1))
        self.input_res = int(getattr(args, "input_res", 0) or 0)
        self.bg_drop = getattr(args, "bg_drop", None)
        self.bg_dilate = int(getattr(args, "bg_dilate", 1))
        self.dit_seconds, self.n_clips, self.kept_tokens, self.total_tokens = 0.0, 0, 0, 0
        self.dit = DiTFeatureExtractor(
            args.config,
            lora_path=args.lora,
            layers=layers,
            quantization=args.quantization,
            device=device,
            keyframe=False,
            extra_lora_path=args.extra_lora,
            stop_after=self.stop_after,
            skip_blocks=self.skip_blocks,
        )
        self.dit.encode_caption(cache=args.caption_cache)
        self.cond_sigma = args.cond_sigma
        if args.extra_lora is not None and self.cond_sigma is None:
            self.dit._ensure_loaded()
            self.cond_sigma = float(self.dit.extra_lora_meta["student_sigma"])
        self.sigmas = [float(x) for x in args.sigmas.split(",")]
        self.keep = args.keep.split(",") if args.keep else [f"s{x:g}" for x in self.sigmas]
        self.layer, self.device = args.layer, device
        self.down = None
        if args.projector is not None:
            sd = torch.load(args.projector, map_location="cpu")
            w, b = sd[f"down.{args.layer}.weight"], sd[f"down.{args.layer}.bias"]
            self.down = (w.float().to(device), b.float().to(device))
        logger.info(
            f"LTX: lora {args.lora}, input sigmas {self.sigmas} -> sets {self.keep}, conditioning sigma "
            f"{self.cond_sigma}, block {self.layer}, projector {args.projector}"
        )
        logger.info(
            f"LTX efficiency: extra layers {self.extra_layers}, stop after {self.stop_after}, skip {self.skip_blocks}, "
            f"frame stride {self.frame_stride}, input res {self.input_res or 'native'}, bg drop {self.bg_drop} "
            f"(dilate {self.bg_dilate}); gpu {torch.cuda.get_device_name(device)}"
        )

    @torch.inference_mode()
    def latents(self, frames: Tensor) -> Tensor:
        """[B, T, H, W, 3] uint8 -> normalised VAE means [B, 128, 1 + T/8, H/32, W/32]."""
        x = frames.to(self.device).permute(0, 4, 1, 2, 3).to(torch.bfloat16) / 255.0 * 2.0 - 1.0
        return self.vae(x.contiguous()).float()

    @torch.inference_mode()
    def token_keep(self, frames: Tensor, f: int, h: int, w: int) -> Tensor:
        """Window tokens whose 32-px patch holds any foreground in its latent's frames (plus `bg_dilate` rings).

        Cutouts have one flat background colour: the border median of frame 0. Latent 0 is frame 0, latent k >= 1
        covers frames 8(k-1)+1 .. 8k. Every clip in the batch keeps the same number K of tokens (the batch maximum),
        the extra ones being its highest-scoring background patches, so the batch forwards as one [B, K] gather."""
        x = frames.to(self.device).float()  # [B, T, H, W, 3]
        b, t, hh, ww, _ = x.shape
        border = torch.cat([x[:, 0, 0], x[:, 0, -1], x[:, 0, :, 0], x[:, 0, :, -1]], dim=1)  # [B, N, 3]
        bg = border.median(dim=1).values.view(b, 1, 1, 1, 3)
        fg = ((x - bg).abs().amax(-1) > 24).float()  # [B, T, H, W]
        rest = fg[:, 1:].reshape(b, f - 1, (t - 1) // (f - 1), hh, ww).mean(2)
        score = torch.cat([fg[:, :1], rest], dim=1).reshape(b * f, 1, hh, ww)
        score = F.avg_pool2d(score, hh // h)  # [B*f, 1, h, w]
        for _ in range(self.bg_dilate):
            score = F.max_pool2d(score, 3, stride=1, padding=1)
        score = score.reshape(b, f * h * w)
        above = score > float(self.bg_drop)
        k = int(above.sum(1).max().item())
        k = max(k, h * w)  # never fewer than one latent's worth
        idx = score.argsort(dim=1, descending=True)[:, :k].sort(dim=1).values
        self.kept_tokens += int(above.sum().item())
        self.total_tokens += b * f * h * w
        return idx.cpu()

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor) -> dict[str, Tensor]:
        """[B, 64, H, W, 3] window frames -> {set: [B, 8, 16, 16, D]} tokens of the window's latents."""
        if self.frame_stride > 1:  # real-speed frames: undo the 2x slow motion by subsampling
            frames = frames[:, :: self.frame_stride]
        if self.input_res and self.input_res != frames.shape[2]:
            b_, t_ = frames.shape[:2]
            x = frames.to(self.device).flatten(0, 1).permute(0, 3, 1, 2).float()
            x = F.interpolate(x, size=(self.input_res, self.input_res), mode="bilinear", antialias=True)
            frames = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).reshape(b_, t_, self.input_res, -1, 3)
        frames = torch.cat([frames[:, :1], frames], dim=1)  # first frame repeated: 8n+1 frames -> n+1 latents
        lat = self.latents(frames)
        b, _, f, h, w = lat.shape
        keep = self.token_keep(frames, f, h, w) if self.bg_drop is not None else None
        full = lambda v: torch.full((b,), v)  # noqa: E731
        meta = {"num_frames": full(f), "height": full(h), "width": full(w), "fps": full(25.0)}
        batch = {"latents": {"latents": lat, **meta}}
        per_sigma = {}
        for sigma in self.sigmas:
            feats = self.dit.extract(batch, sigma, names=names, cond_sigma=self.cond_sigma, token_keep=keep)
            self.dit_seconds += feats.seconds
            for layer, x in feats.window.items():
                x = x[:, 1:]
                key = f"s{sigma:g}" if layer == self.layer else f"s{sigma:g}_b{layer}"
                per_sigma[key] = x.float() if self.down is None else x.float() @ self.down[0].T + self.down[1]
        self.n_clips += b
        out = {k: v for k, v in per_sigma.items() if k.split("_b")[0] in self.keep}
        if "mean" in self.keep:
            out["mean"] = torch.stack([v for k, v in per_sigma.items() if "_b" not in k]).mean(0)
        return out

    def timing(self) -> dict[str, float | str | int]:
        return {
            "gpu": torch.cuda.get_device_name(self.device),
            "clips": self.n_clips,
            "dit_s_per_clip": self.dit_seconds / max(self.n_clips, 1),
            "kept_token_fraction": self.kept_tokens / self.total_tokens if self.total_tokens else 1.0,
        }


class VAEBackbone:
    """The window's own VAE latents (the LTX input), latents 1..8."""

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415
        from ltx_trainer.readout.features import load_run_config, resolve_path  # noqa: PLC0415

        cfg = load_run_config(args.config)
        self.vae = load_video_vae_encoder(resolve_path(cfg["model"]["video_vae_path"]), device=device)
        self.device = device

    latents = LTXBackbone.latents

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor) -> dict[str, Tensor]:  # noqa: ARG002
        lat = self.latents(torch.cat([frames[:, :1], frames], dim=1))
        return {"latent": lat[:, :, 1:].permute(0, 2, 3, 4, 1)}


class VJepa2Backbone:
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from ltx_trainer.readout.sources import VJepa2Source  # noqa: PLC0415

        src = VJepa2Source(device, model_name=args.vjepa2_model, layers=(args.layer,))
        self.encoder, self.patch, self.tubelet = src.encoder, src.patch, src.tubelet
        self.size, self.layer, self.device = src.image_size, args.layer, device

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor) -> dict[str, Tensor]:  # noqa: ARG002
        b, t = frames.shape[:2]
        x = frames.to(self.device).flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True)
        x = normalise(x).to(torch.bfloat16).reshape(b, t, 3, self.size, self.size)
        h = self.encoder.embeddings(x)
        for i, layer in enumerate(self.encoder.layer, start=1):
            h = layer(h, None)[0]
            if i == self.layer:
                g = self.size // self.patch
                return {"out": h.float().reshape(b, t // self.tubelet, g, g, -1)}
        raise ValueError(self.layer)


class DinoV3Backbone:
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from ltx_trainer.readout.sources import DinoV3Source  # noqa: PLC0415

        src = DinoV3Source(device, model_name=args.dinov3_model, layers=(args.layer,))
        self.model, self.layer, self.device, self.pool = src.model, args.layer, device, args.spatial_pool
        self.n_special = 1 + self.model.config.num_register_tokens
        self.patch = self.model.config.patch_size

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor) -> dict[str, Tensor]:  # noqa: ARG002
        b, t, s = frames.shape[:3]
        out = []
        for chunk in frames.flatten(0, 1).split(64):  # one clip's frames per forward
            x = normalise(chunk.to(self.device).permute(0, 3, 1, 2).float() / 255.0).to(torch.bfloat16)
            h = self.model(pixel_values=x, output_hidden_states=True).hidden_states[self.layer][:, self.n_special :]
            g = s // self.patch
            h = h.float().transpose(1, 2).reshape(len(chunk), -1, g, g)
            if self.pool > 1:
                h = F.avg_pool2d(h, self.pool)
            out.append(h.permute(0, 2, 3, 1))
        x = torch.cat(out)
        return {"out": x.reshape(b, t, *x.shape[1:])}


def parse_ints(text: str | None) -> list[int]:
    return [int(v) for v in str(text or "").split(",") if v.strip()]


def parse_skip(text: str | None) -> list[int]:
    """``1,2,3`` or ``@<json>:<key>`` (the ``blocks`` list under ``sets/<key>`` of block_influence.py's output)."""
    text = str(text or "")
    if text.startswith("@"):
        path, key = text[1:].rsplit(":", 1)
        data = json.loads(Path(path).read_text())
        return [int(v) for v in data["sets"][key]["blocks"]]
    return parse_ints(text)


def normalise(x: Tensor) -> Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


BACKBONES = {"ltx": LTXBackbone, "vae": VAEBackbone, "vjepa2": VJepa2Backbone, "dinov3": DinoV3Backbone}


@torch.no_grad()
def fit_pca(mem: dict[str, Tensor], clips: list[str], dim: int, device: torch.device) -> tuple[Tensor, ...]:
    """Channels standardised with the train tokens' statistics, then their top `dim` principal components."""
    n, s1, s2 = 0, 0.0, 0.0
    for c in clips:
        x = mem[c].to(device).double().reshape(-1, mem[c].shape[-1])
        n, s1, s2 = n + x.shape[0], s1 + x.sum(0), s2 + x.T @ x
    mu = s1 / n
    cov = s2 / n - torch.outer(mu, mu)
    sd = cov.diagonal().clamp_min(1e-12).sqrt()
    ev, vec = torch.linalg.eigh(cov / torch.outer(sd, sd))
    logger.info(f"PCA to {dim}: {(ev[-dim:].sum() / ev.sum()).item():.4f} of the standardised variance kept")
    return mu.float(), sd.float(), vec[:, -dim:].flip(1).float().contiguous()


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backbone", choices=list(BACKBONES), required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--sigmas", default="0", help="ltx: input noise levels, one forward each")
    ap.add_argument("--keep", default=None, help="ltx: feature sets to probe, e.g. s0,s0.5,mean (default: each level)")
    ap.add_argument("--projector", type=Path, default=None, help="ltx: CleanDIFT --bottleneck heads.pt (down.<block>)")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--extra-lora", type=Path, default=None, help="ltx: CleanDIFT adapter (conditioning sigma from it)")
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--cond-sigma", type=float, default=None, help="ltx: AdaLN sigma decoupled from the input noise")
    ap.add_argument("--extra-layers", default="", help="ltx: more blocks read from the same forward (sets s<sigma>_b<L>)")
    ap.add_argument("--stop-after", default="none", help="ltx: none | auto (last read block) | <block>: early exit")
    ap.add_argument("--skip-blocks", default="", help="ltx: blocks replaced by identity, '1,2' or '@sets.json:key'")
    ap.add_argument("--frame-stride", type=int, default=1, help="ltx: 2 = real-speed frames (32 of the 64)")
    ap.add_argument("--input-res", type=int, default=0, help="ltx: resize the window frames (0: native 512)")
    ap.add_argument("--bg-drop", type=float, default=None, help="ltx: drop tokens whose patch foreground <= this")
    ap.add_argument("--bg-dilate", type=int, default=1, help="ltx: rings of neighbouring tokens kept around foreground")
    ap.add_argument("--caption-cache", type=Path, default=Path("outputs/readout/caption_generic.pt"))
    ap.add_argument("--dinov3-model", default="dinov3-vitl16-pretrain-lvd1689m")
    ap.add_argument("--vjepa2-model", default="vjepa2-vitl-fpc64-256")
    ap.add_argument("--spatial-pool", type=int, default=1, help="dinov3: average-pool the patch grid by this factor")
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--meta-cache", type=Path, required=True)
    ap.add_argument("--latent-root", type=Path, required=True)
    ap.add_argument("--train-list", type=Path, required=True)
    ap.add_argument("--val-list", type=Path, required=True)
    ap.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--pca-dim", type=int, default=None)
    ap.add_argument("--probes", default="attentive", help="comma list of attentive, attentive_noln, linear")
    ap.add_argument("--encode-batch", type=int, default=2)
    ap.add_argument("--token-cache", type=Path, default=None, help="token_cache.TokenCache root (shared with the pose readout)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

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
    meta = {**vars(args), "git": git.stdout.strip()}
    (args.out_dir / "args.json").write_text(json.dumps(meta, default=str, indent=2))

    # ---- encode every clip's window once, tokens kept in RAM as fp16; with --token-cache they are read from / written
    # to a token_cache.TokenCache shared with the pose readout (train_pose_readout.py), so clips cached there skip encoding
    from ltx_trainer.readout.token_cache import TokenCache  # noqa: PLC0415

    cache = TokenCache(args.token_cache, args) if args.token_cache else None
    mem: dict[str, dict[str, Tensor]] = {}  # feature set -> clip -> fp16 tokens [T, H, W, D]
    all_clips = train + val
    cached = [c for c in all_clips if cache is not None and cache.has(c)]
    for c in cached:
        for k, tok in cache.load(c).items():
            mem.setdefault(k, {})[c] = tok
    if cache is not None:
        logger.info(f"token cache {args.token_cache}: {len(cached)} clips read")
    backbone = BACKBONES[args.backbone](args, device) if len(cached) < len(all_clips) else None

    def frames_of(c: str) -> Tensor:
        arr = load_cutout(find_cutout(c))
        return torch.from_numpy(arr[window_frames(store[c].centre, store[c].num_latent)])

    clips, t0, done = [c for c in all_clips if c not in set(cached)], time.time(), 0
    batches = [clips[i : i + args.encode_batch] for i in range(0, len(clips), args.encode_batch)]
    load = lambda ids: torch.stack([frames_of(c) for c in ids])  # noqa: E731
    with ThreadPoolExecutor(8) as pool:
        ahead = [pool.submit(load, ids) for ids in batches[:16]]  # bounded read-ahead: executor.map would queue all
        for n, ids in enumerate(batches):
            frames = ahead.pop(0).result()
            if n + 16 < len(batches):
                ahead.append(pool.submit(load, batches[n + 16]))
            for k, tokens in backbone(ids, frames).items():
                mem.setdefault(k, {}).update(zip(ids, tokens.half().cpu(), strict=True))
            if cache is not None:
                for c in ids:
                    cache.save(c, {k: v[c] for k, v in mem.items()})
            done += len(ids)
            if n == 0:
                logger.info(
                    f"window frames {tuple(frames.shape)} -> { ({k: tuple(v[ids[0]].shape) for k, v in mem.items()}) }"
                )
            if n % 200 == 0:
                logger.info(f"encoded {done}/{len(clips)} {(time.time() - t0) / done:.2f}s/clip")
    wall = time.time() - t0
    timing = {"wall_s_per_clip": wall / max(done, 1), "encode_hours": wall / 3600, **getattr(backbone, "timing", dict)()}
    if mem:
        first = next(iter(mem.values()))[all_clips[0]]
        timing["tokens_per_clip"] = int(first.shape[0] * first.shape[1] * first.shape[2])
    (args.out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    logger.info(f"TIMING {json.dumps(timing)}")
    del backbone
    torch.cuda.empty_cache()
    logger.info(f"encoded {done} clips in {wall / 3600:.2f} h")

    # ---- probes: every feature set x (full width, PCA) x probe kind, trained side by side on the same batches
    pcas: dict[str, tuple[Tensor, ...] | None] = {}
    for k, m in mem.items():
        pcas[f"{k}/full"] = None
        if args.pca_dim:
            pcas[f"{k}/pca{args.pca_dim}"] = tuple(t.to(device) for t in fit_pca(m, train, args.pca_dim, device))

    def view(x: Tensor, variant: str) -> Tensor:
        pca = pcas[variant]
        return x if pca is None else ((x - pca[0]) / pca[1]) @ pca[2]

    total_steps = args.epochs * math.ceil(len(train) / args.batch_size)
    probes, opts, scheds = {}, {}, {}
    for variant, pca in pcas.items():
        shape = mem[variant.split("/")[0]][clips[0]].shape  # [T, H, W, D]
        dim = shape[-1] if pca is None else args.pca_dim
        for kind in args.probes.split(","):
            name = f"{variant}/{kind}"
            if kind in ("attentive", "attentive_noln"):
                probe = TemporalAttentiveProbe(
                    dim, len(labels), max_frames=shape[0], frame_tokens=shape[1] * shape[2],
                    token_norm=kind == "attentive",
                )  # fmt: skip
            elif kind == "linear":
                probe = ClipMeanProbe(dim, len(labels))
            else:
                raise ValueError(kind)
            probes[name] = probe.to(device)
            opts[name] = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheds[name] = warmup_cosine(opts[name], args.warmup_steps, total_steps)
            logger.info(f"probe {name}: {sum(p.numel() for p in probe.parameters()):,} parameters on {tuple(shape)}")
    criterion = nn.CrossEntropyLoss()
    y_of = {c: labels[store[c].label] for c in clips}

    def micro_batches(ids: list[str]) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
        for i in range(0, len(ids), args.micro_batch):
            sub = ids[i : i + args.micro_batch]
            xs = {k: torch.stack([m[c] for c in sub]).to(device, non_blocking=True).float() for k, m in mem.items()}
            yield xs, torch.tensor([y_of[c] for c in sub], device=device)

    history = []
    for epoch in range(args.epochs):
        order = train[:]
        random.Random(args.seed + epoch).shuffle(order)
        t0, run_loss = time.time(), dict.fromkeys(probes, 0.0)
        for p in probes.values():
            p.train()
        for s in range(0, len(order), args.batch_size):
            ids = order[s : s + args.batch_size]
            for xs, y in micro_batches(ids):
                for name, probe in probes.items():
                    variant = name.rsplit("/", 1)[0]
                    loss = criterion(probe(view(xs[name.split("/")[0]], variant)), y)
                    (loss * len(y) / len(ids)).backward()
                    run_loss[name] += loss.item() * len(y)
            for name, probe in probes.items():
                nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opts[name].step()
                scheds[name].step()
                opts[name].zero_grad(set_to_none=True)
        logits: dict[str, list[Tensor]] = {n: [] for n in probes}
        ys = []
        with torch.no_grad():
            for p in probes.values():
                p.eval()
            for xs, y in micro_batches(val):
                ys.append(y.cpu())
                for name, probe in probes.items():
                    x = view(xs[name.split("/")[0]], name.rsplit("/", 1)[0])
                    logits[name].append(probe(x).float().cpu())
        y_all = torch.cat(ys)
        row = {
            "epoch": epoch,
            "seconds": time.time() - t0,
            "train_loss": {k: v / len(order) for k, v in run_loss.items()},
            "val": {k: rank_metrics(torch.cat(v), y_all, clusters) for k, v in logits.items()},
        }
        history.append(row)
        logger.info(json.dumps({"epoch": epoch, **{k: round(v["top1"], 4) for k, v in row["val"].items()}}))
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))
    torch.save({k: p.state_dict() for k, p in probes.items()}, args.out_dir / "probes.pt")
    logger.info(f"NATIVE_DONE -> {args.out_dir}")


if __name__ == "__main__":
    main()
