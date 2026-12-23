"""Frozen-DiT features for the glossing readout: every block of the 81-frame window, grid-pooled and PCA-reduced.

The readout recipe of the gloss probes (clean input `--sigma 0`, AdaLN `--cond-sigma 0.5`, the 25k BSL LoRA, the
generic caption, all 48 blocks, grid 4, a per-block PCA to 512 channels; `--extra-lora <CleanDIFT adapter>
--cond-sigma auto` for the CleanDIFT backbone) on the generator's own window: the window's 81
cutout frames VAE-encoded alone (11 latents; latent 0 is frame 0, latent k covers frames 8(k-1)+1..8k), every latent
kept, so the tokens cover the caption's frames 0..80.

Two stages, one store (`--store`):
1. `--fit-pca`: encode the first `--pca-fit-clips` train windows (seeded order) at full width, fit the per-block PCA
   (standardised channels), write `pca.pt` and exit.
2. `--shard k --num-shards n`: encode a contiguous slice of the windows of `--splits` and write
   `<caption>/<splits>_shard_<k>_of_<n>[_g200].npy` (fp16 memmap `[N, L, 11, G, G, d]`) with its `.json` path
   list and a `.done.npy` mask, saved as it goes, so a requeued task resumes where it stopped.

`--caption generic` (default) is the readout setting: the DiT never sees a gloss word. `--caption true|wrong` writes
the window's sign clauses into the caption with the real words or with each word swapped for a random other
vocabulary word, for the caption-swap control (use `--subset gloss200` to restrict to the isolated-gloss test clips).
`--caption prefix` is the next-token readout's caption so far: one item per sign of the window, keyed `<path>#<k>`,
whose caption is the head, the earlier clauses (true words) and sign k's clause cut after its opening quote; gloss200
windows also get `<path>#a`, the one-clause forced-choice caption on the clip's own gloss200 frames.

    python glossing_features.py --set-dir data/subsets/glossing_v1 --store <dir> --fit-pca ...
    python glossing_features.py --set-dir data/subsets/glossing_v1 --store <dir> --shard 0 --num-shards 8 ...
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_sweep_probe import _BatchCaptions, grid_pool

from ltx_trainer import logger
from ltx_trainer.readout.features import DEFAULT_CAPTION, DiTFeatureExtractor, load_run_config, resolve_path
from ltx_trainer.readout.glossing import CLAUSE, CLAUSE_POINT
from ltx_trainer.readout.sources import find_cutout, load_cutout

NUM_FRAMES = 81


def read_windows(set_dir: Path, splits: list[str], subset: str) -> list[dict]:
    rows = []
    for split in splits:
        with (set_dir / f"{split}.jsonl").open() as f:
            part = [json.loads(line) for line in f if line.strip()]
        rows += sorted((dict(r, split=split) for r in part), key=lambda r: r["path"])
    if subset == "gloss200":
        rows = [r for r in rows if "gloss200" in r]
    return rows


def prefix_items(rows: list[dict], tail: str = "") -> list[dict]:
    """Expand windows into caption-so-far items (`--caption prefix`): row copies with ``path`` = key and ``text``
    (`tail` appended after the cut: the [SPEECH] / [SOUNDS] / [TEXT] lines, as the caption-CleanDIFT student saw)."""
    from gemma_readout_cache import caption, gloss200_targets  # noqa: PLC0415

    meta = gloss200_targets() if any("gloss200" in r for r in rows) else {}
    out = []
    for r in rows:
        signs = sorted(r["signs"], key=lambda x: (x["start"], x["end"]))
        for k in range(len(signs)):
            text, units = caption(signs[: k + 1])
            word_start = max(a for kind, c, a, _ in units if kind == 0 and c == k)
            out.append(dict(r, path=f"{r['path']}#{k}", text=text[:word_start] + tail))
        if "gloss200" in r:
            g = meta[r["path"]]
            text, units = caption([{"start": g["start"], "end": g["end"], "word": "x"}])
            out.append(dict(r, path=f"{r['path']}#a", text=text[: next(a for kind, _, a, _ in units if kind == 0)] + tail))
    return out


def shifted_span(start: int, end: int) -> tuple[int, int]:
    """Control span (caption_crossover --shift): same length, disjoint from the sign, 9 frames after it (else before)."""
    n = end - start
    fwd = end + 9
    if fwd + n <= 80:
        return fwd, fwd + n
    back = start - 9 - n
    return (back, back + n) if back >= 0 else (0, n)


def mark_items(rows: list[dict], word: str = "x", shift: bool = False) -> list[dict]:
    """`--caption mark`: one item per sign k (key `<path>#k`), the generic caption with a single clause naming sign k's
    frames and a placeholder word (no gloss word anywhere), so the DiT routes the placeholder to sign k's frames.
    `--caption markshift` (control): the clause names a disjoint span of the same length instead (`shifted_span`)."""
    head, *rest = DEFAULT_CAPTION.split("\n")
    out = []
    for r in rows:
        signs = sorted(r["signs"], key=lambda x: (x["start"], x["end"]))
        for k, s in enumerate(signs):
            a, e = shifted_span(s["start"], s["end"]) if shift else (s["start"], s["end"])
            clause = (CLAUSE_POINT if a == e else CLAUSE).format(s=a, e=e, w=word)
            out.append(dict(r, path=f"{r['path']}#{k}", text="\n".join([head + " " + clause, *rest])))
    return out


def ar_items(rows: list[dict], with_mark: bool, word: str = "x") -> list[dict]:
    """`--caption armark` / `arctx`: teacher-forced autoregressive read of sign k (key `<path>#k`): the generic caption with
    the clauses of the earlier signs 0..k-1 (true words) and, for armark, sign k's clause with the placeholder word;
    arctx is the same caption without sign k's clause (the reference for the caption's change)."""
    head, *rest = DEFAULT_CAPTION.split("\n")
    out = []
    for r in rows:
        signs = sorted(r["signs"], key=lambda x: (x["start"], x["end"]))
        for k, s in enumerate(signs):
            cl = [(CLAUSE_POINT if a["start"] == a["end"] else CLAUSE).format(s=a["start"], e=a["end"], w=a["word"])
                  for a in signs[:k]]  # fmt: skip
            if with_mark:
                cl.append((CLAUSE_POINT if s["start"] == s["end"] else CLAUSE).format(s=s["start"], e=s["end"], w=word))
            out.append(dict(r, path=f"{r['path']}#{k}", text="\n".join([" ".join([head, *cl]), *rest])))
    return out


def caption_for(row: dict, mode: str, vocab: list[str], seed: int) -> str:
    """The generic caption with the window's sign clauses (true words, or each swapped for another word)."""
    rng = random.Random(f"{seed}/{row['path']}")
    clauses = []
    for s in row["signs"]:
        word = s["word"]
        if mode == "wrong":
            word = rng.choice([w for w in vocab if w != word])
        clauses.append((CLAUSE_POINT if s["start"] == s["end"] else CLAUSE).format(s=s["start"], e=s["end"], w=word))
    head, *rest = DEFAULT_CAPTION.split("\n")
    return "\n".join([head + " " + " ".join(clauses), *rest])


class WindowEncoder:
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415

        cfg = load_run_config(args.config)
        self.latent_root = args.latent_root
        self.vae = (
            None
            if self.latent_root
            else load_video_vae_encoder(resolve_path(cfg["model"]["video_vae_path"]), device=device)
        )
        self.device, self.blocks, self.grid, self.input_res = device, args.blocks, args.grid, args.input_res
        # stop after the last read block: later blocks never change the read features
        self.dit = DiTFeatureExtractor(
            args.config, lora_path=args.lora, layers=self.blocks, quantization=args.quantization, device=device,
            keyframe=False, taps=("out",), extra_lora_path=args.extra_lora, skip_blocks=args.skip_blocks,
            stop_after=max(self.blocks),
        )  # fmt: skip
        self.out_shape = (11, args.grid, args.grid, args.pca_out)
        self.dit.encode_caption(cache=args.caption_cache)
        self.generic = self.dit.caption
        ablate = [tuple(int(v) for v in x.split(":")) for x in args.ablate.split(",") if x]
        if ablate:  # as caption_crossover --ablate: zero one head's output before to_out
            self.dit._ensure_loaded()
            for bi, hh in ablate:
                attn = self.dit.model.transformer_blocks[bi].attn2
                dh = attn.dim_head

                def zero_head(_mod, inp, hh=hh, dh=dh):
                    x = inp[0].clone()
                    x[..., hh * dh : (hh + 1) * dh] = 0
                    return (x,)

                attn.to_out[0].register_forward_pre_hook(zero_head)
            logger.info(f"ablated text cross-attention heads {ablate}")
        self.sigma, self.cond_sigma = args.sigma, args.cond_sigma
        if self.cond_sigma is None:  # the CleanDIFT student's learned conditioning (block_sweep_probe)
            self.dit._ensure_loaded()
            self.cond_sigma = float(self.dit.extra_lora_meta["student_sigma"])
            logger.info(f"cond sigma {self.cond_sigma} from {args.extra_lora}")
        self.dit_seconds, self.n = 0.0, 0
        self._lat: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: torch.Tensor, caps: list | None = None) -> torch.Tensor:
        """[B, 81, H, W, 3] uint8 -> [B, L, 11, G, G, D] fp16 (cpu)."""
        bases = [n.split("#")[0] for n in names]  # prefix items of one window share its latent
        need = [i for i, b in enumerate(bases) if b not in self._lat]
        if need and self.latent_root:  # the generator's stored window latents
            for i in need:
                z = torch.load(self.latent_root / "latents" / bases[i], map_location="cpu", weights_only=False)
                self._lat = {**dict(list(self._lat.items())[-7:]), bases[i]: z["latents"].to(self.device).float()}
        elif need:
            x = frames[need].to(self.device).permute(0, 4, 1, 2, 3).float() / 255.0  # [n, 3, T, H, W]
            if self.input_res:  # no detail finer than input_res: down to it, back up to the native size
                x = resize_frames(resize_frames(x, self.input_res), frames.shape[2], antialias=False)
            x = (x * 2.0 - 1.0).to(torch.bfloat16)
            for i, z in zip(need, self.vae(x.contiguous()).float(), strict=True):
                self._lat = {**dict(list(self._lat.items())[-7:]), bases[i]: z}
        lat = torch.stack([self._lat[b] for b in bases])
        b, _, f, h, w = lat.shape
        full = lambda v: torch.full((b,), v)  # noqa: E731
        batch = {"latents": {"latents": lat, "num_frames": full(f), "height": full(h), "width": full(w),
                             "fps": full(25.0)}}  # fmt: skip
        self.dit.caption = self.generic if caps is None else _BatchCaptions(caps)
        # noise keyed by the window, so at sigma > 0 a window's captions (generic, every prefix item) share one draw
        feats = self.dit.extract(batch, self.sigma, names=bases, cond_sigma=self.cond_sigma)
        self.dit.caption = self.generic
        self.dit_seconds += feats.seconds
        self.n += b
        win = [feats.window[i] for i in self.blocks]
        if self.grid != win[0].shape[2]:
            win = [grid_pool(x.float(), self.grid) for x in win]
        return torch.stack(win, 1)  # [B, L, 11, G, G, 4096] on the GPU


def resize_frames(x: torch.Tensor, size: int, antialias: bool = True) -> torch.Tensor:
    """[N, 3, T, H, W] float -> [N, 3, T, size, size], bilinear per frame."""
    n, c, t, h, w = x.shape
    y = x.transpose(1, 2).reshape(n * t, c, h, w)
    y = F.interpolate(y, size=(size, size), mode="bilinear", antialias=antialias)
    return y.reshape(n, t, c, size, size).transpose(1, 2)


class VJepa21Encoder:
    """V-JEPA 2.1 ViT-L/384 read as its official frozen eval: own normed hierarchical layers (`out_layers`), all tokens.

    Frame 0 is doubled into the first tubelet (the DiT's single-frame latent 0), so 81 frames give 41 tubelets."""

    REPO = Path("checkpoints/vjepa2/vjepa2_repo")
    HOME = Path("checkpoints/vjepa2/torch_home")

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        os.environ.setdefault("TORCH_HOME", str(self.HOME))
        enc, _ = torch.hub.load(str(self.REPO), "vjepa2_1_vit_large_384", source="local", pretrained=True)
        if not set(args.vjepa_layers) <= set(enc.hierarchical_layers):
            raise SystemExit(f"--vjepa-layers {args.vjepa_layers} not in the normed layers {enc.hierarchical_layers}")
        enc.out_layers = list(args.vjepa_layers)
        self.enc = enc.to(device).eval()  # fp32 weights under bf16 autocast, as the official frozen eval runs it
        self.device, self.size, self.patch, self.tubelet = device, enc.img_height, enc.patch_size, enc.tubelet_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1)
        g = self.size // self.patch
        self.out_shape = ((NUM_FRAMES + 1) // self.tubelet, g, g, enc.embed_dim)
        self.dit_seconds, self.n = 0.0, 0
        logger.info(f"V-JEPA 2.1 ViT-L {self.size} px, layers {enc.out_layers}, store [L, {self.out_shape}]")

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: torch.Tensor, caps: list | None = None) -> torch.Tensor:  # noqa: ARG002
        """[B, 81, H, W, 3] uint8 -> [B, L, 41, 24, 24, 1024] on the GPU."""
        x = frames.to(self.device).permute(0, 4, 1, 2, 3).float() / 255.0
        x = torch.cat([x[:, :, :1], x], 2)
        x = (resize_frames(x, self.size) - self.mean) / self.std
        torch.cuda.synchronize(self.device)
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = self.enc(x)
        b = x.shape[0]
        y = torch.stack([o.reshape(b, *self.out_shape) for o in outs], 1)
        torch.cuda.synchronize(self.device)
        self.dit_seconds += time.time() - t0
        self.n += b
        return y


class VaeEncoder:
    """The generator's frozen pretrained video VAE alone (`--backbone vae`): the latent the DiT would read, as one layer.

    Same frames and `--input-res` round trip as WindowEncoder; [B, 1, 11, 16, 16, 128], no PCA."""

    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415

        cfg = load_run_config(args.config)
        self.vae = load_video_vae_encoder(resolve_path(cfg["model"]["video_vae_path"]), device=device)
        self.device, self.input_res = device, args.input_res
        self.out_shape = (11, 16, 16, 128)
        self.dit_seconds, self.n = 0.0, 0

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: torch.Tensor, caps: list | None = None) -> torch.Tensor:  # noqa: ARG002
        """[B, 81, H, W, 3] uint8 -> [B, 1, 11, 16, 16, 128] on the GPU."""
        x = frames.to(self.device).permute(0, 4, 1, 2, 3).float() / 255.0  # [B, 3, T, H, W]
        if self.input_res:  # as WindowEncoder: no detail finer than input_res
            x = resize_frames(resize_frames(x, self.input_res), frames.shape[2], antialias=False)
        x = (x * 2.0 - 1.0).to(torch.bfloat16)
        torch.cuda.synchronize(self.device)
        t0 = time.time()
        z = self.vae(x.contiguous()).float()  # [B, 128, 11, 16, 16]
        torch.cuda.synchronize(self.device)
        self.dit_seconds += time.time() - t0
        self.n += z.shape[0]
        if tuple(z.shape[1:]) != (128, *self.out_shape[:3]):
            raise ValueError(f"VAE latent {tuple(z.shape)}, expected [B, 128, {self.out_shape[:3]}]")
        return z.permute(0, 2, 3, 4, 1)[:, None]


def parse_blocks(spec: str) -> list[int]:
    """'0-4,18-36' -> [0, 1, 2, 3, 4, 18, ..., 36]."""
    out: set[int] = set()
    for part in filter(None, (p.strip() for p in spec.split(","))):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def frames_of(path: str) -> torch.Tensor:
    path = path.split("#")[0]  # prefix items share their window's frames
    cut = find_cutout(path)
    if cut is None:
        raise FileNotFoundError(f"no cutout for {path}")
    arr = load_cutout(cut, num_frames=NUM_FRAMES)
    if arr.shape[0] != NUM_FRAMES:
        raise ValueError(f"{path}: cutout has {arr.shape[0]} frames, need {NUM_FRAMES}")
    return torch.from_numpy(np.ascontiguousarray(arr))


def main() -> None:  # noqa: PLR0915, PLR0912
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-dir", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--subset", choices=("all", "gloss200"), default="all")
    ap.add_argument("--caption", choices=("generic", "true", "wrong", "prefix", "mark", "markshift", "armark", "arctx"), default="generic")
    ap.add_argument("--prefix-tail", action="store_true", help="close prefix captions with the generic [SPEECH] etc. lines")
    ap.add_argument("--train-stride", type=int, default=1, help="keep every k-th train window (seeded order)")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--extra-lora", type=Path, default=None, help="CleanDIFT adapter stacked on --lora")
    ap.add_argument("--ablate", default="", help="block:head,... text cross-attention heads zeroed (e.g. 27:5,28:18)")
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--sigma", type=float, default=0.0)
    ap.add_argument("--cond-sigma", type=lambda v: None if v == "auto" else float(v), default=0.5,
                    help="AdaLN sigma; `auto` = the --extra-lora student's")  # fmt: skip
    ap.add_argument("--blocks", default="0-47", help="read blocks, e.g. 0-4,18-36; the forward stops after the last")
    ap.add_argument("--skip-blocks", default="", help="pruned blocks run as identities, e.g. 5-17")
    ap.add_argument("--input-res", type=int, default=0, help="resize frames to this and back before the VAE (0: off)")
    ap.add_argument("--backbone", choices=("ltx", "vjepa21", "vae", "laststep"), default="ltx",
                    help="laststep: the render's last distilled step on the noised window (laststep.py)")
    ap.add_argument("--vjepa-layers", default="5,11,17,23", help="vjepa21: normed layers stored, every token, no PCA")
    ap.add_argument("--flush-gb", type=float, default=4.0, help="flush the memmap and done mask every this many GB")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--pca-out", type=int, default=512)
    ap.add_argument("--pca-fit-clips", type=int, default=160)
    ap.add_argument("--fit-pca", action="store_true")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--encode-batch", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--latent-root", type=Path, default=None, help="generator leaf: stored window latents, no VAE")
    ap.add_argument("--caption-cache", type=Path, default=Path("outputs/readout/caption_generic.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.skip_blocks = parse_blocks(args.skip_blocks)
    args.blocks = [b for b in parse_blocks(args.blocks) if b not in args.skip_blocks]
    args.vjepa_layers = parse_blocks(args.vjepa_layers)
    vjepa = args.backbone == "vjepa21"
    raw = args.backbone in ("vjepa21", "vae")  # stored as is, no PCA
    if raw and (args.fit_pca or args.caption != "generic"):
        raise SystemExit(f"{args.backbone} stores raw features (no PCA) under the generic caption only")
    device = torch.device("cuda")
    args.store.mkdir(parents=True, exist_ok=True)
    pca_path = args.store / "pca.pt"

    if args.fit_pca:
        rows = read_windows(args.set_dir, ["train"], "all")
        random.Random(args.seed).shuffle(rows)
        rows = rows[: args.pca_fit_clips]
    else:
        if not raw and not pca_path.is_file():
            raise SystemExit(f"{pca_path} missing: run --fit-pca first")
        rows = read_windows(args.set_dir, args.splits.split(","), args.subset)
        if args.train_stride > 1:
            tr = [r for r in rows if r["split"] == "train"]
            random.Random(args.seed).shuffle(tr)
            keep = {r["path"] for r in tr[:: args.train_stride]}
            rows = [r for r in rows if r["split"] != "train" or r["path"] in keep]
        if args.caption in ("mark", "markshift"):
            rows = mark_items(rows, shift=args.caption == "markshift")
        if args.caption in ("armark", "arctx"):
            rows = ar_items(rows, with_mark=args.caption == "armark")
        if args.caption == "prefix":
            rows = prefix_items(rows, "\n" + "\n".join(DEFAULT_CAPTION.split("\n")[1:]) if args.prefix_tail else "")
        n = len(rows)
        lo, hi = n * args.shard // args.num_shards, n * (args.shard + 1) // args.num_shards
        rows = rows[lo:hi][: args.limit]
    paths = [r["path"] for r in rows]
    logger.info(f"{len(rows)} windows ({'pca fit' if args.fit_pca else f'shard {args.shard}/{args.num_shards}'})")

    caps_all = None
    if args.caption != "generic" and not args.fit_pca:
        vocab = json.loads((args.set_dir / "vocab.json").read_text())
        texts = [
            r["text"] if args.caption in ("prefix", "mark", "markshift", "armark", "arctx") else caption_for(r, args.caption, vocab, args.seed) for r in rows
        ]
        # captions first, before the DiT takes the GPU (the transformer loads lazily on the first forward)
        dit = DiTFeatureExtractor(args.config, lora_path=args.lora, layers=[0], device=device, keyframe=False)
        caps_all = dit.encode_captions(texts)
        del dit
        logger.info(f"encoded {len(caps_all)} {args.caption} captions, e.g. {texts[0]!r}")

    encoders = {"vjepa21": VJepa21Encoder, "vae": VaeEncoder, "ltx": WindowEncoder}
    if args.backbone == "laststep":
        from laststep import LastStepEncoder  # noqa: PLC0415

        encoders["laststep"] = LastStepEncoder
    encoder = encoders[args.backbone](args, device)
    batches = [list(range(i, min(i + args.encode_batch, len(rows)))) for i in range(0, len(rows), args.encode_batch)]
    t0 = time.time()
    failed: list[str] = []

    def load(ix: list[int]) -> torch.Tensor | None:
        """Frames of a batch; a window whose cutout cannot be read gets zeros and is listed in `failed`."""
        if args.latent_root:
            return None
        out = []
        for i in ix:
            try:
                out.append(frames_of(paths[i]))
            except Exception as e:
                logger.warning(f"{paths[i]}: {e}")
                failed.append(paths[i])
                out.append(None)
        like = next((f for f in out if f is not None), None)
        if like is None:
            like = torch.zeros(NUM_FRAMES, 512, 512, 3, dtype=torch.uint8)
        return torch.stack([torch.zeros_like(like) if f is None else f for f in out])

    def prefetched(todo: list[list[int]]) -> Iterator[tuple[int, list[int], torch.Tensor | None]]:
        with ThreadPoolExecutor(8) as pool:
            ahead = [pool.submit(load, ix) for ix in todo[:16]]
            for n, ix in enumerate(todo):
                frames = ahead.pop(0).result()
                if n + 16 < len(todo):
                    ahead.append(pool.submit(load, todo[n + 16]))
                yield n, ix, frames

    if args.fit_pca:  # streamed: per-block channel sums and Gram matrix (shifted by the first batch's mean), fp64
        s1 = gram = ref = None
        count = 0
        for _, ix, frames in prefetched(batches):
            x = encoder([paths[i] for i in ix], frames)  # [B, L, F, G, G, D] on the GPU
            x = x.reshape(x.shape[0], x.shape[1], -1, x.shape[-1]).transpose(0, 1).flatten(1, 2).float()  # [L, N, D]
            if ref is None:
                ref = x.mean(1, keepdim=True)
                s1 = torch.zeros(x.shape[0], x.shape[-1], dtype=torch.float64, device=device)
                gram = torch.zeros(x.shape[0], x.shape[-1], x.shape[-1], dtype=torch.float64, device=device)
            x = x - ref
            s1 += x.sum(1).double()
            gram += torch.bmm(x.transpose(1, 2), x).double()
            count += x.shape[1]
        mus, sds, vs, kept = [], [], [], {}
        for li, blk in enumerate(args.blocks):
            m = s1[li] / count
            cov = gram[li] / count - torch.outer(m, m)
            sd = cov.diagonal().clamp_min(1e-12).sqrt()
            ev, vec = torch.linalg.eigh(cov / torch.outer(sd, sd))
            kept[blk] = (ev[-args.pca_out :].sum() / ev.sum()).item()
            mus.append((ref[li, 0].double() + m).float().cpu()), sds.append(sd.float().cpu())
            vs.append(vec[:, -args.pca_out :].flip(1).float().contiguous().cpu())
        torch.save(
            {"mu": torch.stack(mus), "sd": torch.stack(sds), "v": torch.stack(vs), "kept": kept, "paths": paths,
             "blocks": args.blocks, "tokens": count, "args": {k: str(v) for k, v in vars(args).items()}},
            pca_path,
        )  # fmt: skip
        logger.info(f"PCA on {len(paths)} windows ({count} tokens per block) -> {pca_path}; variance kept {kept}")
        return

    if raw:
        proj = None
        n_layers = len(args.vjepa_layers) if vjepa else 1
    else:
        pca = torch.load(pca_path, map_location="cpu", weights_only=False)
        if pca["blocks"] != args.blocks:
            raise SystemExit(f"PCA blocks {pca['blocks']} != --blocks {args.blocks}")
        mu, sd, v = (pca[k].to(device) for k in ("mu", "sd", "v"))
        w = v / sd[:, :, None]  # standardise-then-project folded into one matrix and offset per block
        proj = (w, torch.einsum("ld,lde->le", mu, w))
        n_layers = len(args.blocks)
    out_dir = args.store / args.caption
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = args.splits.replace(",", "-")
    g200 = "_g200" if args.subset == "gloss200" else ""
    stem = out_dir / f"{splits}_shard_{args.shard:03d}_of_{args.num_shards:03d}{g200}"
    shape = (len(rows), n_layers, *encoder.out_shape)
    npy, done_path = stem.with_suffix(".npy"), stem.with_suffix(".done.npy")
    meta = {"paths": paths, "shape": shape, "caption": args.caption, "splits": [r["split"] for r in rows],
            "backbone": args.backbone, "layers": args.vjepa_layers if vjepa else [0] if raw else args.blocks}  # fmt: skip
    if npy.is_file():
        old = json.loads(stem.with_suffix(".json").read_text())
        if old["paths"] != paths or list(old["shape"]) != list(shape):
            raise SystemExit(f"{stem} exists with another window list or shape")
        done = np.load(done_path) if done_path.is_file() else np.zeros(len(rows), dtype=bool)
    else:
        np.lib.format.open_memmap(npy, mode="w+", dtype=np.float16, shape=shape).flush()  # header + sparse body
        done = np.zeros(len(rows), dtype=bool)
        stem.with_suffix(".json").write_text(json.dumps(meta))
    # positional writes, not a memmap: a memmap reads every page back from BeeGFS before overwriting it
    offset = np.load(npy, mmap_mode="r").offset
    row_bytes = int(np.prod(shape[1:])) * 2
    fd = os.open(npy, os.O_WRONLY)
    todo = [ix for ix in batches if not done[ix].all()]
    logger.info(f"{sum(len(ix) for ix in todo)} of {len(rows)} windows to encode -> {npy} {shape}")

    unflushed: list[int] = []
    dirty = [0]

    def save_done() -> None:
        os.fsync(fd)
        done[unflushed] = True
        unflushed.clear()
        dirty[0] = 0
        tmp = done_path.with_suffix(".tmp.npy")
        np.save(tmp, done)
        tmp.replace(done_path)
        if failed:
            stem.with_suffix(".failed.json").write_text(json.dumps(sorted(set(failed))))

    def write(ix: list[int], arr: np.ndarray) -> None:  # writer thread: memmap copy, flush every --flush-gb
        buf, pos = memoryview(np.ascontiguousarray(arr)).cast("B"), offset + ix[0] * row_bytes
        while buf:
            n = os.pwrite(fd, buf[: 1 << 30], pos)
            buf, pos = buf[n:], pos + n
        unflushed.extend(ix)
        dirty[0] += arr.nbytes
        if dirty[0] >= args.flush_gb * 1e9:
            save_done()

    pending = []
    with ThreadPoolExecutor(1) as writer:
        for n, ix, frames in prefetched(todo):
            caps = None if caps_all is None else [caps_all[i] for i in ix]
            x = encoder([paths[i] for i in ix], frames, caps)
            if proj is not None:
                x = torch.stack([x[:, li].float() @ proj[0][li] - proj[1][li] for li in range(n_layers)], 1)
            arr = x.half().cpu().numpy()
            if len(pending) >= 2:
                pending.pop(0).result()
            pending.append(writer.submit(write, ix, arr))
            if n % 50 == 0 or n == len(todo) - 1:
                rate = (time.time() - t0) / max(sum(len(i) for i in todo[: n + 1]), 1)
                logger.info(f"encoded {int(done.sum()) + len(unflushed)}/{len(rows)} {rate:.2f}s/clip")
        for f in pending:
            f.result()
        writer.submit(save_done).result()
    os.close(fd)
    timing = {
        "wall_s_per_clip": (time.time() - t0) / max(sum(len(i) for i in todo), 1),
        "dit_s_per_clip": encoder.dit_seconds / max(encoder.n, 1),
        "gpu": torch.cuda.get_device_name(device),
        "failed": len(set(failed)),
    }
    stem.with_suffix(".timing.json").write_text(json.dumps(timing))
    logger.info(f"SHARD_DONE {stem} {json.dumps(timing)}")


if __name__ == "__main__":
    main()
