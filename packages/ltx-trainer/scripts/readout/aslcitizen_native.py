"""Native-window DiT tokens for ASL-Citizen retrieval, read the way native_gloss_probe.py reads gloss200.

An ASL-Citizen video is one isolated sign, so its window is the whole video: 64 frames spread evenly over it,
centre-square cropped to 512^2, untrimmed and unmatted (`--trim` keeps the motion span; `--cutouts` reads the matted
2x-interpolated cutouts of aslcitizen_cutout.py instead, `--clock` choosing the frame sampling).
native_gloss_probe.LTXBackbone repeats the first frame as the causal VAE's latent 0, runs the DiT over those 9 latents
alone and keeps latents 1..8 -> [8, 16, 16, D] (D = 4096, or the projector's width with `--projector`). Tokens are
averaged into 4x4 spatial cells, [8, 4, 4, D] fp16 per video, and written in chunks of `--chunk` videos
(<out>/shard<s>of<n>_<k>.pt); existing chunks are skipped, so a requeued job resumes. aslcitizen_head.py reads them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_common import clip_rel, read_splits, read_video_n
from aslcitizen_cutout import SIGNFUSE_SRC, cutout_path
from native_gloss_probe import BACKBONES

from ltx_trainer import logger


class Videos(Dataset):
    """`n` frames of the raw video: centre or motion crop, optionally only the motion span."""

    def __init__(self, root: Path, rows: list[dict], n: int, size: int, crop: str, trim: bool = False):
        self.root, self.rows, self.n, self.size, self.crop, self.trim = root, rows, n, size, crop, trim

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        try:
            x, fps = read_video_n(self.root / "videos" / self.rows[i]["video"], self.n, self.size, self.crop, self.trim)
        except Exception as e:
            return i, None, repr(e)
        return i, torch.from_numpy(x).permute(3, 0, 1, 2), fps  # [C, T, H, W] uint8


class CutoutVideos(Dataset):
    """`n` frames of an aslcitizen_cutout.py cutout (2x BiT frames, matted): clock even (spread over the whole
    cutout), centre (the central n consecutive frames, the training clock), native (the source frames only)."""

    def __init__(self, cutouts: Path, rows: list[dict], n: int, size: int, clock: str):
        self.cutouts, self.rows, self.n, self.size, self.clock = cutouts, rows, n, size, clock

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        sys.path.insert(0, str(SIGNFUSE_SRC))
        from signfuse.preprocessing.arrays import load_video  # noqa: PLC0415

        path = cutout_path(self.cutouts, self.rows[i])
        if not path.is_file():
            return i, None, "no cutout"
        x = load_video(path)[0]
        if self.clock == "native":
            x = x[::2]
        t = len(x)
        if self.clock == "centre":
            idx = np.arange(t) if t < self.n else np.arange((t - self.n) // 2, (t - self.n) // 2 + self.n)
            idx = np.concatenate([idx, np.full(self.n - len(idx), t - 1)])
        else:
            idx = np.round(np.linspace(0, t - 1, self.n)).astype(int)
        x = x[idx]
        if x.shape[1] != self.size:
            x = np.stack([cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_AREA) for f in x])
        return i, torch.from_numpy(np.ascontiguousarray(x)).permute(3, 0, 1, 2), 25.0


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="the unzipped ASL_Citizen directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--glosses", type=Path, help="restrict to the glosses listed one per line")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--layer", type=int, default=32)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--extra-lora", type=Path, default=None, help="CleanDIFT adapter (conditioning sigma from it)")
    ap.add_argument("--projector", type=Path, default=None, help="CleanDIFT --bottleneck heads.pt (down.<block>)")
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--caption-cache", type=Path, default=Path("outputs/readout/caption_generic.pt"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--backbone", default="ltx", help="ltx | dinov3 (64 frames pooled to 8 time bins, 4x4 cells)")
    ap.add_argument("--dinov3-model", default="dinov3-vitl16-pretrain-lvd1689m")
    ap.add_argument("--crop", default="centre", help="centre | motion (square box around the moving pixels)")
    ap.add_argument("--size", type=int, default=512, help="input side; 768 gives 24x24 tokens (hands 1.5x larger)")
    ap.add_argument("--trim", action="store_true", help="raw video: spread the frames over the motion span only")
    ap.add_argument("--cutouts", type=Path, default=None, help="aslcitizen_cutout.py directory (matted, 2x BiT)")
    ap.add_argument("--clock", default="even", help="cutouts: even | centre (training clock) | native (source frames)")
    args = ap.parse_args()
    args.sigmas, args.keep, args.spatial_pool = "0", None, 2

    rows = read_splits(args.root, args.splits.split(","), args.glosses)[args.shard :: args.nshards]
    chunks = [rows[i : i + args.chunk] for i in range(0, len(rows), args.chunk)]
    path = lambda k: args.out / f"shard{args.shard}of{args.nshards}_{k:03d}.pt"  # noqa: E731
    todo = [k for k in range(len(chunks)) if not path(k).is_file()]
    logger.info(f"shard {args.shard}/{args.nshards}: {len(rows)} videos, {len(todo)}/{len(chunks)} chunks to encode")
    if not todo:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    backbone = BACKBONES[args.backbone](args, torch.device("cuda"))
    for k in todo:
        if args.cutouts is not None:
            videos = CutoutVideos(args.cutouts, chunks[k], 64, args.size, args.clock)
        else:
            videos = Videos(args.root, chunks[k], 64, args.size, args.crop, args.trim)
        loader = DataLoader(
            videos,
            batch_size=None,
            num_workers=args.workers,
            prefetch_factor=4,
        )
        kept, cells, failed = [], [], 0
        for i, video, _ in loader:
            if video is None:
                failed += 1
                continue
            row = chunks[k][i]
            (x,) = backbone([clip_rel(row)], video.permute(1, 2, 3, 0)[None]).values()  # [1, 8, 16, 16, D]
            t, h, w, d = x.shape[1:]
            if t > 8:  # dinov3: one token map per frame -> the 8 latents' coverage
                x = x.reshape(1, 8, t // 8, h, w, d).mean(2)
                t = 8
            cells.append(x[0].reshape(t, 4, h // 4, 4, w // 4, d).mean((2, 4)).half().cpu())
            kept.append(row)
        logger.info(f"chunk {k + 1}/{len(chunks)}: {len(kept)} videos, {failed} failed to decode")
        if not kept:
            continue
        tmp = path(k).with_suffix(".tmp")
        torch.save({"rows": kept, "cells": torch.stack(cells)}, tmp)
        tmp.replace(path(k))
    logger.info("NATIVE_ENCODE_DONE")


if __name__ == "__main__":
    main()
