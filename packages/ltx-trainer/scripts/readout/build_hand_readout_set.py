"""Select readout clips the generator never saw, for the hand and class readouts.

A clip qualifies when its BOBSL video holds no bsl1000 training window at all (`--scope video`, the default), or
when its frames miss every training window extended forward by `--extend` source frames plus `--margin`
(`--scope window`). Every clip also needs a cutout, a latent in `--leaf` and the NLF + WiLoR pose labels. Train and val
are video-disjoint. Writes `train.txt` / `val.txt` (`path<TAB>label`, the full set) and `train_hand.txt` /
`val_hand.txt` (the capped subset that gets full-token feature dumps), plus `summary.json`.

    python build_hand_readout_set.py --out data/subsets/hand_readout_v1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from ltx_trainer import logger
from ltx_trainer.readout.gloss_targets import GlossStore

SPAN = re.compile(r"_(\d{8})_(\d{8})")
CUTOUTS = Path("data/cutouts/bobsl")
POSE_LABELS = Path("data/BOBSL/bobsl_run/out")
WINDOWS = Path("signfuse/outputs/selections/bsl1000/windows_bobsl.csv")
TRAINED = Path("data/subsets/bsl1000/source/trained_clips.txt")
LEAF = Path("data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25")


def training_windows(extend: int) -> dict[str, list[tuple[int, int]]]:
    """Source-frame spans [start, end + extend) of every bsl1000 BOBSL window, selection CSV and leaf listing."""
    csv.field_size_limit(1 << 30)
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in csv.DictReader(WINDOWS.open()):
        spans[r["unit"]].append((int(r["win_start"]), int(r["win_end"]) + extend))
    for line in TRAINED.read_text().splitlines():
        video = line.split("/", 1)[0]
        m = SPAN.search(line)
        if video.isdigit() and m:
            spans[video].append((int(m.group(1)), int(m.group(2)) + extend))
    return spans


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--leaf", type=Path, default=LEAF)
    p.add_argument("--scope", choices=["video", "window"], default="video")
    p.add_argument("--extend", type=int, default=40, help="source frames the training windows will grow by")
    p.add_argument("--margin", type=int, default=4)
    p.add_argument("--val-videos", type=float, default=0.15, help="fraction of videos held out for val")
    p.add_argument("--hand-train", type=int, default=3000)
    p.add_argument("--hand-val", type=int, default=700)
    p.add_argument("--max-per-video", type=int, default=30, help="cap per video inside the hand subset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    seen = training_windows(args.extend)
    labelled = {f.split("_")[0] for f in os.listdir(POSE_LABELS) if f.endswith("_combined.h5")}
    stats: Counter[str] = Counter()
    clips: list[str] = []
    for video in sorted(os.listdir(CUTOUTS)):
        if video not in labelled:
            stats["video_without_labels"] += 1
            continue
        latents = set(os.listdir(args.leaf / "latents" / video)) if (args.leaf / "latents" / video).is_dir() else set()
        spans = seen.get(video, [])
        if args.scope == "video" and spans:
            stats["video_seen"] += 1
            continue
        for f in os.listdir(CUTOUTS / video):
            if not f.endswith(".npy.zst"):
                continue
            clip = f.split("__")[0]
            stats["cutouts"] += 1
            if f"{clip}.pt" not in latents:
                stats["no_latent"] += 1
                continue
            m = SPAN.search(clip)
            s, e = int(m.group(1)), int(m.group(2))
            if any(s < we + args.margin and ws < e + args.margin for ws, we in spans):
                stats["window_seen"] += 1
                continue
            clips.append(f"{video}/{clip}.pt")
    logger.info(f"{len(clips)} candidate clips; {dict(stats)}")

    store = GlossStore(args.leaf, args.out / "gloss_meta.json")
    args.out.mkdir(parents=True, exist_ok=True)
    clips = store.usable(sorted(set(clips)))
    label_of = {c: store[c].label for c in clips}
    by_video: dict[str, list[str]] = defaultdict(list)
    for c in clips:
        by_video[c.split("/", 1)[0]].append(c)
    videos = sorted(by_video)
    rng = random.Random(args.seed)
    rng.shuffle(videos)
    n_val = max(1, round(len(videos) * args.val_videos))
    val_videos, train_videos = set(videos[:n_val]), videos[n_val:]
    train = sorted(c for v in train_videos for c in by_video[v])
    val = sorted(c for v in val_videos for c in by_video[v])

    def capped(rows: list[str], limit: int) -> list[str]:
        rows = rows[:]
        rng.shuffle(rows)
        per: Counter[str] = Counter()
        out = []
        for c in rows:
            v = c.split("/", 1)[0]
            if per[v] < args.max_per_video:
                per[v] += 1
                out.append(c)
        return sorted(out[:limit])

    train_hand, val_hand = capped(train, args.hand_train), capped(val, args.hand_val)
    for name, rows in [("train", train), ("val", val), ("train_hand", train_hand), ("val_hand", val_hand)]:
        (args.out / f"{name}.txt").write_text("".join(f"{c}\t{label_of[c]}\n" for c in rows))
    labels = Counter(label_of[c] for c in clips)
    summary = {
        "leaf": str(args.leaf),
        "scope": args.scope,
        "extend": args.extend,
        "margin": args.margin,
        "excluded_against": [str(WINDOWS), str(TRAINED)],
        "stats": dict(stats),
        "clips": len(clips),
        "videos": len(videos),
        "labels": len(labels),
        "train": len(train),
        "val": len(val),
        "train_videos": len(train_videos),
        "val_videos": len(val_videos),
        "train_hand": len(train_hand),
        "val_hand": len(val_hand),
        "seed": args.seed,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    logger.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
