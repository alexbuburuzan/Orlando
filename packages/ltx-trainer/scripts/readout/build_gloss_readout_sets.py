"""Balanced 200-way gloss readout sets on clips the generator never trained on.

Two flavours share one recipe: `--glosses seen` keeps glosses inside the generator's bsl1000 vocabulary, `--glosses
unseen` keeps glosses outside it. Every candidate is a BOBSL cutout from the bsl1007 selection with one unambiguous
spotting. Val clips come only from videos that hold no bsl1000 training window at all; train clips may come from any
video but never overlap a training window extended by `--extend` source frames on either side (+ `--margin`), so
the planned longer cutouts are covered whichever way they grow. Train and
val are video-disjoint, every gloss gets exactly `--train-per` train and `--val-per` val clips, and the `--classes`
glosses are drawn from those that meet both quotas. Writes `train.txt` / `val.txt` (`path<TAB>label`),
`vocab.json`, `need_latents.txt` (clips that still need a VAE encode) and `summary.json`.

    python build_gloss_readout_sets.py --glosses unseen --out data/subsets/gloss200_unseen

Latents: clips already encoded in the bsl1007 leaf are symlinked into `--leaf-out`, the rest are listed in
`need_latents.txt` for `scripts/gloss200_encode.sh`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hand_readout_set import CUTOUTS, LEAF, SPAN, training_windows

BSL1007 = Path("signfuse/outputs/selections/bsl1007/windows_bobsl.csv")
VOCAB = Path("data/subsets/bsl1000/vocab.json")
MIN_SCORE = 0.65


def window_labels() -> dict[tuple[str, int, int], str]:
    csv.field_size_limit(1 << 30)
    out = {}
    for r in csv.DictReader(BSL1007.open()):
        spots = json.loads(r["spots"])
        if len(spots) == 1 and spots[0]["score"] >= MIN_SCORE:  # the encoder's own filter
            out[(r["unit"], int(r["win_start"]), int(r["win_end"]))] = spots[0]["label"]
    return out


def candidates(extend: int, margin: int, keep, encoding: set[str] = frozenset()) -> tuple[list[dict], Counter]:
    seen = {
        v: [(s - extend, e) for s, e in spans] for v, spans in training_windows(extend).items()
    }  # e already + extend
    labels = window_labels()
    rows, stats = [], Counter()
    for video in sorted(os.listdir(CUTOUTS)):
        spans = seen.get(video, [])
        latent_dir = LEAF / "latents" / video
        latents = set(os.listdir(latent_dir)) if latent_dir.is_dir() else set()
        for f in os.listdir(CUTOUTS / video):
            if not f.endswith(".npy.zst"):
                continue
            clip = f.split("__")[0]
            m = SPAN.search(clip)
            s, e = int(m.group(1)), int(m.group(2))
            label = labels.get((video, s, e))
            if label is None:
                stats["ambiguous_or_unlisted"] += 1
                continue
            if not keep(label):
                stats["other_vocabulary"] += 1
                continue
            if any(s < we + margin and ws < e + margin for ws, we in spans):
                stats["window_seen"] += 1
                continue
            rows.append(
                {
                    "path": f"{video}/{clip}.pt",
                    "video": video,
                    "label": label,
                    "latent": f"{clip}.pt" in latents or f"{video}/{clip}.pt" in encoding,
                    "video_seen": bool(spans),
                }
            )
    return rows, stats


def split(
    rows: list[dict], args: argparse.Namespace, seed: int, frac: float
) -> tuple[list[dict], list[dict], list[str]] | None:
    rng = random.Random(seed)
    unseen_videos = sorted({r["video"] for r in rows if not r["video_seen"]})
    rng.shuffle(unseen_videos)
    val_videos = set(unseen_videos[: round(len(unseen_videos) * frac)])
    per_train, per_val = defaultdict(list), defaultdict(list)
    for r in rows:
        (per_val if r["video"] in val_videos else per_train)[r["label"]].append(r)
    ok = sorted(g for g in per_val if len(per_val[g]) >= args.val_per and len(per_train[g]) >= args.train_per)
    if len(ok) < args.classes:
        return None
    rng.shuffle(ok)
    glosses = sorted(ok[: args.classes])

    def pick(pool: list[dict], n: int) -> list[dict]:
        pool = sorted(pool, key=lambda r: (not r["latent"], rng.random()))  # prefer clips already encoded
        per_video: Counter[str] = Counter()
        out: list[dict] = []
        for r in pool:  # spread over videos: first pass caps one clip per video, then fill
            if per_video[r["video"]] == 0:
                per_video[r["video"]] += 1
                out.append(r)
        rest = [r for r in pool if r not in out]
        rng.shuffle(rest)
        return (out + rest)[:n]

    train = [r for g in glosses for r in pick(per_train[g], args.train_per)]
    val = [r for g in glosses for r in pick(per_val[g], args.val_per)]
    return train, val, glosses


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--glosses", choices=["seen", "unseen"], required=True)
    p.add_argument("--classes", type=int, default=200)
    p.add_argument("--train-per", type=int, default=25)
    p.add_argument("--val-per", type=int, default=8)
    p.add_argument(
        "--val-video-frac",
        type=float,
        nargs="+",
        default=[0.3, 0.4, 0.5, 0.6, 0.7],
        help="shares of generator-unseen videos held for val to try",
    )
    p.add_argument("--extend", type=int, default=40)
    p.add_argument("--margin", type=int, default=4)
    p.add_argument(
        "--seeds", type=int, default=20, help="val-video draws tried; the one with most eligible glosses wins"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--leaf-out", type=Path, default=Path("data/latents/gloss200_bobsl_512x512_f81_ltx25"))
    p.add_argument(
        "--encoding",
        type=Path,
        default=None,
        help="clip list already being encoded into --leaf-out: counts as available",
    )
    args = p.parse_args()

    vocab = set(json.loads(VOCAB.read_text()))
    encoding = set(args.encoding.read_text().split()) if args.encoding else set()
    rows, stats = candidates(
        args.extend,
        args.margin,
        (lambda g: g in vocab) if args.glosses == "seen" else (lambda g: g not in vocab),
        encoding,
    )
    print(f"{len(rows)} candidate clips, {len({r['label'] for r in rows})} glosses, {dict(stats)}")

    best = None
    for frac in args.val_video_frac:
        for seed in range(args.seeds):
            res = split(rows, args, seed, frac)
            if res is None:
                continue
            train, val, glosses = res
            score = (sum(r["latent"] for r in train + val), -frac, seed)
            if best is None or score > best[0]:
                best = (score, seed, frac, train, val, glosses)
    if best is None:
        raise SystemExit("no val-video draw yields enough eligible glosses; lower --train-per/--val-per or --classes")
    _, seed, frac, train, val, glosses = best
    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        (args.out / f"{name}.txt").write_text(
            "".join(f"{r['path']}\t{r['label']}\n" for r in sorted(part, key=lambda r: r["path"]))
        )
    (args.out / "vocab.json").write_text(json.dumps(glosses, indent=1))
    need = sorted(r["path"] for r in train + val if not r["latent"])
    for r in train + val:
        if r["latent"] and r["path"] not in encoding:
            dst = args.leaf_out / "latents" / r["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.symlink_to(os.path.relpath(LEAF / "latents" / r["path"], dst.parent))
    (args.out / "need_latents.txt").write_text("".join(f"{c}\n" for c in need))
    summary = {
        "glosses": args.glosses,
        "vocabulary_excluded_or_kept": str(VOCAB),
        "classes": len(glosses),
        "train_per_gloss": args.train_per,
        "val_per_gloss": args.val_per,
        "train": len(train),
        "val": len(val),
        "train_videos": len({r["video"] for r in train}),
        "val_videos": len({r["video"] for r in val}),
        "train_clips_from_generator_seen_videos": sum(r["video_seen"] for r in train),
        "val_clips_from_generator_seen_videos": sum(r["video_seen"] for r in val),
        "need_latents": len(need),
        "extend": args.extend,
        "extend_sides": "both",
        "clips_already_being_encoded": sum(r["path"] in encoding for r in train + val),
        "margin": args.margin,
        "val_video_frac": frac,
        "seed": seed,
        "candidates": len(rows),
        "candidate_stats": dict(stats),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
