"""Glossing readout set: 81-frame BOBSL windows the bsl1000 generator never trained on, every spotted sign timed.

Each window is a bsl1007 cutout clip (41 source frames at 25 fps, BiT slow motion to the generator's 81 frames; the
features are VAE-encoded from the cutout, so no stored latent is needed) that does not overlap any bsl1000 training
window extended by `--extend` source frames on both sides plus `--margin`. Its target is the list of signs spotted
inside it, in time order, in the generator's own caption coordinates: caption frame = 2 x (source frame - window
start), clamped to 0..80, inclusive spans.

Labels come from every spotting with score >= `--min-score` in `final_bobsl_spottings.csv` (plus the window's own
listed spots). A sign counts when at least `--inside` of its source frames lie in the window (the generator's own
captioning rule). Spottings are de-duplicated greedily by score: a spot overlapping a kept one at IoU >= `--nms-iou`
is dropped whatever its label, and so is one of the same word overlapping or within `--same-gap` source frames of a
kept one (the spotter fires several shifted times on one sign). Spottings are sparse (about a fifth of the signs),
so a window's list is a lower bound on what is signed: recall against it is exact, precision is a lower bound.

Words: a label inside a bsl1000 group becomes the group's caption word (what the generator was trained on); any other
label its `strip_variant` word. Words with fewer than `--min-count` train occurrences map to `<unk>`.

Splits are video-disjoint. Test = every video that holds a gloss200 (seen or unseen) val clip, so the isolated-gloss
anchor scores on exactly those clips; val = `--val-frac` of the remaining generator-unseen videos; train = the rest
(generator-seen videos included: their windows never overlap a training window). Writes `{train,val,test}.jsonl`,
`vocab.json` and `summary.json`.

    python build_glossing_set.py --out data/subsets/glossing_v1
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

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_gloss_readout_sets import BSL1007
from build_hand_readout_set import CUTOUTS, SPAN, training_windows

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ltx_trainer.readout.sources import SIGNFUSE_SRC

SPOTTINGS = Path("data/BOBSL/final_bobsl_spottings.csv")
VOCAB = Path("data/subsets/bsl1000/vocab.json")
GLOSS200 = {"seen": Path("data/subsets/gloss200_seen"), "unseen": Path("data/subsets/gloss200_unseen")}
WINDOW_SRC = 40  # source frames from start to end (inclusive): 41 frames -> 81 output frames
MAX_FRAME = 80


def strip_variant(label: str) -> str:
    if str(SIGNFUSE_SRC) not in sys.path:
        sys.path.insert(0, str(SIGNFUSE_SRC))
    from signfuse.data.prompts import strip_variant as sv  # noqa: PLC0415

    return sv(label)


def group_words() -> dict[str, str]:
    """Every bsl1000 member label -> its group's caption word."""
    out = {}
    for entry in json.loads(VOCAB.read_text()).values():
        for m in entry["members"]:
            out[m] = entry["caption"]
    return out


def read_clip_list(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            p, label = line.split("\t")
            out[p] = label
    return out


def windows(extend: int, margin: int) -> tuple[list[dict], Counter]:
    seen = {v: [(s - extend, e) for s, e in spans] for v, spans in training_windows(extend).items()}
    csv.field_size_limit(1 << 30)
    listed = {}
    for r in csv.DictReader(BSL1007.open()):
        listed[(r["unit"], int(r["win_start"]), int(r["win_end"]))] = json.loads(r["spots"])
    rows, stats = [], Counter()
    for video in sorted(os.listdir(CUTOUTS)):
        spans = seen.get(video, [])
        for f in sorted(os.listdir(CUTOUTS / video)):
            if not f.endswith(".npy.zst"):
                continue
            clip = f.split("__")[0]
            m = SPAN.search(clip)
            s, e = int(m.group(1)), int(m.group(2))
            if e - s != WINDOW_SRC:
                stats["not_81_frames"] += 1
                continue
            if (video, s, e) not in listed:
                stats["unlisted"] += 1
                continue
            if any(s < we + margin and ws < e + margin for ws, we in spans):
                stats["overlaps_training_window"] += 1
                continue
            rows.append(
                {"path": f"{video}/{clip}.pt", "video": video, "w0": s, "w1": e, "video_seen": bool(spans),
                 "listed": listed[(video, s, e)]}
            )  # fmt: skip
    return rows, stats


def iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0]) + 1
    if inter <= 0:
        return 0.0
    return inter / ((a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter)


def label_windows(rows: list[dict], args: argparse.Namespace, words: dict[str, str]) -> Counter:
    videos = {r["video"] for r in rows}
    spots = pd.read_csv(SPOTTINGS, usecols=["start_frame", "end_frame", "label", "score", "id"], dtype={"id": str})
    spots = spots[(spots["score"] >= args.min_score) & spots["id"].isin(videos)]
    by_video: dict[str, list[tuple[int, int, str, float]]] = defaultdict(list)
    for s, e, label, score, vid in spots.itertuples(index=False, name=None):
        by_video[vid].append((int(s), int(e), str(label), float(score)))
    for v in by_video.values():
        v.sort()
    stats = Counter()
    for r in rows:
        w0, w1 = r["w0"], r["w1"]
        cands = [c for c in by_video.get(r["video"], []) if c[0] <= w1 and c[1] >= w0]
        cands += [(int(x["start"]), int(x["end"]), x["label"], float(x["score"])) for x in r.pop("listed")]
        kept: list[tuple[int, int, str, float]] = []
        for s, e, label, score in sorted(set(cands), key=lambda c: -c[3]):
            inside = (min(e, w1) - max(s, w0) + 1) / (e - s + 1)
            if score < args.min_score or inside < args.inside:
                stats["spot_mostly_outside_or_low"] += 1
                continue
            word = words.get(label) or strip_variant(label)
            if any(
                iou((s, e), (k[0], k[1])) >= args.nms_iou
                or (
                    (words.get(k[2]) or strip_variant(k[2])) == word
                    and s <= k[1] + args.same_gap
                    and k[0] <= e + args.same_gap
                )
                for k in kept
            ):
                stats["spot_duplicate"] += 1
                continue
            kept.append((s, e, label, score))
        signs = []
        for s, e, label, score in sorted(kept):
            fs, fe = max(0, 2 * (s - w0)), min(MAX_FRAME, 2 * (e - w0))
            signs.append(
                {"start": fs, "end": fe, "label": label, "word": words.get(label) or strip_variant(label),
                 "bsl1000": label in words, "score": round(score, 4)}
            )  # fmt: skip
        r["signs"] = signs
        stats[f"windows_with_{min(len(signs), 4)}_signs"] += 1
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extend", type=int, default=40)
    p.add_argument("--margin", type=int, default=4)
    p.add_argument("--min-score", type=float, default=0.65)
    p.add_argument("--inside", type=float, default=0.75)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--same-gap", type=int, default=2, help="same-word spots this close (source frames) are one sign")
    p.add_argument("--min-count", type=int, default=3)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    words = group_words()
    rows, stats = windows(args.extend, args.margin)
    print(f"{len(rows)} windows, {dict(stats)}", flush=True)
    stats.update(label_windows(rows, args, words))
    rows = [r for r in rows if r["signs"]]

    g200 = {}
    for name, d in GLOSS200.items():
        for path, label in read_clip_list(d / "val.txt").items():
            g200[path] = {"set": name, "label": label}
    test_videos = {p.split("/")[0] for p in g200}
    rest = sorted({r["video"] for r in rows if not r["video_seen"]} - test_videos)
    random.Random(args.seed).shuffle(rest)
    val_videos = set(rest[: round(len(rest) * args.val_frac)])
    parts: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in rows:
        part = "test" if r["video"] in test_videos else "val" if r["video"] in val_videos else "train"
        if r["path"] in g200:
            r["gloss200"] = g200[r["path"]]
        parts[part].append(r)
    missing = sorted(set(g200) - {r["path"] for r in parts["test"]})

    counts = Counter(s["word"] for r in parts["train"] for s in r["signs"])
    vocab = sorted(w for w, n in counts.items() if n >= args.min_count)
    known = set(vocab)
    for part in parts.values():
        for r in part:
            for s in r["signs"]:
                s["token"] = s["word"] if s["word"] in known else "<unk>"

    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        with (args.out / f"{name}.jsonl").open("w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    (args.out / "vocab.json").write_text(json.dumps(vocab, indent=0))
    sign_counts = {n: sum(len(r["signs"]) for r in part) for n, part in parts.items()}
    unk = {n: sum(s["token"] == "<unk>" for r in part for s in r["signs"]) for n, part in parts.items()}
    summary = {
        "windows": {n: len(part) for n, part in parts.items()},
        "videos": {n: len({r["video"] for r in part}) for n, part in parts.items()},
        "signs": sign_counts,
        "unk_signs": unk,
        "bsl1000_signs": {n: sum(s["bsl1000"] for r in part for s in r["signs"]) for n, part in parts.items()},
        "signs_per_window": {
            n: dict(sorted(Counter(len(r["signs"]) for r in part).items())) for n, part in parts.items()
        },
        "train_from_generator_seen_videos": sum(r["video_seen"] for r in parts["train"]),
        "gloss200_val_clips_in_test": {
            k: sum(1 for r in parts["test"] if r.get("gloss200", {}).get("set") == k) for k in GLOSS200
        },
        "gloss200_val_clips_missing": len(missing),
        "vocab": len(vocab),
        "stats": dict(stats),
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
