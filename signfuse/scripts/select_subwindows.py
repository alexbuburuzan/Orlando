#!/usr/bin/env python
"""One shorter window inside each window of a ``select_windows.py`` CSV, read from the parent's cutout.

For a short-clip training phase (81 output frames inside the 161-frame windows) without cutting anything again: each
row of ``--windows`` gets the sub-window holding the most whole targets, ties broken as ``select_windows`` places a
window (most distinct signs, then most spottings, then fewest cuts, then random; ``window_select.best_subwindow``).

    python scripts/select_subwindows.py --windows outputs/selections/.../windows_youtube_asl.csv \
        --num-frames 81 --out outputs/selections/.../windows_youtube_asl_f81.csv

Same columns as the parent CSV, so ``window.source: csv`` reads it under a config with ``clip.num_frames: 81``. A
sub-window is ``source_frames_for(81, 2) = 41`` source frames, or 81 in a native-rate window (``slowmo_speed: 1``).
Its ``extra`` adds ``cutout_key`` (the parent window's key: the dataset reads that cutout), ``cutout_offset`` (the
sub-window's first frame in the parent cutout's output frames) and ``parent_window``. A spotting is listed when it is
whole inside the sub-window or has ``--min-inside`` of its frames there; it stays a target only when whole (an
edge-cut target is captioned like an edge-cut extra). A parent whose sub-window would hold no spotting at all (its
only targets are longer than the sub-window) gets no row, nor does a sub-window another parent already chose
(overlapping parents; its spottings are the same, since every spotting in it is in both).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from signfuse.data.slowmo import source_frames_for
from signfuse.data.window_select import MIN_INSIDE, Spot, _cut_counts, best_subwindow, sign_name

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("select_subwindows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", required=True, help="select_windows.py output (the parent windows)")
    p.add_argument("--num-frames", type=int, default=81, help="output frames of a sub-window")
    p.add_argument("--speed", type=int, default=2, help="slow motion of rows whose extra stamps none")
    p.add_argument("--min-inside", type=float, default=MIN_INSIDE,
                   help="share of a spotting's frames inside the sub-window for it to be captioned")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    csv.field_size_limit(1 << 30)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = n_targets = n_held = n_none = n_empty = n_dup = 0
    seen: set[tuple[str, int]] = set()
    held_hist: Counter = Counter()
    with open(args.windows, newline="") as fin, out_path.open("w", newline="") as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            extra = json.loads(row.get("extra") or "{}")
            speed = int(extra.get("slowmo_speed", args.speed))
            speed = speed if speed >= 2 else 1
            sub = source_frames_for(args.num_frames, speed) if speed >= 2 else args.num_frames
            ps, pe = int(row["win_start"]), int(row["win_end"])
            if pe - ps + 1 < sub:
                raise ValueError(f"{row['unit']} {ps}-{pe} is shorter than a {sub}-frame sub-window")
            raw = json.loads(row["spots"])
            spots = [Spot(int(s["start"]), int(s["end"]), s["label"], float(s.get("score") or 0.0)) for s in raw]
            group_of = {s["label"]: int(s["group"]) for s in raw if "group" in s}
            is_target = [bool(s.get("target", True)) for s in raw]
            targets = [s for s, t in zip(spots, is_target) if t]
            others = [s for s, t in zip(spots, is_target) if not t]
            unit = row["unit"]
            w0 = best_subwindow(targets, others, ps, pe - sub + 1, sub, group_of,
                                seed=args.seed ^ zlib.crc32(f"{unit}/{ps}".encode()))
            w1 = w0 + sub - 1

            kept = []
            for s, spot, t in zip(raw, spots, is_target):
                whole = w0 <= spot.start and spot.end <= w1
                inside = min(spot.end, w1) - max(spot.start, w0) + 1
                if whole or inside >= args.min_inside * (spot.end - spot.start + 1):
                    kept.append({**s, "target": t and whole})
            if not kept:  # only targets longer than the sub-window, mostly outside it: nothing to caption
                n_empty += 1
                continue
            if (unit, w0) in seen:  # overlapping parents chose the same frames: one clip (same id, same spottings)
                n_dup += 1
                continue
            seen.add((unit, w0))
            held = sum(s["target"] for s in kept)
            n += 1
            n_targets += len(targets)
            n_held += held
            n_none += held == 0
            held_hist[held] += 1
            writer.writerow({
                **row,
                "win_start": w0,
                "win_end": w1,
                "win_frames": sub,
                "n_spots": len(kept),
                "n_targets": held,
                "n_groups": len({sign_name(s["label"], group_of) for s in kept}),
                "n_cuts": _cut_counts(w0, w0, sorted(spots, key=lambda s: (s.start, s.end)), sub)[0],
                "oversize": 0,
                "spots": json.dumps(kept),
                "extra": json.dumps({**extra, "cutout_key": f"{unit}_{ps:08d}_{pe:08d}",
                                     "cutout_offset": speed * (w0 - ps), "parent_window": [ps, pe]}),
            })

    stats = {"windows": n, "parent_targets": n_targets, "targets_held": n_held,
             "targets_held_share": round(n_held / n_targets, 4) if n_targets else 0.0,
             "windows_without_target": n_none, "windows_without_spot_dropped": n_empty,
             "duplicates_dropped": n_dup, "targets_per_window": dict(sorted(held_hist.items())),
             "num_frames": args.num_frames, "min_inside": args.min_inside, "seed": args.seed, "parents": args.windows}
    out_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    logger.info("%d sub-windows hold %d of %d targets (%.1f%%); %d hold none; targets per window %s; %d parents "
                "dropped (no spotting fits), %d duplicates", n, n_held, n_targets, 100 * stats["targets_held_share"], n_none,
                stats["targets_per_window"], n_empty, n_dup)
    logger.info("wrote %s", out_path)


if __name__ == "__main__":
    main()
