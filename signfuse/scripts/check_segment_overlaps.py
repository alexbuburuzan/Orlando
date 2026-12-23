"""Do track segments overlap, and does that duplicate a sign across two of them?

Segments are cut per caption, and consecutive ones of a track can share source video. A spotting
lives in exactly one segment, so a shared second can be annotated twice — invisible to any dedup
keyed on ``video_seg_id``. This measures three things per corpus:

  1. the gap between consecutive same-track segments (negative = overlap)
  2. spottings that overrun, or sit flush against, their segment's ends
  3. same-name spottings overlapping in *absolute source time* across two segments

    python scripts/check_segment_overlaps.py --corpus asl
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CODED = re.compile(r"^[a-z]_\d{3}_\d{3}_\d{3}_(.+)$")
CORPORA = {
    "asl": ("YouTube-ASL", "final_youtubeasl_spottings.csv"),
    "bsl": ("YouTube-BSL", "final_youtubebsl_spottings.csv"),
}


def gloss_name(label: str) -> str:
    m = CODED.match(label)
    return m.group(1) if m else label


def read_segments(csv_dir: Path, limit: int | None) -> dict[str, tuple]:
    seg: dict[str, tuple] = {}
    paths = sorted(csv_dir.glob("*.csv"))
    if limit:
        paths = paths[:limit]
    for p in paths:
        with p.open(newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                sid = f"{r['id']}_seg{r['segment_number']}_track{r['track_id']}"
                seg[sid] = (r["id"], int(r["track_id"]),
                            float(r["track_start_time"]), float(r["track_end_time"]))
    return seg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=sorted(CORPORA), required=True)
    ap.add_argument("--videos", type=int, help="limit to the first N per-video CSVs")
    args = ap.parse_args()

    root = Path("data") / CORPORA[args.corpus][0]
    seg = read_segments(root / "csv_segments_v2", args.videos)
    counts = json.loads((root / "derived/segment_frames.json").read_text())
    print(f"[{args.corpus}] {len(seg):,} segments, {len({v[0] for v in seg.values()}):,} videos, "
          f"frame index covers {len(counts):,}")

    # 1. gaps between consecutive segments of one track
    s = pd.DataFrame([(v[0], v[1], v[2], v[3]) for v in seg.values()],
                     columns=["vid", "track", "t0", "t1"]).sort_values(["vid", "track", "t0"])
    g = s.groupby(["vid", "track"])
    gap = (s["t0"] - s["t1"].shift(1))[g.cumcount() > 0]
    print(f"\n  {len(gap):,} consecutive same-track boundaries")
    print(f"    overlap (gap < -0.05s): {(gap < -0.05).mean():6.1%}   median gap {gap.median():+.2f}s")
    print(f"    abut     (|gap| < .05): {(gap.abs() < 0.05).mean():6.1%}")
    print(f"    real gap (> 0.5s)     : {(gap > 0.5).mean():6.1%}")
    ov = -gap[gap < -0.05]
    if len(ov):
        print(f"    overlap length: median {ov.median():.2f}s  p90 {ov.quantile(0.9):.2f}s  "
              f"max {ov.max():.2f}s")

    df = pd.read_csv(root / CORPORA[args.corpus][1])
    df = df[df.video_seg_id.isin(seg)].copy()
    df["n"] = df.video_seg_id.map(counts)
    total = len(df)
    df = df[df.n.notna()].copy()
    print(f"\n  {total:,} spottings in these videos, {len(df):,} with an indexed segment "
          f"({len(df)/max(total,1):.1%})")

    # 2. spottings against their segment's ends
    n = df.n.to_numpy()
    over = df.end_frame.to_numpy() > n
    flush_e = (df.end_frame.to_numpy() >= n - 1) & ~over
    flush_s = df.start_frame.to_numpy() <= 1
    print(f"    overrun the last frame : {over.sum():,} ({over.mean():.3%})")
    print(f"    flush against the end  : {flush_e.sum():,} ({flush_e.mean():.3%})")
    print(f"    flush at frame 0/1     : {flush_s.sum():,} ({flush_s.mean():.3%})")

    # 3. the same word annotated in two segments that share source time
    meta = df.video_seg_id.map(seg)
    t0 = np.array([m[2] for m in meta]); t1 = np.array([m[3] for m in meta])
    step = (t1 - t0) / n
    df["vid"] = [m[0] for m in meta]; df["track"] = [m[1] for m in meta]
    df["abs_s"] = t0 + df.start_frame.to_numpy() * step
    df["abs_e"] = t0 + df.end_frame.to_numpy() * step
    df["name"] = df.label.astype(str).map(gloss_name)

    cross, within, ious = 0, 0, []
    for _, grp in df.groupby(["vid", "track"], sort=False):
        if len(grp) < 2:
            continue
        o = grp.sort_values("abs_s")
        a, b = o.abs_s.to_numpy(), o.abs_e.to_numpy()
        nm, sg = o.name.to_numpy(), o.video_seg_id.to_numpy()
        for i in range(len(o)):
            for j in range(i + 1, len(o)):
                if a[j] >= b[i]:
                    break
                if nm[i] != nm[j]:
                    continue
                inter = min(b[i], b[j]) - max(a[i], a[j])
                union = (b[i] - a[i]) + (b[j] - a[j]) - inter
                if inter <= 0 or union <= 0:
                    continue
                if sg[i] == sg[j]:
                    within += 1
                else:
                    cross += 1
                    ious.append(inter / union)
    print(f"\n  same-name pairs overlapping in absolute source time")
    print(f"    within one segment : {within:,}")
    print(f"    across two segments: {cross:,}  ({cross/max(len(df),1):.3%} of spottings)")
    if ious:
        arr = np.array(ious)
        print(f"    cross IoU: median {np.median(arr):.3f}  >0.5 {(arr > 0.5).mean():.1%}  "
              f"max {arr.max():.3f}")


if __name__ == "__main__":
    main()
