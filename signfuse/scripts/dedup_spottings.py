"""Collapse repeated spottings of one sign: overlapping rows of the same gloss name become one.

NMS upstream only removed pairs at IoU >= 0.5, so the same production still appears several times
under variant ids (``l_003_023_000_large`` / ``..._001_large``). Rows that overlap at all and carry
the same name are one event; the highest-scoring row survives.

    python scripts/dedup_spottings.py --csv <spottings.csv> --out <deduped.csv>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

CODED = re.compile(r"^[a-z]_\d{3}_\d{3}_\d{3}_(.+)$")


def gloss_name(label: str) -> str:
    """The word a coded id ends with; uncoded ids (most of YouTube-BSL) are already names."""
    m = CODED.match(label)
    return m.group(1) if m else label


def keep_mask(df: pd.DataFrame, min_iou: float) -> np.ndarray:
    """True for the row to keep in each group of overlapping same-name spottings."""
    seg = pd.factorize(df["video_seg_id"])[0]
    name = pd.factorize(df["name"])[0]
    order = np.lexsort((df["end_frame"].to_numpy(), df["start_frame"].to_numpy(), name, seg))
    s = df["start_frame"].to_numpy(np.int64)[order]
    e = df["end_frame"].to_numpy(np.int64)[order]
    sc = df["score"].to_numpy(np.float64)[order]
    key = seg[order].astype(np.int64) * (name.max() + 1) + name[order]

    parent = np.arange(len(order))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]
    for a, b in zip(starts, ends):
        for i in range(a, b):
            for j in range(i + 1, b):
                if s[j] >= e[i]:
                    break
                inter = min(e[i], e[j]) - max(s[i], s[j])
                union = (e[i] - s[i]) + (e[j] - s[j]) - inter
                if inter > 0 and union > 0 and inter / union > min_iou:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj

    best: dict[int, int] = {}
    for i in range(len(order)):
        r = find(i)
        if r not in best or sc[i] > sc[best[r]]:
            best[r] = i
    mask = np.zeros(len(order), bool)
    mask[list(best.values())] = True
    out = np.zeros(len(order), bool)
    out[order] = mask
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-iou", type=float, default=0.0,
                    help="overlap above this merges; 0 means any overlap at all")
    args = ap.parse_args()

    df = pd.read_csv(Path(args.csv).expanduser())
    df["name"] = df["label"].astype(str).map(gloss_name)
    print(f"{len(df):,} spottings, {df['label'].nunique():,} ids, {df['name'].nunique():,} names")

    mask = keep_mask(df, args.min_iou)
    kept = df[mask].drop(columns=["name"])
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    kept.to_csv(out, index=False)

    print(f"kept {len(kept):,} ({len(kept)/len(df):.1%}), dropped {(~mask).sum():,}")
    print(f"  ids {kept['label'].nunique():,}  names {df.loc[mask, 'name'].nunique():,}  "
          f"segments {kept['video_seg_id'].nunique():,}")
    print(f"  score of kept rows: median {kept['score'].median():.4f} "
          f"(was {df['score'].median():.4f})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
