#!/usr/bin/env python
"""The SignMatch drop list from the ``<clip>__signmatch.npz`` sidecars of a cutout cache.

Per spotting, cosine of each stored vector against the label's dictionary entry (``own``) and the best member of its
group (``grp``); a window is kept when every target spotting's ``ctx_cut_grp`` reaches ``--threshold``. Nothing is
renamed or deleted: the CSVs are the filter, and re-running with another group file or threshold re-makes them.

    python scripts/signmatch_flags.py --cutouts data/cutouts --dataset youtube_asl \\
        --dict data/YouTube-ASL/derived/signmatch/asldict --groups outputs/selections/asl1000_final_2026-10-24/groups.json \\
        --out outputs/signmatch_flags/asl1000.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from signfuse.preprocessing.cache import SIGNMATCH_SUFFIX  # noqa: E402
from signfuse.preprocessing.signmatch import FITS, load_sidecar  # noqa: E402
from signfuse.utils.paths import resolve_path  # noqa: E402

VECTORS = [f"{fit}_{side}" for fit in FITS for side in ("raw", "cut")]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cutouts", required=True, help="cutout cache root (the config's cutout.dir)")
    p.add_argument("--dataset", action="append", required=True, help="repeatable: dataset directories under the root")
    p.add_argument("--dict", required=True, help="directory with names.npy and embeddings.npy of the dictionary")
    p.add_argument("--groups", required=True, help="groups.json of the selection (members per group)")
    p.add_argument("--out", required=True, help="per-spotting CSV; the per-window CSV goes beside it as *_windows.csv")
    p.add_argument("--threshold", type=float, default=0.5, help="ctx_cut_grp below this drops the window")
    p.add_argument("--override", help="root whose <dataset>/<video>/<key>__signmatch.npz replace the cache's (signmatch_respan.py)")
    args = p.parse_args()

    d = resolve_path(args.dict)
    names = [str(x) for x in np.load(d / "names.npy")]
    emb = np.load(d / "embeddings.npy", mmap_mode="r")
    row_of = {m: k for k, m in enumerate(names)}
    groups = json.load(open(resolve_path(args.groups)))
    group_of = {m: g for g, v in groups.items() for m in v["members"]}
    rows_of = {g: np.array([row_of[m] for m in v["members"] if m in row_of], np.int64) for g, v in groups.items()}
    rows_cache: dict[str, np.ndarray] = {}

    def member_rows(label: str) -> tuple[np.ndarray, str]:
        g = group_of.get(label, "")
        if g not in rows_cache:
            rows_cache[g] = np.asarray(emb[rows_of[g]], np.float32) if g else np.zeros((0, emb.shape[1]), np.float32)
        return rows_cache[g], g

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    spot_cols = ["dataset", "video_id", "key", "label", "group", "target", "start", "end", "n25", "csv_score"] + \
        [f"{v}_{k}" for v in VECTORS for k in ("own", "grp")] + ["keep"]
    windows, n_spots = [], 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(spot_cols)
        for dataset in args.dataset:
            tree = resolve_path(args.cutouts) / dataset
            for side in sorted(tree.glob(f"*/*{SIGNMATCH_SUFFIX}")):
                key = side.name[: -len(SIGNMATCH_SUFFIX)]
                alt = Path(resolve_path(args.override)) / dataset / side.parent.name / side.name if args.override else None
                z = load_sidecar(alt if alt is not None and alt.exists() else side)
                scores, rows = [], []
                for i, label in enumerate(z["label"]):
                    label = str(label)
                    members, g = member_rows(label)
                    own_row = row_of.get(label)
                    rec = [dataset, side.parent.name, key, label, g, int(z["target"][i]), int(z["start"][i]), int(z["end"][i]),
                           int(z["n25"][i]), "" if np.isnan(z["csv_score"][i]) else round(float(z["csv_score"][i]), 4)]
                    for v in VECTORS:
                        q = z[v][i].astype(np.float32)
                        own = float(emb[own_row] @ q) if own_row is not None else float("nan")
                        grp = float((members @ q).max()) if len(members) else own
                        rec += [round(own, 4), round(grp, 4)]
                        if v == "ctx_cut" and z["target"][i]:
                            scores.append(grp)
                    rows.append(rec)
                worst = min(scores) if scores else float("nan")
                keep = int(not scores or worst >= args.threshold)   # no scorable target: nothing says it is wrong
                for rec in rows:
                    w.writerow(rec + [keep])
                windows.append([dataset, side.parent.name, key, len(rows), int(sum(z["target"])), round(worst, 4), keep])
                n_spots += len(rows)
    wout = out.with_name(out.stem + "_windows.csv")
    with open(wout, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "video_id", "key", "n_spots", "n_target", "min_target_ctx_cut_grp", "keep"])
        w.writerows(windows)
    kept = sum(r[-1] for r in windows)
    print(f"[signmatch_flags] {len(windows)} windows, {n_spots} spottings; keep {kept} ({kept / max(len(windows), 1):.1%}) "
          f"at ctx_cut_grp >= {args.threshold}; wrote {out} and {wout}")


if __name__ == "__main__":
    main()
