#!/usr/bin/env python
"""Lengthen the windows of a select_windows.py CSV forward, keeping every window's start.

Each row keeps its targets; its extras are recomputed over the whole longer window from the raw pool, deduped per
window (``window_select.window_extras``: same sign at >= 25% of the shorter span, edge-cut signs with >= 75%
inside). ``n_cuts`` is recomputed for the new end. The output CSV is cut from scratch like any other.

    python scripts/extend_windows.py --data-config configs/data/bsl1000_mix.yaml:bobsl \\
        --spottings-csv final_bobsl_spottings.csv --num-frames 161 \\
        --groups-json outputs/selections/bsl1000/groups.json \\
        --out outputs/selections/bsl1000_f161/windows_bobsl.csv [--limit 30000 --seed 0]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from omegaconf import OmegaConf  # noqa: E402
from select_windows import FIELDS, _rows_by_unit  # noqa: E402

from signfuse.data.datasets.common import slowmo_config  # noqa: E402
from signfuse.data.datasets.spottings import _load_durations, source_for  # noqa: E402
from signfuse.data.slowmo import source_frames_for  # noqa: E402
from signfuse.data.window_select import (  # noqa: E402
    MIN_INSIDE,
    SAME_SIGN_OVERLAP,
    Spot,
    _cut_counts,
    near_window,
    sign_name,
    window_extras,
)
from signfuse.utils.config import load_config  # noqa: E402
from signfuse.utils.paths import resolve_path  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("extend_windows")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-config", required=True, help="signfuse data YAML, or <mixture yaml>:<component>")
    p.add_argument("--csv", help="windows CSV to extend; default: the config's window.csv")
    p.add_argument("--spottings-csv", required=True,
                   help="spottings pool, relative to the config's root: the file select_groups.py read "
                        "(final_bobsl_spottings.csv), not the config's top200 default")
    p.add_argument("--num-frames", type=int, required=True, help="new output window length (8k+1)")
    p.add_argument("--out", required=True, help="extended windows CSV")
    p.add_argument("--groups-json", help="merged gloss_groups JSON; spottings of one group are one sign")
    p.add_argument("--extras", choices=["none", "vocab", "all"], default="vocab",
                   help="which pool spottings in the added stretch to caption: of the CSV's target groups, or any group")
    p.add_argument("--max-spots", type=int, default=None, help="cap spottings per window (extras trimmed by score)")
    p.add_argument("--min-inside", type=float, default=MIN_INSIDE,
                   help="caption an extra crossing the window edge when this share of its frames is inside")
    p.add_argument("--limit", type=int, default=None, help="extend a random subset of this many windows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--override", nargs="*", default=[], help="OmegaConf dotlist, full paths")
    args = p.parse_args()

    spec = args.data_config
    path, _, component = spec.rpartition(":") if ":" in spec else ("", "", spec)
    cfg = load_config(path or component)
    if path:
        cfg = cfg.components[component].dataset
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))
    cfg.spottings_csv = args.spottings_csv
    src = source_for(cfg)
    speed, _ = slowmo_config(cfg)
    speed = speed if speed >= 2 else 1
    win_new = source_frames_for(args.num_frames, speed) if speed >= 2 else args.num_frames
    csv_path = Path(args.csv) if args.csv else resolve_path(cfg.window.csv)

    group_of: dict[str, int] | None = None
    if args.groups_json:
        gj = json.loads(Path(args.groups_json).read_text())
        if "gloss_groups" in gj:  # the dictionary merge file, as select_windows.py reads it
            banned = set(gj.get("dataset_remove", [])) | set(gj.get("fingerspelling", []))
            group_of = {m: gi for gi, g in enumerate(gj["gloss_groups"]) for m in g if m not in banned}
        else:  # a selection's groups.json, keyed by the same group ids
            group_of = {m: int(gi) for gi, g in gj.items() for m in g["members"]}
    if args.extras != "none" and group_of is None:
        p.error("--extras needs --groups-json")

    rows = list(csv.DictReader(csv_path.open(newline="")))
    win_old = {int(r["win_frames"]) for r in rows}
    if len(win_old) != 1 or win_old.pop() >= win_new:
        raise SystemExit(f"{csv_path} windows are {sorted(win_old)} source frames; the new length is {win_new}")
    vocab = {s["group"] for r in rows for s in json.loads(r["spots"]) if s.get("target") and "group" in s}
    if args.limit is not None and args.limit < len(rows):
        rows = random.Random(args.seed).sample(rows, args.limit)
        rows.sort(key=lambda r: (r["unit"], int(r["win_start"])))
    units = {r["unit"] for r in rows}
    logger.info("%s: %d windows over %d units -> %d source frames (%d output at %dx)",
                src.name, len(rows), len(units), win_new, args.num_frames, speed)

    _, pool, _, raw_pool = _rows_by_unit(cfg, units, src, None, None, group_of, with_raw=True)
    raw_sorted = {u: sorted(s, key=lambda x: (x.start, x.end)) for u, s in raw_pool.items()}
    raw_starts = {u: [x.start for x in s] for u, s in raw_sorted.items()}
    durations = _load_durations(cfg)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_added = n_dropped = n_edge = n_cuts = n_clamped = 0
    per_window = Counter()
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            unit, w0 = row["unit"], int(row["win_start"])
            w1 = w0 + win_new - 1
            spots = json.loads(row["spots"])
            targets = [s for s in spots if s.get("target", True)]
            have = [Spot(int(s["start"]), int(s["end"]), s["label"], float(s["score"])) for s in targets]
            old_extras = {(s["label"], int(s["start"]), int(s["end"])) for s in spots if not s.get("target", True)}
            unit_pool = pool.get(unit, [])
            extras: list[Spot] = []
            if args.extras != "none":
                near = near_window(raw_sorted.get(unit, []), raw_starts.get(unit, []), w0, w1)
                cands = [s for s in near if s.label in group_of and (args.extras == "all" or group_of[s.label] in vocab)]
                extras = window_extras(cands, have, w0, w1, group_of, args.min_inside)
                if args.max_spots is not None and len(have) + len(extras) > args.max_spots:
                    extras = sorted(sorted(extras, key=lambda s: -s.score)[: max(0, args.max_spots - len(have))],
                                    key=lambda s: (s.start, s.end))
            new_keys = {(s.label, s.start, s.end) for s in extras}
            n_added += len(new_keys - old_extras)
            n_dropped += len(old_extras - new_keys)
            n_edge += sum(s.start < w0 or s.end > w1 for s in extras)
            spots = targets + [{"label": s.label, "start": s.start, "end": s.end, "score": round(s.score, 4),
                                "target": False, **({"group": group_of[s.label]} if s.label in group_of else {})}
                               for s in extras]
            spots.sort(key=lambda s: (s["start"], s["end"]))
            cuts = _cut_counts(w0, w0, unit_pool, win_new)[0]
            sec = durations.get(unit)
            clamped = bool(sec) and w1 >= round(sec * float(row["fps"]))
            n_cuts += cuts
            n_clamped += clamped
            per_window[len(spots)] += 1
            extra = json.loads(row.get("extra") or "{}")
            extra["extended_from"] = int(row["win_end"])
            writer.writerow({**row, "win_end": w1, "win_frames": win_new, "n_spots": len(spots),
                             "n_groups": len({sign_name(s["label"], group_of) for s in spots}),
                             "n_cuts": cuts, "spots": json.dumps(spots), "extra": json.dumps(extra)})

    stats = {"windows": len(rows), "num_frames": args.num_frames, "win_frames": win_new, "added_extras": n_added,
             "dropped_extras": n_dropped, "edge_cut_extras": n_edge, "min_inside": args.min_inside,
             "same_sign_overlap": SAME_SIGN_OVERLAP,
             "cuts": n_cuts, "eof_clamped": n_clamped, "spots_per_window": dict(sorted(per_window.items())),
             "extras_scope": args.extras, "max_spots": args.max_spots, "limit": args.limit, "seed": args.seed,
             "source_csv": str(csv_path)}
    out_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    logger.info("wrote %s: %d windows, extras vs the source CSV +%d / -%d (%d cross an edge), %d boundary cuts, "
                "%d clamped at EOF", out_path, len(rows), n_added, n_dropped, n_edge, n_cuts, n_clamped)
    logger.info("spottings per window: %s", dict(sorted(per_window.items())))


if __name__ == "__main__":
    main()
