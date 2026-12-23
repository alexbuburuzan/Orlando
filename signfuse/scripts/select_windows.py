#!/usr/bin/env python
"""Pick the fewest fixed-length windows covering a gloss whitelist, and write them as a CSV.

The dataloader's own windowing emits one window per spotting, so nearby signs become near-identical
clips. This selects a minimum cover instead; point `window.source: csv` at the output.

    python scripts/select_windows.py --data-config configs/data/bobsl.yaml \
        --whitelist-file glosses_1000.txt --out data/windows/bobsl_1000_f41.csv

Windows are in SOURCE frames: 81 output frames at slowmo 2x is a 41-frame source window.

With ``source_fps`` in the data config (``scripts/index_source_fps.py``), each video is read from the rendition the
index names, and every unit is renumbered in that video's own frames (spot spans, window bounds, ``seg_step = 1/fps``):
a window is consecutive real frames, never the spotter's ~26 fps grid, which skips frames of a 30 fps video and
repeats frames of a 24 fps one. A video at ``slowmo.native_fps_min`` or above is not slowed (``slowmo_speed: 1``):
161 of its own frames fill a 161-frame window. Below it, 81 frames go through BiT at 2x.

With ``content_fps`` too (``scripts/measure_content_fps.py``), a video is windowed at the rate of its distinct
frames, not its container's: a 60 fps file of doubled frames is a 30 fps video (81 frames, every 2nd file frame,
BiT). Videos under ``slowmo.min_content_fps``, with an uneven cadence (24 fps film in a 2:3 pattern) or still,
are dropped; the counts are logged and written to the stats file.

With ``slowmo.skip_repeats`` too, a video whose copies come at no fixed step (24 fps film in a 30 fps file)
is kept at its content rate and flagged ``skip_repeats``: the reader drops the copies as it decodes.

With ``renditions`` in the data config (e.g. ``[youtube-sl-720p]``), units of videos the index reads from any
other rendition are dropped (``rendition`` in the drop counts).

With ``--groups-json`` and ``--extras`` each window is also placed to contain the most distinct sign
groups, and the non-target spottings it holds are written with ``"target": false``.

With ``--fixed-windows`` (``unit,win_start,win_end``, e.g. the windows of a cutout cache to reuse) those windows
take the targets they hold first and keep their frames; only the targets none of them holds get new windows.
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

from omegaconf import DictConfig, OmegaConf

from signfuse.data.datasets.common import read_label_set, slowmo_config
from signfuse.data.datasets.spottings import (
    _csv_units,
    video_dir_for,
    _filtered_rows,
    _load_durations,
    _load_split_ids,
    eligible_units,
    source_for,
)
from signfuse.data.slowmo import source_frames_for
from signfuse.data.source_index import content_rate, load_source_index
from signfuse.data.window_select import (
    MIN_INSIDE,
    SAME_SIGN_OVERLAP,
    Spot,
    dedup_spots,
    select_windows,
    sign_name,
)
from signfuse.utils.config import load_config
from signfuse.utils.paths import resolve_path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("select_windows")

FIELDS = ["dataset", "unit", "video_path", "track_id", "fps", "win_start", "win_end",
          "win_frames", "n_spots", "n_targets", "n_groups", "n_cuts", "oversize", "spots", "extra"]


def _rows_by_unit(cfg: DictConfig, units: set[str], src, whitelist: set[str] | None,
                  targets_csv: Path | None, group_of: dict[str, int] | None = None, with_raw: bool = False):
    """Per unit: (targets, pool, representative CSV row), plus the pool before its per-unit dedup with ``with_raw``."""
    csv_path = resolve_path(cfg.root) / cfg.spottings_csv
    pool_filter = OmegaConf.merge(cfg.filter, OmegaConf.create({"label_whitelist": None}))

    pool: dict[str, list[Spot]] = {}
    rows: dict[str, dict] = {}
    for unit, spot, row in _filtered_rows(csv_path, pool_filter, units, src):
        pool.setdefault(unit, []).append(Spot(spot.start, spot.end, spot.label, spot.score))
        rows.setdefault(unit, dict(row))

    targets: dict[str, list[Spot]] = {}
    if targets_csv is not None:
        # scripts/select_glosses.py already deduped and capped these; the file is authoritative.
        for row in csv.DictReader(targets_csv.open(newline="")):
            if row["dataset"] != src.name or row["unit"] not in units:
                continue
            targets.setdefault(row["unit"], []).append(
                Spot(int(row["start_frame"]), int(row["end_frame"]), row["label"], float(row["score"])))
    else:
        for unit, spot, _ in _filtered_rows(csv_path, cfg.filter, units, src):
            if whitelist is not None and spot.label not in whitelist:
                continue
            targets.setdefault(unit, []).append(Spot(spot.start, spot.end, spot.label, spot.score))
    # One production is often spotted twice under synonymous ids; captioning both would place two
    # different signs on the same frames, and it would inflate the window count. Idempotent on a
    # targets CSV, which is already clean.
    targets = {u: dedup_spots(s, group_of=group_of) for u, s in targets.items()}
    raw = pool
    pool = {u: dedup_spots(s, group_of=group_of) for u, s in pool.items()}
    return (targets, pool, rows, raw) if with_raw else (targets, pool, rows)


def _load_source_fps(cfg: DictConfig) -> tuple[dict[str, list] | None, set[str]]:
    """``(video_id -> [path relative to raw_video_dir, fps], banned ids)``, or ``(None, set())`` when the config
    names no index. Videos indexed at a rendition outside ``renditions`` are banned, not read."""
    name = cfg.get("source_fps")
    if not name:
        return None, set()
    index, banned = load_source_index(resolve_path(cfg.root) / name, cfg.get("renditions"))
    rel, _ = next(iter(index.values()))
    if not (video_dir_for(cfg) / rel).exists():
        raise FileNotFoundError(f"{name} paths are relative to the tree it was built over, but "
                                f"{video_dir_for(cfg) / rel} does not exist: point raw_video_dir there")
    return index, banned


def _load_content_fps(cfg: DictConfig) -> dict[str, dict] | None:
    """``video_id -> {content_fps, kind, ...}`` from ``scripts/measure_content_fps.py``, or None."""
    name = cfg.get("content_fps")
    return json.loads((resolve_path(cfg.root) / name).read_text()) if name else None


def _to_native(spots: list[Spot], k: float) -> list[Spot]:
    """Segment-frame spans as the video's own frames, ``k`` of them per segment frame; inclusive ends."""
    out = []
    for s in spots:
        a = round(s.start * k)
        out.append(Spot(a, max(a, round((s.end + 1) * k) - 1), s.label, s.score))
    return out


def _all_units(cfg: DictConfig, split: str, src) -> set[str]:
    """CSV units of ``split`` regardless of which videos this machine has."""
    root = resolve_path(cfg.root)
    units = _csv_units(root / cfg.spottings_csv, src)
    if src.known_units is not None:
        units &= src.known_units()
    splits_json = cfg.get("splits_json")
    return units & _load_split_ids(root / splits_json, split) if splits_json else units


def _extras_for(pool: list[Spot], targets: list[Spot], group_of: dict[str, int], scope: str,
                vocab: set[int]) -> list[Spot]:
    """Pool spottings that may ride along in a window: grouped, in scope, and not a target."""
    target_set = set(targets)
    return [s for s in pool if s not in target_set and s.label in group_of
            and (scope == "all" or group_of[s.label] in vocab)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-config", required=True,
                   help="signfuse data YAML, or <mixture yaml>:<component> to window with exactly "
                        "the settings the encode will use")
    p.add_argument("--split", default="train")
    p.add_argument("--out", required=True, help="output windows CSV")
    p.add_argument("--whitelist", help="comma-separated gloss labels")
    p.add_argument("--whitelist-file", help="newline-delimited gloss labels")
    p.add_argument("--targets-csv", help="scripts/select_glosses.py output; replaces the whitelist "
                   "as the target definition (rows for other datasets are ignored)")
    p.add_argument("--groups-json", help="merged gloss_groups JSON; spottings of one group are one sign")
    p.add_argument("--extras", choices=["none", "vocab", "all"], default=None,
                   help="place windows to also contain other spottings: of the target groups, or of any group "
                        "(default: all with --groups-json, else none)")
    p.add_argument("--max-spots", type=int, default=None, help="cap spottings per window (extras trimmed by score)")
    p.add_argument("--min-inside", type=float, default=MIN_INSIDE,
                   help="caption an extra crossing the window edge when this share of its frames is inside")
    p.add_argument("--all-units", action="store_true", help="every CSV unit of the split, videos present or not")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-units", type=int, default=None, help="cap units, for a smoke run")
    p.add_argument("--fixed-windows", help="CSV unit,win_start,win_end of windows already cut, used first")
    p.add_argument("--override", nargs="*", default=[], help="OmegaConf dotlist, full paths")
    args = p.parse_args()

    spec = args.data_config
    path, _, component = spec.rpartition(":") if ":" in spec else ("", "", spec)
    cfg = load_config(path or component)
    if path:
        cfg = cfg.components[component].dataset
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))
    if args.whitelist_file:
        cfg.filter.label_whitelist = args.whitelist_file
    elif args.whitelist:
        cfg.filter.label_whitelist = [g.strip() for g in args.whitelist.split(",") if g.strip()]
    targets_csv = Path(args.targets_csv) if args.targets_csv else None
    whitelist = read_label_set(cfg.filter.get("label_whitelist"))
    if whitelist is None and targets_csv is None:
        logger.warning("no whitelist and no targets CSV: every spotting is a target")

    src = source_for(cfg)
    speed, _ = slowmo_config(cfg)
    num_frames = int(cfg.clip.num_frames)
    win_frames = source_frames_for(num_frames, speed) if speed >= 2 else num_frames
    logger.info("%s: %d output frames at %dx -> %d source frames per window", src.name, num_frames, speed, win_frames)
    fps_index, banned_vids = _load_source_fps(cfg)
    if banned_vids:
        logger.info("%s: %d videos indexed only at a rendition outside %s are not read",
                    src.name, len(banned_vids), list(cfg.renditions))
    native_min = float((cfg.get("slowmo") or {}).get("native_fps_min") or 0)
    min_fps = float((cfg.get("slowmo") or {}).get("min_content_fps") or 0)
    skip = bool((cfg.get("slowmo") or {}).get("skip_repeats", False))
    content_index = _load_content_fps(cfg)
    if content_index is not None and fps_index is None:
        raise ValueError("content_fps windows videos in their own frames: it needs source_fps too")
    if fps_index is not None and native_min and speed >= 2:
        logger.info("%s: videos at >= %g fps fill the window with their own %d frames, no slow motion",
                    src.name, native_min, num_frames)

    group_of: dict[str, int] | None = None
    if args.groups_json:
        gj = json.loads(Path(args.groups_json).read_text())
        banned = set(gj.get("dataset_remove", [])) | set(gj.get("fingerspelling", []))
        group_of = {m: gi for gi, g in enumerate(gj["gloss_groups"]) for m in g if m not in banned}
    args.extras = args.extras or ("all" if group_of else "none")
    if args.extras != "none" and group_of is None:
        p.error("--extras needs --groups-json")

    dropped: Counter = Counter()      # units dropped by frame rate or rendition, by reason
    dropped_videos: dict[str, set] = {}
    n_banned_targets = 0
    units = _all_units(cfg, args.split, src) if args.all_units else eligible_units(cfg, args.split, src)
    if args.max_units:
        units = set(sorted(units)[: args.max_units])
    logger.info("%s: %d eligible units", src.name, len(units))
    if banned_vids and targets_csv is not None and not args.all_units:
        # eligible_units already left these out (with --all-units the loop below counts them)
        banned_units = src.units_of(banned_vids)
        with targets_csv.open(newline="") as fh:
            lost = Counter(r["unit"] for r in csv.DictReader(fh) if r["unit"] in banned_units)
        dropped["rendition"] += len(lost)
        n_banned_targets = sum(lost.values())
        logger.info("%s: %d targets in %d units sit in banned-rendition videos", src.name, sum(lost.values()), len(lost))

    targets, pool, rows, raw_pool = _rows_by_unit(cfg, units, src, whitelist, targets_csv, group_of, with_raw=True)
    durations = _load_durations(cfg)
    vocab = {group_of[s.label] for ts in targets.values() for s in ts if s.label in group_of} if group_of else set()

    fixed: dict[str, list[int]] = {}
    if args.fixed_windows:
        if fps_index is not None:
            raise ValueError("--fixed-windows is in segment frames; this config renumbers units in their own frames")
        for r in csv.DictReader(open(args.fixed_windows, newline="")):
            if int(r["win_end"]) - int(r["win_start"]) + 1 != win_frames:
                raise ValueError(f"fixed window {r['unit']} {r['win_start']}-{r['win_end']} is not {win_frames} frames")
            fixed.setdefault(r["unit"], []).append(int(r["win_start"]))
        logger.info("fixed windows: %d over %d units", sum(map(len, fixed.values())), len(fixed))
    n_fixed = 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_targets = n_windows = n_cuts = n_oversize = n_extras = n_with_extras = 0
    n_native = n_unread = 0
    n_strided = 0
    n_skip = 0  # windows of videos read with their copied frames skipped
    per_window = Counter()
    per_window_groups = Counter()
    glosses = Counter()
    extra_groups = Counter()
    target_groups = Counter()

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for unit in sorted(targets):
            row = rows.get(unit)
            if row is None:  # a targets CSV built under laxer filters than this config's
                logger.warning("unit %s has targets but no rows passing cfg.filter; skipped", unit)
                continue
            fps = float(row["fps"])
            sec = durations.get(unit)
            length = round(sec * fps) if sec else None
            unit_targets, unit_pool, unit_raw, unit_win = targets[unit], pool.get(unit, []), raw_pool.get(unit, []), win_frames
            video_path = src.video_path(row)
            extra = src.extra_fields(row) if src.extra_fields else {}
            if fps_index is not None:
                entry = fps_index.get(Path(video_path).stem)
                if entry is None:
                    if Path(video_path).stem in banned_vids:
                        dropped["rendition"] += 1
                        dropped_videos.setdefault("rendition", set()).add(Path(video_path).stem)
                    else:
                        n_unread += 1
                    continue
                video_path, file_fps = entry
                stem = Path(video_path).stem
                if content_index is not None:
                    c = content_index.get(stem)
                    video_fps, why = content_rate(c, min_fps, skip) if c is not None else (None, "unmeasured")
                else:
                    video_fps, why = (file_fps, "") if file_fps >= min_fps else (None, "slow")
                if video_fps is None:
                    dropped[why] += 1
                    dropped_videos.setdefault(why, set()).add(stem)
                    continue
                if "seg_step" not in extra:
                    raise ValueError(f"{unit}: own-frame windows need a segment time map (seg_step)")
                k = extra["seg_step"] * video_fps
                unit_targets, unit_pool, unit_raw = (_to_native(s, k) for s in (unit_targets, unit_pool, unit_raw))
                length = round(length * k) if length is not None else None  # rounded like the spans
                native = bool(native_min) and speed >= 2 and video_fps >= native_min
                unit_win = num_frames if native else win_frames
                # Frames are numbered at the content rate; the reader maps time -> nearest file frame,
                # so a doubled 60 fps file is read every 2nd frame. ``file_fps`` keeps the container rate.
                extra = {**extra, "seg_step": 1.0 / video_fps, "video_fps": video_fps,
                         "slowmo_speed": 1 if native else speed,
                         **({"file_fps": file_fps} if video_fps != file_fps else {}),
                         **({"skip_repeats": True} if why == "skip_repeats" else {})}
            extras = raw_extras = None
            if args.extras != "none":
                extras = _extras_for(unit_pool, unit_targets, group_of, args.extras, vocab)
                raw_extras = _extras_for(unit_raw, unit_targets, group_of, args.extras, vocab)
            wins = select_windows(unit_targets, unit_pool, unit_win, length,
                                  # crc32, not hash(): str hashing is salted per process, so
                                  # hash() would move the windows on every run.
                                  seed=args.seed ^ zlib.crc32(unit.encode()),
                                  extras=extras, group_of=group_of, max_spots=args.max_spots,
                                  raw_extras=raw_extras, min_inside=args.min_inside, fixed=fixed.get(unit, ()))
            n_fixed += sum(w.start in set(fixed.get(unit, ())) for w in wins)
            n_targets += len(unit_targets)
            n_windows += len(wins)
            n_native += len(wins) if extra.get("slowmo_speed") == 1 and speed >= 2 else 0
            n_strided += len(wins) if "file_fps" in extra and "skip_repeats" not in extra else 0
            n_skip += len(wins) if "skip_repeats" in extra else 0
            for w in wins:
                n_cuts += w.cuts
                n_oversize += w.oversize
                n_extras += len(w.extras)
                n_with_extras += bool(w.extras)
                per_window[len(w.covered) + len(w.extras)] += 1
                glosses.update(s.label for s in w.covered)
                groups = {sign_name(s.label, group_of) for s in (*w.covered, *w.extras)}
                per_window_groups[len(groups)] += 1
                target_groups.update({sign_name(s.label, group_of) for s in w.covered})
                extra_groups.update({sign_name(s.label, group_of) for s in w.extras})
                all_spots = sorted(((s, True) for s in w.covered), key=lambda x: (x[0].start, x[0].end))
                all_spots += [(s, False) for s in w.extras]
                all_spots.sort(key=lambda x: (x[0].start, x[0].end))
                writer.writerow({
                    "dataset": src.name,
                    "unit": unit,
                    "video_path": video_path,
                    "track_id": row.get("track_id", ""),
                    "fps": fps,
                    "win_start": w.start,
                    "win_end": w.start + unit_win - 1,
                    "win_frames": unit_win,
                    "n_spots": len(all_spots),
                    "n_targets": len(w.covered),
                    "n_groups": len(groups),
                    "n_cuts": w.cuts,
                    "oversize": int(w.oversize),
                    "spots": json.dumps([{"label": s.label, "start": s.start, "end": s.end,
                                          "score": round(s.score, 4), "target": is_target,
                                          **({"group": group_of[s.label]} if group_of and s.label in group_of else {})}
                                         for s, is_target in all_spots]),
                    "extra": json.dumps(extra),
                })

    ratio = n_targets / n_windows if n_windows else 0.0
    logger.info("windows: %d covering %d spottings (%.2f spottings/window, %.1f%% fewer clips)",
                n_windows, n_targets, ratio, 100 * (1 - n_windows / n_targets) if n_targets else 0)
    logger.info("spottings per window: %s", dict(sorted(per_window.items())))
    logger.info("boundary cuts: %d sliced signs over %d windows (%.2f per window); oversize targets: %d",
                n_cuts, n_windows, n_cuts / n_windows if n_windows else 0, n_oversize)
    logger.info("distinct glosses covered: %d", len(glosses))
    if fixed:
        logger.info("fixed windows used: %d of %d; new windows: %d", n_fixed, sum(map(len, fixed.values())),
                    n_windows - n_fixed)
    if fps_index is not None:
        logger.info("native-rate windows (no slow motion): %d; units skipped with no readable video: %d",
                    n_native, n_unread)
        logger.info("windows read at a content rate below the file rate (repeated frames skipped): %d", n_strided)
        logger.info("windows read with copies skipped as decoded (no fixed stride): %d", n_skip)
        logger.info("units dropped by frame rate (min %g fps) or rendition: %s over videos %s", min_fps, dict(dropped),
                    {k: len(v) for k, v in dropped_videos.items()})
    if args.extras != "none":
        logger.info("extras: %d spottings over %d windows (%.2f per window), %d groups; windows by distinct "
                    "groups: %s", n_extras, n_with_extras,
                    n_extras / n_windows if n_windows else 0, len(extra_groups),
                    dict(sorted(per_window_groups.items())))
        logger.info("groups with extras but no target here: %d; groups in vocab: %d",
                    len(set(extra_groups) - set(target_groups)), len(vocab))
    stats = {
        "windows": n_windows, "targets": n_targets, "extras": n_extras, "windows_with_extras": n_with_extras,
        "cuts": n_cuts, "oversize": n_oversize,
        "spots_per_window": dict(sorted(per_window.items())),
        "groups_per_window": dict(sorted(per_window_groups.items())),
        "distinct_labels": len(glosses), "extra_groups": len(extra_groups), "target_groups": len(target_groups),
        "extras_scope": args.extras, "max_spots": args.max_spots, "seed": args.seed, "min_inside": args.min_inside,
        "same_sign_overlap": SAME_SIGN_OVERLAP,
        "native_windows": n_native, "units_without_video": n_unread, "strided_windows": n_strided,
        "skip_repeats_windows": n_skip,
        "units_dropped": dict(dropped), "videos_dropped": {k: len(v) for k, v in dropped_videos.items()},
        "targets_in_banned_renditions": n_banned_targets,
        **({"fixed_windows": args.fixed_windows, "fixed_used": n_fixed} if fixed else {}),
    }
    out_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1))
    logger.info("wrote %s", out_path)


if __name__ == "__main__":
    main()
