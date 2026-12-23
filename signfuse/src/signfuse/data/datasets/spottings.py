"""Corpora annotated by a spottings CSV: one window per spotting, placed around the sign.

A corpus is a :class:`SpottingSource`. With ``window.pack.max_spots > 1`` a window is placed where
it also covers neighbouring whitelisted spottings, and captions all of them; the glosses are
written only by :func:`common.spot_fields`.
"""

from __future__ import annotations

import bisect
import csv
import json
import logging
import random
import zlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from omegaconf import DictConfig

from ...utils.paths import resolve_path
from .. import clip_store
from ..mouthing import MouthingIndex, WindowMouthings, mouthing_index
from ..prompts import (
    DEFAULT_VERSION,
    build_gloss_ids,
    strip_variant,
)
from ..schema import SignClip
from ..source_index import load_source_index
from .clip_dataset import ClipDataset
from .common import (
    CaptionOptions,
    build_clip_dataset,
    caption_map_config,
    caption_options_config,
    clip_store_dir,
    language_config,
    make_spot,
    prompt_version_config,
    read_label_set,
    slowmo_config,
    spot_fields,
)

_LOG = logging.getLogger(__name__)

_SPLIT_ALIASES = {"test": "public_test"}
_LABEL_PATH_STRIP = str.maketrans("", "", ":^'")
# Two spottings overlapping this much are one production annotated twice, not two signs — the
# threshold the corpora's own NMS used.
DUP_IOU = 0.5

Row = Mapping[str, str]


@dataclass(frozen=True)
class SpottingSource:
    """What differs between two spottings corpora; everything else in this module is shared.

    ``unit`` is the mp4 a row's frames are numbered in — also the eligibility key and the shard id.
    """

    name: str
    language: str
    unit: Callable[[Row], str]
    video_path: Callable[[Row], str]
    # Units framed by these source video ids (BOBSL: the unit is the video; YouTube: its track segments).
    units_of: Callable[[set[str]], set[str]]
    # Per-row framing that only some corpora have: crop box, segment -> source-video time map.
    extra_fields: Callable[[Row], dict] | None = None
    # Units the corpus can frame at all, videos present or not; None means every CSV unit.
    known_units: Callable[[], set[str]] | None = None


def video_dir_for(cfg: DictConfig) -> Path:
    """The tree ``video_path`` is relative to; ``raw_video_dir`` when the videos sit outside ``root``."""
    raw = cfg.get("raw_video_dir")
    return resolve_path(raw) if raw else resolve_path(cfg.root) / cfg.video_dir


def source_for(cfg: DictConfig) -> SpottingSource:
    """The corpus descriptor for a spottings-based config, by ``cfg.name``."""
    name = str(cfg.name)
    if name == "bobsl":
        from .bobsl import BOBSL

        return BOBSL
    if name in ("youtube_asl", "youtube_bsl"):
        from .youtube import source_for as youtube_source

        return youtube_source(cfg)
    raise KeyError(f"{name!r} is not a spottings corpus (expected bobsl / youtube_asl / youtube_bsl)")


def _videos_on_disk(cfg: DictConfig) -> set[str]:
    """Source video ids present under ``video_dir_for``.

    With ``source_fps`` the videos sit in rendition subtrees (``youtube-sl-720p/<id>.mp4``, ...) and
    the index says which copy each video is read from, so presence is checked on that copy. Videos
    indexed at a rendition outside ``renditions`` are not on disk as far as the dataset is concerned.
    """
    video_dir = video_dir_for(cfg)
    rel = cfg.get("source_fps")
    if not rel:
        _check_renditions(cfg, video_dir)
        return {p.stem for p in video_dir.glob("*.mp4")}
    index, _ = load_source_index(resolve_path(cfg.root) / str(rel), cfg.get("renditions"))
    return {vid for vid, (path, _) in index.items() if (video_dir / path).exists()}


def _check_renditions(cfg: DictConfig, video_dir: Path) -> None:
    """Without an index the whole tree is one rendition: refuse it when ``renditions`` bans it."""
    allowed = list(cfg.get("renditions") or [])
    if allowed and video_dir.name not in allowed:
        raise ValueError(f"{cfg.get('name')}: raw_video_dir {video_dir} is not an allowed rendition "
                         f"({allowed}); set source_fps (scripts/index_source_fps.py) to pick copies per video")


def banned_videos(cfg: DictConfig) -> set[str]:
    """Video ids indexed only at a rendition ``renditions`` excludes."""
    rel = cfg.get("source_fps")
    if not rel or not cfg.get("renditions"):
        return set()
    return load_source_index(resolve_path(cfg.root) / str(rel), cfg.get("renditions"))[1]


def eligible_units(cfg: DictConfig, split: str, src: SpottingSource) -> set[str]:
    """Units available for ``split``: (videos ∪ clip store ∪ cutout cache) ∩ CSV, narrowed by ``splits_json``."""
    from ...preprocessing.cache import cached_video_ids

    root = resolve_path(cfg.root)
    avail = src.units_of(_videos_on_disk(cfg))
    store = clip_store_dir(cfg)
    if store:  # a machine without the source videos still serves the store's units
        avail |= clip_store.units(store)
    cutout_root = (cfg.get("cutout") or {}).get("dir")
    if cutout_root:  # and one with neither serves the units whose cutouts are cached (partial ones included)
        avail |= src.units_of(cached_video_ids(cutout_root, src.name))
    units = avail & _csv_units(root / cfg.spottings_csv, src)
    units -= src.units_of(banned_videos(cfg))  # cached clips of a banned copy stay out too
    splits_json = cfg.get("splits_json")
    if splits_json:
        return units & _load_split_ids(root / splits_json, split)
    if split != "train":
        raise RuntimeError(
            f"{src.name} has no {split!r} split: there is no splits_json, so every clip is in "
            "train. No eval clip source exists for it yet."
        )
    return units


def build(cfg: DictConfig, split: str, src: SpottingSource) -> ClipDataset:
    root = resolve_path(cfg.root)
    video_dir = video_dir_for(cfg)
    windowed = bool((cfg.get("window") or {}).get("enabled", True))

    eligible = eligible_units(cfg, split, src)
    # Optional cap on the number of units; handy for quick viewers and smoke tests.
    max_units = cfg.get("max_episodes")
    if max_units:
        eligible = set(sorted(eligible)[: int(max_units)])
    if not eligible:
        raise RuntimeError(
            f"{src.name} split={split!r} has no eligible videos (on-disk ∩ CSV ∩ split is empty). "
            f"The spottings CSV may cover only a subset of the videos on disk — try `--split train`."
        )

    if windowed:
        clips = window_clips(cfg, eligible, src)
    else:
        clips = list(_iter_clips(root / cfg.spottings_csv, cfg.filter, eligible, src))
    return build_clip_dataset(cfg, clips, video_dir)


def window_clips(cfg: DictConfig, units: set[str], src: SpottingSource) -> list[SignClip]:
    """Enumerate windowed clips for ``units``, a subset of :func:`eligible_units`.

    Public so callers can enumerate one unit at a time. Conditioning-frame selection is deferred
    to sample load; enumeration only stashes the per-clip seed and gloss bounds.
    """
    slowmo_speed, _ = slowmo_config(cfg)
    wcfg = cfg.get("window") or {}
    if cfg.get("source_fps") and str(wcfg.get("source", "spottings")) != "csv":
        raise ValueError("source_fps picks renditions and frame rates in scripts/select_windows.py; "
                         "it needs window.source=csv")
    if str(wcfg.get("source", "spottings")) == "csv":
        if not wcfg.get("csv"):
            raise ValueError("window.source=csv needs window.csv — run scripts/select_windows.py first")
        return list(
            _iter_csv_windows(
                resolve_path(str(wcfg.csv)),
                set(units),
                int(cfg.clip.num_frames),
                src,
                slowmo_speed=slowmo_speed,
                prompt_version=prompt_version_config(cfg),
                language=language_config(cfg, src.language),
                gloss_ids=gloss_ids_config(cfg),
                caption_map=caption_map_config(cfg),
                captions=caption_options_config(cfg),
                mouthing=mouthing_index(cfg),
            )
        )
    return list(
        _iter_windows(
            resolve_path(cfg.root) / cfg.spottings_csv,
            cfg.filter,
            set(units),
            int(cfg.clip.num_frames),
            _load_durations(cfg),
            src,
            slowmo_speed=slowmo_speed,
            prompt_version=prompt_version_config(cfg),
            language=language_config(cfg, src.language),
            gloss_ids=gloss_ids_config(cfg),
            max_spots=pack_config(cfg),
            caption_map=caption_map_config(cfg),
            captions=caption_options_config(cfg),
            mouthing=mouthing_index(cfg),
        )
    )


def gloss_ids_config(cfg: DictConfig) -> dict[str, str]:
    """Coded label -> caption gloss id (``s_007_013_000_shark`` -> ``shark02``), numbered against
    every plain gloss in the CSV and in ``gloss_ids.reserve_dirs`` (the dictionaries share the
    namespace).

    Built from the unfiltered CSV, so the ids do not move when the whitelist does.
    """
    gi = cfg.get("gloss_ids") or {}
    if not bool(gi.get("enabled", True)):
        return {}
    root = resolve_path(cfg.root)
    return _gloss_id_map(
        root / cfg.spottings_csv,
        tuple(sorted(root / str(d) for d in (gi.get("reserve_dirs") or []))),
    )


class _Spot(NamedTuple):
    start: int  # inclusive, in the unit's own frame numbering
    end: int    # inclusive
    label: str
    score: float


def pack_config(cfg: DictConfig) -> int:
    """``window.pack.max_spots`` — how many whitelisted signs one window may caption; 1 packs none."""
    pack = (cfg.get("window") or {}).get("pack") or {}
    return max(1, int(pack.get("max_spots", 1)))


def _feasible(spot: _Spot, num_frames: int, length: int | None) -> tuple[int, int]:
    """Inclusive range of window starts that fully cover ``spot``, clamped to the unit."""
    lo = max(0, spot.end - num_frames + 1)
    hi = spot.start
    if length is not None:
        hi = min(hi, max(0, length - num_frames))
    return min(lo, hi), hi


def _best_starts(lo: int, hi: int, intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sub-ranges of ``[lo, hi]`` where the most intervals overlap — a sweep over their endpoints."""
    if not intervals:
        return [(lo, hi)]
    delta: dict[int, int] = {}
    for a, b in intervals:
        delta[a] = delta.get(a, 0) + 1
        delta[b + 1] = delta.get(b + 1, 0) - 1
    points = sorted({lo, hi + 1} | set(delta))
    best, segs, count = -1, [], 0
    for x, nxt in zip(points, points[1:]):
        count += delta.get(x, 0)
        a, b = max(x, lo), min(nxt - 1, hi)
        if a > b:
            continue
        if count > best:
            best, segs = count, [(a, b)]
        elif count == best:
            segs.append((a, b))
    return segs


def _pick_start(segs: list[tuple[int, int]], seed: int) -> int:
    """A window start drawn uniformly over the optimal ranges, so equally good placements vary."""
    total = sum(b - a + 1 for a, b in segs)
    pick = random.Random(seed).randrange(total)
    for a, b in segs:
        if pick <= b - a:
            return a + pick
        pick -= b - a + 1
    return segs[-1][1]


def _pack_window(target: _Spot, neighbours: list[_Spot], num_frames: int, length: int | None,
                 seed: int, max_spots: int) -> tuple[int, list[_Spot]]:
    """Place the window over ``target`` where it also covers the most other whitelisted signs.

    A window starting at ``w0`` covers ``[s, e]`` iff ``w0 ∈ [e - num_frames + 1, s]``, so the best
    placement is the point stabbing the most such intervals — exact, not greedy.
    """
    lo, hi = _feasible(target, num_frames, length)
    near = _near(neighbours, target, lo, hi + num_frames - 1)
    intervals = []
    for spot in near:
        a, b = max(lo, spot.end - num_frames + 1), min(hi, spot.start)
        if a <= b:
            intervals.append((a, b))
    w0 = _pick_start(_best_starts(lo, hi, intervals), seed)
    covered = [s for s in near if w0 <= s.start and s.end <= w0 + num_frames - 1]
    # The target always survives the cap; the rest go by confidence.
    return w0, _distinct_signs(target, covered)[:max_spots]


def _iou(a: _Spot, b: _Spot) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start) + 1
    if inter <= 0:
        return 0.0
    return inter / ((a.end - a.start + 1) + (b.end - b.start + 1) - inter)


def _distinct_signs(target: _Spot, others: list[_Spot]) -> list[_Spot]:
    """``target`` first, then the others by confidence, minus repeats of a sign already captioned.

    One production is spotted repeatedly under synonymous ids — as ``milk`` /
    ``m_007_029_000_milk`` (same name, what ``scripts/dedup_spottings.py`` removes), and as
    ``better`` / ``a_007_026_006_amend`` (different names, which it cannot see). Captioning both
    would tell the model two different signs occupy the same frames.
    """
    kept = [target]
    for spot in sorted(others, key=lambda s: -s.score):
        same_name = strip_variant(spot.label).lower()
        if any(_iou(spot, k) >= DUP_IOU
               or (strip_variant(k.label).lower() == same_name and _iou(spot, k) > 0) for k in kept):
            continue
        kept.append(spot)
    return kept


def _near(spots: list[_Spot], target: _Spot, lo: int, hi: int) -> list[_Spot]:
    """Spottings other than ``target`` that could fall inside a window starting in ``[lo, ...]``."""
    i = bisect.bisect_left(spots, (lo,))
    out = []
    for spot in spots[i:]:
        if spot.start > hi:
            break
        if spot != target:
            out.append(spot)
    return out


def _window(spot_start: int, spot_end: int, num_frames: int, length: int | None, seed: int) -> tuple[int, int]:
    """Inclusive ``[w0, w1]`` window placing the gloss at a deterministic random offset, clamped to the unit."""
    max_offset = max(0, num_frames - (spot_end - spot_start + 1))
    w0 = spot_start - random.Random(seed).randint(0, max_offset)
    hi = max(0, length - num_frames) if length is not None else w0
    w0 = max(0, min(w0, hi))
    return w0, w0 + num_frames - 1


def _iter_windows(
    csv_path: Path,
    fcfg: DictConfig,
    units: set[str],
    num_frames: int,
    durations: dict[str, float],
    src: SpottingSource,
    slowmo_speed: int = 1,
    prompt_version: str = DEFAULT_VERSION,
    language: str = "bsl",
    gloss_ids: dict[str, str] | None = None,
    max_spots: int = 1,
    caption_map: dict[str, str] | None = None,
    captions: CaptionOptions | None = None,
    mouthing: MouthingIndex | WindowMouthings | None = None,
) -> Iterator[SignClip]:
    """Emit one window per spotting, fully overlapping it and, when packing, its neighbours too.

    CSV ``end_frame`` is inclusive, but ``SignClip.end_frame`` is exclusive, so ``read_clip`` reads
    exactly ``win_frames`` frames; under slow motion source frame ``i`` becomes output ``speed * i``.
    """
    from ..slowmo import (
        source_frames_for,  # local: keeps this module torch/decord-free at import
    )

    speed = slowmo_speed if slowmo_speed >= 2 else 1
    win_frames = source_frames_for(num_frames, speed) if speed >= 2 else num_frames
    captions = captions or CaptionOptions()
    if isinstance(mouthing, WindowMouthings):
        raise ValueError("mouthing.labels_csv is keyed by select_windows windows: it needs window.source: csv")

    # Only the packing path needs to see a spotting's neighbours, and it costs a second CSV pass.
    by_unit = _spots_by_unit(csv_path, fcfg, units, src) if max_spots > 1 else {}

    n_valid = 0
    n_packed = 0

    for unit, spot, row in _filtered_rows(csv_path, fcfg, units, src):
        fps = float(row["fps"])
        sec = durations.get(unit)
        length = round(sec * fps) if sec else None
        seed = zlib.crc32(f"{unit}/{spot.start}/{spot.label}".encode())
        # Window sized in source frames, so the gloss stays inside the interpolated region.
        if max_spots > 1:
            w0, covered = _pack_window(spot, by_unit[unit], win_frames, length, seed, max_spots)
        else:
            w0, _ = _window(spot.start, spot.end, win_frames, length, seed)
            covered = [spot]
        w1 = w0 + win_frames - 1

        # Source-space (window-relative), inclusive; a packed neighbour is clamped like the target.
        spots = [make_spot(s.label, max(0, s.start - w0), min(win_frames - 1, s.end - w0), gloss_ids, caption_map,
                           score=s.score, target=s == spot)
                 for s in covered]
        # Phrased in output coords: the model is shown num_frames slowed frames.
        out_spots = [{"gloss": s["gloss"], "caption": s.get("caption"), "start": speed * s["start"],
                      "end": speed * s["end"], "target": s.get("target", True),
                      "aux": s.get("aux", False)} for s in spots]
        mouths = mouthing.annotate(unit, w0, w0 + win_frames, fps, spot_fields(spots)["spots"]) if mouthing else []
        prompt, caption_extra = captions.stamp(out_spots, version=prompt_version, language=language, seed=seed,
                                               mouthings=_out_peaks(mouths, speed, num_frames))

        n_valid += 1
        n_packed += len(spots) > 1
        window_key = f"{unit}_{w0:08d}_{w1:08d}"
        yield SignClip(
            clip_id=(
                f"{window_key}_{spot.start:08d}_{spot.end:08d}_"
                f"{spot.label.translate(_LABEL_PATH_STRIP)}"
            ),
            dataset=src.name,
            video_path=src.video_path(row),
            start_frame=w0,
            end_frame=w0 + win_frames,  # exclusive; reads win_frames real source frames
            fps=fps,
            text=prompt,
            confidence=spot.score,
            extra={
                "track_id": int(row["track_id"]),
                # The cut depends on the window alone: packed spottings share one cached array.
                "cutout_key": window_key,
                **spot_fields(spots),
                # Seed for deferred conditioning-frame selection at sample-load time.
                "cond_seed": int(seed),
                # Up-sampling factor applied in ClipDataset; 1 = no slow motion.
                "slowmo_speed": speed,
                **caption_extra,
                **({"mouthings": mouths} if mouthing else {}),
                **(src.extra_fields(row) if src.extra_fields else {}),
            },
        )

    _LOG.info("%s windows: %d valid, %d carrying more than one gloss", src.name, n_valid, n_packed)




def _out_peaks(mouths: list[dict], speed: int, num_frames: int) -> list[dict]:
    """Mouthing peaks (and the annotated interval, unclamped: the prompt floors its start at 0 after any caption shift)
    in the clip's output frame coords, for the caption."""
    out = []
    for m in mouths:
        peak = {"word": m["word"], "frame": min(num_frames - 1, speed * int(m["frame"]))}
        if m.get("interval"):
            a, b = speed * int(m["interval"][0]), speed * int(m["interval"][1])
            if a <= b:
                peak["span"] = (a, b)
        out.append(peak)
    return out


def _iter_csv_windows(
    csv_path: Path,
    units: set[str],
    num_frames: int,
    src: SpottingSource,
    slowmo_speed: int = 1,
    prompt_version: str = DEFAULT_VERSION,
    language: str = "bsl",
    gloss_ids: dict[str, str] | None = None,
    caption_map: dict[str, str] | None = None,
    captions: CaptionOptions | None = None,
    mouthing: MouthingIndex | WindowMouthings | None = None,
) -> Iterator[SignClip]:
    """Emit the windows chosen by ``scripts/select_windows.py``; the CSV is authoritative.

    Window bounds and spot spans in the CSV are absolute source frames, so nothing is re-placed here.
    A row whose ``extra`` stamps ``slowmo_speed`` (a high-frame-rate video, numbered in its own frames) keeps
    that speed instead of the config's.
    """
    from ..slowmo import (
        source_frames_for,  # local: keeps this module torch/decord-free at import
    )

    speed = slowmo_speed if slowmo_speed >= 2 else 1
    captions = captions or CaptionOptions()

    n_valid = n_packed = n_skipped = 0
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            unit = row["unit"]
            if unit not in units:
                n_skipped += 1
                continue
            extra = json.loads(row.get("extra") or "{}")
            row_speed = int(extra.get("slowmo_speed", speed))
            row_speed = row_speed if row_speed >= 2 else 1
            row_win = source_frames_for(num_frames, row_speed) if row_speed >= 2 else num_frames
            if int(row["win_frames"]) != row_win:
                raise ValueError(
                    f"{csv_path} was built for {row['win_frames']}-frame windows but this config "
                    f"asks for {row_win} (clip.num_frames={num_frames}, slowmo={row_speed}x)"
                )
            if isinstance(mouthing, MouthingIndex) and "video_fps" in extra:
                raise ValueError(f"{row['unit']}: mouthing peaks are in segment frames, this window is in the "
                                 "video's own frames")
            w0, w1 = int(row["win_start"]), int(row["win_end"])
            seed = zlib.crc32(f"{unit}/{w0}".encode())
            raw_spots = json.loads(row["spots"])
            spots = [make_spot(s["label"], max(0, int(s["start"]) - w0),
                               min(row_win - 1, int(s["end"]) - w0), gloss_ids, caption_map,
                               score=s.get("score"), target=s.get("target"))
                     for s in raw_spots]
            # Edge-cut extras: the bounds above stay clamped (frame indices); references and the caption end use these.
            for spot, s in zip(spots, raw_spots):
                spot["full_start"], spot["full_end"] = int(s["start"]) - w0, int(s["end"]) - w0
            # The caption gets an edge-cut extra's true bounds: the end may pass the last frame, the start may be
            # negative (the prompt floors it at 0 after any caption shift, so a shifted twin keeps the true start).
            out_spots = [{"gloss": s["gloss"], "caption": s.get("caption"), "start": row_speed * s["full_start"],
                          "end": row_speed * s["full_end"], "target": s.get("target", True),
                          "aux": s.get("aux", False)} for s in spots]
            if isinstance(mouthing, WindowMouthings):  # labels of the parent f161 window, shifted to this sub-window
                mouths = mouthing.annotate_window(extra.get("cutout_key", f"{unit}_{w0:08d}_{w1:08d}"),
                                                  w0 - int(extra.get("parent_window", [w0])[0]), row_win,
                                                  spot_fields(spots)["spots"])
            else:
                mouths = (mouthing.annotate(unit, w0, w0 + row_win, float(row["fps"]), spot_fields(spots)["spots"])
                          if mouthing else [])  # win_end is inclusive, annotate's end is not
            prompt, caption_extra = captions.stamp(out_spots, version=prompt_version, language=language, seed=seed,
                                                   mouthings=_out_peaks(mouths, row_speed, num_frames))

            n_valid += 1
            n_packed += len(spots) > 1
            yield SignClip(
                # One window = one clip: the id is also the cutout array's and the latent's name.
                clip_id=f"{unit}_{w0:08d}_{w1:08d}",
                dataset=src.name,
                video_path=row["video_path"],
                start_frame=w0,
                end_frame=w0 + row_win,  # exclusive
                fps=float(row["fps"]),
                text=prompt,
                confidence=max(float(s["score"]) for s in raw_spots),
                extra={
                    "track_id": int(row["track_id"]) if row.get("track_id") else 0,
                    **spot_fields(spots),
                    "cond_seed": int(seed),
                    **caption_extra,
                    **({"mouthings": mouths} if mouthing else {}),
                    **extra,
                    "slowmo_speed": row_speed,
                },
            )

    _LOG.info("%s csv windows: %d valid, %d carrying more than one gloss (%d rows outside the split)",
              src.name, n_valid, n_packed, n_skipped)


def _filtered_rows(csv_path: Path, fcfg: DictConfig, units: set[str],
                   src: SpottingSource) -> Iterator[tuple[str, _Spot, Row]]:
    """Rows passing ``cfg.filter``, in CSV order, as ``(unit, spot, row)``."""
    min_score = float(fcfg.min_score)
    min_dur = int(fcfg.min_duration_frames)
    max_dur = int(fcfg.max_duration_frames)
    whitelist = read_label_set(fcfg.get("label_whitelist"))
    blacklist = set(fcfg.get("label_blacklist") or [])

    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            unit = src.unit(row)
            if unit not in units:
                continue
            score = float(row["score"])
            if score < min_score:
                continue
            label = row["label"].strip()
            if not label or label in blacklist:
                continue
            if whitelist is not None and label not in whitelist:
                continue
            start = int(row["start_frame"])
            end = int(row["end_frame"])  # inclusive
            duration = end - start + 1
            if duration < min_dur or duration > max_dur:
                continue
            yield unit, _Spot(start, end, label, score), row


def _spots_by_unit(csv_path: Path, fcfg: DictConfig, units: set[str],
                   src: SpottingSource) -> dict[str, list[_Spot]]:
    """Every eligible spotting per unit, start-sorted — the pool a window may pack from."""
    by_unit: dict[str, list[_Spot]] = {}
    for unit, spot, _ in _filtered_rows(csv_path, fcfg, units, src):
        by_unit.setdefault(unit, []).append(spot)
    for spots in by_unit.values():
        spots.sort()
    return by_unit


def _iter_clips(csv_path: Path, fcfg: DictConfig, units: set[str],
                src: SpottingSource) -> Iterator[SignClip]:
    """Legacy non-windowed path: one clip per spotting (the spotting span itself)."""
    min_score = float(fcfg.min_score)
    min_dur = int(fcfg.min_duration_frames)
    max_dur = int(fcfg.max_duration_frames)
    whitelist = read_label_set(fcfg.get("label_whitelist"))
    blacklist = set(fcfg.get("label_blacklist") or [])

    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            unit = src.unit(row)
            if unit not in units:
                continue
            if float(row["score"]) < min_score:
                continue
            label = row["label"].strip()
            if not label or label in blacklist:
                continue
            if whitelist is not None and label not in whitelist:
                continue
            start = int(row["start_frame"])
            end = int(row["end_frame"])
            if end - start < min_dur or end - start > max_dur:
                continue
            yield SignClip(
                clip_id=f"{unit}_{start:08d}_{end:08d}_{label.translate(_LABEL_PATH_STRIP)}",
                dataset=src.name,
                video_path=src.video_path(row),
                start_frame=start,
                end_frame=end,
                fps=float(row["fps"]),
                text=label,
                confidence=float(row["score"]),
                extra={"track_id": int(row["track_id"]),
                       **(src.extra_fields(row) if src.extra_fields else {})},
            )


@lru_cache(maxsize=4)
def _gloss_id_map(csv_path: Path, reserve_dirs: tuple[Path, ...]) -> dict[str, str]:
    reserved = {p.stem for d in reserve_dirs for p in d.glob("*") if p.stem}
    return build_gloss_ids(_csv_labels(csv_path), reserved)


def _load_durations(cfg: DictConfig) -> dict[str, float]:
    """Per-unit duration (seconds), for clamping windows to the end without opening videos.

    Optional: a corpus without the file clamps only at 0, and a window running off the end is
    zero-padded by ``read_clip`` and then trimmed back by the cutout pipeline.
    """
    name = cfg.get("video_durations")
    if not name:
        return {}
    with (resolve_path(cfg.root) / name).open() as f:
        return json.load(f)


def _csv_units(csv_path: Path, src: SpottingSource) -> set[str]:
    with csv_path.open(newline="") as f:
        return {src.unit(row) for row in csv.DictReader(f)}


def _csv_labels(csv_path: Path) -> set[str]:
    with csv_path.open(newline="") as f:
        return {row["label"].strip() for row in csv.DictReader(f)}


def _load_split_ids(splits_json: Path, split: str) -> set[str]:
    with splits_json.open() as f:
        data = json.load(f)
    key = _SPLIT_ALIASES.get(split, split)
    if key not in data:
        raise KeyError(
            f"split {split!r} (upstream key {key!r}) not in {splits_json} "
            f"(available: {sorted(data)})"
        )
    return set(data[key])
