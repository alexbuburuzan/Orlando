"""YouTube-ASL and YouTube-BSL: spottings numbered inside per-track segments, read from the
source videos.

The 256x256 segment mp4s are no longer decoded — ``csv_segments_v2`` gives each segment's crop box
and track time span, so a clip is a native-resolution crop out of ``<video_id>.mp4``. Frames stay
numbered in the segment (``video_seg_id`` is still the windowing unit); ``clip_dataset`` maps them
to source frames.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from omegaconf import DictConfig

from ...utils.paths import resolve_path
from ..registry import register_dataset
from .clip_dataset import ClipDataset
from .spottings import SpottingSource
from .spottings import build as build_spottings


@dataclass(frozen=True)
class TrackSegment:
    video_id: str
    crop: tuple[float, float, float, float]  # fractions, so any rendition of the video can be read
    start_time: float
    step: float  # seconds per segment frame; the segment's declared 25 fps is nominal


def _read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


@lru_cache(maxsize=4)
def _track_segments(csv_dir: Path, frames_json: Path, dims_json: Path) -> dict[str, TrackSegment]:
    """``video_seg_id -> TrackSegment``, joining the crop CSVs to the frame-count and size indexes.

    The frame count is the divisor of the time map and the size is the box's own pixel space, so a
    segment missing from either index is dropped.
    """
    counts = json.loads(frames_json.read_text())
    dims = json.loads(dims_json.read_text())
    paths = sorted(csv_dir.glob("*.csv"))
    segments: dict[str, TrackSegment] = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for rows in pool.map(_read_rows, paths):
            for r in rows:
                seg_id = f"{r['id']}_seg{r['segment_number']}_track{r['track_id']}"
                n, wh = counts.get(seg_id), dims.get(r["id"])
                if not n or not wh:
                    continue
                w, h = wh
                t0, t1 = float(r["track_start_time"]), float(r["track_end_time"])
                segments[seg_id] = TrackSegment(
                    video_id=r["id"],
                    crop=(int(r["x_min"]) / w, int(r["y_min"]) / h,
                          int(r["x_max"]) / w, int(r["y_max"]) / h),
                    start_time=t0,
                    step=(t1 - t0) / n,
                )
    return segments


def _source(name: str, language: str, cfg: DictConfig) -> SpottingSource:
    root = resolve_path(cfg.root)
    segments = _track_segments(root / cfg.segments_csv_dir, root / cfg.segment_frames,
                               root / cfg.source_dims)

    def available(video_dir: Path) -> set[str]:
        on_disk = {p.stem for p in video_dir.glob("*.mp4")}
        return {k for k, s in segments.items() if s.video_id in on_disk}

    def extra_fields(row: dict) -> dict:
        s = segments[row["video_seg_id"]]
        return {"crop_frac": s.crop, "seg_t0": s.start_time, "seg_step": s.step}

    return SpottingSource(
        name=name,
        language=language,
        unit=lambda row: row["video_seg_id"],
        video_path=lambda row: f"{segments[row['video_seg_id']].video_id}.mp4",
        available=available,
        extra_fields=extra_fields,
    )


def source_for(cfg: DictConfig) -> SpottingSource:
    """The corpus descriptor for ``cfg.name``; language follows the corpus suffix."""
    name = str(cfg.name)
    return _source(name, "asl" if name.endswith("asl") else "bsl", cfg)


@register_dataset("youtube_asl")
def build_asl(cfg: DictConfig, split: str) -> ClipDataset:
    return build_spottings(cfg, split, _source("youtube_asl", "asl", cfg))


@register_dataset("youtube_bsl")
def build_bsl(cfg: DictConfig, split: str) -> ClipDataset:
    return build_spottings(cfg, split, _source("youtube_bsl", "bsl", cfg))
