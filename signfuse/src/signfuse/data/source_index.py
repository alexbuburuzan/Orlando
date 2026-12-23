"""Which copy of each source video is read, and which copies may be read at all.

``source_fps.json`` (``scripts/index_source_fps.py``) maps ``video_id -> [path relative to raw_video_dir,
fps]``. The path's first part names the rendition (``youtube-sl-720p``, ``youtube-sl-videos`` = 360p). The
index keeps every video, so a ban is reversible; ``renditions`` in a data config lists the renditions that
may be read, and a video indexed at any other is left out everywhere the index is read: target selection
(``scripts/select_groups.py``), windows (``scripts/select_windows.py``) and the dataset.

``content_fps.json`` (``scripts/measure_content_fps.py``) holds each video's rate of distinct frames;
:func:`content_rate` is the one rule for which rate a video is windowed at, or why it is dropped, and
:func:`repeats` the one rule for which frame steps are copies.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

SURE = 0.1  # grey levels (160x90, mean abs step): a step this small repeats the previous frame


def rendition_of(rel: str) -> str:
    return Path(rel).parts[0]


def load_source_index(path: str | Path, renditions: Iterable[str] | None = None) -> tuple[dict[str, list], set[str]]:
    """``(index, banned)``: the entries whose rendition is allowed, and the video ids indexed at any other.

    ``renditions`` None or empty allows all.
    """
    index = json.loads(Path(path).read_text())
    allowed = set(renditions or ())
    if not allowed:
        return index, set()
    banned = {vid for vid, (rel, _) in index.items() if rendition_of(rel) not in allowed}
    return {vid: e for vid, e in index.items() if vid not in banned}, banned


def repeats(d: np.ndarray, thresh: float = 0.3, sure: float = SURE, ratio: float = 0.25, reach: int = 2) -> np.ndarray:
    """Steps that repeat the previous frame, from ``d`` = mean absolute grey step at 160x90.

    Under ``sure`` grey levels a step is a repeat (re-encoded copies measure 0.00-0.05). Between ``sure``
    and ``thresh`` slow signing and repeats overlap, so a step there counts only when it is under
    ``ratio`` of the largest step within ``reach`` frames: slow signing makes every step small together,
    a repeat is small between steps that move.
    """
    pad = np.pad(d, reach, mode="edge")
    near = np.stack([pad[reach + o: reach + o + len(d)] for o in range(-reach, reach + 1) if o]).max(axis=0)
    return (d < sure) | ((d < thresh) & (d < ratio * near))


def content_rate(entry: dict, min_fps: float, skip_repeats: bool = False) -> tuple[float | None, str]:
    """The rate to window a video at, or ``(None, why)`` when the video is dropped.

    Doubled frames make a 60 fps file a 30 fps video, read at every 2nd frame. Copies at no fixed step
    ("uneven", e.g. 24 fps film in a 30 fps file: every 5th frame a copy) cannot be strided away; with
    ``skip_repeats`` such a video is kept at its content rate and returns ``why == "skip_repeats"``: the
    reader drops the copies as it decodes (``read_clip(skip_repeats=True)``). Below ``min_fps`` signs smear
    into a slide show.
    """
    kind = entry.get("kind", "error")
    if kind in ("still", "error") or (kind == "uneven" and not skip_repeats):
        return None, kind
    rate = float(entry["content_fps"])
    if rate < min_fps:
        return None, "slow"
    return rate, ("skip_repeats" if kind == "uneven" else "")


def usable_videos(source_fps: str | Path, renditions: Iterable[str] | None = None,
                  content_fps: str | Path | None = None, min_content_fps: float = 0.0,
                  skip_repeats: bool = False) -> set[str]:
    """Video ids that may be read and windowed: indexed at an allowed rendition and, with ``content_fps``,
    measured at a usable rate. Unmeasured videos are left out, as ``scripts/select_windows.py`` drops them:
    measure them first (``scripts/measure_content_fps.py --videos``)."""
    index, _ = load_source_index(source_fps, renditions)
    if not content_fps:
        return set(index)
    rates = json.loads(Path(content_fps).read_text())
    return {v for v in index
            if v in rates and content_rate(rates[v], min_content_fps, skip_repeats)[0] is not None}
