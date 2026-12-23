"""BOBSL: BBC episodes with gloss spottings. One mp4 per episode, frames numbered in that episode."""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

from ..registry import register_dataset
from ..schema import SignClip
from .clip_dataset import ClipDataset
# The re-exports below are LTX-2's import surface: it imports them from *this* module by name.
from .common import cond_config, slowmo_config  # noqa: F401
from .spottings import SpottingSource
from .spottings import build as build_spottings
from .spottings import eligible_units, gloss_ids_config  # noqa: F401
from .spottings import window_clips as _window_clips

BOBSL = SpottingSource(
    name="bobsl",
    language="bsl",
    unit=lambda row: Path(row["video_file"]).stem,
    video_path=lambda row: row["video_file"],
    available=lambda video_dir: {p.stem for p in video_dir.glob("*.mp4")},
)


@register_dataset("bobsl")
def build(cfg: DictConfig, split: str) -> ClipDataset:
    return build_spottings(cfg, split, BOBSL)


def eligible_episodes(cfg: DictConfig, split: str) -> set[str]:
    return eligible_units(cfg, split, BOBSL)


def window_clips(cfg: DictConfig, split: str, video_ids: set[str]) -> list[SignClip]:
    """LTX-2's `compare_bobsl_loras.py` calls this by name with this signature; ``split`` is unused."""
    return _window_clips(cfg, set(video_ids), BOBSL)
