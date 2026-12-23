"""ASL dictionary demonstrations: `data/YouTube-ASL/asl_dict/`, one mp4 per gloss id."""

from __future__ import annotations

from omegaconf import DictConfig

from ..registry import register_dataset
from .clip_dataset import ClipDataset
from .dictionary import DictionarySource
from .dictionary import build as build_dictionary

ASLDICT = DictionarySource(name="asldict", language="asl")


@register_dataset("asldict")
def build(cfg: DictConfig, split: str) -> ClipDataset:
    return build_dictionary(cfg, split, ASLDICT)
