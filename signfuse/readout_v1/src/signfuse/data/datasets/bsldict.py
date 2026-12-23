"""BSL dictionary demonstrations: `data/bsl_dictionaries/bsldict_cropped/`, one mp4 per gloss id."""

from __future__ import annotations

from omegaconf import DictConfig

from ..registry import register_dataset
from .clip_dataset import ClipDataset
from .dictionary import DictionarySource
from .dictionary import build as build_dictionary

BSLDICT = DictionarySource(name="bsldict", language="bsl")


@register_dataset("bsldict")
def build(cfg: DictConfig, split: str) -> ClipDataset:
    return build_dictionary(cfg, split, BSLDICT)
