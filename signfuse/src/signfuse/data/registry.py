from __future__ import annotations

from typing import Callable, Protocol

from omegaconf import DictConfig
from torch.utils.data import Dataset


class DatasetBuilder(Protocol):
    def __call__(self, cfg: DictConfig, split: str) -> Dataset: ...


_DATASETS: dict[str, DatasetBuilder] = {}


def register_dataset(name: str) -> Callable[[DatasetBuilder], DatasetBuilder]:
    def deco(fn: DatasetBuilder) -> DatasetBuilder:
        if name in _DATASETS:
            raise KeyError(f"dataset already registered: {name}")
        _DATASETS[name] = fn
        return fn
    return deco


def build_dataset(cfg: DictConfig, split: str) -> Dataset:
    name = cfg.name
    if name not in _DATASETS:
        raise KeyError(f"unknown dataset: {name}; registered={list(_DATASETS)}")
    return _DATASETS[name](cfg, split)
