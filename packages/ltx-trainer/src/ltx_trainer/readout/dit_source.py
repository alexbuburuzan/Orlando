"""DiT feature source for the probe trainer: hooked block outputs at several sigmas, keyed ``b<block>_s<sigma>``."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torch.utils.data._utils.collate import default_collate

from ltx_trainer.readout.features import DEFAULT_CAPTION, DiTFeatureExtractor

DEFAULT_CAPTION_CACHE = Path("outputs/readout/caption_generic.pt")


def feature_name(block: int, sigma: float) -> str:
    return f"b{block:02d}_s{sigma:g}"


class DiTSource:
    """Wraps ``DiTFeatureExtractor`` so ``iter_clips`` follows the caller's clip order (one epoch = one shuffle)."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        config_path: str | Path,
        lora_path: str | Path | None,
        layers: Sequence[int],
        sigmas: Sequence[float],
        latent_root: str | Path,
        device: torch.device,
        caption: str | None = DEFAULT_CAPTION,
        caption_cache: str | Path | None = DEFAULT_CAPTION_CACHE,
        quantization: str | None = None,
        num_workers: int = 2,
        extractor: DiTFeatureExtractor | None = None,
        keyframe: bool = True,
    ) -> None:
        self.extractor = extractor or DiTFeatureExtractor(
            config_path,
            lora_path=lora_path,
            layers=layers,
            quantization=quantization,
            device=device,
            latent_root=latent_root,
            keyframe=keyframe,
        )
        if extractor is None:
            if caption == "disk":
                self.extractor.use_disk_captions()
            else:
                self.extractor.encode_caption(caption or DEFAULT_CAPTION, cache=caption_cache)
        self.sigmas = tuple(float(s) for s in sigmas)
        self.blocks = tuple(self.extractor.layers)
        self.layers = tuple(feature_name(b, s) for s in self.sigmas for b in self.blocks)
        self.num_workers = num_workers
        self.device = device
        self._dataset = None
        self._index: dict[str, int] = {}

    def _prepare(self, clips: Sequence[str]) -> None:
        missing = [c for c in clips if c not in self._index]
        if self._dataset is None or missing:
            self._dataset = self.extractor.dataset(sorted(set(clips) | set(self._index)))
            self._index = {self._dataset.rel_path(i): i for i in range(len(self._dataset))}

    def iter_clips(self, clips: list[str], batch_size: int) -> Iterator[tuple[list[str], dict[str, Tensor]]]:
        self._prepare(clips)
        order = [self._index[c] for c in clips if c in self._index]
        loader = DataLoader(
            Subset(self._dataset, order),
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=default_collate,
            pin_memory=self.device.type == "cuda",
        )
        for batch in loader:
            names = [self._dataset.rel_path(int(i)) for i in batch["idx"]]
            feats: dict[str, Tensor] = {}
            for sigma in self.sigmas:
                out = self.extractor.extract(batch, sigma, names)
                for block, window in out.window.items():
                    feats[feature_name(block, sigma)] = window.float()
            yield names, feats
