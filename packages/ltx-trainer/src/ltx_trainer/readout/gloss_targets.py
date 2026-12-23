"""Gloss labels and the SignMatch-matched latent window of every clip in a latent leaf."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

NATIVE_WINDOW = 32  # SignMatch continuous window, native 25 fps frames
SLOWMO = 2  # BiT 2x slow motion: cutout frame index = native frame index * 2
TEMPORAL = 8
WINDOW_LATENTS = NATIVE_WINDOW * SLOWMO // TEMPORAL


@dataclass(frozen=True)
class GlossClip:
    label: str
    span: tuple[int, int]  # inclusive pixel-frame span in the clip's own (slow-motion) timeline
    num_latent: int

    @property
    def centre(self) -> float:
        return (self.span[0] + self.span[1]) / 2

    @property
    def native_centre(self) -> float:
        return self.centre / SLOWMO


def latent_frame_index(num_latent: int, temporal_factor: int = TEMPORAL) -> list[list[int]]:
    """Pixel frames each latent frame covers: [0], [1..8], [9..16], ..."""
    out = [[0]]
    for k in range(1, num_latent):
        out.append(list(range(temporal_factor * (k - 1) + 1, temporal_factor * k + 1)))
    return out


def window_latents(centre: float, num_latent: int = 11, width: int = WINDOW_LATENTS) -> list[int]:
    """The `width` consecutive latent frames (never latent 0) centred on a pixel frame, clamped like SignMatch."""
    # latent k >= 1 covers pixels 8k-7..8k (centre 8k-3.5), so a run from k0 is centred at 8*k0 + 4*(width-1) - 3.5
    k0 = round((centre + 3.5 - TEMPORAL * (width - 1) / 2) / TEMPORAL)
    k0 = max(1, min(num_latent - width, k0))
    return list(range(k0, k0 + width))


def _read(latent_root: Path, rel: str) -> GlossClip | None:
    """None for a window with several spots and no target flag (1% of bsl1007 train windows): its label is ambiguous."""
    rec = torch.load(latent_root / "latents" / rel, map_location="cpu", weights_only=False, mmap=True)
    glosses, spans = (
        json.loads(rec[k]) if isinstance(rec[k], str) else rec[k] for k in ("glosses", "gloss_frame_spans")
    )
    targets = rec.get("gloss_targets")
    if isinstance(targets, str):
        targets = json.loads(targets)
    if targets and any(targets):
        i = targets.index(True)
    elif len(glosses) == 1:
        i = 0
    else:
        return None
    return GlossClip(str(glosses[i]), (int(spans[i][0]), int(spans[i][1])), int(rec["num_frames"]))


class GlossStore:
    """Per-clip gloss metadata read from the latents, cached as one JSON per leaf."""

    def __init__(self, latent_root: Path, cache: Path | None = None) -> None:
        self.latent_root = Path(latent_root)
        self.cache_path = cache
        self.meta: dict[str, GlossClip | None] = {}
        if cache is not None and cache.exists():
            self.meta = {k: v and GlossClip(v[0], (v[1], v[2]), v[3]) for k, v in json.loads(cache.read_text()).items()}

    def has(self, rel: str) -> bool:
        return rel in self.meta or (self.latent_root / "latents" / rel).exists()

    def usable(self, clips: list[str]) -> list[str]:
        """Clips with a latent and one unambiguous label, metadata loaded."""
        clips = [c for c in clips if self.has(c)]
        self.load(clips)
        return [c for c in clips if self.meta[c] is not None]

    def load(self, clips: list[str], workers: int = 16) -> None:
        todo = [c for c in clips if c not in self.meta]
        if not todo:
            return
        with ThreadPoolExecutor(workers) as pool:
            for rel, m in zip(todo, pool.map(lambda r: _read(self.latent_root, r), todo), strict=True):
                self.meta[rel] = m
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({k: v and [v.label, *v.span, v.num_latent] for k, v in self.meta.items()}))
            tmp.replace(self.cache_path)

    def __getitem__(self, rel: str) -> GlossClip:
        if rel not in self.meta:
            self.load([rel])
        m = self.meta[rel]
        if m is None:
            raise KeyError(f"{rel}: ambiguous label")
        return m


class LabelIndex:
    """Sorted vocabulary labels, the order every gloss logit vector uses (same as signmatch_eval's `glosses`)."""

    def __init__(self, vocab_path: Path) -> None:
        self.labels = sorted(json.loads(Path(vocab_path).read_text()))
        self.index = {g: i for i, g in enumerate(self.labels)}

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, label: str) -> int:
        return self.index[label]
