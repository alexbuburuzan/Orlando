"""Reference clips for in-context generation: per gloss, its dictionary entry plus its most confident
spottings, cut tight to the sign out of the window's cutout (matted + slow motion: the training pipeline).

Enumerated from an already-built mixture, so the store covers exactly the training vocabulary. The LTX
encoder VAE-encodes each reference individually; the trainer joins them to clips by gloss label.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import Dataset

from .datasets.clip_dataset import ClipDataset
from .schema import SignClip

_LOG = logging.getLogger(__name__)

_KEY_STRIP = str.maketrans("/:^'", "____")


@dataclass(frozen=True)
class ReferenceSpec:
    """The ``references:`` config block."""

    dictionary: str | None
    segments: tuple[str, ...]
    segments_per_gloss: int = 8
    min_score: float = 0.0
    per_video: int = 1
    pad_frames: int = 0
    resolution: int | None = None
    temporal_factor: int = 8
    supplement: bool = False


@dataclass(frozen=True)
class Reference:
    """One reference: ``span`` (inclusive source frames) inside ``window``, an enumerated clip."""

    key: str
    gloss: str
    gloss_id: str
    source: str
    video_id: str
    score: float | None
    window: SignClip
    span: tuple[int, int]


def reference_config(cfg: DictConfig) -> ReferenceSpec | None:
    rc = cfg.get("references")
    if not rc:
        return None
    return ReferenceSpec(
        dictionary=rc.get("dictionary"),
        segments=tuple(str(s) for s in (rc.get("segments") or ())),
        segments_per_gloss=int(rc.get("segments_per_gloss", 8)),
        min_score=float(rc.get("min_score", 0.0)),
        per_video=int(rc.get("per_video", 1)),
        pad_frames=int(rc.get("pad_frames", 0)),
        resolution=int(rc["resolution"]) if rc.get("resolution") else None,
        temporal_factor=int(rc.get("temporal_factor", 8)),
        supplement=bool(rc.get("supplement", False)),
    )


def _component(clip: SignClip) -> str:
    return str(clip.extra.get("source", clip.dataset))


def _reference(clip: SignClip, spot: dict, source: str, spec: ReferenceSpec) -> Reference:
    n = clip.num_frames
    a = max(0, int(spot["start"]) - spec.pad_frames)
    b = min(n - 1, int(spot["end"]) + spec.pad_frames)
    key = f"{source}__{clip.video_id}__{clip.start_frame + a:08d}".translate(_KEY_STRIP)
    return Reference(
        key=key,
        gloss=str(spot["gloss"]),
        gloss_id=str(spot.get("gloss_id", spot["gloss"])),
        source=source,
        video_id=clip.video_id,
        score=spot.get("score"),
        window=clip,
        span=(a, b),
    )


def select_segments(cands: list[tuple[Reference, bool]], k: int, per_video: int) -> list[Reference]:
    """The ``k`` most confident spottings, spread over video ids first; edge-clamped ones rank last."""
    order = sorted(range(len(cands)), key=lambda i: (cands[i][1], -(cands[i][0].score or 0.0)))
    picked: list[int] = []
    per_vid: Counter[str] = Counter()
    for i in order:
        if len(picked) >= k:
            break
        if per_vid[cands[i][0].video_id] < per_video:
            picked.append(i)
            per_vid[cands[i][0].video_id] += 1
    if len(picked) < k:
        taken = set(picked)
        picked += [i for i in order if i not in taken][: k - len(picked)]
    return [cands[i][0] for i in picked]


def reference_clips(clips: list[SignClip], spec: ReferenceSpec) -> list[Reference]:
    """Every reference of the vocabulary spanned by ``clips``' spots: one dictionary entry per gloss
    (the supplement tree only when ``spec.supplement``) and up to ``segments_per_gloss`` spottings."""
    labels: set[str] = set()
    dictionary: dict[str, Reference] = {}
    segments: dict[str, list[tuple[Reference, bool]]] = defaultdict(list)
    for clip in clips:
        component = _component(clip)
        spots = clip.extra.get("spots") or ()
        labels.update(str(s["gloss"]) for s in spots)
        if component == spec.dictionary and spots:
            if clip.extra.get("supplement") and not spec.supplement:
                continue
            dictionary.setdefault(str(spots[0]["gloss"]), _reference(clip, spots[0], component, spec))
        elif component in spec.segments:
            for spot in spots:
                if (spot.get("score") or 0.0) < spec.min_score:
                    continue
                edge = int(spot["start"]) <= 0 or int(spot["end"]) >= clip.num_frames - 1
                segments[str(spot["gloss"])].append((_reference(clip, spot, component, spec), edge))

    refs: list[Reference] = []
    n_dict = n_seg = n_none = 0
    for label in sorted(labels):
        mine: list[Reference] = []
        if label in dictionary:
            mine.append(dictionary[label])
            n_dict += 1
        if segments.get(label):
            picked = select_segments(segments[label], spec.segments_per_gloss, spec.per_video)
            mine.extend(picked)
            n_seg += 1
        n_none += not mine
        refs.extend(mine)
    _LOG.info(
        "references: %d glosses, %d with a dictionary entry, %d with spottings (%d/gloss max), "
        "%d with none; %d references",
        len(labels), n_dict, n_seg, spec.segments_per_gloss, n_none, len(refs),
    )
    return refs


def resample_indices(n: int, factor: int) -> list[int]:
    """Frame picks stretching ``n`` frames onto ``k * factor + 1`` (the VAE's grid), nearest ``k``."""
    k = max(1, round((n - 1) / factor))
    m = k * factor + 1
    return [round(j * (n - 1) / (m - 1)) for j in range(m)]


class ReferenceDataset(Dataset):
    """Cuts each reference's span out of its window's cutout, so references see exactly the training
    pipeline (matte, background, slow motion), then resamples it to the VAE grid ``8k+1``.

    ``reader`` is the built (mixture) ``ClipDataset``: it knows every component's cutout tree, clip
    store and slow-motion factor. ``fill_on_miss`` overrides its cache policy (the pipeline holds CUDA
    state, so fill only with ``num_workers=0``).
    """

    def __init__(
        self, refs: list[Reference], spec: ReferenceSpec, reader: ClipDataset, fill_on_miss: bool | None = None
    ) -> None:
        self.refs = refs
        self.spec = spec
        self.reader = reader
        if fill_on_miss is not None and bool(fill_on_miss) != reader.fill_on_miss:
            self.reader = copy.copy(reader)
            self.reader.fill_on_miss = bool(fill_on_miss)
            self.reader._pipeline = None

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> dict:
        ref = self.refs[idx]
        window = ref.window
        video, n_real, _, _, _ = self.reader._read_cutout(window)  # [T, C, H, W] in [0, 1], output coords
        speed = max(int(window.extra.get("slowmo_speed", self.reader.slowmo_speed)), 1)
        hi = max(0, n_real - 1)
        a = min(ref.span[0] * speed, hi)
        b = max(a, min(ref.span[1] * speed, hi))
        clip = video[a : b + 1]
        res = self.spec.resolution
        if res and tuple(clip.shape[-2:]) != (res, res):
            clip = F.interpolate(clip, size=(res, res), mode="bilinear", align_corners=False)
        picks = resample_indices(len(clip), self.spec.temporal_factor)
        return {
            "key": ref.key,
            "gloss": ref.gloss,
            "gloss_id": ref.gloss_id,
            "source": ref.source,
            "video_id": ref.video_id,
            "score": ref.score,
            "window_clip_id": window.clip_id,
            "span": [a, b],
            "num_source_frames": ref.span[1] - ref.span[0] + 1,
            "slowmo_speed": speed,
            "fps": float(window.fps),
            "video": clip[torch.tensor(picks)],
        }
