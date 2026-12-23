"""Several datasets concatenated into one ``ClipDataset``: the LTX trainer reads a single
``preprocessed_data_root``, so a mixture has to encode into one latent store. ``components:`` is a
mapping so ``components.<name>....`` resolves as a dotlist override — dotlists cannot index lists.
"""

from __future__ import annotations

import logging
from copy import deepcopy

from omegaconf import DictConfig, OmegaConf

from ..registry import build_dataset, register_dataset
from .clip_dataset import ClipDataset
from .common import cond_config, cutout_fill_policy

_LOG = logging.getLogger(__name__)

# Components are built only to enumerate clips; the mixture's own load block decides what is read.
_ENUMERATE_ONLY = {"load": {"video": False}}


@register_dataset("mixture")
def build(cfg: DictConfig, split: str) -> ClipDataset:
    components = cfg.get("components")
    if not components:
        raise ValueError("mixture requires a non-empty `components:` mapping")

    num_frames = int(cfg.clip.num_frames)
    resolution = tuple(cfg.clip.resolution)
    clips, counts = [], []
    # Slow motion is per-clip (``extra['slowmo_speed']``, stamped by each component's builder), but the
    # interpolator is per-dataset: take it from the first component that actually slows down.
    slowmo: str | None = None
    for name, entry in components.items():
        part = build_dataset(OmegaConf.merge(entry.dataset, _ENUMERATE_ONLY), entry.get("split", split))
        if not isinstance(part, ClipDataset):
            raise TypeError(f"mixture component {name!r} is a {type(part).__name__}, not a ClipDataset")
        if part.num_frames != num_frames or part.resolution != resolution:
            raise ValueError(
                f"component {name!r} has geometry {part.num_frames}f {part.resolution}, "
                f"but the mixture is {num_frames}f {resolution}: one latent store needs one geometry"
            )
        if part.slowmo_speed > 1:
            if slowmo is not None and slowmo != part.slowmo_strategy:
                _LOG.warning("component %r wants %s slow motion; keeping %s", name, part.slowmo_strategy, slowmo)
            elif slowmo is None:
                slowmo = part.slowmo_strategy
        for clip in part.clips:
            clip = deepcopy(clip)
            # Absolutize against the component's own root: one merged dataset, many source trees.
            clip.video_path = str(clip.resolved_video_path(part.video_root))
            clip.extra.setdefault("source", name)  # which component a clip came from (UI filters on it)
            if part.cutout_dir is not None:
                # Components keep their own cutout tree, so one mixture can span several caches.
                clip.extra.setdefault("cutout_dir", str(part.cutout_dir))
            if part.clip_store is not None:
                # Same for clip stores: each component decodes from its own exported windows.
                clip.extra.setdefault("clip_store", str(part.clip_store))
            clips.append(clip)
        counts.append((name, len(part.clips)))

    ids = [c.clip_id for c in clips]
    if len(set(ids)) != len(ids):
        raise ValueError("mixture components produced duplicate clip_ids; latents would overwrite")
    _LOG.info(
        "mixture: %d clips (%s)", len(clips), ", ".join(f"{n}={k}" for n, k in counts)
    )

    cutout_cfg = cfg.get("cutout") or {}
    load_cfg = cfg.get("load") or {}
    cond_strategy, num_candidates = cond_config(cfg)
    return ClipDataset(
        clips=clips,
        video_root="/",
        num_frames=num_frames,
        resolution=resolution,
        load_video=bool(load_cfg.get("video", True)),
        cond_strategy=cond_strategy,
        num_candidates=num_candidates,
        cutout_dir=cutout_cfg.get("dir"),
        fill_on_miss=bool(cutout_cfg.get("fill_on_miss", False)),
        cutout_opts=dict(cutout_cfg.get("opts") or {}),
        # slowmo_speed stays 1: the per-clip stamps decide, so a 1× component is never slowed.
        slowmo_strategy=slowmo or "bit",
        **cutout_fill_policy(cutout_cfg),
    )
