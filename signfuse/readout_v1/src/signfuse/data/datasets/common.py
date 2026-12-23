"""Config blocks every dataset shares, and the one place a ``ClipDataset`` is constructed.

A dataset module decides *which clips exist*; everything after that is parsed here.
"""

from __future__ import annotations

import logging
from pathlib import Path

from omegaconf import DictConfig, ListConfig

from ...utils.paths import resolve_path
from ..cond_frame import STRATEGIES
from ..prompts import DEFAULT_VERSION, LANGUAGES, VERSIONS, strip_path_code
from ..schema import SignClip
from .clip_dataset import ClipDataset

_LOG = logging.getLogger(__name__)


def make_spot(gloss: str, start: int, end: int, gloss_ids: dict[str, str] | None = None) -> dict:
    """One sign inside a window; bounds are window-relative source coords, inclusive."""
    return {"gloss": gloss, "gloss_id": strip_path_code(gloss, gloss_ids),
            "start": int(start), "end": int(end)}


def spot_fields(spots: list[dict]) -> dict:
    """The gloss half of a clip's ``extra`` — the single place a clip's glosses are written.

    Both families go through this, so a packed window and a dictionary entry differ only in length.
    """
    return {"spots": sorted(spots, key=lambda s: (s["start"], s["end"]))}


def clip_store_dir(cfg: DictConfig) -> Path | None:
    """``clip_store`` — pre-extracted source clips, active only where the directory exists.

    The same config then runs on machines with the source videos (store absent, decoded from
    source) and without (store present); the frames are byte-identical either way.
    """
    store = cfg.get("clip_store")
    if not store:
        return None
    path = resolve_path(str(store))
    if not path.is_dir():
        _LOG.info("clip_store %s not present; decoding source videos", path)
        return None
    return path


def cond_config(cfg: DictConfig) -> tuple[str, int]:
    """Parse the ``cond_frame`` block: ``(strategy, num_candidates)``, consumed at sample load."""
    cond_cfg = cfg.get("cond_frame") or {}
    strategy = str(cond_cfg.get("strategy", "outside_gloss"))
    if strategy not in STRATEGIES:
        raise ValueError(f"cond_frame.strategy={strategy!r} must be one of {STRATEGIES}")
    return strategy, int(cond_cfg.get("num_candidates", 8))


def prompt_version_config(cfg: DictConfig) -> str:
    """``prompt.version`` — the caption wording; ``v1`` reproduces what older LoRAs were trained on."""
    version = str((cfg.get("prompt") or {}).get("version", DEFAULT_VERSION))
    if version not in VERSIONS:
        raise ValueError(f"prompt.version={version!r} must be one of {VERSIONS}")
    return version


def language_config(cfg: DictConfig, default: str) -> str:
    """``language`` — which sign language the captions name. Datasets carry a default."""
    language = str(cfg.get("language", default))
    if language not in LANGUAGES:
        raise ValueError(f"language={language!r} must be one of {tuple(LANGUAGES)}")
    return language


def slowmo_config(cfg: DictConfig) -> tuple[int, str, dict]:
    """Parse the optional ``slowmo`` block: ``(playback_speed, strategy, opts)``.

    Only the active strategy's nested option block is forwarded, so flipping ``strategy`` is
    enough to switch; non-reserved top-level keys pass through as shared opts.
    """
    from ..slowmo import STRATEGIES as SLOWMO_STRATEGIES

    sm = cfg.get("slowmo") or {}
    speed = int(sm.get("playback_speed", 1))
    strategy = str(sm.get("strategy", "amt"))
    if speed >= 2 and strategy not in SLOWMO_STRATEGIES:
        raise ValueError(f"slowmo.strategy={strategy!r} must be one of {SLOWMO_STRATEGIES}")
    reserved = {"playback_speed", "strategy", "enabled", *SLOWMO_STRATEGIES}
    flat = {k: v for k, v in sm.items() if k not in reserved}
    nested = dict(sm.get(strategy) or {})
    opts = {**flat, **nested}
    if not bool(sm.get("enabled", speed >= 2)):
        speed = 1
    return speed, strategy, opts


def read_label_set(spec) -> set[str] | None:
    """Resolve a label whitelist/blacklist spec — inline sequence or path to a newline-delimited
    file — to a set of labels, or ``None``. Relative paths anchor at the repo root, like every
    other config path."""
    if not spec:
        return None
    if isinstance(spec, (list, tuple, ListConfig)):
        return {str(label).strip() for label in spec if str(label).strip()}
    return {line.strip() for line in resolve_path(spec).read_text().splitlines() if line.strip()}


def filter_to_cached_latents(clips: list[SignClip], latent_db: str) -> list[SignClip]:
    """Keep only clips already in the latent store — ``load.require_latent``."""
    db_path = resolve_path(latent_db)
    if str(db_path).endswith(".lmdb"):
        from ..latents import open_latent_store
        store = open_latent_store(db_path, readonly=True)
        try:
            kept = [c for c in clips if f"{c.video_id}/{c.clip_id}" in store]
        finally:
            store.close()
    else:
        kept = [c for c in clips if (db_path / c.video_id / f"{c.clip_id}.npy").exists()]
    if not kept:
        raise RuntimeError(
            f"require_latent=true but no clip has a cached latent under {latent_db} "
            f"(checked {len(clips)} clips)."
        )
    return kept


def build_clip_dataset(cfg: DictConfig, clips: list[SignClip], video_root: Path,
                       **overrides) -> ClipDataset:
    """Wrap an enumerated clip list in the runtime dataset, reading every shared config block.

    ``load.require_latent`` filters here, so it applies identically to every dataset.
    """
    load_cfg = cfg.get("load") or {}
    latent_db = load_cfg.get("latent_db")
    if bool(load_cfg.get("require_latent", False)):
        if not latent_db:
            raise ValueError("load.require_latent=true requires load.latent_db to be set")
        clips = filter_to_cached_latents(clips, latent_db)

    cond_strategy, num_candidates = cond_config(cfg)
    cutout_cfg = cfg.get("cutout") or {}
    slowmo_speed, slowmo_strategy, slowmo_opts = slowmo_config(cfg)
    kwargs = dict(
        clips=clips,
        video_root=video_root,
        num_frames=int(cfg.clip.num_frames),
        resolution=tuple(cfg.clip.resolution),
        load_video=bool(load_cfg.get("video", True)),
        load_latent=bool(load_cfg.get("latent", False)),
        latent_db_path=latent_db,
        cond_strategy=cond_strategy,
        num_candidates=num_candidates,
        cutout_dir=cutout_cfg.get("dir"),
        fill_on_miss=bool(cutout_cfg.get("fill_on_miss", False)),
        cutout_opts=dict(cutout_cfg.get("opts") or {}),
        cutout_source_bg=bool(cutout_cfg.get("source_bg", False)),
        slowmo_speed=slowmo_speed,
        slowmo_strategy=slowmo_strategy,
        slowmo_opts=slowmo_opts,
        clip_store=clip_store_dir(cfg),
    )
    kwargs.update(overrides)
    return ClipDataset(**kwargs)
