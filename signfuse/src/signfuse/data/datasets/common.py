"""Config blocks every dataset shares, and the one place a ``ClipDataset`` is constructed.

A dataset module decides *which clips exist*; everything after that is parsed here.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, ListConfig

from ...utils.paths import resolve_path
from ..cond_frame import STRATEGIES
from ..prompts import (
    DEFAULT_VERSION,
    LANGUAGES,
    VERSIONS,
    build_spots_prompt,
    caption_variants,
    strip_path_code,
)
from ..schema import SignClip
from .clip_dataset import ClipDataset

_LOG = logging.getLogger(__name__)
VAE_TEMPORAL_FACTOR = 8  # LTX's causal VAE: a caption shift must keep the latent grid, so it is a multiple of this


def make_spot(gloss: str, start: int, end: int, gloss_ids: dict[str, str] | None = None,
              caption_map: Mapping[str, str] | None = None, score: float | None = None,
              target: bool | None = None) -> dict:
    """One sign inside a window; bounds are window-relative source coords, inclusive.

    A ``caption_map`` hit makes the group word both the caption (verbatim) and the vocabulary id.
    ``target`` marks the spotting the window was placed for (False = a packed extra). A packed extra outside
    the caption map is ``aux``: never a caption word, only shown in context (``build_spots_prompt``).
    """
    caption = (caption_map or {}).get(gloss.strip())
    if caption_map and not caption and target:
        target = False  # a target outside the map (BOBSL final labels' alias promotions) trains as an auxiliary extra
    spot = {"gloss": gloss, "gloss_id": caption or strip_path_code(gloss, gloss_ids),
            "start": int(start), "end": int(end)}
    if caption:
        spot["caption"] = caption
    elif caption_map and target is False:
        spot["aux"] = True
    if score is not None:
        spot["score"] = float(score)
    if target is not None:
        spot["target"] = bool(target)
    return spot


def caption_map_config(cfg: DictConfig) -> dict[str, str] | None:
    """``caption_map``: a ``select_groups.py`` ``groups.json``; every member label captions as its group word.
    Two groups sharing a caption word would be one gloss to the model, so that is an error."""
    path = cfg.get("caption_map")
    if not path:
        return None
    groups = json.loads(resolve_path(str(path)).read_text())
    by_caption: dict[str, list[str]] = {}
    for gid, g in groups.items():
        by_caption.setdefault(str(g["caption"]), []).append(str(gid))
    dup = {k: v for k, v in by_caption.items() if len(v) > 1}
    if dup:
        raise ValueError(f"caption_map {path}: groups sharing a caption word: {dup}")
    return {m: g["caption"] for g in groups.values() for m in g["members"]}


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


@dataclass(frozen=True)
class CaptionOptions:
    """Which captions a clip carries besides its plain one: in-context variants and a shifted twin."""

    reference_modes: tuple[str, ...] | None = None  # None: no variants; () would be every applicable mode
    shift_max: int = 0  # 0: no shifted twin
    shift_step: int = VAE_TEMPORAL_FACTOR
    sorted_p: float = 0.0  # share of clips whose clauses go by start frame (seeded per clip, shared by every variant)
    shift_p: float | None = None  # set: the shift is drawn here per clip and only the drawn captions are kept

    def stamp(self, spots: list[dict], **prompt_kw) -> tuple[str, dict]:
        """``(text, extra fields)`` of a clip: ``text_variants`` and, with a shift, ``caption_shift``
        = ``{"frames", "text", "variants"}`` — every frame number moved by a per-clip multiple of the step.
        With ``shift_p`` the clip keeps one caption set instead, shifted with that probability, and
        ``caption_shift_baked`` = its shift in frames (0 = plain)."""
        seed = int(prompt_kw.get("seed", 0))
        if self.sorted_p:
            prompt_kw = {**prompt_kw, "sorted_p": self.sorted_p}
        frames = 0
        if self.shift_max:
            steps = self.shift_max // self.shift_step
            frames = self.shift_step * random.Random(seed ^ 0x5A1F7).randint(1, steps)
        modes = self.reference_modes if self.reference_modes else None
        if self.shift_p is not None:
            shift = frames if self.shift_max and random.Random(seed ^ 0x5B1F7).random() < self.shift_p else 0
            extra: dict = {"caption_shift_baked": shift}
            if self.reference_modes is not None:
                variants = caption_variants(spots, modes, shift=shift, **prompt_kw)
                if variants:
                    extra["text_variants"] = variants
            return build_spots_prompt(spots, shift=shift, **prompt_kw), extra
        text = build_spots_prompt(spots, **prompt_kw)
        extra = {}
        if self.reference_modes is not None:
            variants = caption_variants(spots, modes, **prompt_kw)
            if variants:
                extra["text_variants"] = variants
        if self.shift_max:
            shifted = {"frames": frames, "text": build_spots_prompt(spots, shift=frames, **prompt_kw)}
            if self.reference_modes is not None:
                shifted["variants"] = caption_variants(spots, modes, shift=frames, **prompt_kw)
            extra["caption_shift"] = shifted
        return text, extra


def caption_options_config(cfg: DictConfig) -> CaptionOptions:
    """``prompt.reference_captions`` stamps the in-context variants (``prompt.reference_modes`` narrows them);
    ``prompt.shift: {max, step}`` adds a shifted caption twin, the shift a multiple of ``step`` in ``[step, max]``;
    ``prompt.sorted_p`` is the share of clips captioned in start-frame order; ``prompt.shift.p`` draws the shift per
    clip at stamp time (one caption set kept, shifted with that probability) instead of storing both twins."""
    pcfg = cfg.get("prompt") or {}
    modes = None
    if bool(pcfg.get("reference_captions", False)):
        modes = tuple(str(m) for m in (pcfg.get("reference_modes") or ()))
    shift = pcfg.get("shift") or {}
    shift_max = int(shift.get("max", 0))
    shift_step = int(shift.get("step", VAE_TEMPORAL_FACTOR))
    if shift_max and (shift_step <= 0 or shift_step % VAE_TEMPORAL_FACTOR or shift_max < shift_step):
        raise ValueError(f"prompt.shift needs step a positive multiple of {VAE_TEMPORAL_FACTOR} and max >= step")
    sorted_p = float(pcfg.get("sorted_p", 0.0))
    if not 0.0 <= sorted_p <= 1.0:
        raise ValueError(f"prompt.sorted_p={sorted_p} must be in [0, 1]")
    shift_p = shift.get("p")
    if shift_p is not None and not (shift_max and 0.0 <= float(shift_p) <= 1.0):
        raise ValueError(f"prompt.shift.p={shift_p} needs prompt.shift.max and a value in [0, 1]")
    return CaptionOptions(modes, shift_max, shift_step, sorted_p, None if shift_p is None else float(shift_p))


def language_config(cfg: DictConfig, default: str) -> str:
    """``language`` — which sign language the captions name. Datasets carry a default."""
    language = str(cfg.get("language", default))
    if language not in LANGUAGES:
        raise ValueError(f"language={language!r} must be one of {tuple(LANGUAGES)}")
    return language


def slowmo_config(cfg: DictConfig) -> tuple[int, str]:
    """Parse the optional ``slowmo`` block: ``(playback_speed, strategy)``."""
    from ..slowmo import STRATEGIES as SLOWMO_STRATEGIES

    sm = cfg.get("slowmo") or {}
    speed = int(sm.get("playback_speed", 1))
    strategy = str(sm.get("strategy", "bit"))
    if speed >= 2 and strategy not in SLOWMO_STRATEGIES:
        raise ValueError(f"slowmo.strategy={strategy!r} must be one of {SLOWMO_STRATEGIES}")
    if not bool(sm.get("enabled", speed >= 2)):
        speed = 1
    return speed, strategy


def read_label_set(spec) -> set[str] | None:
    """Resolve a label whitelist/blacklist spec — inline sequence or path to a newline-delimited
    file — to a set of labels, or ``None``. Relative paths anchor at the repo root, like every
    other config path."""
    if not spec:
        return None
    if isinstance(spec, (list, tuple, ListConfig)):
        return {str(label).strip() for label in spec if str(label).strip()}
    return {line.strip() for line in resolve_path(spec).read_text().splitlines() if line.strip()}


def build_clip_dataset(cfg: DictConfig, clips: list[SignClip], video_root: Path,
                       **overrides) -> ClipDataset:
    """Wrap an enumerated clip list in the runtime dataset, reading every shared config block."""
    load_cfg = cfg.get("load") or {}
    cond_strategy, num_candidates = cond_config(cfg)
    cutout_cfg = cfg.get("cutout") or {}
    slowmo_speed, slowmo_strategy = slowmo_config(cfg)
    kwargs = dict(
        clips=clips,
        video_root=video_root,
        num_frames=int(cfg.clip.num_frames),
        resolution=tuple(cfg.clip.resolution),
        load_video=bool(load_cfg.get("video", True)),
        cond_strategy=cond_strategy,
        num_candidates=num_candidates,
        cutout_dir=cutout_cfg.get("dir"),
        fill_on_miss=bool(cutout_cfg.get("fill_on_miss", False)),
        cutout_opts=dict(cutout_cfg.get("opts") or {}),
        slowmo_speed=slowmo_speed,
        slowmo_strategy=slowmo_strategy,
        clip_store=clip_store_dir(cfg),
        **cutout_fill_policy(cutout_cfg),
    )
    kwargs.update(overrides)
    return ClipDataset(**kwargs)


def cutout_fill_policy(cutout_cfg) -> dict:
    """``ClipDataset`` kwargs for what a fill on miss writes back and which face pre-pass it reads."""
    gone = [k for k in ("extend_from", "extend_held") if k in cutout_cfg]
    if gone:
        raise ValueError(f"cutout.{gone[0]}: extending cached cutouts was removed (2026-10-25); cut from scratch")
    return dict(
        cutout_persist=str(cutout_cfg.get("persist", "array")),
        cutout_faces=cutout_cfg.get("faces"),
    )
