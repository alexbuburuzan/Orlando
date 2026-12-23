"""Sign-dictionary demonstrations: one flat mp4 per coded gloss id, already signed slowly.

The gloss span is *inferred* from pixel motion, not annotated — a heuristic.
"""

from __future__ import annotations

import json
import logging
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig

from ...utils.paths import resolve_path
from ..schema import SignClip
from .clip_dataset import ClipDataset
from .common import (
    build_clip_dataset,
    caption_map_config,
    caption_options_config,
    language_config,
    make_spot,
    prompt_version_config,
    read_label_set,
    spot_fields,
)

_LOG = logging.getLogger(__name__)

FPS_RANGE = (10.0, 60.0)   # outside this the container metadata is junk (200, 1000 seen)
DEFAULT_FPS = 25.0

SPAN_RULE = 3           # bump on any change below; the cached index is keyed on it
PROBE_SIZE = 96         # motion is measured on a thumbnail; the camera is static
MIN_LIT_MEAN = 16.0     # below this the frame is a fade-in black, not a dim studio
MIN_LIT_FRAC = 0.5      # ...and so is anything this far under the entry's own typical brightness
MOTION_FRAC = 0.15      # active when the smoothed frame-diff clears this share of the peak
MOTION_PAD = 2          # the sign starts just before the diff does
SMOOTH = 5


@dataclass(frozen=True)
class DictionarySource:
    """What differs between two dictionaries. Root, video dir and index path come from the YAML."""

    name: str
    language: str


def _lit_bounds(bright) -> tuple[int, int]:
    """First and last frame that is lit — fade-ins open on black and dim through the fade.

    Measured against the entry's own median, never its max: signing changes overall brightness, so
    a max-relative gate throws away most of a normally-lit entry.
    """
    floor = max(MIN_LIT_MEAN, MIN_LIT_FRAC * float(np.median(bright)))
    lit = np.flatnonzero(bright >= floor)
    return (0, len(bright)) if not len(lit) else (int(lit[0]), int(lit[-1]) + 1)


def active_span(gray) -> tuple[int, int, int, int]:
    """``(lit_start, lit_end, span_start, span_end)``, both half-open.

    The lit range is the usable part of the entry — windows are clamped to it, so a fade never
    reaches the model. Inside it, the span runs from the first motion burst to the last: a
    dictionary entry opens and closes on a static rest pose, and many entries sign the gloss twice.
    """
    bright = gray.reshape(len(gray), -1).mean(1)
    lo, hi = _lit_bounds(bright)
    if hi - lo < SMOOTH:      # 'same' pads a shorter signal out to the kernel width
        return lo, hi, lo, hi
    d = np.abs(np.diff(gray[lo:hi], axis=0)).reshape(hi - lo - 1, -1).mean(1)
    d = np.convolve(d, np.ones(SMOOTH) / SMOOTH, mode="same")
    on = np.flatnonzero(d >= MOTION_FRAC * (d.max() or 1.0))
    if not len(on):
        return lo, hi, lo, hi
    return (lo, hi,
            max(lo, lo + int(on[0]) - MOTION_PAD),
            min(hi, lo + int(on[-1]) + 2 + MOTION_PAD))


def scan_videos(video_dir: Path, index_path: Path, workers: int = 16) -> dict[str, list]:
    """``gloss -> [frames, h, w, fps, lit_start, lit_end, span_start, span_end]``, cached.

    The cache hits only on an exact gloss-set match at the current ``SPAN_RULE``, so retuning the
    span constants or swapping one entry for another forces the rescan (NFS-bound, tens of
    minutes); a count check alone would not. Unreadable entries are stored as ``null`` and count.
    """
    paths = sorted(video_dir.glob("*.mp4"))
    stems = {p.stem for p in paths}
    if index_path.exists():
        try:
            cached = json.loads(index_path.read_text())
        except ValueError:  # a scan killed mid-write must cost a rescan, not every later build
            _LOG.warning("dictionary: %s is corrupt, rescanning", index_path)
            cached = {}
        entries = cached.get("entries") if isinstance(cached, dict) else None
        if entries is not None and cached.get("rule") == SPAN_RULE and set(entries) == stems:
            return {g: meta for g, meta in entries.items() if meta}

    def probe(path: Path):
        import decord  # type: ignore

        try:
            reader = decord.VideoReader(str(path), num_threads=1)
            h, w = reader[0].shape[:2]
            fps = float(reader.get_avg_fps())
            thumbs = decord.VideoReader(str(path), num_threads=1,
                                        width=PROBE_SIZE, height=PROBE_SIZE)
            gray = thumbs[:].asnumpy().astype(np.float32).mean(-1)
        except Exception as exc:  # noqa: BLE001 -- a corrupt entry must not kill the scan
            _LOG.warning("dictionary: unreadable %s (%s)", path.name, type(exc).__name__)
            return path.stem, None
        lo, hi, a, b = active_span(gray)
        return path.stem, [len(reader), int(h), int(w), fps, lo, hi, a, b]

    _LOG.info("dictionary: scanning %d videos -> %s", len(paths), index_path)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        index = dict(pool.map(probe, paths))
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps({"rule": SPAN_RULE, "entries": index}))
    return {g: meta for g, meta in index.items() if meta}


def window_for(usable: tuple[int, int], num_frames: int, span: tuple[int, int]) -> tuple[int, int]:
    """The window centred on the active span and clamped inside ``usable``, the entry's lit range.

    Clamping here is what keeps fade frames out: they are dropped before the window exists, rather
    than left for the matte to catch downstream.
    """
    u0, u1 = usable
    a, b = span
    start = min(max(u0, a + (b - a - num_frames) // 2), max(u0, u1 - num_frames))
    return start, min(u1, start + num_frames)


def centre_square(height: int, width: int) -> list[int]:
    """Largest centred square in source pixels — these entries frame the signer centrally."""
    side = min(height, width)
    x0, y0 = (width - side) // 2, (height - side) // 2
    return [x0, y0, x0 + side, y0 + side]


def build(cfg: DictConfig, split: str, src: DictionarySource) -> ClipDataset:
    if int((cfg.get("slowmo") or {}).get("playback_speed", 1)) > 1:
        raise ValueError(f"{src.name} demonstrations are already slow; slowmo is not supported")
    if split != "train":
        raise RuntimeError(
            f"{src.name} has no {split!r} split: the dictionary is unsplit, so every gloss is in "
            "train. Hold glosses out with filter.exclude_glosses if you need an eval set."
        )

    root = resolve_path(cfg.root)
    video_dir = root / cfg.video_dir
    num_frames = int(cfg.clip.num_frames)
    index = scan_videos(video_dir, root / cfg.get("frame_index", "derived/dictionary_frames.json"))
    # A second tree folded into this same dataset, for the words the primary one lacks. Its own
    # index file, so adding it never invalidates the primary scan (tens of NFS-bound minutes).
    sup_cfg = cfg.get("supplement") or {}
    sup_dir, sup_index = None, {}
    sup_mouthing = bool(sup_cfg.get("mouthing", True))
    if sup_cfg.get("enabled", False):
        sup_dir = resolve_path(sup_cfg["video_dir"])
        raw = scan_videos(sup_dir, resolve_path(sup_cfg["frame_index"]))
        # Exact ids, as filter.label_whitelist matches: `show` is a different entry from
        # `s_008_038_000_show`, so the two trees' schemes are disjoint and nothing is shadowed.
        sup_index = {g: m for g, m in raw.items() if g not in index}
        _LOG.info("dictionary: supplement adds %d of %d entries the primary tree lacks",
                  len(sup_index), len(raw))

    filter_cfg = cfg.get("filter") or {}
    excluded = read_label_set(filter_cfg.get("exclude_glosses")) or set()
    sizes = filter_cfg.get("source_sizes")
    whitelist = read_label_set(filter_cfg.get("label_whitelist"))
    min_frames = int(filter_cfg.get("min_frames", 0))

    def keep_glosses(idx: dict[str, list]) -> list[str]:
        out = sorted(set(idx) - excluded)
        if sizes:
            want = {tuple(int(v) for v in s) for s in sizes}
            out = [g for g in out if tuple(idx[g][1:3]) in want]
        if whitelist:
            # Exact gloss ids: the numeric suffix marks a *different* sign, so matching the base
            # word (abashed vs a_001_008_001_abashed) would pull in unrelated signs.
            out = [g for g in out if g in whitelist]
        if min_frames:
            # Usable length, not container length: unlit frames are not available to a window.
            out = [g for g in out if idx[g][5] - idx[g][4] >= min_frames]
        return out

    # (gloss, metadata, tree, mouthing) — the supplement is the same corpus, so it takes the same
    # name; what can differ is whether its demonstrators mouth (signbank's do not).
    items = [(g, index[g], video_dir, True) for g in keep_glosses(index)]
    items += [(g, sup_index[g], sup_dir, sup_mouthing) for g in keep_glosses(sup_index)]
    if not items:
        raise RuntimeError(
            f"no {src.name} glosses left: {len(index)} scanned, {len(excluded)} excluded")

    prompt_version = prompt_version_config(cfg)
    language = language_config(cfg, src.language)
    caption_map = caption_map_config(cfg)
    captions = caption_options_config(cfg)
    clips: list[SignClip] = []
    truncated = 0
    for gloss, meta, tree, mouthing in items:
        _, height, width, fps, lit_start, lit_end, span_start, span_end = meta
        if not FPS_RANGE[0] <= fps <= FPS_RANGE[1]:
            fps = DEFAULT_FPS      # junk container metadata; prompts quote seconds off this
        start, end = window_for((int(lit_start), int(lit_end)), num_frames,
                                (int(span_start), int(span_end)))
        truncated += int(span_end - span_start > num_frames)
        spot_start = max(0, int(span_start) - start)
        spot_end = max(spot_start, min(end - start, int(span_end) - start) - 1)
        # One spot, but the same record the packed spottings path writes; no slowmo, so window
        # coords are output coords.
        spots = [make_spot(gloss, spot_start, spot_end, caption_map=caption_map)]
        text, caption_extra = captions.stamp(spots, style="dictionary", version=prompt_version, language=language,
                                             seed=zlib.crc32(gloss.encode()), mouthing=mouthing)
        clips.append(
            SignClip(
                # Namespaced: the two dictionaries share 61 gloss ids, and a bare id would collide
                # in a mixture, in the latent store and in the cutout cache.
                clip_id=f"{src.name}-{gloss}",
                dataset=src.name,
                video_path=(f"{tree.relative_to(root)}/{gloss}.mp4"
                            if tree.is_relative_to(root) else str(tree / f"{gloss}.mp4")),
                start_frame=start,
                end_frame=end,
                fps=float(fps),
                text=text,
                extra={
                    # Window-relative and inclusive, as the spottings corpora — here from the
                    # motion span.
                    **spot_fields(spots),
                    "cond_seed": int(zlib.crc32(gloss.encode())),
                    "crop": centre_square(int(height), int(width)),
                    "source_size": [int(height), int(width)],
                    "slowmo_speed": 1,
                    # The supplement tree (signbank) is the same corpus, but references may exclude it.
                    "supplement": tree is sup_dir,
                    **caption_extra,
                },
            )
        )

    limit = filter_cfg.get("limit")
    if limit:
        clips = clips[: int(limit)]
    _LOG.info("%s: %d clips (%d scanned, %d whose signing spans more than %d frames and are "
              "centre-truncated)", src.name, len(clips), len(index), truncated, num_frames)
    return build_clip_dataset(cfg, clips, root)
