# Modified for Orlando from LTX-2.x (Lightricks, https://github.com/Lightricks/LTX-2); see LICENSE.md, Section 3.
import functools
import itertools
import json
import math
import multiprocessing
import os
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange
from torch import Tensor
from torch.utils.data import Dataset, Sampler, default_collate

from ltx_core.conditioning.types.in_context_reference_cond import reference_time_bounds, warp_time_bounds
from ltx_trainer import logger
from ltx_trainer.bg_tokens import PriorRule, load_faces, prior_tokens

ICL_KEY_PREFIX = "icl_"  # conditions/ keys of the in-context caption variants
REF_INDEX_NAME = "index.json"
REF_KEY_STRIP = str.maketrans("/:^'", "____")  # signfuse's reference-key sanitising (references._KEY_STRIP)
SIBLING_CACHE_NAME = ".sibling_bg_cache.json"
META_CACHE_NAME = ".sample_meta_cache.json"
SCAN_SERIAL_BELOW = 256  # fewer files than this: read in-process
SCAN_PROCS = 32  # per-clip scans: torch.load is CPU-bound under the GIL (threads stop at ~4 ms/file), processes scale
SIBLING_BG_MAX_DIST = 4.0  # corner-latent L2: same cutout colour ~0.4, different ~16
SIBLING_FACE_MIN = 0.5  # signer ArcFace cosine for two clips to be the same signer (signfuse pipeline.ID_MIN)
PALETTE_BG_NAMES = {"gray", "green", "orange", "purple", "teal", "cyan"}  # signfuse BG_COLOURS + LEGACY_COLOURS
# SignBank videos (signfuse's bsldict "supplement" tree): evaluation only, never a training clip or reference.
SIGNBANK_IDS = frozenset((Path(__file__).parent / "signbank_ids.txt").read_text().split())


def _is_signbank_clip(path: Path) -> bool:
    """A SignBank dictionary clip: ``signbank-<id>.pt`` (legacy) or signfuse's ``<id>/bsldict-<id>.pt`` supplement."""
    return path.stem.startswith("signbank-") or (path.stem.startswith("bsldict-") and path.parent.name in SIGNBANK_IDS)


_WINDOW_NAME = re.compile(r"_(\d+)_(\d+)$")


def _window_bounds(rel_path: Path) -> tuple[int, int] | None:
    """Source-frame ``(start, end)`` of a windows-CSV clip from its ``<video>_<start>_<end>`` stem, else None."""
    m = _WINDOW_NAME.search(rel_path.stem)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _window_unit(rel_path: Path) -> str:
    """The source a window's frame numbers count in: its stem without ``_<start>_<end>`` (a YouTube video directory
    holds several segments, each numbered from 0; a BOBSL episode is one)."""
    m = _WINDOW_NAME.search(rel_path.stem)
    return rel_path.stem[: m.start()] if m else rel_path.stem


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _keep_out_bounds(window: tuple[int, int] | None, latents: dict) -> tuple[int, int] | None:
    """Source frames no sibling keyframe may come from: the window widened to every captioned sign's whole span."""
    if window is None:
        return None
    spans = latents.get("gloss_frame_spans_full", latents.get("gloss_frame_spans"))
    if spans is None:
        return window
    pixel_last = (int(latents["num_frames"]) - 1) * 8  # causal 8x VAE: F latent frames hold 8(F-1)+1 pixel frames
    per_pixel = (window[1] - window[0]) / max(1, pixel_last)
    lo, hi = window
    for s, e in json.loads(spans) if isinstance(spans, str) else spans:
        lo = min(lo, window[0] + math.floor(int(s) * per_pixel))
        hi = max(hi, window[0] + math.ceil(int(e) * per_pixel))
    return lo, hi


@dataclass(frozen=True)
class FaceOptions:
    """In-context mouthing references: ``select_mouth_refs.py``'s list and the ``encode_face_refs.py`` store."""

    pairing_file: str
    root: str  # holds face_latents/<word>/<key>.pt
    p: float = 1.0  # probability that an in-context draw also carries its face references


@dataclass(frozen=True)
class FaceSlot:
    gloss: int  # index of the mouthed spot among the clip's glosses
    peak_px: float  # the target's mouthing peak, window pixel frames
    crop_box: tuple[float, float, float, float]  # the target's face crop box, pixels
    picks: tuple[str, ...]  # face_latents/ paths, best first


@dataclass(frozen=True)
class InContextOptions:
    """How references are drawn for a clip; ``root`` defaults to ``<data root>/ref_latents``."""

    reference_p: float = 0.5  # share of all clips per epoch served with the placeholder caption + references
    dict_p: float = 0.5
    reference_spots: str = "extra"  # "extra": only non-target spots get a reference; "all": every spot does
    drop_first_latent: bool = True
    max_ref_frames: int | None = 24  # cap on appended latent frames per clip; a draw over it trains text-only
    root: str | None = None
    dict_source: str = "bsldict"
    temporal_factor: int = 8
    pairing: str = "label"  # "label": a random same-label reference; "counterfactual": a draw from the spot's list
    pairing_file: str | None = None  # select_refs.py's counterfactual_refs.json, read under pairing "counterfactual"
    faces: FaceOptions | None = None
    sibling_buckets: bool = False  # batch rows with and without a sibling keyframe apart (keyframe_outside_only)


@dataclass(frozen=True)
class RefEntry:
    path: str  # relative to the reference root
    gloss: str
    source: str
    video_id: str
    frames: int  # stored latent frames (before dropping latent 0)
    score: float


@dataclass(frozen=True)
class ICLItem:
    """A dataset index with its in-context draw: the placeholder caption and one reference path per slot."""

    clip: int
    refs: tuple[str, ...]
    faces: tuple[tuple[int, str], ...] = ()  # (face slot index, face_latents/ path)


# Constants for precomputed data directories
PRECOMPUTED_DIR_NAME = ".precomputed"


class DummyDataset(Dataset):
    """Produce random latents and prompt embeddings. For minimal demonstration and benchmarking purposes"""

    def __init__(
        self,
        width: int = 1024,
        height: int = 1024,
        num_frames: int = 25,
        fps: int = 24,
        dataset_length: int = 200,
        latent_dim: int = 128,
        latent_spatial_compression_ratio: int = 32,
        latent_temporal_compression_ratio: int = 8,
        prompt_embed_dim: int = 4096,
        prompt_sequence_length: int = 256,
    ) -> None:
        if width % 32 != 0:
            raise ValueError(f"Width must be divisible by 32, got {width=}")

        if height % 32 != 0:
            raise ValueError(f"Height must be divisible by 32, got {height=}")

        if num_frames % 8 != 1:
            raise ValueError(f"Number of frames must have a remainder of 1 when divided by 8, got {num_frames=}")

        self.width = width
        self.height = height
        self.num_frames = num_frames
        self.fps = fps
        self.dataset_length = dataset_length
        self.latent_dim = latent_dim
        self.num_latent_frames = (num_frames - 1) // latent_temporal_compression_ratio + 1
        self.latent_height = height // latent_spatial_compression_ratio
        self.latent_width = width // latent_spatial_compression_ratio
        self.latent_sequence_length = self.num_latent_frames * self.latent_height * self.latent_width
        self.prompt_embed_dim = prompt_embed_dim
        self.prompt_sequence_length = prompt_sequence_length

    def __len__(self) -> int:
        return self.dataset_length

    def __getitem__(self, idx: int) -> dict[str, dict[str, Tensor]]:
        return {
            "latent_conditions": {
                "latents": torch.randn(
                    self.latent_dim,
                    self.num_latent_frames,
                    self.latent_height,
                    self.latent_width,
                ),
                "num_frames": self.num_latent_frames,
                "height": self.latent_height,
                "width": self.latent_width,
                "fps": self.fps,
            },
            "text_conditions": {
                "video_prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),
                "audio_prompt_embeds": torch.randn(
                    self.prompt_sequence_length,
                    self.prompt_embed_dim,
                ),
                "prompt_attention_mask": torch.ones(
                    self.prompt_sequence_length,
                    dtype=torch.bool,
                ),
            },
        }


_DROPPED_KEYS: set[str] = set()


def collate_shared_keys(batch: list) -> object:
    """``default_collate`` over the keys every row has: a key some rows lack (optional per-file metadata) is
    dropped with a one-time warning instead of failing the whole run with a KeyError."""
    if isinstance(batch[0], dict):
        shared = set(batch[0]).intersection(*batch[1:])
        for key in set().union(*batch) - shared - _DROPPED_KEYS:
            _DROPPED_KEYS.add(key)
            have = sum(key in row for row in batch)
            logger.warning(f"collate: dropping '{key}', present in only {have}/{len(batch)} rows of a batch")
        return {k: collate_shared_keys([row[k] for row in batch]) for k in batch[0] if k in shared}
    return default_collate(batch)


# Smoke tests only: the probability that SafeItems treats a load attempt as failed, to exercise the retry and drop.
DEBUG_BAD_P = float(os.environ.get("LTX_DEBUG_BAD_P", "0"))
_COUNTS = {"items": 0, "bad": 0}  # per process


def _warn_bad(message: str) -> None:
    """One dropped clip, logged; after the first 20 in a process only every 100th."""
    _COUNTS["bad"] += 1
    n = _COUNTS["bad"]
    if n <= 20 or n % 100 == 0:
        logger.warning(f"⚠️ Bad sample dropped ({n} in this process): {message}")


def _nonfinite_keys(row: dict, prefix: str = "") -> list[str]:
    out = []
    for key, value in row.items():
        if isinstance(value, dict):
            out += _nonfinite_keys(value, f"{prefix}{key}.")
        elif isinstance(value, Tensor) and value.is_floating_point() and not bool(torch.isfinite(value).all()):
            out.append(f"{prefix}{key}")
    return out


class SafeItems(Dataset):
    """A dataset view where one broken clip never stops a run: an item that fails to load twice (the retry covers a
    transient filesystem error) or holds a non-finite float tensor comes back as None, and ``collate_safe`` drops it
    from its batch."""

    def __init__(self, dataset: Dataset, kill_worker_at: int = 0) -> None:
        self.dataset = dataset
        self.kill_worker_at = kill_worker_at  # smoke tests only: a worker exits at its n-th item (loader rebuild)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, item: object) -> dict | None:
        _COUNTS["items"] += 1
        if self.kill_worker_at and _COUNTS["items"] == self.kill_worker_at and torch.utils.data.get_worker_info():
            os._exit(1)
        for attempt in range(2):
            try:
                if DEBUG_BAD_P and random.random() < DEBUG_BAD_P:
                    raise OSError("LTX_DEBUG_BAD_P test failure")
                row = self.dataset[item]
                break
            except Exception as e:
                error = e
                if attempt == 0:
                    time.sleep(1.0)
        else:
            _warn_bad(f"item {item} failed to load twice ({type(error).__name__}: {error})")
            return None
        bad = _nonfinite_keys(row)
        if bad:
            _warn_bad(f"clip {row.get('idx', item)} has non-finite values in {bad}")
            return None
        return row


def _signature(x: object) -> object:
    """A row's structure: nested keys, tensor shapes and dtypes (what has to agree for the rows to stack)."""
    if isinstance(x, dict):
        return tuple(sorted((k, _signature(v)) for k, v in x.items()))
    if isinstance(x, Tensor):
        return (tuple(x.shape), x.dtype)
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(_signature(v) for v in x))
    return "number" if isinstance(x, (int, float, bool)) else type(x).__name__


def collate_safe(batch: list) -> object:
    """The training collate: drops the rows ``SafeItems`` gave up on (None) and the rows whose keys or tensor shapes
    differ from the batch's most common structure, then ``collate_shared_keys`` over the rest. None when no row is
    usable; the trainer then draws the next batch."""
    rows = [row for row in batch if row is not None]
    if rows:
        signatures = [_signature(row) for row in rows]
        common = Counter(signatures).most_common(1)[0][0]
        if any(s != common for s in signatures):
            odd = [row.get("idx") for row, s in zip(rows, signatures, strict=True) if s != common]
            _warn_bad(f"clips {odd} differ in keys or tensor shapes from the rest of their batch")
            rows = [row for row, s in zip(rows, signatures, strict=True) if s == common]
    if not rows:
        return None
    try:
        return collate_shared_keys(rows)
    except Exception as e:
        _warn_bad(f"collate failed for clips {[row.get('idx') for row in rows]} ({type(e).__name__}: {e})")
        return None


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _as_tensor(values: list | None) -> Tensor | None:
    return None if values is None else torch.tensor(values)


def _read_meta_fields(path: Path) -> list:
    """The fields SampleMeta needs, as stored: [dataset, glosses, gloss_targets, gloss_aux, spans, num_frames]."""
    d = _load(path)
    spans = d.get("gloss_frame_spans_full", d.get("gloss_frame_spans"))
    num_frames = int(d["num_frames"]) if "num_frames" in d else None
    return [d.get("dataset", "default"), d.get("glosses"), d.get("gloss_targets"), d.get("gloss_aux"), spans,
            num_frames]


def _read_sibling_fields(path: Path) -> list:
    """[background signature, palette name, unit face mean] from one read; tensors as lists for the process pool."""
    d = _load(path)
    sig, face = PrecomputedDataset._signature_of(d), PrecomputedDataset._face_of(d)
    name = PrecomputedDataset._name_of(d)
    return [None if sig is None else sig.tolist(), name, None if face is None else face.tolist()]


class PrecomputedDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        data_sources: dict[str, str] | list[str] | None = None,
        sibling_cond_frames: bool = False,
        clip_list: str | Path | Sequence[str] | None = None,
        in_context: InContextOptions | None = None,
        caption_shift_p: float = 0.0,
        bg_masks: bool = False,
        bg_prior: PriorRule | None = None,
    ) -> None:
        """
        Generic dataset for loading precomputed data from multiple sources.
        Args:
            data_root: Root directory containing preprocessed data
            data_sources: Either:
              - Dict mapping directory names to output keys
              - List of directory names (keys will equal values)
              - None (defaults to ["latents", "conditions"])
            sibling_cond_frames: Also load one `cond_latents` frame from a random OTHER clip in the
              same primary subdirectory (video id) — see `_load_sibling_cond_latent`.
            clip_list: Keep only these primary-source files (paths relative to its directory): a file
              with one path per line ('#' comments allowed) or the paths themselves.
            in_context: Serve `ICLItem` indices — append gloss references from the reference store and
              swap in the matching caption variant (see `InContextBatchSampler`).
            caption_shift_p: Per-sample probability of serving the stored shifted caption (`shift_*` keys)
              and stamping its `shift_frames` as `caption_shift`; 0 on every sample otherwise.
            bg_masks: Attach each clip's precomputed signer-token footprint (`<data_root>/bg_masks/<rel>`, written
              by `scripts/bg_token_masks.py`) as `bg_mask` [H, W] + `bg_mask_valid`, and with `sibling_cond_frames`
              the sibling keyframe's own clip footprint as `sibling_bg_mask`. A clip without a mask file gets an
              all-True mask with `bg_mask_valid` False (nothing dropped).
            bg_prior: With `bg_masks`, serve the face-registered reach prior instead (`ltx_trainer.bg_tokens`), placed
              by each clip's frame-0 face box from `<data_root>/bg_faces`; a clip without an entry keeps every token.
        Example:
            # Standard mode (list)
            dataset = PrecomputedDataset("data/", ["latents", "conditions"])
            # Standard mode (dict)
            dataset = PrecomputedDataset("data/", {"latents": "latent_conditions", "conditions": "text_conditions"})
            # IC-LoRA mode
            dataset = PrecomputedDataset("data/", ["latents", "conditions", "reference_latents"])
        Note:
            Latents are always returned in non-patchified format [C, F, H, W].
            Legacy patchified format [seq_len, C] is automatically converted.
        """
        super().__init__()

        self.data_root = self._setup_data_root(data_root)
        self.data_sources = self._normalize_data_sources(data_sources)
        self.source_paths = self._setup_source_paths()
        self._primary_dir_name = "latents" if "latents" in self.data_sources else next(iter(self.data_sources))
        self._clip_filter = self._read_clip_list(clip_list)
        self.sample_files = self._discover_samples()
        self._validate_setup()
        self._sibling_groups = self._build_sibling_groups() if sibling_cond_frames else None
        self._windows = [_window_bounds(p) for p in self._primary_rel_paths] if sibling_cond_frames else None
        self._window_units = [_window_unit(p) for p in self._primary_rel_paths] if sibling_cond_frames else None
        self.in_context = in_context
        self.caption_shift_p = caption_shift_p
        self._bg_mask_dir = self.data_root / "bg_masks" if bg_masks else None
        self._bg_prior = bg_prior if bg_masks else None
        self._bg_faces = load_faces(self.data_root) if self._bg_prior is not None else None
        if self._bg_faces is not None:
            have = [self._bg_faces.get(str(r)) for r in self._primary_rel_paths]
            logger.info(
                f"bg_drop prior (support >= {bg_prior.k}{', mirrored' if bg_prior.mirror else ''}): "
                f"{sum(f is not None for f in have)}/{len(have)} clips have a face entry, "
                f"{sum(f is not None and f['box'] is None for f in have)} of them without a face (all tokens kept)"
            )
        self.reference_index: ReferenceIndex | None = None
        if in_context is not None:
            root = Path(in_context.root).expanduser() if in_context.root else self.data_root / "ref_latents"
            self.reference_index = ReferenceIndex.load(root, in_context.dict_source)
            if in_context.pairing == "counterfactual" and not in_context.pairing_file:
                raise ValueError("in_context pairing 'counterfactual' needs pairing_file")
        self._meta: list[SampleMeta] | None = None
        self._cf_pools: list[list[tuple[RefEntry, ...]]] | None = None
        self._face_pools: list[list[FaceSlot]] | None = None

    @staticmethod
    def _setup_data_root(data_root: str) -> Path:
        """Setup and validate the data root directory."""
        data_root = Path(data_root).expanduser().resolve()

        if not data_root.exists():
            raise FileNotFoundError(f"Data root directory does not exist: {data_root}")

        # If the given path is the dataset root, use the precomputed subdirectory
        if (data_root / PRECOMPUTED_DIR_NAME).exists():
            data_root = data_root / PRECOMPUTED_DIR_NAME

        return data_root

    @staticmethod
    def _read_clip_list(clip_list: str | Path | Sequence[str] | None) -> set[str] | None:
        """Relative primary-source paths to keep, or None for no filtering."""
        if clip_list is None:
            return None
        if isinstance(clip_list, (str, Path)):
            lines = Path(clip_list).expanduser().read_text().splitlines()
            clip_list = [line.split("\t")[0].strip() for line in lines if line.strip() and not line.startswith("#")]
        return set(clip_list)

    @staticmethod
    def _normalize_data_sources(data_sources: dict[str, str] | list[str] | None) -> dict[str, str]:
        """Normalize data_sources input to a consistent dict format."""
        if data_sources is None:
            # Default sources
            return {"latents": "latent_conditions", "conditions": "text_conditions"}
        elif isinstance(data_sources, list):
            # Convert list to dict where keys equal values
            return {source: source for source in data_sources}
        elif isinstance(data_sources, dict):
            return data_sources.copy()
        else:
            raise TypeError(f"data_sources must be dict, list, or None, got {type(data_sources)}")

    def _setup_source_paths(self) -> dict[str, Path]:
        """Map data source names to their actual directory paths."""
        source_paths = {}

        for dir_name in self.data_sources:
            source_path = self.data_root / dir_name
            source_paths[dir_name] = source_path

            # Check that all sources exist.
            if not source_path.exists():
                raise FileNotFoundError(f"Required {dir_name} directory does not exist: {source_path}")

        return source_paths

    def _discover_samples(self) -> dict[str, list[Path]]:
        """Discover all valid sample files across all data sources.
        Uses a fast two-pass approach: first globs all sources in parallel to build
        full-path sets in memory, then checks expected paths via set membership.
        This avoids O(N * num_sources) stat calls on networked filesystems while
        correctly handling path remapping (e.g. latent_X.pt -> condition_X.pt).
        """
        if not self.data_sources:
            raise ValueError("No data sources configured")

        data_key = self._primary_dir_name
        data_path = self.source_paths[data_key]

        # Pass 1: Glob all sources in parallel, build full-path sets
        def _glob_source(dir_name: str) -> tuple[list[Path], set[str]]:
            source_path = self.source_paths[dir_name]
            paths = list(source_path.glob("**/*.pt"))
            path_set = {str(p) for p in paths}
            return paths, path_set

        with ThreadPoolExecutor(max_workers=len(self.data_sources)) as executor:
            glob_results = dict(
                zip(
                    self.data_sources.keys(),
                    executor.map(_glob_source, self.data_sources.keys()),
                    strict=True,
                )
            )

        # Get primary source files (cached from glob, no second scan)
        data_files, _ = glob_results[data_key]
        if not data_files:
            raise ValueError(f"No data files found in {data_path}")
        data_files.sort()
        if self._clip_filter is not None:
            data_files = [f for f in data_files if str(f.relative_to(data_path)) in self._clip_filter]
            if len(data_files) < len(self._clip_filter):
                logger.warning(
                    f"clip_list: {len(self._clip_filter) - len(data_files)} listed clips not found under {data_path}"
                )
            logger.info(f"clip_list keeps {len(data_files)} of the clips under {data_path}")
        n_all = len(data_files)
        data_files = [f for f in data_files if not _is_signbank_clip(f)]
        if len(data_files) < n_all:
            logger.info(f"Dropped {n_all - len(data_files)} SignBank clips under {data_path} (evaluation only)")

        # Build path sets for non-primary sources
        other_path_sets = {
            dir_name: path_set for dir_name, (_, path_set) in glob_results.items() if dir_name != data_key
        }

        # Pass 2: For each primary file, check if expected paths exist in other sources' sets
        sample_files: dict[str, list[Path]] = {output_key: [] for output_key in self.data_sources.values()}
        valid_count = 0

        for data_file in data_files:
            rel_path = data_file.relative_to(data_path)

            # Check all other sources via set lookup (O(1) per source, no stat calls)
            all_exist = True
            for dir_name, path_set in other_path_sets.items():
                expected = self._get_expected_file_path(dir_name, data_file, rel_path)
                if str(expected) not in path_set:
                    logger.debug(f"Skipping {data_file.name}: no matching {dir_name} file at {expected}")
                    all_exist = False
                    break

            if all_exist:
                self._fill_sample_data_files(data_file, rel_path, sample_files)
                valid_count += 1

        skipped = len(data_files) - valid_count
        if skipped > 0:
            logger.info(f"Skipped {skipped} invalid samples from {len(data_files)} total")

        return sample_files

    def _get_expected_file_path(self, dir_name: str, data_file: Path, rel_path: Path) -> Path:
        """Get the expected file path for a given data source."""
        source_path = self.source_paths[dir_name]

        # For conditions, handle legacy naming where latent_X.pt maps to condition_X.pt
        if dir_name == "conditions" and data_file.name.startswith("latent_"):
            return source_path / f"condition_{data_file.stem[7:]}.pt"

        return source_path / rel_path

    def _fill_sample_data_files(self, data_file: Path, rel_path: Path, sample_files: dict[str, list[Path]]) -> None:
        """Add a valid sample to the sample_files tracking."""
        for dir_name, output_key in self.data_sources.items():
            expected_path = self._get_expected_file_path(dir_name, data_file, rel_path)
            sample_files[output_key].append(expected_path.relative_to(self.source_paths[dir_name]))

    def _validate_setup(self) -> None:
        """Validate that the dataset setup is correct."""
        sample_counts = {key: len(files) for key, files in self.sample_files.items()}
        if not sample_counts or all(count == 0 for count in sample_counts.values()):
            raise ValueError(
                f"No valid samples found in {self.data_root} - all configured data sources "
                f"({list(self.data_sources)}) must have matching files (per-source counts: {sample_counts})"
            )

        # Verify all output keys have the same number of samples
        if len(set(sample_counts.values())) > 1:
            raise ValueError(f"Mismatched sample counts across sources: {sample_counts}")

    @property
    def _primary_key(self) -> str:
        """Output key the primary source (usually `latents`) is exposed under."""
        return self.data_sources[self._primary_dir_name]

    @property
    def _primary_rel_paths(self) -> list[Path]:
        """Per-sample path of the primary source's file, relative to its directory."""
        return self.sample_files[self._primary_key]

    def rel_path(self, index: int) -> str:
        """Primary-source file of one sample, relative to its directory (the clip's identity)."""
        return str(self._primary_rel_paths[index])

    def _load_primary(self, index: int) -> dict:
        """mmap the primary `.pt` of one sample — only the fields actually read are paged in."""
        path = self.source_paths[self._primary_dir_name] / self._primary_rel_paths[index]
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    def _bg_mask(self, index: int, grid: tuple[int, int]) -> tuple[Tensor, bool]:
        """One clip's kept tokens ``[H, W]`` bool (footprint file or prior) and whether it has them (else all True)."""
        if self._bg_faces is not None:
            face = self._bg_faces.get(self.rel_path(index))
            if face is None:
                return torch.ones(grid, dtype=torch.bool), False
            if grid[0] != grid[1]:
                raise ValueError(f"the reach prior needs a square latent grid, got {tuple(grid)}")
            rule = self._bg_prior
            return torch.from_numpy(prior_tokens(face, rule.k, rule.mirror, rule.min_score, size=32 * grid[0])), True
        path = self._bg_mask_dir / self._primary_rel_paths[index]
        if not path.exists():
            return torch.ones(grid, dtype=torch.bool), False
        mask = torch.load(path, map_location="cpu", weights_only=True)["mask"]
        if tuple(mask.shape) != tuple(grid):
            raise ValueError(f"{path}: mask {tuple(mask.shape)} vs latent grid {tuple(grid)}")
        return mask, True

    def _primary_path(self, index: int) -> Path:
        return self.source_paths[self._primary_dir_name] / self._primary_rel_paths[index]

    def _scan(self, fn: Callable[[Path], list], indices: Sequence[int]) -> list:
        """``fn`` over the primary files of ``indices`` in worker processes (results are plain Python, no tensors)."""
        paths = [self._primary_path(i) for i in indices]
        if len(paths) < SCAN_SERIAL_BELOW:
            return [fn(path) for path in paths]
        workers = min(SCAN_PROCS, len(os.sched_getaffinity(0)), math.ceil(len(paths) / 64))
        # spawn, not fork: the trainer holds CUDA/NCCL threads, and a forked child can deadlock on their locks
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            return list(executor.map(fn, paths, chunksize=64))

    @staticmethod
    def _signature_of(d: dict) -> Tensor | None:
        """Mean corner cell of the first stored candidate frame ``[C]``: the clip's background colour."""
        cond = d.get("cond_latents")
        if cond is None or cond.shape[0] == 0:
            return None
        frame = cond[0, :, 0]  # [C, H, W]
        return torch.stack([frame[:, 0, 0], frame[:, 0, -1], frame[:, -1, 0], frame[:, -1, -1]]).float().mean(0)

    @staticmethod
    def _name_of(d: dict) -> str | None:
        """The stamped `bg_colour` palette name, or None when absent, unknown or a per-clip source colour."""
        name = d.get("bg_colour")
        return name if isinstance(name, str) and name in PALETTE_BG_NAMES else None

    @staticmethod
    def _face_of(d: dict) -> Tensor | None:
        """The stamped signer ArcFace mean ``[512]``, unit length, or None when the clip has none."""
        face = d.get("face_mean")
        return None if face is None else torch.nn.functional.normalize(face.float(), dim=0)


    @staticmethod
    def _face_labels(faces: list[Tensor | None]) -> list[int | None]:
        """Same-signer clusters within one directory: a clip joins the first cluster it matches at
        `SIBLING_FACE_MIN` with every member, else starts one; None without a face mean."""
        clusters: list[list[Tensor]] = []
        labels: list[int | None] = []
        for face in faces:
            if face is None:
                labels.append(None)
                continue
            for c, cluster in enumerate(clusters):
                if all(float(face @ other) >= SIBLING_FACE_MIN for other in cluster):
                    cluster.append(face)
                    labels.append(c)
                    break
            else:
                clusters.append([face])
                labels.append(len(clusters) - 1)
        return labels

    def _build_sibling_groups(self) -> list[list[int]]:
        """Per-sample indices sharing its primary subdirectory (BOBSL: video id), its background and its signer.

        Cutout backgrounds are drawn per clip, so a same-video sibling on another colour would teach the
        model to ignore the reference's background. Two stamped palette names decide it outright; otherwise
        (older leaves, kept source backgrounds) only siblings within `SIBLING_BG_MAX_DIST` count. A YouTube
        video holds several signers' tracks, so once a leaf stamps `face_mean` a sibling must also be in the
        clip's same-signer cluster (`_face_labels`); a clip without a face gets none. Leaves without face means
        keep the background rule alone.
        """
        cache_path = self.source_paths[self._primary_dir_name] / SIBLING_CACHE_NAME
        cache: dict[str, list] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        computed = 0

        by_parent: dict[Path, list[int]] = {}
        for index, rel_path in enumerate(self._primary_rel_paths):
            by_parent.setdefault(rel_path.parent, []).append(index)
        shared = [members for members in by_parent.values() if len(members) >= 2]

        # Directories with any clip missing from the cache are read once per clip, in parallel.
        stale = [m for m in shared if not all(len(cache.get(self.rel_path(i), ())) > 2 for i in m)]
        todo = [i for m in stale for i in m]
        fields = dict(zip(todo, self._scan(_read_sibling_fields, todo), strict=True)) if todo else {}

        def background(index: int) -> tuple[Tensor | None, str | None]:
            nonlocal computed
            key = self.rel_path(index)
            if key not in cache:
                sig, name, _ = fields[index]
                cache[key] = [sig, name]
                computed += 1
            sig, name = cache[key][:2]
            return (torch.tensor(sig) if sig is not None else None), name

        def face_labels(members: list[int]) -> list[int | None]:
            nonlocal computed
            keys = [self.rel_path(i) for i in members]
            if not all(len(cache[k]) > 2 for k in keys):
                for k, label in zip(keys, self._face_labels([_as_tensor(fields[i][2]) for i in members]), strict=True):
                    cache[k] = [*cache[k][:2], label]
                computed += 1
            return [cache[k][2] for k in keys]

        backgrounds_of = [[background(i) for i in members] for members in shared]
        labels_of = [face_labels(members) for members in shared]
        by_face = any(label is not None for labels in labels_of for label in labels)

        groups: list[list[int]] = [[index] for index in range(len(self._primary_rel_paths))]
        any_sibling = 0
        for members, backgrounds, labels in zip(shared, backgrounds_of, labels_of, strict=True):
            any_sibling += len(members)
            sigs = [sig for sig, _ in backgrounds]
            valid = [k for k, sig in enumerate(sigs) if sig is not None]
            if len(valid) < 2:
                continue
            stacked = torch.stack([sigs[k] for k in valid])
            close = torch.cdist(stacked, stacked) < SIBLING_BG_MAX_DIST
            names = [backgrounds[k][1] for k in valid]
            for a, name_a in enumerate(names):
                for b, name_b in enumerate(names):
                    if name_a is not None and name_b is not None:
                        close[a, b] = name_a == name_b
                    if by_face and a != b:
                        face_a, face_b = labels[valid[a]], labels[valid[b]]
                        close[a, b] &= face_a is not None and face_a == face_b
            for row, k in enumerate(valid):
                groups[members[k]] = [members[valid[col]] for col in close[row].nonzero().flatten().tolist()]

        if computed:
            tmp = cache_path.with_suffix(f".json.tmp{os.getpid()}")
            tmp.write_text(json.dumps(cache))
            tmp.replace(cache_path)
        logger.info(f"Sibling background cache: {computed} computed, {len(cache)} entries in {cache_path}")
        with_sibling = sum(1 for group in groups if len(group) > 1)
        logger.info(
            f"Sibling cond frames: {with_sibling}/{len(groups)} samples have a same-background"
            + (" same-signer" if by_face else "")
            + f" sibling ({any_sibling} share a directory with another sample"
            + ("" if by_face else "; no face_mean stamped, so the signer is not checked")
            + ")"
        )
        return groups

    def sibling_candidates(self, index: int, own: tuple[int, int] | None) -> list[int]:
        """Same-signer, same-background siblings whose window misses *own* (this window widened to its signs' spans);
        windows of another segment of the video count their frames from another origin, so they never overlap."""
        unit = self._window_units[index]
        return [
            i
            for i in self._sibling_groups[index]
            if i != index
            and (
                own is None
                or self._windows[i] is None
                or self._window_units[i] != unit
                or not _overlaps(own, self._windows[i])
            )
        ]

    def _attach_sibling_cond_latent(self, result: dict, index: int) -> None:
        """Add `sibling_cond_latent` [C, 1, H, W] + `sibling_cond_valid` to the primary source's dict.

        The frame comes from a random OTHER same-directory sample whose window (``<video>_<start>_<end>`` name)
        overlaps neither this window nor any captioned sign's full span. The invalid case stores this sample's own
        first candidate so `default_collate` gets a uniform shape; consumers must gate on `sibling_cond_valid`.
        """
        latents = result[self._primary_key]
        if "cond_latents" not in latents:
            return

        sibling = sibling_index = None
        eligible = self.sibling_candidates(index, _keep_out_bounds(self._windows[index], latents))
        if eligible:
            sibling_index = random.choice(eligible)
            candidates = self._load_primary(sibling_index).get("cond_latents")
            if candidates is not None and candidates.shape[0] > 0:
                sibling = candidates[random.randrange(candidates.shape[0])].clone()

        latents["sibling_cond_valid"] = sibling is not None
        latents["sibling_cond_latent"] = sibling if sibling is not None else latents["cond_latents"][0]
        if self._bg_mask_dir is not None:  # the sibling keyframe's footprint comes from its own clip
            grid = tuple(latents["latents"].shape[-2:])
            latents["sibling_bg_mask"] = (
                self._bg_mask(sibling_index, grid)[0] if sibling is not None else torch.ones(grid, dtype=torch.bool)
            )

    def get_sample_sources(self) -> list[str]:
        """Per-sample 'dataset' tag (mixture source, e.g. 'bobsl'/'bsldict'), read via mmap so tensor
        payloads aren't paged in. Samples without the tag (pre-mixture latents) default to 'default'."""
        return [m.dataset for m in self.get_sample_meta()]

    def get_sample_meta(self) -> list["SampleMeta"]:
        """Per-sample source tag, video id and glosses: read once per leaf into ``META_CACHE_NAME``, then from it.

        Delete the cache file if the leaf's latent files are rewritten in place.
        """
        if self._meta is None:
            cache_path = self.source_paths[self._primary_dir_name] / META_CACHE_NAME
            cache: dict[str, list] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
            keys = [self.rel_path(i) for i in range(len(self._primary_rel_paths))]
            todo = [i for i, key in enumerate(keys) if key not in cache]
            if todo:
                for i, fields in zip(todo, self._scan(_read_meta_fields, todo), strict=True):
                    cache[keys[i]] = fields
                tmp = cache_path.with_suffix(f".json.tmp{os.getpid()}")
                tmp.write_text(json.dumps(cache))
                tmp.replace(cache_path)
            logger.info(f"Sample meta cache: {len(todo)} read, {len(cache)} entries in {cache_path}")
            tf = self.in_context.temporal_factor if self.in_context is not None else None
            self._meta = []
            for i, key in enumerate(keys):
                dataset, glosses, targets, aux, spans, num_frames = cache[key]
                self._meta.append(
                    SampleMeta(
                        dataset=dataset,
                        video_id=self._primary_rel_paths[i].parent.name,
                        glosses=tuple(json.loads(glosses)) if glosses is not None else (),
                        targets=tuple(bool(t) for t in json.loads(targets)) if targets is not None else (),
                        aux=tuple(bool(a) for a in json.loads(aux)) if aux is not None else (),
                        spans=tuple((int(s), int(e)) for s, e in json.loads(spans)) if spans is not None else (),
                        pixel_last=(num_frames - 1) * tf if tf is not None and num_frames is not None else 0,
                    )
                )
        return self._meta

    def reference_slots(self, index: int) -> list[int]:
        """Spot indices that draw a reference: every spot, or with ``reference_spots == "extra"`` only the
        non-target ones (the leaf must then carry ``gloss_targets``). A clip with no target draws none: signfuse
        writes the ``icl_extra_placeholder`` caption only for windows holding both a target and an extra."""
        meta = self.get_sample_meta()[index]
        if self.in_context.reference_spots == "all":
            return list(range(len(meta.glosses)))
        if meta.glosses and len(meta.targets) != len(meta.glosses):
            raise ValueError(f"{self.rel_path(index)}: reference_spots='extra' needs gloss_targets in the latent file")
        if not any(meta.targets):
            return []
        return [i for i, target in enumerate(meta.targets) if not target]

    def counterfactual_pools(self) -> list[list[tuple[RefEntry, ...]]]:
        """Per clip, per reference slot, the spot's counterfactual references from ``pairing_file`` that the
        store holds, best first; an empty tuple (unmatched spot, or a clip the file omits) means no reference."""
        if self._cf_pools is not None:
            return self._cf_pools
        clips = json.loads(Path(self.in_context.pairing_file).expanduser().read_text())["clips"]
        index = self.reference_index
        pools, n_listed, n_missing_refs, unmatched = [], 0, 0, 0
        for i, meta in enumerate(self.get_sample_meta()):
            spots = clips.get(self.rel_path(i))
            per_gloss = _match_counterfactual_spots(meta, spots, Path(self.rel_path(i)).stem) if spots else {}
            n_listed += spots is not None
            unmatched += len(spots or ()) - len(per_gloss)
            slots = []
            for g in self.reference_slots(i):
                keys = per_gloss.get(g, ())
                found = tuple(e for e in (index.by_key(k) for k in keys) if e is not None)
                n_missing_refs += len(keys) - len(found)
                slots.append(found)
            pools.append(slots)
        n_ok = sum(bool(s) and all(s) for s in pools)
        logger.info(
            f"Counterfactual pairing {self.in_context.pairing_file}: {n_listed}/{len(pools)} clips listed, "
            f"{n_ok} with a reference for every slot; {unmatched} listed spots matched no gloss, "
            f"{n_missing_refs} picks are not in the store"
        )
        self._cf_pools = pools
        return pools

    def face_pools(self) -> list[list[FaceSlot]]:
        """Per clip, its mouthed spots that have at least one face reference in the store (empty without faces)."""
        if self._face_pools is not None:
            return self._face_pools
        faces = self.in_context.faces if self.in_context is not None else None
        if faces is None:
            self._face_pools = [[] for _ in range(len(self))]
            return self._face_pools
        root = Path(faces.root).expanduser() / "face_latents"
        stored = {p.stem: str(p.relative_to(root)) for p in root.glob("*/*.pt")}
        clips = json.loads(Path(faces.pairing_file).expanduser().read_text())["clips"]
        pools, n_slots, n_missing = [], 0, 0
        for i, meta in enumerate(self.get_sample_meta()):
            spots = clips.get(self.rel_path(i)) or []
            matched = _match_spots(meta, spots, Path(self.rel_path(i)).stem)
            slots = []
            for g, spot in sorted(matched.items()):
                picks = tuple(stored[k] for r in spot["refs"] if (k := r["key"].translate(REF_KEY_STRIP)) in stored)
                n_missing += len(spot["refs"]) - len(picks)
                if picks:
                    peak = float(spot["peak"]) * int(spot.get("speed", 1))
                    slots.append(FaceSlot(g, peak, tuple(float(v) for v in spot["crop_box"]), picks))
            n_slots += len(slots)
            pools.append(slots)
        logger.info(
            f"Face references {faces.pairing_file}: {sum(bool(p) for p in pools)}/{len(pools)} clips with a mouthed "
            f"spot that has one ({n_slots} slots, {len(stored)} in the store, {n_missing} listed picks missing)"
        )
        self._face_pools = pools
        return pools

    def face_length(self, item: "ICLItem | int") -> int:
        """Face latent frames appended for ``item``."""
        if isinstance(item, int) or not item.faces:
            return 0
        drop = int(self.in_context.drop_first_latent)
        root = Path(self.in_context.faces.root).expanduser() / "face_latents"
        return sum(_face_frames(root / path) - drop for _, path in item.faces)

    def icl_caption_key(self) -> str:
        """The stored placeholder caption: ``icl_placeholder``, or ``icl_extra_placeholder`` under extra-only refs."""
        prefix = "extra_" if self.in_context.reference_spots == "extra" else ""
        return f"{ICL_KEY_PREFIX}{prefix}placeholder"

    def icl_length(self, item: "ICLItem | int") -> int:
        """Reference latent frames appended for ``item`` (0 for a plain index)."""
        if isinstance(item, int) or self.reference_index is None:
            return 0
        drop = int(self.in_context.drop_first_latent)
        return sum(self.reference_index.entry(path).frames - drop for path in item.refs)

    def fixed_item(self, index: int) -> "ICLItem | int":
        """The deterministic in-context draw of a clip for the fixed eval: the placeholder caption with
        each spot's dictionary reference, else its best segment; the plain index when a spot has no
        eligible reference."""
        if self.reference_index is None:
            return index
        meta = self.get_sample_meta()[index]
        if self.in_context.pairing == "counterfactual":
            refs = [pool[0] if pool else None for pool in self.counterfactual_pools()[index]]
        else:
            refs = [self.reference_index.fixed(meta.glosses[i], meta.video_id) for i in self.reference_slots(index)]
        if not refs or any(r is None for r in refs):
            return index
        cap = self.in_context.max_ref_frames
        if cap is not None and self.icl_length(ICLItem(index, tuple(r.path for r in refs))) > cap:  # as the sampler
            return index
        faces = tuple((k, slot.picks[0]) for k, slot in enumerate(self.face_pools()[index]))
        return ICLItem(index, tuple(r.path for r in refs), faces)

    def __len__(self) -> int:
        # Use the first output key as reference count
        first_key = next(iter(self.sample_files.keys()))
        return len(self.sample_files[first_key])

    def __getitem__(self, item: "int | ICLItem") -> dict[str, torch.Tensor]:
        index = item if isinstance(item, int) else item.clip
        result = {}

        for dir_name, output_key in self.data_sources.items():
            source_path = self.source_paths[dir_name]
            file_rel_path = self.sample_files[output_key][index]
            file_path = source_path / file_rel_path

            try:
                data = torch.load(file_path, map_location="cpu", weights_only=True)

                # Normalize video latent format if this is a latent source
                if "latent" in dir_name.lower():
                    data = self._normalize_video_latents(self._resolve_latents_from(data))
                elif "prompt_seq_len" in data:
                    data = self._restore_prompt_padding(data)

                result[output_key] = data
            except Exception as e:
                raise RuntimeError(f"Failed to load {output_key} from {file_path}: {e}") from e

        # Read at index time only (sibling signer check); 23 of the phase-1 clips have none, which broke the collate.
        result[self._primary_key].pop("face_mean", None)
        if self._bg_mask_dir is not None:
            latents = result[self._primary_key]
            latents["bg_mask"], latents["bg_mask_valid"] = self._bg_mask(index, tuple(latents["latents"].shape[-2:]))
        if self._sibling_groups is not None:
            self._attach_sibling_cond_latent(result, index)
        self._select_caption(result, item)

        # Add index for debugging
        result["idx"] = index
        return result

    def _select_caption(self, result: dict, item: "int | ICLItem") -> None:
        """Serve one caption: the plain one, the item's in-context variant, or (with `caption_shift_p`)
        their stored shifted twin, whose `shift_frames` lands in the latents as `caption_shift` (else 0).
        A file whose shift was drawn at encode time (`caption_shift_frames`) holds one caption set; its shift is served.

        Every variant key is removed, so a batch collates whichever caption each row is in.
        """
        latents = result[self._primary_key]
        conditions = result[self.data_sources["conditions"]] if "conditions" in self.data_sources else None
        if conditions is not None and "caption_shift_frames" in conditions:
            frames = int(conditions.pop("caption_shift_frames"))
            if self.caption_shift_p <= 0 and frames:  # e.g. the fixed eval, which is always unshifted
                index = item if isinstance(item, int) else item.clip
                raise ValueError(
                    f"{self.rel_path(index)}: its caption was shifted at encode time; an unshifted pass "
                    "(caption_shift_p 0, the fixed eval) needs clips whose caption_shift_frames is 0"
                )
            if self.caption_shift_p > 0:
                latents["caption_shift"] = frames
            if self.in_context is not None:
                self._attach_references(result, item)
            for key in [k for k in conditions if k.startswith(("shift_", ICL_KEY_PREFIX))]:
                conditions.pop(key)
            return
        shifted = (
            conditions is not None
            and "shift_frames" in conditions
            and self.caption_shift_p > 0
            and random.random() < self.caption_shift_p
        )
        if self.caption_shift_p > 0:
            latents["caption_shift"] = int(conditions["shift_frames"]) if shifted else 0
        prefix = "shift_" if shifted else ""
        if self.in_context is not None:
            self._attach_references(result, item, prefix)
        elif shifted:
            for key in ("video_prompt_embeds", "prompt_attention_mask", "prompt"):
                conditions[key] = conditions[f"shift_{key}"]
        if conditions is not None:
            for key in [k for k in conditions if k.startswith(("shift_", ICL_KEY_PREFIX))]:
                conditions.pop(key)

    def _attach_references(self, result: dict, item: "int | ICLItem", prefix: str = "") -> None:
        """Append the item's references (`icl_ref_latents` [C, F, h, w], `icl_ref_times` [F, 2] target
        pixel-frame bounds, `icl_ref_segments` [F] which reference each frame is) and swap in its caption variant; a
        plain index keeps the text-only caption.

        ``prefix`` (``"shift_"``) selects the shifted twins of both captions.
        """
        latents = result[self._primary_key]
        conditions = result[self.data_sources["conditions"]] if "conditions" in self.data_sources else None
        if isinstance(item, int) and prefix and conditions is not None:
            for key in ("video_prompt_embeds", "prompt_attention_mask", "prompt"):
                conditions[key] = conditions[f"{prefix}{key}"]
        if not isinstance(item, int):
            slots = self.reference_slots(item.clip)
            span_key = "gloss_frame_spans_full" if "gloss_frame_spans_full" in latents else "gloss_frame_spans"
            spans = [json.loads(latents[span_key])[i] for i in slots]
            if len(spans) != len(item.refs):
                raise ValueError(
                    f"{self.rel_path(item.clip)}: {len(spans)} reference slots but {len(item.refs)} references"
                )
            opts = self.in_context
            blocks, times = [], []
            for (s, e), rel in zip(spans, item.refs, strict=True):
                ref = torch.load(self.reference_index.root / rel, map_location="cpu", weights_only=True, mmap=True)
                x = ref["latents"]
                times.append(
                    reference_time_bounds(x.shape[1], (int(s), int(e)), opts.temporal_factor, opts.drop_first_latent)
                )
                blocks.append(x[:, 1:] if opts.drop_first_latent else x)
            latents["icl_ref_latents"] = torch.cat(blocks, dim=1).clone()
            latents["icl_ref_times"] = torch.cat(times, dim=0)
            latents["icl_ref_segments"] = torch.cat([torch.full((x.shape[1],), i) for i, x in enumerate(blocks)])
            if item.faces:
                self._attach_faces(latents, item, json.loads(latents[span_key]))
            if conditions is not None:
                key = f"{prefix}{self.icl_caption_key()}"
                if f"{key}_prompt_embeds" not in conditions:
                    raise KeyError(f"{self.rel_path(item.clip)}: no {key} caption variant in conditions")
                conditions["video_prompt_embeds"] = conditions[f"{key}_prompt_embeds"]
                conditions["prompt_attention_mask"] = conditions[f"{key}_attention_mask"]
                conditions["prompt"] = conditions.get(f"{key}_prompt", "")

    def _attach_faces(self, latents: dict, item: "ICLItem", spans: list) -> None:
        """``icl_face_latents`` [C, F, h, w], ``icl_face_times`` [F, 2] (warped so the mouthing peaks meet) and
        ``icl_face_box`` [4], the target's face crop box every face block is laid over."""
        opts = self.in_context
        root = Path(opts.faces.root).expanduser() / "face_latents"
        slots = self.face_pools()[item.clip]
        blocks, times = [], []
        for slot_idx, path in item.faces:
            slot = slots[slot_idx]
            ref = torch.load(root / path, map_location="cpu", weights_only=True, mmap=True)
            x = ref["latents"]
            span = (int(spans[slot.gloss][0]), int(spans[slot.gloss][1]))
            bounds = reference_time_bounds(x.shape[1], span, opts.temporal_factor, opts.drop_first_latent)
            times.append(warp_time_bounds(bounds, span, float(ref["peak_frac"]), slot.peak_px))
            blocks.append(x[:, 1:] if opts.drop_first_latent else x)
        latents["icl_face_latents"] = torch.cat(blocks, dim=1).clone()
        latents["icl_face_times"] = torch.cat(times, dim=0)
        latents["icl_face_box"] = torch.tensor(slots[item.faces[0][0]].crop_box, dtype=torch.float32)

    @staticmethod
    def _restore_prompt_padding(data: dict) -> dict:
        """Re-pad prompt features stored with their (left-side) padding trimmed off.

        ``encode_signfuse.py`` writes only the real-token suffix plus ``prompt_seq_len``; the
        connector overwrites padded slots with a learnable register anyway, so zeros suffice.
        Without this, clips whose captions tokenize to different lengths (85-95 here) cannot be
        stacked by ``default_collate``.
        """
        seq_len = int(data.pop("prompt_seq_len"))

        for key in [k for k in data if k.endswith(("_prompt_embeds", "_attention_mask")) or k == "prompt_embeds"]:
            value = data.get(key)
            if not isinstance(value, torch.Tensor):
                continue
            axis = -1 if key.endswith("_attention_mask") else -2  # [..., L] mask vs [..., L, D] feats
            width = value.shape[axis]
            if width >= seq_len:
                continue  # already full width (untrimmed file)
            shape = list(value.shape)
            shape[axis] = seq_len
            padded = value.new_zeros(shape)
            if axis == -1:
                padded[..., -width:] = value
            else:
                padded[..., -width:, :] = value
            data[key] = padded

        return data

    def _resolve_latents_from(self, data: dict) -> dict:
        """A head clip (``encode_signfuse.py --latents-from``) stores no latents: slice its parent's first
        ``num_frames`` latent frames (exact for the causal VAE). The path is relative to this leaf's parent dir."""
        if "latents_from" not in data:
            return data
        parent = torch.load(
            self.data_root.parent / data["latents_from"], map_location="cpu", weights_only=True, mmap=True
        )
        head = {k: v for k, v in data.items() if k != "latents_from"}  # a string key would break collation with full clips
        return {**head, "latents": parent["latents"][:, : int(data["num_frames"])].clone()}

    @staticmethod
    def _normalize_video_latents(data: dict) -> dict:
        """
        Normalize video latents to non-patchified format [C, F, H, W].
        Used for keeping backward compatibility with legacy datasets.
        """
        latents = data["latents"]

        # Check if latents are in legacy patchified format [seq_len, C]
        if latents.dim() == 2:
            # Legacy format: [seq_len, C] where seq_len = F * H * W
            num_frames = data["num_frames"]
            height = data["height"]
            width = data["width"]

            # Unpatchify: [seq_len, C] -> [C, F, H, W]
            latents = rearrange(
                latents,
                "(f h w) c -> c f h w",
                f=num_frames,
                h=height,
                w=width,
            )

            # Update the data dict with unpatchified latents
            data = data.copy()
            data["latents"] = latents

        return data


class SourceHomogeneousBatchSampler(Sampler[list[int]]):
    """Batch sampler that keeps every batch on a single mixture source (`dataset` tag).

    `keyframe_conditioning` needs this: it appends the keyframe block for the whole batch or not at
    all, so a batch mixing a `text_only_sources` clip with keyframe clips trains no keyframe. Indices
    are drawn in `sampler`'s order (a WeightedRandomSampler when oversampling, else a fresh
    permutation), bucketed by source, and emitted as soon as a bucket fills — so the weighting is
    preserved. Ragged per-source remainders are dropped, matching `drop_last=True`.
    """

    def __init__(self, sources: list[str], batch_size: int, sampler: Sampler[int] | None = None) -> None:
        super().__init__()
        self.sources = sources
        self.batch_size = batch_size
        self.sampler = sampler

    def __iter__(self) -> Iterator[list[int]]:
        order = iter(self.sampler) if self.sampler is not None else iter(torch.randperm(len(self.sources)).tolist())
        buckets: dict[str, list[int]] = {}
        for index in order:
            bucket = buckets.setdefault(self.sources[int(index)], [])
            bucket.append(int(index))
            if len(bucket) == self.batch_size:
                yield bucket
                buckets[self.sources[int(index)]] = []

    def __len__(self) -> int:
        # Exact for the unweighted case; an estimate under oversampling, where per-source draw counts
        # are random. Only used for progress reporting — the training loop re-iterates on exhaustion.
        counts: dict[str, int] = {}
        for source in self.sources:
            counts[source] = counts.get(source, 0) + 1
        return sum(count // self.batch_size for count in counts.values())


@dataclass(frozen=True)
class SampleMeta:
    dataset: str
    video_id: str
    glosses: tuple[str, ...]
    targets: tuple[bool, ...] = ()  # per gloss, from `gloss_targets`; empty when the leaf predates the key
    aux: tuple[bool, ...] = ()  # per gloss, from `gloss_aux`: auxiliary extras, omitted from the plain caption
    spans: tuple[tuple[int, int], ...] = ()  # per gloss, pixel frames (`gloss_frame_spans_full` when stored)
    pixel_last: int = 0  # last pixel frame of the window; 0 without in-context options


def _match_counterfactual_spots(meta: SampleMeta, spots: list[dict], stem: str) -> dict[int, list[str]]:
    """Gloss index -> pick keys of the counterfactual spot with that label nearest in relative window position."""
    return {g: [r["key"] for r in spot["refs"]] for g, spot in _match_spots(meta, spots, stem).items()}


@functools.lru_cache(maxsize=65536)
def _face_frames(path: Path) -> int:
    return int(torch.load(path, map_location="cpu", weights_only=True, mmap=True)["latents"].shape[1])


def _match_spots(meta: SampleMeta, spots: list[dict], stem: str) -> dict[int, dict]:
    """Gloss index -> the listed spot with that label nearest in relative window position.

    Spots carry window-relative source-frame spans; ``stem`` ends in the window's ``<start>_<end>`` source frames.
    """
    parts = stem.rsplit("_", 2)
    length = int(parts[2]) - int(parts[1]) if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit() else 0
    out: dict[int, dict] = {}
    for spot in spots:
        cands = [g for g, label in enumerate(meta.glosses) if label == spot["label"] and g not in out]
        if not cands:
            continue
        if len(cands) > 1 and length > 0 and meta.pixel_last > 0 and len(meta.spans) == len(meta.glosses):
            rel = spot["span"][0] / length
            cands.sort(key=lambda g: abs(meta.spans[g][0] / meta.pixel_last - rel))
        out[cands[0]] = spot
    return out


class ReferenceIndex:
    """The reference store: ``<root>/<gloss>/<key>.pt`` files, one ``RefEntry`` each, grouped by gloss.

    ``index.json`` caches the scan (one mmap read per file otherwise) and is rewritten when stale.
    """

    def __init__(self, root: Path, entries: dict[str, list[RefEntry]], dict_source: str) -> None:
        self.root = Path(root)
        self.entries = entries
        self.dict_source = dict_source
        self._by_path = {e.path: e for es in entries.values() for e in es}
        self._by_key = {Path(e.path).stem: e for e in self._by_path.values()}

    @classmethod
    def load(cls, root: str | Path, dict_source: str = "bsldict", keep_signbank: bool = False) -> "ReferenceIndex":
        """``keep_signbank`` is for evaluation only: training never sees a SignBank reference."""
        root = Path(root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"reference store not found: {root}")
        files = sorted(str(p.relative_to(root)) for p in root.glob("*/*.pt"))
        index_path = root / REF_INDEX_NAME
        raw = None
        if index_path.is_file():
            raw = json.loads(index_path.read_text())
            if sorted(raw) != files:
                raw = None
        if raw is None:
            raw = {}
            for rel in files:
                d = torch.load(root / rel, map_location="cpu", weights_only=True, mmap=True)
                raw[rel] = {
                    "gloss": d["gloss"],
                    "source": d["source"],
                    "video_id": d["video_id"],
                    "frames": int(d["latents"].shape[1]),
                    "score": float(d.get("score") or 0.0),
                }
            tmp = index_path.with_suffix(f".json.tmp{os.getpid()}")
            tmp.write_text(json.dumps(raw))
            tmp.replace(index_path)
        entries: dict[str, list[RefEntry]] = {}
        signbank = {
            rel
            for rel, m in raw.items()
            if not keep_signbank and m["source"] == dict_source and m["video_id"] in SIGNBANK_IDS
        }
        if signbank:
            logger.info(f"Reference store {root}: dropped {len(signbank)} SignBank references (evaluation only)")
        for rel, m in raw.items():
            if rel in signbank:
                continue
            entries.setdefault(m["gloss"], []).append(
                RefEntry(rel, m["gloss"], m["source"], m["video_id"], m["frames"], m["score"])
            )
        for es in entries.values():  # dictionary first, then segments by confidence
            es.sort(key=lambda e: (e.source != dict_source, -e.score, e.path))
        n_dict = sum(any(e.source == dict_source for e in es) for es in entries.values())
        logger.info(
            f"Reference store {root}: {len(files)} references, {len(entries)} glosses, {n_dict} with a dictionary entry"
        )
        return cls(root, entries, dict_source)

    def entry(self, path: str) -> RefEntry:
        return self._by_path[path]

    def by_key(self, key: str) -> RefEntry | None:
        """The reference stored as ``<gloss>/<key>.pt`` (the key as signfuse sanitises it), if any."""
        return self._by_key.get(key.translate(REF_KEY_STRIP))

    def eligible(self, gloss: str, exclude_video_id: str) -> tuple[list[RefEntry], list[RefEntry]]:
        """``(dictionary, segments)`` references of ``gloss`` from any other video than the target's."""
        dictionary, segments = [], []
        for e in self.entries.get(gloss, ()):
            if e.video_id == exclude_video_id:
                continue
            (dictionary if e.source == self.dict_source else segments).append(e)
        return dictionary, segments

    @staticmethod
    def choose(
        dictionary: list[RefEntry], segments: list[RefEntry], rng: random.Random, dict_p: float
    ) -> RefEntry | None:
        """One reference: the dictionary entry with probability ``dict_p``, else a random segment; the
        other pool when the drawn one is empty."""
        if not dictionary and not segments:
            return None
        if dictionary and (not segments or rng.random() < dict_p):
            return rng.choice(dictionary)
        return rng.choice(segments)

    def fixed(self, gloss: str, exclude_video_id: str) -> RefEntry | None:
        """The deterministic pick: the dictionary entry, else the most confident segment."""
        dictionary, segments = self.eligible(gloss, exclude_video_id)
        return dictionary[0] if dictionary else (segments[0] if segments else None)


class InContextBatchSampler(Sampler[list]):
    """Per-epoch in-context draws, batched so every row appends the same number of reference latents.

    A share `InContextOptions.reference_p` of all clips is served per epoch with the placeholder caption and
    one reference per reference slot (`reference_spots`: every spot, or the non-target ones) from another
    video than its own (dictionary vs segment by `dict_p`; under `pairing: counterfactual` a uniform draw from the
    spot's list instead); the rest train on the plain caption. Clips with a
    slot that has no eligible reference, or no slot at all, are always text-only, so the share is reached by
    drawing the eligible clips more often (an absolute share, not a per-clip probability). A clip holding an
    auxiliary sign (`gloss_aux`) with a reference for every slot is always in-context and counts toward the share;
    without one, or on a draw over ``max_ref_frames``, it trains on the plain caption, which leaves that sign
    unmentioned. Batches bucket on ``(dataset, appended frames)`` (and, with ``sibling_buckets``, whether the clip has
    a sibling keyframe), so they are source-homogeneous too; ragged
    remainders are dropped and redrawn next epoch. The draw is seeded, so every DDP rank produces the same sequence.
    """

    def __init__(self, dataset: PrecomputedDataset, batch_size: int, seed: int = 0) -> None:
        super().__init__()
        if dataset.in_context is None or dataset.reference_index is None:
            raise ValueError("InContextBatchSampler needs a dataset built with in_context options")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.meta = dataset.get_sample_meta()
        self.opts = dataset.in_context
        self._epoch = 0
        if self.opts.pairing == "counterfactual":  # one pool per slot: the list, drawn uniformly
            self._pools = [[((), pool) for pool in slots] for slots in dataset.counterfactual_pools()]
        else:
            self._pools = [
                [dataset.reference_index.eligible(m.glosses[i], m.video_id) for i in dataset.reference_slots(index)]
                for index, m in enumerate(self.meta)
            ]
        cap, drop = self.opts.max_ref_frames, int(self.opts.drop_first_latent)

        def fits(pools: list) -> bool:  # the shortest reference per slot within the cap
            return cap is None or sum(min(e.frames for e in d + s) - drop for d, s in pools) <= cap

        ok = [bool(p) and all(d or s for d, s in p) and fits(p) for p in self._pools]
        self._ok = ok
        self._forced = [o and any(m.aux) for o, m in zip(ok, self.meta, strict=True)]
        n_ref, n_forced = sum(ok), sum(self._forced)
        n_aux = sum(any(m.aux) for m in self.meta)
        if n_aux > n_forced:  # e.g. a store built from the caption vocabulary only (REFERENCE_VOCAB) has no aux refs
            logger.warning(
                f"{n_aux - n_forced}/{n_aux} clips with an auxiliary sign lack a reference for some slot; "
                "they train on the plain caption with that sign unmentioned"
            )
        want = self.opts.reference_p * len(self.meta) - n_forced
        self._p_eligible = min(1.0, max(0.0, want / (n_ref - n_forced))) if n_ref > n_forced else 0.0
        logger.info(
            f"In-context sampler ({self.opts.pairing} pairing, {self.opts.reference_spots} spots): "
            f"{n_ref}/{len(self.meta)} clips have a "
            f"reference for every reference slot within max_ref_frames, {n_forced} of them hold an auxiliary sign "
            "(always in-context); "
            f"share {self.opts.reference_p:.2f} of all clips -> p={self._p_eligible:.3f} per other eligible clip"
            + (" (share unreachable, every eligible clip is in-context)" if self._p_eligible >= 1.0 else "")
            + (" (auxiliary clips alone exceed the share)" if want < 0 else "")
        )

        self._faces = dataset.face_pools()
        # A batch appends the sibling keyframe only when every row has one (keyframe_outside_only), so rows without
        # a same-signer, same-background sibling would cost their whole batch its keyframe: bucket them apart.
        groups = dataset._sibling_groups if self.opts.sibling_buckets else None
        self._has_sibling = [False] * len(self.meta)
        if groups is not None:
            for i, m in enumerate(self.meta):  # the dataset's own eligibility, its keep-out widened by the stored spans
                like = {"gloss_frame_spans_full": list(m.spans), "num_frames": m.pixel_last // 8 + 1}
                self._has_sibling[i] = bool(dataset.sibling_candidates(i, _keep_out_bounds(dataset._windows[i], like)))
            logger.info(f"Sibling buckets: {sum(self._has_sibling)}/{len(self.meta)} clips have a sibling keyframe")
        self._buckets: dict[tuple[str, int, int, bool], list] = {}  # kept across epochs: leftovers wait, never dropped
        self._rest: Iterator[list] | None = None  # the rest of an epoch fast_forward stopped inside

    def draw(self, index: int, rng: random.Random) -> ICLItem | int:
        """The clip's item for this epoch; a draw over ``max_ref_frames`` is text-only (no shortest-reference swap)."""
        pools = self._pools[index]
        if not self._ok[index]:
            return index
        if not self._forced[index] and rng.random() >= self._p_eligible:
            return index
        refs = tuple(ReferenceIndex.choose(d, s, rng, self.opts.dict_p).path for d, s in pools)
        item = ICLItem(index, refs)
        cap = self.opts.max_ref_frames
        if cap is not None and self.dataset.icl_length(item) > cap:
            return index
        slots = self._faces[index]
        if slots and rng.random() < self.opts.faces.p:
            item = ICLItem(index, item.refs, tuple((k, rng.choice(slot.picks)) for k, slot in enumerate(slots)))
        return item

    def __iter__(self) -> Iterator[list]:
        rest, self._rest = self._rest, None
        return rest if rest is not None else self._draw_epoch()

    def fast_forward(self, n_batches: int) -> None:
        """Draw and discard the first ``n_batches`` batches: a resumed run continues the data order where it stopped."""
        while n_batches > 0:
            epoch = self._draw_epoch()
            n_batches -= sum(1 for _ in itertools.islice(epoch, n_batches))
            self._rest = epoch

    def _draw_epoch(self) -> Iterator[list]:
        rng = random.Random(self.seed ^ (self._epoch * 0x9E3779B1))
        self._epoch += 1
        order = list(range(len(self.meta)))
        rng.shuffle(order)
        for index in order:
            item = self.draw(index, rng)
            key = (self.meta[index].dataset, self.dataset.icl_length(item), self.dataset.face_length(item),
                   self._has_sibling[index])
            bucket = self._buckets.setdefault(key, [])
            bucket.append(item)
            if len(bucket) == self.batch_size:
                yield bucket
                self._buckets[key] = []

    def __len__(self) -> int:
        return len(self.meta) // self.batch_size
