"""Preprocess signfuse sign-language clips into LTX precomputed latents + text embeddings.

This is the *composition root* of the signfuse <-> LTX integration: it is the one
place allowed to import both sides. It drives signfuse's model-agnostic data layer
(clip enumeration / framing / captions) and feeds the clips through LTX's own VAE +
Gemma text encoder, writing the exact on-disk layout that ``PrecomputedDataset``
(ltx-trainer) consumes:

    <output-dir>/<leaf>/                      leaf auto-derived, e.g. bobsl_train_512x512_f81
      ├── latents/<video_id>/<clip_id>.pt    {"latents":[C,F',H',W'], "num_frames","height","width","fps",
      │                                       "num_real_frames","cond_frame_idxs":[k],"cond_latents":[K,C,1,H',W'],
      │                                       "dataset" (source component, for mixture oversampling),
      │                                       "bg_colour" (cutout background: palette name or src-rrggbb),
      │                                       "glosses","gloss_frame_spans","gloss_latent_spans" (JSON, incl.),
      │                                       "gloss_frame_spans_full" (JSON, unclamped: edge-cut signs),
      │                                       "gloss_targets" (JSON bools, target spotting vs packed extra),
      │                                       "gloss_aux" (JSON bools, auxiliary extra: in-context when referenceable),
      │                                       "face_mean":[512] fp16 (signer ArcFace mean, if a face sidecar),
      │                                       "gloss_latent_mask":[F'] (1.0 on latent frames holding a sign)}
      ├── conditions/<video_id>/<clip_id>.pt  {"video_prompt_embeds":[n,D],"prompt_attention_mask":[n],
      │                                        "prompt_seq_len":L,"prompt":str[,"audio_prompt_embeds":[n,Da]]
      │                                        [, "icl_<mode>_prompt_embeds", "icl_<mode>_attention_mask", ...]}
      └── ref_latents/<gloss>/<key>.pt         {"latents":[C,F',h,w], "gloss","gloss_id","source","video_id","score",
                                               "num_frames","height","width","num_pixel_frames","span",...}

One caption per clip, stored with the padding trimmed to the ``n`` real tokens of ``L``, which
``PrecomputedDataset`` restores transparently. With ``prompt.reference_captions`` the in-context
variants ride along as ``icl_<mode>_*`` keys; with a ``references:`` block each gloss's reference
clips (dictionary entry + top spottings, raw frames at their own resolution) are encoded into
``ref_latents/`` for the trainer's ``in_context`` option.

``--output-dir`` is the *base*; a leaf subfolder is auto-named from dataset/split/geometry
(``--output-name`` overrides it). Point the trainer's ``data.preprocessed_data_root`` at the
printed ``<output-dir>/<leaf>``.

signfuse never imports ltx-core; ltx-core never imports signfuse. Both meet only here.

On a split checkpoint pack (LTX-2.5) ``--video-vae-path`` is required and ``--text-encoder-path`` is
the packed text-encoder safetensors, not a Gemma directory. Caption features are Gemma-specific, so a
2.5 encode must go to a fresh leaf — it cannot share ``conditions/`` with a 2.3 one.

Clip geometry (``clip.num_frames`` / ``clip.resolution`` as ``[H, W]``) comes from the data
config. Tweak any config field with ``--override`` (plain OmegaConf dotlist, full path),
e.g. ``--override clip.resolution=[224,224]``.

Example
-------
    uv run python scripts/encode_signfuse.py \
        --data-config /path/to/signfuse/configs/data/bobsl.yaml \
        --split train \
        --model-path /models/ltx-2.5-transformer.safetensors \
        --text-encoder-path /models/gemma4-12b-with-proj.safetensors \
        --video-vae-path /models/ltx-2.5-video-vae-conv.safetensors \
        --output-dir data/BOBSL/processed/ltx_latents
        # writes to .../ltx_latents/bobsl_train_448x448_f81/ (geometry from bobsl.yaml;
        # add e.g. `--override clip.resolution=[224,224]` to change it)

Sharding: ``--num-shards N --shard-index I`` processes only the clips with
``clip_index % N == I``, so the same command can be fanned out across a SLURM job
array (one GPU per shard). Shards write disjoint output files, so they are safe to
run concurrently against one ``--output-dir`` (see ``scripts/encode_bsl1000.sh``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tqdm.auto import tqdm

from ltx_trainer import logger
from ltx_trainer.gpu_utils import free_gpu_memory_context
from ltx_trainer.model_loader import (
    embedding_weight_paths,
    load_embeddings_processor,
    load_text_encoder,
    load_video_vae_encoder,
    read_video_scale_factors,
    resolve_video_vae_path,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig
    from signfuse.data.datasets.clip_dataset import ClipDataset
    from signfuse.data.references import Reference, ReferenceSpec
    from signfuse.data.schema import ClipBatch, SignClip

    from ltx_core.model.video_vae import VideoEncoder
    from ltx_core.text_encoders.gemma import GemmaTextEncoder
    from ltx_core.text_encoders.gemma.embeddings_processor import EmbeddingsProcessor

# LTX latent-space constraints. Defaults for the standard VAE; `_set_vae_factors` replaces them with
# the loaded checkpoint's own factors, since a less-compressed VAE changes both the geometry check and
# the pixel->latent gloss-span mapping.
VAE_SPATIAL_FACTOR = 32
VAE_TEMPORAL_FACTOR = 8

# Number of clips processed under --debug (enough to validate shapes/format).
DEBUG_CLIPS = 4


def _import_signfuse(signfuse_src: str | None) -> None:
    """Make ``signfuse`` importable. signfuse ships no pyproject (PYTHONPATH-only),
    so until it is ``pip install -e``'d into the uv env we inject its ``src`` dir.
    The data layer has only light deps (torch, omegaconf, decord) so this is safe."""
    if signfuse_src:
        src = Path(signfuse_src).expanduser().resolve()
        if not (src / "signfuse").is_dir():
            raise FileNotFoundError(f"--signfuse-src must contain a 'signfuse' package dir: {src}")
        sys.path.insert(0, str(src))
    try:
        # Deferred: signfuse is only importable after the sys.path injection above.
        import signfuse.data.datasets  # noqa: F401, PLC0415  (registers bobsl/phoenix builders)
    except ImportError as e:
        raise SystemExit(
            f"Could not import signfuse ({e}). Pass --signfuse-src /path/to/signfuse/src "
            "or `uv pip install -e` the signfuse repo into this env."
        ) from e


def _atomic_save(data: dict, out: Path) -> None:
    """Crash-safe save: write to a per-process temp file then rename."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f"{out.suffix}.tmp.{os.getpid()}")
    torch.save(data, tmp)
    tmp.replace(out)


# Encode-path invariants, merged on top of the user config (so they always win): always read
# pixels (never cached latents — works without a latent_db), and fill the signer-cutout cache on
# a miss, so the first encode over a split cuts what it needs (~22 s/clip) and later ones hit.
# The cutout also restricts cond_frame_idxs to signer-present frames upstream.
_ENCODE_INVARIANTS = {
    "load": {"video": True, "latent": False, "require_latent": False},
    "cutout": {"fill_on_miss": True},
}


def _set_vae_factors(video_vae_path: str) -> None:
    """Adopt the checkpoint's own spatial/temporal compression factors as the module constants."""
    global VAE_SPATIAL_FACTOR, VAE_TEMPORAL_FACTOR
    factors = read_video_scale_factors(video_vae_path)
    if factors.height != factors.width:
        raise SystemExit(f"non-square spatial VAE factors are unsupported here: {factors}")
    VAE_SPATIAL_FACTOR, VAE_TEMPORAL_FACTOR = factors.height, factors.time
    logger.info("VAE factors from checkpoint: spatial %dx, temporal %dx", VAE_SPATIAL_FACTOR, VAE_TEMPORAL_FACTOR)


def _validate_geometry(num_frames: int, height: int, width: int) -> None:
    """Enforce the LTX latent-space constraints on the (config-driven) clip geometry."""
    if num_frames % VAE_TEMPORAL_FACTOR != 1:
        raise SystemExit(f"num_frames={num_frames} is invalid: LTX requires frames % {VAE_TEMPORAL_FACTOR} == 1.")
    for name, dim in (("height", height), ("width", width)):
        if dim % VAE_SPATIAL_FACTOR != 0:
            raise SystemExit(f"{name}={dim} is invalid: must be divisible by {VAE_SPATIAL_FACTOR}.")


def _load_config(data_config: str, overrides: "list[str]") -> "DictConfig":
    """Resolve the data config: YAML, then ``--override`` dotlist, then encode invariants.

    Config is the single source of truth. ``load_config`` (not ``OmegaConf.load``) resolves
    the YAML's ``includes:``/``_from`` (bobsl.yaml pulls from _bobsl_base.yaml). Overrides
    are plain OmegaConf dotlist entries (e.g. ``clip.num_frames=81``) — full path required,
    no special-cased flags — and the invariants merge last so they can't be clobbered.
    """
    # Deferred: both importable only after _import_signfuse() ran.
    from omegaconf import OmegaConf  # noqa: PLC0415
    from signfuse.utils.config import load_config  # noqa: PLC0415

    return OmegaConf.merge(
        load_config(data_config),
        OmegaConf.from_dotlist(list(overrides)),
        _ENCODE_INVARIANTS,
    )


def _build_clip_dataset(cfg: "DictConfig", split: str) -> "ClipDataset":
    """Build the signfuse ClipDataset from the prepared config."""
    # Deferred: signfuse is only importable after _import_signfuse() ran.
    from signfuse.data.datasets.clip_dataset import ClipDataset  # noqa: PLC0415
    from signfuse.data.registry import build_dataset  # noqa: PLC0415

    dataset = build_dataset(cfg, split=split)
    if not isinstance(dataset, ClipDataset):
        raise TypeError(f"expected ClipDataset, got {type(dataset).__name__}")
    _assert_glosses_unambiguous(dataset)
    return dataset


def _assert_glosses_unambiguous(dataset: "ClipDataset") -> None:
    """Fail if two different signs caption as the same gloss — the model could not tell them apart.
    A caption-map group is one sign by design, so its member labels may share the word. An auxiliary spot whose
    label is a caption word only warns: it is never a caption word (only shown through a reference, keyed by its
    raw label)."""
    from signfuse.data.prompts import strip_path_code  # noqa: PLC0415

    by_caption: dict[str, set[str]] = {}
    aux_by_caption: dict[str, set[str]] = {}
    for clip in dataset.clips:
        for spot in clip.extra.get("spots") or ():
            label = spot.get("gloss")
            if label:
                # gloss_id is the caption id the builder actually used; fall back for older clips.
                caption = spot.get("gloss_id") or strip_path_code(label)
                if spot.get("aux"):
                    aux_by_caption.setdefault(caption, set()).add(label)
                else:
                    by_caption.setdefault(caption, set()).add(
                        f"group {spot['caption']}" if spot.get("caption") else label
                    )
    clashes = {k: sorted(v) for k, v in by_caption.items() if len(v) > 1}
    if clashes:
        raise ValueError(
            "signs sharing one caption (narrow filter.label_whitelist to pick one per gloss): "
            + "; ".join(f"{k!r} <- {v}" for k, v in sorted(clashes.items()))
        )
    shared = {k: sorted(by_caption[k] | v) for k, v in aux_by_caption.items() if k in by_caption}
    if shared:
        logger.warning(
            "%d auxiliary labels share a word with a caption gloss (never captioned, so not ambiguous): %s",
            len(shared),
            "; ".join(f"{k!r} <- {v}" for k, v in sorted(shared.items())),
        )


def _gloss_latent_span(g0: int, g1: int, num_latent_frames: int) -> tuple[int, int]:
    """Map an inclusive pixel-frame gloss span ``[g0, g1]`` to the inclusive latent-frame
    span that CONTAINS it, under the causal ``VAE_TEMPORAL_FACTOR``x temporal VAE.

    Causal temporal mapping (F=VAE_TEMPORAL_FACTOR, here 8):
      * latent frame 0        <- pixel frame 0                     (1:1)
      * latent frame ``k>=1`` <- pixel frames ``[F*(k-1)+1 .. F*k]`` (F pixels each)
    so the latent frame holding pixel ``p`` is ``ceil(p / F) = (p + F - 1) // F`` (which
    also gives 0 for ``p == 0``). The per-pixel map is monotone non-decreasing, so the set
    of latent frames overlapping ``[g0, g1]`` is the contiguous span
    ``[(g0 + F - 1)//F, (g1 + F - 1)//F]``. Any latent whose F-pixel receptive field
    overlaps the gloss is included (a latent mixes ~F pixel frames, so partial overlap still
    carries gloss signal). Clamped to ``[0, num_latent_frames - 1]``.

    Example (F=8): a gloss at pixels 9..10 -> ((9+7)//8, (10+7)//8) = (2, 2) = latent frame
    2, which covers pixels 9..16 — one latent frame, matching the causal receptive field.
    """
    f = VAE_TEMPORAL_FACTOR
    lo = (g0 + f - 1) // f
    hi = (g1 + f - 1) // f
    top = max(0, num_latent_frames - 1)
    return min(lo, top), min(hi, top)


def _gloss_metadata(batch: "ClipBatch", b: int, num_latent_frames: int) -> dict:
    """Gloss-localization keys for clip ``b`` in ``batch`` (empty for non-gloss clips)."""
    pick = lambda field: (getattr(batch, field) or [None] * (b + 1))[b]  # noqa: E731
    return _gloss_keys(
        pick("glosses"),
        pick("gloss_spans"),
        pick("gloss_spans_full"),
        pick("gloss_targets"),
        num_latent_frames,
        pick("gloss_aux"),
    )


def _gloss_keys(
    glosses: "list[str] | None",
    spans: "list[tuple[int, int]] | None",
    spans_full: "list[tuple[int, int]] | None",
    targets: "list[bool] | None",
    num_latent_frames: int,
    aux: "list[bool] | None" = None,
) -> dict:
    """A window may hold several signs, so spans are per gloss. Training reads ``gloss_latent_mask``,
    one fixed-length row: the trainer uses the default collate, which cannot stack a ragged list.
    """
    if not spans:
        return {}
    mask = torch.zeros(num_latent_frames)
    latent_spans = []
    for g0, g1 in spans:
        lat0, lat1 = _gloss_latent_span(int(g0), int(g1), num_latent_frames)
        mask[lat0 : lat1 + 1] = 1.0
        latent_spans.append([int(lat0), int(lat1)])
    return {
        # JSON for the same collate reason; these are for inspection, not for the loss.
        "glosses": json.dumps(list(glosses or [])),
        "gloss_frame_spans": json.dumps([[int(a), int(z)] for a, z in spans]),  # pixel, inclusive
        # Unclamped twin: in-context references of an edge-cut sign align to its whole span.
        "gloss_frame_spans_full": json.dumps([[int(a), int(z)] for a, z in (spans_full or spans)]),
        "gloss_latent_spans": json.dumps(latent_spans),  # latent-frame, inclusive
        "gloss_latent_mask": mask,  # 1.0 on every latent frame holding a sign
        # Per gloss: the window's target spotting vs a packed extra; in-context `reference_spots: extra` reads it.
        "gloss_targets": json.dumps([bool(t) for t in (targets or [])]),
        # Per gloss: an auxiliary extra (outside the caption vocabulary); the in-context sampler always references it.
        "gloss_aux": json.dumps([bool(a) for a in (aux or [False] * len(spans))]),
    }


_GLOSS_KEYS = (
    "glosses",
    "gloss_frame_spans",
    "gloss_frame_spans_full",
    "gloss_latent_spans",
    "gloss_latent_mask",
    "gloss_targets",
    "gloss_aux",
)


def _restamp_gloss(dataset: "ClipDataset", output_root: Path, num_workers: int) -> None:
    """Rewrite only the gloss keys of existing latent files from the current windows (no VAE, no video)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from signfuse.data.cond_frame import clip_gloss_spans, clip_gloss_spans_full  # noqa: PLC0415

    latents_dir = output_root / "latents"

    def one(clip: "SignClip") -> str:
        path = latents_dir / clip.video_id / f"{clip.clip_id}.pt"
        if not path.is_file():
            return "missing"
        data = torch.load(path, map_location="cpu", weights_only=True)
        spots = clip.extra.get("spots") or ()
        keys = _gloss_keys(
            [str(sp["gloss"]) for sp in spots],
            clip_gloss_spans(clip, int(data["num_real_frames"])),
            clip_gloss_spans_full(clip),
            [bool(sp.get("target", True)) for sp in spots],
            int(data["num_frames"]),
            [bool(sp.get("aux", False)) for sp in spots],
        )
        old = {k: data.pop(k) for k in _GLOSS_KEYS if k in data}
        same = old.keys() == keys.keys() and all(
            torch.equal(old[k], v) if isinstance(v, torch.Tensor) else old[k] == v for k, v in keys.items()
        )
        if same:
            return "unchanged"
        data.update(keys)
        _atomic_save(data, path)
        return "rewritten"

    counts: Counter = Counter()
    with ThreadPoolExecutor(max(1, num_workers)) as pool:
        for outcome in tqdm(pool.map(one, dataset.clips), total=len(dataset.clips), desc="restamp gloss"):
            counts[outcome] += 1
    logger.info("restamp gloss: %s", dict(counts))


def _cond_frame_idxs(num_frames: int, cond_frame_idxs: "list[int] | None", num_candidates: int) -> list[int]:
    """Validate a clip's candidate conditioning pixel indices.

    Each index is VAE-encoded INDIVIDUALLY downstream ([C, 1, H', W']) so it maps to exactly
    one pixel frame. A temporal slice of the window latent would span ~8 pixel frames
    (causal 8x VAE) — mis-mapping the index and leaking neighbouring frames — so the training
    strategy injects these as clean keyframes (à la VideoConditionByKeyframeIndex).

    ``signfuse.data.cond_frame.select_cond_frames`` guarantees exactly ``num_candidates``
    real, non-zero indices, so this only asserts that contract rather than repairing it: a
    ragged K breaks the trainer (``PrecomputedDataset`` collates with
    ``torch.default_collate``, which cannot stack ragged fields, and the keyframe strategy
    assumes a fixed ``[B, K, ...]``). Failing loudly here beats silently padding, which is
    how a mismatched candidate set went unnoticed before.
    """
    idxs = [int(i) for i in (cond_frame_idxs or [])]
    if len(idxs) != num_candidates or any(not (0 < i < num_frames) for i in idxs):
        raise ValueError(
            f"expected {num_candidates} conditioning candidates in (0, {num_frames}), got {idxs}. "
            "select_cond_frames returns exactly k real, non-zero indices; an empty set means the "
            "signer is present only at frame 0 (the latent-0 anchor), so this clip has no keyframe."
        )
    return idxs


def _log_timing_breakdown(
    prof: dict[str, float],
    frames: dict[str, int],
    n_batches: int,
    n_clips: int,
    total_clips: int,
    wall: float,
    *,
    detailed: bool,
    final: bool = False,
) -> None:
    """Log a phase-by-phase timing breakdown of the encode loop.

    ``data-wait`` (time blocked on the dataloader) and clips/s throughput are always
    meaningful. The GPU split (h2d / fwd_window / fwd_cond / d2h) is only trustworthy
    under ``--profile``, which inserts ``cuda.synchronize`` so each timer captures just
    its own work; without it the forwards launch async and the ``.cpu()`` copy absorbs
    most of the GPU time (so the split is hidden unless ``detailed``).
    """
    if n_batches == 0:
        return
    cps = n_clips / wall if wall > 0 else 0.0
    head = "latents timing (final)" if final else f"latents timing @ {n_batches} batches"
    line0 = f"{head}: {n_clips}/{total_clips} clips / {wall:.1f}s = {cps:.2f} clips/s"
    if cps > 0 and total_clips > n_clips and not final:
        line0 += f"  (~{(total_clips - n_clips) / cps / 60:.1f} min left)"
    lines = [line0]
    data_pct = 100 * prof["data"] / wall if wall else 0.0
    lines.append(
        f"  data-wait    {prof['data']:7.1f}s  ({data_pct:3.0f}% of wall)  "
        "<- high => dataloader-bound (raise --num-workers / drop resolution)"
    )
    if detailed:
        sections = ("h2d", "fwd_window", "fwd_cond", "d2h", "save")
        acc = sum(prof[k] for k in sections) or 1.0
        for k in sections:
            lines.append(
                f"  {k:11s}  {prof[k]:7.1f}s  ({100 * prof[k] / acc:3.0f}% busy)  "
                f"{1000 * prof[k] / n_batches:6.1f} ms/batch"
            )
        # Per-frame cost: the window encodes B*F frames as one clip; the cond pass encodes
        # sumK single-frame (F=1) clips, which amortize poorly through the causal VAE. The
        # ratio is the key number — how much more each cond frame costs than a window frame.
        win_f, cond_f = frames["window"], frames["cond"]
        win_ms = 1000 * prof["fwd_window"] / win_f if win_f else 0.0
        cond_ms = 1000 * prof["fwd_cond"] / cond_f if cond_f else 0.0
        ratio = cond_ms / win_ms if win_ms else 0.0
        lines.append(
            f"  per-frame    window {win_ms:6.2f} ms/f ({win_f} f)  |  "
            f"cond {cond_ms:6.2f} ms/f ({cond_f} f)  |  cond {ratio:4.1f}x costlier/frame"
        )
        # GPU-forward busy fraction (the real compute-bound number; cleaner than sampling
        # gpustat), and the cond pass's share of forward time vs its share of frames — the
        # gap between those two is exactly the overhead you'd recover by trimming candidates.
        gpu = prof["fwd_window"] + prof["fwd_cond"]
        fwd_total = gpu or 1.0
        all_f = (win_f + cond_f) or 1
        lines.append(
            f"  gpu-forward  {gpu:7.1f}s  ({100 * gpu / wall:3.0f}% of wall busy)  "
            f"cond={100 * prof['fwd_cond'] / fwd_total:3.0f}% of forward for {100 * cond_f / all_f:3.0f}% of frames"
        )
        # Headroom: peak memory vs the 48 GB card tells you whether a bigger batch even fits.
        if torch.cuda.is_available():
            peak_alloc = torch.cuda.max_memory_allocated() / 1e9
            peak_resv = torch.cuda.max_memory_reserved() / 1e9
            lines.append(f"  gpu-mem      peak {peak_alloc:5.1f} GB alloc / {peak_resv:5.1f} GB reserved")
    logger.info("\n".join(lines))


class _DroppingClips(torch.utils.data.Dataset):
    """``dataset[indices]`` where a clip that fails or that the fill policy skips yields ``None`` instead of
    killing the shard: under fill-on-miss one unreadable source video is not worth the other 10k clips."""

    def __init__(self, dataset: "ClipDataset", indices: list[int]) -> None:
        self.dataset, self.indices = dataset, indices
        self.failed: dict[str, str] = {}
        self.skipped: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        from signfuse.data.datasets.clip_dataset import SkipClip  # noqa: PLC0415

        clip = self.dataset.clips[self.indices[i]]
        try:
            return self.dataset[self.indices[i]]
        except SkipClip as exc:
            self.skipped[clip.clip_id] = str(exc)
        except Exception as exc:
            logger.warning("latents: dropping %s: %s: %s", clip.clip_id, type(exc).__name__, exc)
            self.failed[clip.clip_id] = f"{type(exc).__name__}: {exc}"
        return None


def _collate_present(items: list) -> "ClipBatch | None":
    from signfuse.data.datasets.clip_dataset import collate  # noqa: PLC0415

    kept = [s for s in items if s is not None]
    return collate(kept) if kept else None


def _encode_latents(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917
    dataset: "ClipDataset",
    vae: "VideoEncoder",
    output_root: Path,
    device: torch.device,
    overwrite: bool,
    batch_size: int,
    num_workers: int,
    num_candidates: int,
    profile: bool = False,
    drop_log: Path | None = None,
    latents_from: Path | None = None,
    check_parent: int = 0,
) -> set[str]:
    """Phase 1: VAE-encode each clip's pixels -> latents/<video_id>/<clip_id>.pt; the clip ids dropped.

    ``latents_from`` (a leaf whose clips are these clips' ``extra.cutout_key`` at ``cutout_offset`` 0): the window is
    not encoded; the file points at the parent latent (``latents_from``), whose head the trainer slices (causal VAE).

    Batched: a ``DataLoader`` (``num_workers`` parallel decord decoders) feeds fixed-geometry
    window clips in groups of ``batch_size``; each group is VAE-encoded in a single forward
    pass, and the per-clip candidate conditioning frames are gathered across the batch and
    encoded in one extra pass (single-frame items, so cheap). Already-encoded clips are
    skipped up front (so workers never decode them).
    """
    from torch.utils.data import DataLoader  # noqa: PLC0415

    latents_dir = output_root / "latents"
    vae_dtype = next(vae.parameters()).dtype
    fps_by_clip = {c.clip_id: float(c.fps) for c in dataset.clips}
    parent_of = {c.clip_id: _parent_latent(c, latents_from) for c in dataset.clips} if latents_from else {}
    orphans = [cid for cid, rel in parent_of.items() if rel is None]
    if orphans:
        logger.warning(
            "latents_from: %d clips have no parent latent and are dropped, e.g. %s", len(orphans), orphans[:3]
        )
    check: list[dict] = []

    # Skip-on-exists up front: the worker pool then never decodes already-cached clips.
    pending = [i for i, c in enumerate(dataset.clips) if not latents_from or parent_of[c.clip_id] is not None]
    if not overwrite:
        pending = [
            i
            for i in pending
            if not (latents_dir / dataset.clips[i].video_id / f"{dataset.clips[i].clip_id}.pt").is_file()
        ]
    if not pending:
        logger.info("latents: all %d clips already encoded; nothing to do", len(dataset.clips))
        return set(orphans)
    # Slow motion runs a GPU interpolator (BiT/RIFE/AMT) inside ClipDataset.__getitem__.
    # DataLoader workers are forked, and CUDA is already initialized in this process (the VAE),
    # so a forked worker cannot touch the GPU ("Cannot re-initialize CUDA in forked subprocess").
    # Spawn would need one model copy per worker; instead decode in-process.
    if getattr(dataset, "slowmo_speed", 1) >= 2 and num_workers > 0:
        logger.warning(
            "slowmo is enabled (speed=%d, %s) -> forcing num_workers=0: the interpolator runs on "
            "the GPU inside the dataset, which forked workers cannot do",
            dataset.slowmo_speed,
            dataset.slowmo_strategy,
        )
        num_workers = 0

    logger.info(
        "latents: encoding %d/%d clips (batch_size=%d, num_workers=%d)",
        len(pending),
        len(dataset.clips),
        batch_size,
        num_workers,
    )

    source = _DroppingClips(dataset, pending)
    loader = DataLoader(
        source,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=_collate_present,
        shuffle=False,
        pin_memory=(num_workers > 0),
    )

    prof = dict.fromkeys(("data", "h2d", "fwd_window", "fwd_cond", "d2h", "save"), 0.0)
    frames = {"window": 0, "cond": 0}
    total_clips = len(pending)
    n_batches = n_clips = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()  # so peak mem reflects the encode, not model load
    wall0 = time.perf_counter()

    def _sync() -> None:
        # Under --profile only: serialize so each section timer captures just its own GPU
        # work (otherwise async launches make the window/cond/d2h split meaningless).
        if profile:
            torch.cuda.synchronize(device)

    loader_it = iter(loader)
    pbar = tqdm(total=len(loader), desc="latents", unit="batch")
    while True:
        t = time.perf_counter()
        try:
            batch = next(loader_it)
        except StopIteration:
            break
        prof["data"] += time.perf_counter() - t  # blocked waiting on the dataloader
        pbar.update(1)

        if batch is None:
            continue
        if batch.video is None:
            logger.warning("No video decoded for batch %s; skipping", batch.clip_id)
            continue

        # --- host gather + H2D copy -----------------------------------------------------
        t = time.perf_counter()
        # Fixed geometry -> collate stacks to [B,T,C,H,W]; fall back to a list otherwise.
        videos = list(batch.video) if isinstance(batch.video, torch.Tensor) else batch.video
        # Pinned copy first, permute/scale on GPU — a CPU-side stack + pageable copy was the bottleneck.
        stacked = batch.video if isinstance(batch.video, torch.Tensor) else torch.stack(videos)
        vae_in = stacked.to(device=device, non_blocking=True)  # [B,T,C,H,W]
        vae_in = (vae_in.permute(0, 2, 1, 3, 4).to(vae_dtype) * 2.0 - 1.0).contiguous()  # [B,C,F,H,W]

        # Flatten every clip's K candidate conditioning frames into one tensor. K is the same
        # for every clip (select_cond_frames guarantees it), so the scatter below is a fixed stride.
        if batch.cond_frame_idxs is None:
            raise ValueError("batch carries no cond_frame_idxs — this encoder requires windowed clips")
        cond_idxs_per = [
            _cond_frame_idxs(batch.num_frames[b], batch.cond_frame_idxs[b], num_candidates) for b in range(len(videos))
        ]
        cond_pixels = [  # [K,C,1,H,W] in [-1,1]
            v[idxs].unsqueeze(2) * 2.0 - 1.0 for v, idxs in zip(videos, cond_idxs_per, strict=True)
        ]
        cond_in = torch.cat(cond_pixels, dim=0).to(device=device, dtype=vae_dtype)  # [B*K,C,1,H,W]
        _sync()
        prof["h2d"] += time.perf_counter() - t
        frames["window"] += vae_in.shape[0] * vae_in.shape[2]  # B * F (window pixel frames)
        frames["cond"] += cond_in.shape[0]  # B*K single frames

        with torch.inference_mode():
            # --- window VAE forward -----------------------------------------------------
            t = time.perf_counter()
            encode = latents_from is None or len(check) < check_parent
            latents_gpu = vae(vae_in) if encode else None  # [B, C, F', H', W']
            _sync()
            prof["fwd_window"] += time.perf_counter() - t

            # --- conditioning VAE forward (B*K single-frame items) ----------------------
            t = time.perf_counter()
            cond_latents_gpu = vae(cond_in)  # [B*K, C, 1, H', W']
            _sync()
            prof["fwd_cond"] += time.perf_counter() - t

            # --- D2H copy (.cpu() also forces a sync) -----------------------------------
            t = time.perf_counter()
            latents = latents_gpu.cpu() if latents_gpu is not None else None
            cond_latents_flat = cond_latents_gpu.cpu()
            prof["d2h"] += time.perf_counter() - t

        # --- scatter back + atomic save to disk -----------------------------------------
        t = time.perf_counter()
        off = 0
        for b, clip_id in enumerate(batch.clip_id):
            out_file = latents_dir / batch.video_id[b] / f"{clip_id}.pt"
            if latents_from is not None:
                parent = torch.load(latents_from / parent_of[clip_id], map_location="cpu", weights_only=True, mmap=True)
                f_lat = (int(batch.num_frames[b]) - 1) // 8 + 1
                head = parent["latents"][:, :f_lat]
                h_lat, w_lat = head.shape[-2:]
                if latents is not None:
                    check.append(_compare_latents(clip_id, latents[b], head))
                tensor = {"latents_from": f"{latents_from.name}/{parent_of[clip_id]}"}
            else:
                _, f_lat, h_lat, w_lat = latents[b].shape
                # .clone(), not .contiguous(): these slices are already contiguous, so .contiguous()
                # kept the whole-batch storage and torch.save wrote all B clips into every file.
                tensor = {"latents": latents[b].clone()}  # [C, F', H', W'] — denoising target
            data = {
                **tensor,
                "num_frames": f_lat,
                "height": h_lat,
                "width": w_lat,
                "fps": fps_by_clip[clip_id],
                # Non-stock: num_real_frames (padded-frame loss masking) + individually-encoded
                # candidate conditioning frames, one of which the strategy injects per step.
                "num_real_frames": int(batch.num_frames[b]),
                "cond_frame_idxs": cond_idxs_per[b],
                "cond_latents": cond_latents_flat[off : off + num_candidates].clone(),  # [K,C,1,H',W']
                # Source dataset ("bobsl"/"signbank"): a mixture writes one leaf, so this is the
                # only way to weight or hold out a component at train time.
                "dataset": batch.dataset[b],
                # Cutout background colour name, so the trainer need not infer it from the corner cells.
                "bg_colour": (batch.bg_colour[b] if batch.bg_colour else None) or "unknown",
            }
            off += num_candidates
            face = (getattr(batch, "face_mean", None) or [None] * (b + 1))[b]
            if face is not None:  # the signer's ArcFace mean: siblings must share it (datasets.SIBLING_FACE_MIN)
                data["face_mean"] = torch.as_tensor(face, dtype=torch.float16)
            data.update(_gloss_metadata(batch, b, f_lat))  # gloss pixel + latent spans (if any)
            _atomic_save(data, out_file)
        prof["save"] += time.perf_counter() - t

        n_batches += 1
        n_clips += len(batch.clip_id)
        if profile:
            _log_timing_breakdown(
                prof, frames, n_batches, n_clips, total_clips, time.perf_counter() - wall0, detailed=True
            )

    pbar.close()
    if check:
        (output_root / "latents_from_check.json").write_text(json.dumps(check, indent=1))
        worst = max(c["max_abs"] for c in check)
        logger.info("latents_from check: %d clips encoded and compared, worst max |diff| %.4g", len(check), worst)
    _log_timing_breakdown(
        prof, frames, n_batches, n_clips, total_clips, time.perf_counter() - wall0, detailed=profile, final=True
    )
    if source.failed or source.skipped:
        logger.warning(
            "latents: %d clips failed, %d skipped by the fill policy", len(source.failed), len(source.skipped)
        )
        if drop_log is not None:
            drop_log.parent.mkdir(parents=True, exist_ok=True)
            drop_log.write_text(json.dumps({"failed": source.failed, "skipped": source.skipped}, indent=1))
            logger.warning("latents: dropped clips listed in %s", drop_log)
    return set(source.failed) | set(source.skipped) | set(orphans)


def _parent_latent(clip: "SignClip", leaf: Path) -> str | None:
    """``latents/<video>/<cutout_key>.pt`` of a head clip (parent window at offset 0); None if the leaf lacks it."""
    key, offset = clip.extra.get("cutout_key"), int(clip.extra.get("cutout_offset", 0))
    if not key or offset != 0:
        raise ValueError(f"{clip.clip_id}: --latents-from needs extra.cutout_key at cutout_offset 0 ({key}, {offset})")
    rel = f"latents/{clip.video_id}/{key}.pt"
    return rel if (leaf / rel).is_file() else None


def _compare_latents(clip_id: str, own: torch.Tensor, head: torch.Tensor) -> dict:
    """The clip's own encode against the parent latent's head, per latent frame."""
    a, b = own.float(), head.float()
    per_frame = (a - b).abs().flatten(2).amax(-1).amax(0)
    return {
        "clip": clip_id,
        "frames": list(a.shape),
        "max_abs": float((a - b).abs().max()),
        "rel_l2": float((a - b).norm() / b.norm()),
        "max_abs_per_frame": [round(float(x), 5) for x in per_frame],
        "std": float(b.std()),
    }


def _trim_padding(clip_id: str, embeds: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Drop the left-side padding (~92% of the file); PrecomputedDataset re-pads from prompt_seq_len."""
    seq_len = mask.shape[-1]
    keep = int(mask.sum())
    # Trimming to a suffix is only lossless while the real tokens ARE the last `n`.
    if keep and not bool(mask[-keep:].all()):
        raise ValueError(
            f"{clip_id}: prompt_attention_mask is not left-padded (real tokens are not "
            f"the last {keep} of {seq_len}); the padding trim would drop real tokens."
        )
    # clone(): a slice is saved with its whole padded storage (8.4 MB per caption instead of ~1 MB).
    return embeds[-keep:].clone(), mask[-keep:].clone(), seq_len


def _with_cached_cutouts(dataset: "ClipDataset", clips: list) -> list:
    """The clips whose cutout is cached; the rest would need a full cut from the source video."""
    from signfuse.preprocessing.cache import cached_keys, cutout_key  # noqa: PLC0415

    index: dict[tuple[str, str], set[str]] = {}
    kept = []
    for clip in clips:
        root = clip.extra.get("cutout_dir") or dataset.cutout_dir
        if root is None:
            raise ValueError("--cutouts-only needs cutout.dir in the data config")
        key = (str(root), clip.dataset)
        if key not in index:
            index[key] = cached_keys(root, clip.dataset)
        if cutout_key(clip) in index[key]:
            kept.append(clip)
    logger.info("cutouts only: %d of %d clips have a cached cutout", len(kept), len(clips))
    return kept


def _encode_conditions(
    dataset: "ClipDataset",
    text_encoder: "GemmaTextEncoder",
    embeddings_processor: "EmbeddingsProcessor",
    output_root: Path,
    overwrite: bool,
    skip_audio: bool = False,
) -> None:
    """Phase 2: Gemma-encode each caption -> conditions/<video_id>/<clip_id>.pt.

    Mirrors process_captions.py: saves *pre-connector* features (blocks 1+2). The
    embeddings connector (block 3) is applied by the trainer at train time. A clip's in-context
    caption variants (``extra['text_variants']``) are encoded in the same call as ``icl_<mode>_*``, and
    its shifted twin (``extra['caption_shift']``) as ``shift_*`` / ``shift_icl_<mode>_*`` plus ``shift_frames``.
    """
    conditions_dir = output_root / "conditions"

    for clip in tqdm(dataset.clips, desc="conditions", unit="clip"):
        out_file = conditions_dir / clip.video_id / f"{clip.clip_id}.pt"
        if out_file.is_file() and not overwrite:
            continue

        shift = clip.extra.get("caption_shift") or {}
        keyed = [("", clip.text)]
        keyed += [(f"icl_{mode}_", text) for mode, text in (clip.extra.get("text_variants") or {}).items()]
        if shift:
            keyed.append(("shift_", shift["text"]))
            keyed += [(f"shift_icl_{mode}_", text) for mode, text in (shift.get("variants") or {}).items()]
        with torch.inference_mode():
            # 2.5 batches: encode() takes a list of prompts and returns one tuple per prompt.
            encoded = text_encoder.encode([text for _, text in keyed])
            feats = [embeddings_processor.feature_extractor(h, m, "left") for h, m in encoded]
        data: dict = {}
        for (prefix, text), (h_a, (_, m)) in zip(keyed, zip(feats, encoded, strict=True), strict=True):
            v, mk, seq_len = _trim_padding(clip.clip_id, h_a[0][0].cpu().contiguous(), m[0].cpu().contiguous())
            data[f"{prefix}video_prompt_embeds" if prefix in ("", "shift_") else f"{prefix}prompt_embeds"] = v
            data[f"{prefix}prompt_attention_mask" if prefix in ("", "shift_") else f"{prefix}attention_mask"] = mk
            data[f"{prefix}prompt"] = text  # non-stock, for debugging only
            if prefix == "":
                data["prompt_seq_len"] = seq_len  # marks the file as padding-trimmed; the width to restore
                if h_a[1] is not None and not skip_audio:
                    data["audio_prompt_embeds"] = h_a[1][0].cpu()[-v.shape[0] :].clone()
        if shift:
            data["shift_frames"] = int(shift["frames"])
        if "caption_shift_baked" in clip.extra:  # the stored captions are already shifted by this many frames
            data["caption_shift_frames"] = int(clip.extra["caption_shift_baked"])
        _atomic_save(data, out_file)


def _encode_references(
    refs: "list[Reference]",
    spec: "ReferenceSpec",
    dataset: "ClipDataset",
    vae: "VideoEncoder",
    output_root: Path,
    device: torch.device,
    overwrite: bool,
    num_workers: int,
) -> None:
    """Phase 1b: VAE-encode each reference clip individually -> ref_latents/<gloss>/<key>.pt.

    References are cut from their window's cutout (``dataset`` is the reader) and vary in length
    (resampled to the VAE's ``8k+1`` grid, never padded), so they go through one at a time.
    """
    from signfuse.data.references import ReferenceDataset  # noqa: PLC0415
    from torch.utils.data import DataLoader, Subset  # noqa: PLC0415

    ref_dir = output_root / "ref_latents"
    strip = str.maketrans("/:^'", "____")

    def out_path(ref: "Reference") -> Path:
        return ref_dir / ref.gloss.translate(strip) / f"{ref.key}.pt"

    pending = [i for i, r in enumerate(refs) if overwrite or not out_path(r).is_file()]
    if not pending:
        logger.info("references: all %d already encoded; nothing to do", len(refs))
        return
    if num_workers > 0 and (dataset.fill_on_miss or getattr(dataset, "slowmo_speed", 1) >= 2):
        logger.warning("references: the cutout pipeline holds CUDA state -> forcing num_workers=0")
        num_workers = 0
    logger.info("references: encoding %d/%d (resolution %s)", len(pending), len(refs), spec.resolution or "cutout")
    ref_ds = ReferenceDataset(refs, spec, reader=dataset)
    loader = DataLoader(Subset(ref_ds, pending), batch_size=None, num_workers=num_workers, shuffle=False)
    vae_dtype = next(vae.parameters()).dtype
    for item in tqdm(loader, desc="references", unit="clip", total=len(pending)):
        video = item["video"]  # [T, C, H, W] in [0, 1]
        vae_in = (video.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=vae_dtype) * 2.0 - 1.0).contiguous()
        with torch.inference_mode():
            latents = vae(vae_in)[0].cpu()  # [C, F', h, w]
        data = {
            "latents": latents.clone(),
            "num_frames": int(latents.shape[1]),
            "height": int(latents.shape[2]),
            "width": int(latents.shape[3]),
            "num_pixel_frames": int(video.shape[0]),
            "num_source_frames": int(item["num_source_frames"]),
            "slowmo_speed": int(item["slowmo_speed"]),
            "resolution": int(video.shape[-1]),
            "fps": float(item["fps"]),
            "gloss": item["gloss"],
            "gloss_id": item["gloss_id"],
            "source": item["source"],
            "video_id": item["video_id"],
            "score": item["score"],
            "window_clip_id": item["window_clip_id"],
            "span": [int(v) for v in item["span"]],
        }
        _atomic_save(data, ref_dir / item["gloss"].translate(strip) / f"{item['key']}.pt")


def _listed_references(path: Path, clips: list, spec: "ReferenceSpec") -> "list[Reference]":
    """Every distinct pick of a ``counterfactual_refs.json`` whose window is among ``clips``, keyed by the pick key,
    so the trainer's ``pairing: counterfactual`` finds it as ``ref_latents/<label>/<key>.pt``."""
    from signfuse.data.references import Reference  # noqa: PLC0415

    strip = str.maketrans("/:^'", "____")
    windows = {f"{c.video_id}/{c.clip_id}.pt": c for c in clips}
    picks = {}
    for spots in json.loads(path.read_text())["clips"].values():
        for spot in spots:
            for r in spot["refs"]:
                picks.setdefault(r["key"], r)
    refs, absent, unmatched = [], 0, 0
    for key, r in picks.items():
        clip = windows.get(r["clip"])
        if clip is None:
            absent += 1
            continue
        span = (int(r["span"][0]), int(r["span"][1]))
        spots = clip.extra.get("spots") or ()
        same = [
            s for s in spots if (int(s["start"]), int(s["end"])) == span and s["gloss"] == r.get("label", s["gloss"])
        ]
        if not same and len(spots) == 1 and r["dataset"] == spec.dictionary:
            same = list(spots)  # a dictionary pick carries its encoded span, the entry has one spot
        if not same:
            unmatched += 1
            continue
        s = same[0]
        a, b = max(0, span[0]), min(clip.num_frames - 1, span[1])
        refs.append(
            Reference(
                key=key.translate(strip),
                gloss=str(s["gloss"]),
                gloss_id=str(s.get("gloss_id", s["gloss"])),
                source=str(clip.extra.get("source", clip.dataset)),
                video_id=clip.video_id,
                score=s.get("score"),
                window=clip,
                span=(a, b),
            )
        )
    logger.info(
        "reference list %s: %d distinct picks, %d with their window here, %d windows elsewhere, %d spans unmatched",
        path,
        len(picks),
        len(refs),
        absent,
        unmatched,
    )
    return refs


def main() -> None:  # noqa: PLR0912, PLR0915
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-config", required=True, help="signfuse data YAML (e.g. configs/data/bobsl.yaml)")
    p.add_argument("--split", default="train")
    p.add_argument("--model-path", required=True, help="Unified LTX checkpoint, or a split pack's transformer")
    p.add_argument(
        "--text-encoder-path",
        required=True,
        help="Gemma model directory, or a split pack's packed text-encoder safetensors",
    )
    p.add_argument(
        "--video-vae-path",
        default=None,
        help="Standalone video VAE safetensors. Required for a split pack; defaults to --model-path otherwise.",
    )
    p.add_argument(
        "--output-dir",
        required=True,
        help="Base output dir. A leaf subfolder (e.g. bobsl_train_512x512_f81) is auto-derived "
        "from dataset/split/geometry and written here; point data.preprocessed_data_root at that leaf.",
    )
    p.add_argument(
        "--output-name",
        default=None,
        help="Override the auto-derived leaf subfolder name under --output-dir.",
    )
    p.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="OmegaConf dotlist overrides on the data config (full dotted path required), "
        "e.g. clip.resolution=[512,512] clip.num_frames=81.",
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=2, help="Clips per VAE forward pass (phase 1)")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader workers decoding video in parallel (phase 1)")
    p.add_argument("--signfuse-src", default=None, help="Path to signfuse 'src' dir if not pip-installed")
    p.add_argument("--load-text-encoder-8bit", action="store_true")
    p.add_argument("--num-shards", type=int, default=1, help="Partition clips into N shards (== SLURM array size)")
    p.add_argument("--shard-index", type=int, default=0, help="This process's shard (0-based; SLURM_ARRAY_TASK_ID)")
    p.add_argument("--debug", action="store_true", help=f"Smoke test: process only the first {DEBUG_CLIPS} clips")
    p.add_argument(
        "--references",
        choices=["auto", "only", "skip"],
        default="auto",
        help="ref_latents/ from the config's `references:` block: auto = after the clips, only = nothing else, skip",
    )
    p.add_argument(
        "--clip-list",
        type=Path,
        action="append",
        default=None,
        help="encode only these clips (<video_id>/<clip_id>.pt per line, relative to latents/); repeatable",
    )
    p.add_argument(
        "--reference-vocab",
        type=Path,
        default=None,
        help="vocab.json: glosses no listed clip names still get references (their dictionary entry + spottings)",
    )
    p.add_argument(
        "--reference-list",
        type=Path,
        default=None,
        help="counterfactual_refs.json: encode exactly its picks (those whose window this config holds) instead of "
        "the references: block's enumeration; run once per geometry into the same store",
    )
    p.add_argument(
        "--cutouts-only",
        action="store_true",
        help="encode only clips whose cutout is cached (a miss would need the source video); rerun as more arrive",
    )
    p.add_argument("--profile", action="store_true", help="Log phase-1 per-phase timing (adds cuda syncs)")
    p.add_argument("--compile", action="store_true", help="torch.compile(dynamic=True) the VAE encoder")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-conditions", action="store_true", help="latents only; rerun without it for the captions")
    p.add_argument("--conditions-only", action="store_true", help="captions only: no VAE pass (latents live elsewhere)")
    p.add_argument("--latents-from", type=Path, default=None, help="leaf of the parent windows: point, do not encode")
    p.add_argument(
        "--check-parent", type=int, default=0, help="with --latents-from: also encode the first N clips and compare"
    )
    p.add_argument(
        "--restamp-gloss",
        action="store_true",
        help="only rewrite the gloss keys of existing latent files from the current windows CSV, then exit",
    )
    p.add_argument(
        "--skip-audio-conditions",
        action="store_true",
        help="do not store audio_prompt_embeds (a third of the conditions bytes). Video-only "
        "training never reads them; an audio run against such a dataset would fail.",
    )
    args = p.parse_args()

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit(
            f"invalid sharding: need 0 <= shard_index < num_shards (got {args.shard_index}/{args.num_shards})"
        )
    _import_signfuse(args.signfuse_src)

    device = torch.device(args.device)

    # Resolve the VAE first: its factors drive the geometry check and the gloss span mapping below.
    video_vae_path = resolve_video_vae_path(args.model_path, args.video_vae_path)
    _set_vae_factors(video_vae_path)

    # Config is the single source of truth; --override = full-path OmegaConf dotlist tweaks.
    cfg = _load_config(args.data_config, args.override)
    num_frames, (height, width) = cfg.clip.num_frames, cfg.clip.resolution
    _validate_geometry(num_frames, height, width)

    # Deferred import: signfuse is only importable after _import_signfuse() ran.
    from signfuse.data.datasets.bobsl import cond_config  # noqa: PLC0415

    # select_cond_frames guarantees exactly this many candidates for EVERY clip, so the whole
    # encode path below can treat K as a constant (the trainer needs it to collate).
    _, num_candidates = cond_config(cfg)
    if num_candidates < 1:
        raise ValueError(
            f"cond_frame.num_candidates must be >= 1 for keyframe-conditioning encodes, got {num_candidates}"
        )

    # Auto-derive a per-dataset/-split/-geometry leaf under the base --output-dir. Split is
    # in the name so train/val never share a PrecomputedDataset root (which reads everything
    # under it, else val clips leak into training).
    leaf = args.output_name or f"{cfg.get('name', 'dataset')}_{args.split}_{height}x{width}_f{num_frames}"
    output_root = (Path(args.output_dir).expanduser() / leaf).resolve()
    logger.info("Output root: %s", output_root)

    dataset = _build_clip_dataset(cfg, args.split)
    all_clips = list(dataset.clips)
    if args.cutouts_only:
        all_clips = _with_cached_cutouts(dataset, all_clips)
        dataset.clips = list(all_clips)
    if args.clip_list:
        keep = {
            line.split("\t")[0].strip() for f in args.clip_list for line in f.read_text().splitlines() if line.strip()
        }
        dataset.clips = [c for c in all_clips if f"{c.video_id}/{c.clip_id}.pt" in keep]
        logger.info("clip list: %d of %d clips kept (%d listed)", len(dataset.clips), len(all_clips), len(keep))
        if len(dataset.clips) < len(keep):
            logger.warning("clip list: %d listed clips are not in this mixture", len(keep) - len(dataset.clips))
    # References are enumerated from the encoded clips (so held-out windows never serve as references), plus
    # every clip naming a --reference-vocab gloss that no encoded clip names (unseen glosses at eval).
    from signfuse.data.references import reference_clips, reference_config  # noqa: PLC0415

    ref_spec = reference_config(cfg) if args.references != "skip" else None
    if args.reference_list is not None and ref_spec is None:
        from signfuse.data.references import ReferenceSpec  # noqa: PLC0415

        ref_spec = ReferenceSpec(dictionary="bsldict", segments=(), resolution=height)
    ref_pool = list(dataset.clips)
    if ref_spec is not None and args.reference_vocab is not None:
        vocab = set(json.loads(args.reference_vocab.read_text()))
        seen = {str(sp["gloss"]) for c in dataset.clips for sp in c.extra.get("spots") or ()}
        unseen = vocab - seen
        listed = {id(c) for c in dataset.clips}
        extra = [
            c
            for c in all_clips
            if id(c) not in listed and any(str(sp["gloss"]) in unseen for sp in c.extra.get("spots") or ())
        ]
        ref_pool += extra
        logger.info(
            "reference vocab: %d glosses, %d unseen by the clip list -> %d extra clips",
            len(vocab),
            len(unseen),
            len(extra),
        )
    if args.reference_list is not None:
        refs = _listed_references(args.reference_list, ref_pool, ref_spec)
    else:
        refs = reference_clips(ref_pool, ref_spec) if ref_spec is not None else []
    if refs and args.reference_vocab is not None:
        refs = [r for r in refs if r.gloss in vocab]
        logger.info("reference vocab: %d references kept for its %d glosses", len(refs), len({r.gloss for r in refs}))
    if args.references == "only" and ref_spec is None:
        raise SystemExit("--references only needs a `references:` block in the data config")
    if args.debug:
        dataset.clips = dataset.clips[:DEBUG_CLIPS]
        refs = refs[:DEBUG_CLIPS]
        logger.warning("--debug: smoke test on only the first %d clips", len(dataset.clips))
    if args.num_shards > 1:
        # Hash partition: disjoint, balanced and stable however the clip list changes between two shards'
        # startups (a strided split misaligns when cutouts arrive in between).
        def mine(key: str) -> bool:
            return zlib.crc32(key.encode()) % args.num_shards == args.shard_index

        dataset.clips = [c for c in dataset.clips if mine(c.clip_id)]
        refs = [r for r in refs if mine(r.key)]
        logger.info(
            "shard %d/%d: %d clips, %d references", args.shard_index, args.num_shards, len(dataset.clips), len(refs)
        )
    if args.references == "only":
        dataset.clips = []
    logger.info(
        "Loaded %d clips (split=%s, %dx%d, %d frames); fill on miss: persist %s",
        len(dataset),
        args.split,
        height,
        width,
        num_frames,
        dataset.cutout_persist,
    )

    if args.restamp_gloss:
        _restamp_gloss(dataset, output_root, args.num_workers)
        return

    # Phase 1: video latents (load VAE, encode, free).
    if args.conditions_only:  # the leaf's latents were encoded elsewhere; captions only
        dataset.close()
    else:
        with free_gpu_memory_context():
            logger.info("Loading video VAE encoder from %s", video_vae_path)
            vae = load_video_vae_encoder(video_vae_path, device=device, dtype=torch.bfloat16)
            if args.compile:
                logger.info("torch.compile(dynamic=True) the VAE encoder (first batches pay the compile cost)")
                vae = torch.compile(vae, dynamic=True)
            try:
                if dataset.clips:
                    dropped = _encode_latents(
                        dataset,
                        vae,
                        output_root,
                        device,
                        args.overwrite,
                        args.batch_size,
                        args.num_workers,
                        num_candidates,
                        args.profile,
                        drop_log=output_root / "encode_dropped" / f"shard{args.shard_index}.json",
                        latents_from=args.latents_from.expanduser().resolve() if args.latents_from else None,
                        check_parent=args.check_parent,
                    )
                    if dropped:
                        dataset.clips = [c for c in dataset.clips if c.clip_id not in dropped]
                if refs:
                    _encode_references(
                        refs, ref_spec, dataset, vae, output_root, device, args.overwrite, args.num_workers
                    )
            finally:
                # The cutout pipeline's workers (sapiens subprocess, BiT, rf-detr) must give the GPU back before Gemma
                # loads, and the subprocess would outlive a crash otherwise.
                dataset.close()

    if not dataset.clips or args.skip_conditions:
        logger.info("Done (no captions). Latents at %s", output_root)
        return

    # Phase 2: text embeddings (load Gemma + embeddings processor, encode, free).
    with free_gpu_memory_context():
        logger.info("Loading Gemma text encoder from %s", args.text_encoder_path)
        text_encoder = load_text_encoder(
            args.text_encoder_path,
            device=device,
            dtype=torch.bfloat16,
            load_in_8bit=args.load_text_encoder_8bit,
        )
        embeddings_processor = load_embeddings_processor(
            embedding_weight_paths(args.model_path, args.text_encoder_path),
            gemma_model_path=args.text_encoder_path,
            device=device,
            dtype=torch.bfloat16,
        )
        _encode_conditions(
            dataset, text_encoder, embeddings_processor, output_root, args.overwrite, args.skip_audio_conditions
        )

    logger.info("Done. Precomputed dataset at %s", output_root)
    logger.info("Set data.preprocessed_data_root: %s in your training config.", output_root)


if __name__ == "__main__":
    main()
