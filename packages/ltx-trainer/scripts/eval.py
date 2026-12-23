"""Generate the bsl1007 gloss-timing eval (plan and suites: ``eval_protocol.py``) for each given LoRA.

Writes ``<run dir>/eval/step<NNNNN>/<suite>_<mode>/<name>.mp4`` plus a span-marked
``_preview`` and ``manifest.json``. The plan is deterministic, so ``--shard k/n`` splits it and reruns
skip finished clips:

    scripts/eval_civo.sh outputs/<experiment>       # 6-way array, see the script
    .venv/bin/python packages/ltx-trainer/scripts/eval.py outputs/<experiment> --shard 0/6

Suites: ``mix4_ref250_seeded`` conditions on one of the four ``test_signer_reference_cutouts`` signers,
picked per clip by a hash of the seed and the clip name (``clips[i]["cond_image"]`` in the manifest),
appended at frame 250; ``t2v_seeded`` is text-only. Each clip's noise seed is likewise a hash of its
name (``clips[i]["seed"]``); there is no global seed. Outputs go to ``step<NNNNN>/[<vocab>/][<tag>/]<suite>/``;
``--tag`` nests one level deeper so a re-render never resumes into old clips.

The in-context suites (``mix4_ref250_icl_placeholder_seeded``, ``t2v_icl3_placeholder_seeded``) append each gloss's
reference from ``--ref-root`` (default: the run's ``<latent root>/ref_latents``) below the frame at the
prompted span, with the geometry read from the LoRA's ``in_context_*`` metadata; ``--ref-source`` picks
the dictionary entry (default) or the most confident spotting.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import gc
import json
import os
import sys
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_protocol as ep

from ltx_trainer import logger
from ltx_trainer.overlay import overlay_progress

if TYPE_CHECKING:
    from ltx_pipelines.distilled import DistilledPipeline

REPO_ROOT = Path(__file__).resolve().parents[3]

NUM_FRAMES, RESOLUTION, FPS, SEED = ep.NUM_FRAMES, 512, 25, 0
REF_DICT_P = 0.5  # dictionary vs spotting reference draw, as the in-context configs train
CRF_CLEAN, CRF_PREVIEW = 14, 28  # libx264 quality: the deliverable vs the annotated preview
# EVAL_REF_DIR swaps in other reference images of the same four signers (sorted alike, so each clip keeps its signer)
REF_SIGNERS = sorted(Path(os.environ.get("EVAL_REF_DIR", REPO_ROOT / "data/BOBSL/test_signer_reference_cutouts")).glob("signer*.png"))
REF_SIGNERS_BY_COND = {f"cond_{p.stem}.png": p for p in REF_SIGNERS}  # the step dir's copy -> its source

# The split-checkpoint components, relative to the LTX-2.5 checkpoint pack.
DISTILLED_TRANSFORMER = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
DURATION_HEAD = "model_patches/ltx-2.5-duration-head-bf16.safetensors"


def cond_choice(name: str, n: int, seed: int = SEED) -> int:
    """Deterministic pick of one of n conditioning images for a clip (independent of the prompt seed)."""
    return zlib.crc32(f"cond:{name}".encode(), seed) % n


def clip_seed(name: str, seed: int = SEED) -> int:
    """Per-clip noise seed: distinct across clips, identical across reruns, shards and suites."""
    return zlib.crc32(f"seed:{name}".encode(), seed)


@contextmanager
def _passthrough_gpu_model(model, **_kwargs):
    """``gpu_model`` replacement that never frees on exit, so warm components stay resident."""
    yield model


def _memoize_once(fn):
    cache = {}

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if "v" not in cache:
            cache["v"] = fn(*args, **kwargs)
        return cache["v"]

    return wrapper


class _CachedBuilder:
    """Wrap a model builder so ``.build()`` is computed once and reused."""

    def __init__(self, inner):
        self._inner = inner
        self._cached = None

    def build(self, *args, **kwargs):
        if self._cached is None:
            self._cached = self._inner.build(*args, **kwargs)
        return self._cached

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _LatentTap:
    """Stands in for ``pipe.video_decoder`` and keeps the last latent handed to it (``--save-latents``)."""

    def __init__(self, inner):
        self._inner, self.last = inner, None

    def __call__(self, latent, *args, **kwargs):
        self.last = latent.detach().cpu().clone()
        return self._inner(latent, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _warm(pipe: DistilledPipeline) -> None:
    """Build every stage / VAE / text encoder once and keep it GPU-resident across calls."""
    from ltx_pipelines.utils import blocks as blocks_module  # noqa: PLC0415

    blocks_module.gpu_model = _passthrough_gpu_model
    pipe.stage._build_transformer = _memoize_once(pipe.stage._build_transformer)
    pipe.prompt_encoder._build_text_encoder = _memoize_once(pipe.prompt_encoder._build_text_encoder)
    pipe.prompt_encoder._build_embeddings_processor = _memoize_once(pipe.prompt_encoder._build_embeddings_processor)
    pipe.image_conditioner._build_encoder = _memoize_once(pipe.image_conditioner._build_encoder)
    pipe.video_decoder._decoder_builder = _CachedBuilder(pipe.video_decoder._decoder_builder)


def _quantize_transformer(pipe: DistilledPipeline, precision: str, build_on_cpu: bool = False) -> None:
    """Quantize the stage transformer with optimum-quanto, mirroring the trainer."""
    from ltx_trainer.quantization import quantize_model  # noqa: PLC0415

    def _wrap(build_fn):
        @functools.wraps(build_fn)
        def wrapper(*args, **kwargs):
            # On CPU the bf16 model never lands on the GPU whole; blockwise quantization streams it over.
            if build_on_cpu:
                kwargs["device"] = torch.device("cpu")
                # The builder fuses a CPU model's LoRA on CUDA and leaves every fused weight there (~30 GB).
                from ltx_core.loader import fuse_loras  # noqa: PLC0415

                fuse_loras._fusion_device = lambda target_device: target_device
                # bf16 CPU matmul has no fast kernel on AVX2-only (EPYC) nodes: 14.8 s per B@A vs 0.1 s in fp32.
                fuse_loras.device_fuse_rule = lambda _device, rule: dataclasses.replace(
                    rule, aggregation_dtype=torch.float32
                )
            model = build_fn(*args, **kwargs)
            quantize_model(model.velocity_model, precision=precision)
            if build_on_cpu:
                model.to("cuda")
            orig_forward = model.forward

            # quanto dequant emits fp32 activations; re-establish the trainer's bf16 autocast.
            @functools.wraps(orig_forward)
            def forward(*a: object, **k: object) -> object:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return orig_forward(*a, **k)

            model.forward = forward
            return model

        return wrapper

    pipe.stage._build_transformer = _wrap(pipe.stage._build_transformer)


def _quantize_text_encoder(pipe: DistilledPipeline) -> None:
    """Build Gemma on CPU and 8-bit it onto the GPU, as the trainer does: 12.5 GB resident instead of 24.5."""
    from ltx_trainer.gemma_8bit import quantize_gemma_to_8bit  # noqa: PLC0415

    enc = pipe.prompt_encoder

    def build() -> torch.nn.Module:
        # bitsandbytes converts during the .to(cuda) inside, so the full-precision peak stays on the host.
        text_encoder = enc._text_encoder_builder.build(device=torch.device("cpu"), dtype=enc._dtype).eval()
        return quantize_gemma_to_8bit(text_encoder, torch.device("cuda"))

    enc._build_text_encoder = build


def _compile_config() -> object:
    """LTX_COMPILE=1 compiles every transformer block (static sequence length), as for the project page; the paper ran without."""
    if os.environ.get("LTX_COMPILE", "0") in ("", "0"):
        return None
    from ltx_core.model.transformer.compiling import CompilationConfig  # noqa: PLC0415

    return CompilationConfig(seq_dim_dynamic=False)  # dynamic seq dim gets specialised by the appended-keyframe path


def build_pipeline(
    ckpt: Path,
    precision: str,
    text_encoder_8bit: bool = False,
    lora_strength: float = 1.0,
    video_vae: Path | None = None,
    save_latents: bool = False,
) -> DistilledPipeline:
    """The distilled 8-step pipeline with *ckpt* applied, warm so it is built once per model."""
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps  # noqa: PLC0415
    from ltx_pipelines.distilled import DistilledPipeline  # noqa: PLC0415
    from ltx_pipelines.utils.model_paths import ModelPaths  # noqa: PLC0415
    from ltx_pipelines.utils.types import OffloadMode  # noqa: PLC0415

    pack = Path(os.environ.get("LTX_CKPT_DIR", REPO_ROOT / "checkpoints/LTX-2.5"))
    pipe = DistilledPipeline(
        model_paths=ModelPaths.from_split(
            transformer_path=str(pack / DISTILLED_TRANSFORMER),
            text_encoder_path=str(pack / TEXT_ENCODER),
            video_vae_path=str(video_vae or pack / VIDEO_VAE),
            audio_vae_path=str(pack / AUDIO_VAE),
            duration_head_path=str(pack / DURATION_HEAD),
        ),
        spatial_upsampler_path=None,  # stage 1 only: 2.5 has no upsampler and 2.3's is a different latent space
        loras=[LoraPathStrengthAndSDOps(str(ckpt), lora_strength, LTXV_LORA_COMFY_RENAMING_MAP)],
        device=torch.device("cuda"),
        quantization=None,
        compilation_config=_compile_config(),
        offload_mode=OffloadMode.NONE,
    )
    if precision != "bf16":
        _quantize_transformer(pipe, precision, build_on_cpu=text_encoder_8bit)
    if text_encoder_8bit:
        _quantize_text_encoder(pipe)
    _warm(pipe)
    if save_latents:
        pipe.video_decoder = _LatentTap(pipe.video_decoder)
    return pipe


@torch.inference_mode()
def generate(  # noqa: PLR0913, PLR0917
    pipe: DistilledPipeline,
    prompt: str,
    cond_png: Path,
    cond_frame_idx: int | None,
    spans: list[list[int]],
    labels: list[str],
    stem: Path,
    seed: int,
    extra_conditionings: list | None = None,
    references: list | None = None,
    mouthings: list | None = None,
) -> None:
    """One generation -> ``<stem>.mp4`` (clean) + ``<stem>_preview.mp4`` (span overlay baked in)."""
    from ltx_core.model.video_vae import AUTO_TILING, get_video_chunks_number  # noqa: PLC0415
    from ltx_pipelines.utils.args import ImageConditioningInput  # noqa: PLC0415
    from ltx_pipelines.utils.media_io import encode_video  # noqa: PLC0415

    # Stage 1 runs at half the request, so ask 2x and skip stage 2 to land at the training resolution.
    vid, _, _, tiling = pipe(
        prompt=prompt,
        seed=seed,
        height=RESOLUTION * 2,
        width=RESOLUTION * 2,
        num_frames=NUM_FRAMES,
        frame_rate=float(FPS),
        images=[] if cond_frame_idx is None else [ImageConditioningInput(str(cond_png), cond_frame_idx, 1.0)],
        tiling_config=AUTO_TILING,
        enhance_prompt=False,
        skip_stage_2=True,
        generate_audio=False,
        extra_conditionings=extra_conditionings or (),
    )
    frames = torch.cat(list(vid), dim=0)  # [T, H, W, C] in [0, 1]
    chunks = get_video_chunks_number(NUM_FRAMES, tiling)
    if isinstance(pipe.video_decoder, _LatentTap):  # AUTO tiling depends on free memory, so keep the resolved one
        torch.save({"latent": pipe.video_decoder.last[0], "tiling": tiling, "seed": seed}, f"{stem}.latent.pt")
    annotated = overlay_progress(
        frames.permute(0, 3, 1, 2), spans, span_labels=labels, references=references or (), mouthings=mouthings or ()
    )
    encode_video(
        video=annotated.permute(0, 2, 3, 1).contiguous(),
        fps=FPS,
        audio=None,
        output_path=f"{stem}_preview.mp4",
        video_chunks_number=chunks,
        crf=CRF_PREVIEW,
    )
    # The clean mp4 is the completion marker for resumes, so it is written last and renamed into place.
    encode_video(
        video=frames, fps=FPS, audio=None, output_path=f"{stem}.part.mp4", video_chunks_number=chunks, crf=CRF_CLEAN
    )
    Path(f"{stem}.part.mp4").replace(f"{stem}.mp4")


def checkpoint_metadata(ckpt: Path) -> dict:
    """The LoRA's safetensors metadata (`get_checkpoint_metadata`), {} when it has none."""
    from safetensors import safe_open  # noqa: PLC0415

    with safe_open(str(ckpt), framework="pt") as f:
        return f.metadata() or {}


def icl_metadata(ckpt: Path) -> dict:
    """The reference geometry the LoRA was trained with (`get_checkpoint_metadata`), or {} for a plain LoRA."""
    return {k: v for k, v in checkpoint_metadata(ckpt).items() if k.startswith("in_context_")}


def bg_sampling_config(ckpt: Path, args: argparse.Namespace) -> object:
    """The token-drop rule for this LoRA: ``--bg-drop-rule``, prior settings from its ``bg_drop`` metadata."""
    from ltx_trainer.bg_tokens import sampling_config  # noqa: PLC0415

    cfg = sampling_config(
        checkpoint_metadata(ckpt), tau=args.bg_drop_tau, rings=args.bg_drop_rings, rule=args.bg_drop_rule
    )
    logger.info(f"bg-drop sampling for {ckpt.name}: {cfg}")
    return cfg


def bg_keep(cfg: object, png: Path, cond_frame_idx: int | None) -> object:
    """The ``[H, W]`` kept tokens for one generation; None (the silhouette rule, or no keyframe)."""
    from ltx_trainer.bg_tokens import keyframe_keep  # noqa: PLC0415

    return keyframe_keep(png, cfg) if cond_frame_idx is not None else None


def reference_conditionings(refs: list[str], spans: list[list[int]], ref_root: Path, md: dict) -> list:
    """One `VideoConditionByInContextReference` per (reference, span), built like the trainer does."""
    from ltx_core.conditioning.types.in_context_reference_cond import (  # noqa: PLC0415
        VideoConditionByInContextReference,
        reference_time_bounds,
    )

    drop_first = md.get("in_context_drop_first_latent", "True") == "True"
    y_offset = md.get("in_context_y_offset_px", "height")
    y_offset = float(RESOLUTION) if y_offset == "height" else float(y_offset)
    items = []
    for rel, span in zip(refs, spans, strict=True):
        ref = torch.load(ref_root / rel, map_location="cpu", weights_only=True)
        x = ref["latents"]
        times = reference_time_bounds(x.shape[1], (int(span[0]), int(span[1])), 8, drop_first)
        x = (x[:, 1:] if drop_first else x).unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
        items.append(VideoConditionByInContextReference(x, times, (RESOLUTION // 32) / x.shape[-2], y_offset))
    return items


@functools.lru_cache(maxsize=1)
def _vae_decoder():  # noqa: ANN202
    from ltx_trainer.model_loader import load_video_vae_decoder  # noqa: PLC0415

    pack = Path(os.environ.get("LTX_CKPT_DIR", REPO_ROOT / "checkpoints/LTX-2.5"))
    return load_video_vae_decoder(pack / VIDEO_VAE, device="cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def reference_frames(refs: list[str], ref_root: Path, md: dict) -> list:
    """Decode each reference to PIL frames for the preview's right panel (latent 0 dropped like the model input)."""
    from ltx_trainer.overlay import frames_to_pils  # noqa: PLC0415

    drop_first = md.get("in_context_drop_first_latent", "True") == "True"
    out = []
    for rel in refs:
        x = torch.load(ref_root / rel, map_location="cpu", weights_only=True)["latents"]
        video = _vae_decoder()(
            x.unsqueeze(0).to("cuda", torch.bfloat16), generator=torch.Generator("cuda").manual_seed(0)
        )
        video = ((video[0].permute(1, 0, 2, 3).float() + 1) / 2).clamp(0, 1)  # [F, C, H, W]
        out.append(frames_to_pils(video[1:] if drop_first and video.shape[0] > 1 else video))
    return out


def draw_references(index, labels: list[str], n: int, max_frames: int | None, drop_first: bool, seed: int) -> list[str]:  # noqa: ANN001
    """``n`` distinct references over the labels' pools, dictionary vs segment by ``REF_DICT_P`` like training."""
    import random  # noqa: PLC0415

    from ltx_trainer.datasets import ReferenceIndex  # noqa: PLC0415

    dictionary, segments = [], []
    for g in labels:
        d, s = index.eligible(g, "")
        dictionary += d
        segments += s
    if max_frames is not None:
        dictionary = [e for e in dictionary if e.frames - int(drop_first) <= max_frames]
        segments = [e for e in segments if e.frames - int(drop_first) <= max_frames]
    rng, out = random.Random(seed), []
    while len(out) < n:
        e = ReferenceIndex.choose(dictionary, segments, rng, REF_DICT_P)
        if e is None:
            break
        out.append(e.path)
        (dictionary if e in dictionary else segments).remove(e)
    return out


def resolve_checkpoint(lora: Path, step: int | None) -> Path:
    if lora.is_file():
        return lora
    ckpts = sorted(lora.rglob("checkpoints/lora_weights_step_*.safetensors"))
    if step is not None:
        ckpts = [c for c in ckpts if c.stem.endswith(f"_{step:05d}")]
    if not ckpts:
        raise SystemExit(f"no LoRA checkpoint under {lora} (step={step})")
    return ckpts[-1]


def latent_root(run_dir: Path) -> Path:
    import re  # noqa: PLC0415

    cfg = (run_dir / "training_config.yaml").read_text()
    root = Path(re.search(r"preprocessed_data_root: (.+)", cfg).group(1).strip())
    return root if root.is_absolute() else REPO_ROOT / root


def plan_for(lora: Path, args: argparse.Namespace, k: int, n: int) -> tuple[Path, Path, Path, list[dict]]:  # noqa: PLR0912, PLR0915
    """Resolve one LoRA's checkpoint, write its manifest and return this shard's pending clips."""
    from PIL import Image  # noqa: PLC0415
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    if len(REF_SIGNERS) != 4:
        raise SystemExit(f"expected 4 reference signers for mix4, found {len(REF_SIGNERS)}")
    ckpt = resolve_checkpoint(lora, args.step)
    run_dir = ckpt.parent.parent
    step_dir = run_dir / "eval" / ckpt.stem.replace("lora_weights_step_", "step")
    nested = (args.vocab_json.stem if args.vocab_json is not None else None, args.tag)
    step_dir = step_dir.joinpath(*filter(None, nested))
    step_dir.mkdir(parents=True, exist_ok=True)
    if (step_dir / "manifest.json").exists():  # resumes must not mix 81- and 41-frame renders in one step dir
        old_frames = ep.load_manifest(step_dir).get("num_frames", ep.NUM_FRAMES)
        if old_frames != NUM_FRAMES:
            raise SystemExit(f"{step_dir} holds {old_frames}-frame renders; pass --tag to render {NUM_FRAMES} frames")
    if args.vocab_json is not None:
        vocab = json.loads(args.vocab_json.read_text())
    else:
        vocab = ep.build_vocab(args.latent_root or latent_root(run_dir))
    plan = ep.build_plan(vocab, args.suites, args.groups, SEED)
    if NUM_FRAMES == ep.NATIVE_FRAMES:  # planned in 81-frame coords, then halved (prompt, render and scoring)
        plan = [ep.native_clip(c, vocab) for c in plan]
    for c in plan:
        # A vocab entry's `caption` (bsl1000 group word) reaches the prompt verbatim, as make_spot did in training.
        spots = [
            {
                "gloss": g,
                "start": s0,
                "end": s1,
                **({"caption": vocab[g]["caption"]} if vocab[g].get("caption") else {}),
            }
            for g, (s0, s1) in zip(c["glosses"], c["spans"], strict=True)
        ]
        if c["suite"] in ep.MOUTH_SUITES:  # the group's mouthed word, peak half-way through the span
            bad = [g for g in c["glosses"] if not vocab[g].get("mouthing")]
            if bad:
                raise SystemExit(f"{c['suite']} needs `mouthing` for {bad}: pass mouthing_vocab.json as --vocab-json")
            c["mouthings"] = [
                {
                    "word": vocab[g]["mouthing"],
                    "frame": (f := s0 + round(ep.MOUTH_PEAK_REL * (s1 - s0))),
                    "start": max(0, f - 30),
                }
                for g, (s0, s1) in zip(c["glosses"], c["spans"], strict=True)
            ]
            mouthings = c["mouthings"]
        else:
            mouthings = [] if c["suite"] in ep.RANDOM_SPAN_SUITES else None  # the default [SPEECH] line, no word
        c["prompt"] = build_spots_prompt(spots, seed=c["prompt_seed"], reference=c.get("icl"), mouthings=mouthings)
    if any("icl" in c for c in plan):
        from ltx_trainer.datasets import ReferenceIndex  # noqa: PLC0415

        ref_root = args.ref_root or (args.latent_root or latent_root(run_dir)) / "ref_latents"
        index = ReferenceIndex.load(ref_root, keep_signbank=True)
        icl_md = icl_metadata(ckpt)
        drop_first = icl_md.get("in_context_drop_first_latent", "True") == "True"
        missing, picks, short = set(), {}, set()
        for c in plan:
            if "icl" not in c:
                continue
            if "ref_pick" in c:  # one clip per drawn reference; the pool spans the group's member labels
                g = c["glosses"][0]
                if g not in picks:
                    members = vocab[g].get("members") or [g]
                    n_refs = ep.RANDOM_SPAN_SUITES[c["suite"]]
                    picks[g] = draw_references(
                        index, members, n_refs, args.max_ref_frames, drop_first, SEED ^ zlib.crc32(g.encode())
                    )
                    if len(picks[g]) < n_refs:
                        (missing if not picks[g] else short).add(g)
                if c["ref_pick"] < len(picks[g]):
                    c["refs"] = [picks[g][c["ref_pick"]]]
                continue
            refs = []
            for g in c["glosses"]:
                dictionary, segments = index.eligible(g, "")
                pool = dictionary or segments if args.ref_source == "bsldict" else segments or dictionary
                if not pool:
                    missing.add(g)
                    break
                refs.append(pool[0].path)
            c["refs"] = refs
        if missing:
            logger.warning(
                "%d glosses have no reference under %s; their in-context clips are skipped", len(missing), ref_root
            )
        if short:
            logger.warning(
                "%d glosses have fewer references than clips planned; the extra clips are skipped", len(short)
            )
        plan = [c for c in plan if "icl" not in c or (c.get("refs") and len(c["refs"]) == len(c["glosses"]))]
        if not icl_md:
            logger.warning("%s carries no in_context_* metadata; using the default reference geometry", ckpt.name)
    else:
        ref_root, icl_md = None, {}
    cond_pngs = REF_SIGNERS_BY_COND  # one per clip, seeded pick
    names = list(cond_pngs)
    for c in plan:
        c["cond_image"] = names[cond_choice(c["name"], len(names))]
        c["seed"] = clip_seed(c["glosses"][0] if "ref_pick" in c else c["name"])  # same noise across a gloss's refs
    if args.prompts_from:  # captions as an earlier render wrote them (signfuse's wording has changed since)
        old = {(c["suite"], c["name"]): c["prompt"] for c in ep.load_manifest(args.prompts_from)["clips"]}
        lost = [c["name"] for c in plan if (c["suite"], c["name"]) not in old]
        if lost:
            raise SystemExit(f"--prompts-from {args.prompts_from} lacks {len(lost)} planned clips, e.g. {lost[0]}")
        for c in plan:
            c["prompt"] = old[(c["suite"], c["name"])]
    manifest = {
        "checkpoint": str(ckpt),
        "seed": SEED,
        "seeding": "per_clip",
        "cond_images": [str(p) for p in REF_SIGNERS],
        "ref_root": str(ref_root) if ref_root else None,
        "in_context": icl_md,
        "num_frames": NUM_FRAMES,
        "interp": 1 if NUM_FRAMES == ep.NATIVE_FRAMES else 2,  # rendered frames per real 25 fps frame
        "resolution": RESOLUTION,
        "fps": FPS,
        "vocab": vocab,
        "clips": plan,
    }
    ep.write_json_atomic(step_dir / "manifest.json", manifest)
    for png_name, src in cond_pngs.items():
        cond_png = step_dir / png_name
        if cond_png.exists():
            continue
        cond = np.asarray(Image.open(src).convert("RGB"))
        if cond.shape[:2] != (RESOLUTION, RESOLUTION):
            raise SystemExit(f"{src}: frame is {cond.shape[1]}x{cond.shape[0]}, expected {RESOLUTION} square")
        Image.fromarray(cond).save(cond_png)
    todo = [c for i, c in enumerate(plan) if i % n == k and not ep.clip_path(step_dir, c).exists()]
    logger.info(
        "%s: plan %d clips, shard %d/%d -> %d to generate in %s", ckpt.name, len(plan), k, n, len(todo), step_dir
    )
    return ckpt, step_dir, todo, (ref_root, icl_md)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("loras", nargs="+", type=Path, help="Experiment dirs (newest run) or .safetensors")
    p.add_argument("--step", type=int, default=None, help="checkpoint step (default: latest)")
    p.add_argument(
        "--suites",
        nargs="+",
        default=list(ep.DEFAULT_SUITES),
        choices=list(ep.SUITES),
        help="default: both",
    )
    p.add_argument(
        "--groups",
        nargs="+",
        default=None,
        choices=list(ep.GROUP_ORDER),
        help="restrict the vocabulary to these frequency groups (e.g. orig10 for old LoRAs)",
    )
    p.add_argument("--shard", default="0/1", help="k/n: generate every n-th clip of the plan, offset k")
    p.add_argument(
        "--precision",
        default="bf16",
        choices=["bf16", "int8-quanto", "fp8-quanto"],
        help="bf16 (~42 GB) fits an A100 80GB alongside the text encoder; int8-quanto halves it",
    )
    p.add_argument(
        "--text-encoder-8bit",
        action="store_true",
        help="bitsandbytes 8-bit Gemma (24.5 -> 12.5 GB) and a CPU-staged transformer build; fits a 48 GB card",
    )
    p.add_argument("--signfuse-src", type=Path, default=Path("signfuse/src").expanduser())
    p.add_argument(
        "--latent-root",
        type=Path,
        default=None,
        help="latent leaf for the span lengths (default: the run's preprocessed_data_root)",
    )
    p.add_argument(
        "--vocab-json",
        type=Path,
        default=None,
        help="vocabulary override, {label: {groups, span_len, n_spottings}}; outputs nest under its stem",
    )
    p.add_argument("--tag", default=None, help="nest the outputs one level deeper under step<NNNNN>/.../<tag>/")
    p.add_argument(
        "--ref-root",
        type=Path,
        default=None,
        help="reference store for the in-context suites (default: <latent root>/ref_latents)",
    )
    p.add_argument(
        "--ref-source", default="bsldict", choices=["bsldict", "segment"], help="preferred reference per gloss"
    )
    p.add_argument(
        "--max-ref-frames", type=int, default=None, help="skip references longer than this (appended latent frames)"
    )
    p.add_argument(
        "--bg-drop",
        action="store_true",
        help="forward only the signer's tokens at every denoising step (ltx_trainer.bg_tokens.TokenDropDenoiser); "
        "outputs nest under --tag (default bgdrop)",
    )
    p.add_argument(
        "--bg-drop-rule",
        default="auto",
        choices=["auto", "silhouette", "prior"],
        help="silhouette: the keyframe's silhouette grown by --bg-drop-rings; prior: the face prior placed by the "
        "keyframe's face box (bg_faces.json beside it); auto: silhouette on a cutout keyframe, else prior",
    )
    p.add_argument("--bg-drop-tau", type=float, default=2.0, help="foreground threshold on the latent distance")
    p.add_argument("--bg-drop-rings", type=int, default=3, help="rings kept around the keyframe silhouette")
    p.add_argument("--video-vae", type=Path, default=None, help="whole VAE file to decode with (default: the pack's)")
    p.add_argument(
        "--prompts-from", type=Path, default=None, help="step dir whose manifest supplies every clip's prompt"
    )
    p.add_argument(
        "--save-latents", action="store_true", help="also write <name>.latent.pt, the latent the decoder received"
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=ep.NUM_FRAMES,
        choices=[ep.NUM_FRAMES, ep.NATIVE_FRAMES],
        help="81: BiT 2x slow motion (default); 41: real-speed renders for the w/o-BiT generators, spans halved",
    )
    p.add_argument("--dry-run", action="store_true", help="write the manifest and exit")
    args = p.parse_args()
    global NUM_FRAMES  # noqa: PLW0603  read by plan_for / generate
    NUM_FRAMES = args.num_frames
    if args.bg_drop:
        from ltx_trainer.bg_tokens import TokenDropDenoiser, install_token_drop  # noqa: PLC0415

        bg_state = install_token_drop()
        bg_state["grid"] = ((NUM_FRAMES - 1) // 8 + 1, RESOLUTION // 32, RESOLUTION // 32)  # stage 1 renders here
        args.tag = args.tag or "bgdrop"

    sys.path.insert(0, str(args.signfuse_src))
    from tqdm import tqdm  # noqa: PLC0415

    k, n = (int(x) for x in args.shard.split("/"))
    plans = [plan_for(lora, args, k, n) for lora in args.loras]
    if args.dry_run:
        return
    bar = tqdm(total=sum(len(t) for _, _, t, _ in plans), unit="video")
    for ckpt, step_dir, todo, (ref_root, icl_md) in plans:
        if not todo:
            continue
        pipe = build_pipeline(
            ckpt, args.precision, args.text_encoder_8bit, video_vae=args.video_vae, save_latents=args.save_latents
        )
        if args.bg_drop:
            bg_state["cfg"] = bg_sampling_config(ckpt, args)
        times = []
        try:
            for c in todo:
                path = ep.clip_path(step_dir, c)
                path.parent.mkdir(exist_ok=True)
                bar.set_postfix_str(f"{c['suite']} {c['name'][-32:]}")
                t0 = time.perf_counter()
                cond_png = step_dir / c["cond_image"]
                if args.bg_drop:  # the face entry sits beside the source image, not the copy in the step dir
                    src = REF_SIGNERS_BY_COND[c["cond_image"]]
                    bg_state["keep"] = bg_keep(bg_state["cfg"], src, c["cond_frame_idx"])
                extra = reference_conditionings(c["refs"], c["spans"], ref_root, icl_md) if c.get("refs") else None
                if args.bg_drop:  # each reference keeps its own foreground, as in training
                    bg_state["ref_frames"] = [r.latent.shape[2] for r in extra] if extra else None
                shown = reference_frames(c["refs"], ref_root, icl_md) if c.get("refs") else None
                generate(
                    pipe,
                    c["prompt"],
                    cond_png,
                    c["cond_frame_idx"],
                    c["spans"],
                    c["glosses"],
                    path.with_suffix(""),
                    c["seed"],
                    extra,
                    shown,
                    c.get("mouthings"),
                )
                times.append(time.perf_counter() - t0)
                bar.update(1)
        finally:
            if times:
                ep.write_json_atomic(
                    step_dir / f"timing_shard{k}of{n}.json",
                    {
                        "clips": len(times),
                        "sec_per_clip": sum(times) / len(times),
                        "sec_per_clip_warm": sum(times[1:]) / max(len(times) - 1, 1),  # first clip builds lazily
                        "times": [round(t, 1) for t in times],
                        "gpu": torch.cuda.get_device_name(0),
                        "precision": args.precision,
                        "text_encoder_8bit": args.text_encoder_8bit,
                        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 1),
                        **({"bg_drop": TokenDropDenoiser.last_stats} if args.bg_drop else {}),  # the last clip's
                    },
                )
            del pipe
            gc.collect()
            torch.cuda.empty_cache()
    bar.close()


if __name__ == "__main__":
    main()
