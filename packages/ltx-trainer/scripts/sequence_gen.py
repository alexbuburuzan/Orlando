"""Free-form gloss-sequence generation on the eval inference path (no protocol plan).

Give an ordered gloss list; spans use each gloss's mean training length (``eval_protocol.build_vocab``),
laid out sequentially with a small gap. ``--num-frames`` omitted -> the smallest 8k+1 that fits at full
span length; given -> spans shrink by a common scale to fit (the s4 mechanism). One video per
``--cond-image``, conditioned outside the clip (default frame ``num_frames + 169``, the training
offset of ref250 past an 81-frame window):

    python sequence_gen.py outputs/<exp> --step 20000 \\
        --glosses slow river church --cond-image data/BOBSL/test_signer_reference_cutouts/*.png

``--random N`` instead samples N clips: each picks ``--k`` glosses (subset of --glosses, order shuffled)
and one of the cond images, at ``--num-frames`` (default 81 there). Deterministic in --seed.

``--icl`` appends each gloss's in-context reference (``--ref-root``, repeatable, first store holding the
gloss wins) at its span and uses the placeholder caption, like the eval's icl suites.
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import random
import sys
import time
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as qe
import eval_protocol as ep

from ltx_trainer import logger
from ltx_trainer.overlay import overlay_progress

if TYPE_CHECKING:
    from ltx_trainer.datasets import ReferenceIndex

REPO_ROOT = qe.REPO_ROOT
RESOLUTION, FPS = qe.RESOLUTION, qe.FPS


def round_frames(n: int) -> int:
    """Smallest frame count >= n satisfying frames % 8 == 1."""
    return n + (1 - n) % 8


def layout(
    span_lens: list[int], gap: int, start: int, tail: int, num_frames: int | None, dense: bool = False
) -> tuple[list, int, float]:
    """Sequential spans with >= gap between; slack spreads into the gaps (mirrors ep.pack_spans), or with
    ``dense`` stays at the end so every gap is exactly ``gap``."""
    k = len(span_lens)
    if num_frames is None:
        num_frames = round_frames(start + sum(span_lens) + gap * (k - 1) + tail)
    avail = num_frames - start - tail - gap * (k - 1)
    scale = min(1.0, avail / sum(span_lens))
    lens = [max(ep.PACK_MIN_LEN, int(n * scale)) for n in span_lens]
    slack = avail - sum(lens)
    if slack < 0:
        raise SystemExit(f"{k} spans of {span_lens} cannot fit in {num_frames} frames")
    if dense:
        gaps = [gap] * (k - 1)
    else:
        gaps = [gap + slack // max(k - 1, 1) + (i < slack % max(k - 1, 1)) for i in range(k - 1)]
    spans, pos = [], start
    for i, n in enumerate(lens):
        spans.append([pos, pos + n - 1])
        pos += n + (gaps[i] if i < k - 1 else 0)
    return spans, num_frames, round(scale, 4)


def generate(  # noqa: PLR0913, PLR0917
    pipe: object,
    prompt: str,
    cond_png: Path | None,
    cond_frame_idx: int | list[int] | None,
    spans: list[list[int]],
    labels: list[str],
    num_frames: int,
    stem: Path,
    seed: int,
    extra_conditionings: list | None = None,
    references: list | None = None,
    mouthings: list | None = None,
) -> None:
    """qe.generate with a per-call frame count -> ``<stem>.mp4`` + ``<stem>_preview.mp4``."""
    import torch  # noqa: PLC0415

    from ltx_core.model.video_vae import AUTO_TILING, get_video_chunks_number  # noqa: PLC0415
    from ltx_pipelines.utils.args import ImageConditioningInput  # noqa: PLC0415
    from ltx_pipelines.utils.media_io import encode_video  # noqa: PLC0415

    frames = [] if cond_frame_idx is None else [cond_frame_idx] if isinstance(cond_frame_idx, int) else list(cond_frame_idx)
    with torch.inference_mode():
        vid, _, _, tiling = pipe(
            prompt=prompt,
            seed=seed,
            height=RESOLUTION * 2,
            width=RESOLUTION * 2,
            num_frames=num_frames,
            frame_rate=float(FPS),
            images=[ImageConditioningInput(str(cond_png), i, 1.0) for i in frames],
            tiling_config=AUTO_TILING,
            enhance_prompt=False,
            skip_stage_2=True,
            generate_audio=False,
            extra_conditionings=extra_conditionings or (),
        )
        frames = torch.cat(list(vid), dim=0)
    chunks = get_video_chunks_number(num_frames, tiling)
    annotated = overlay_progress(
        frames.permute(0, 3, 1, 2), spans, span_labels=labels, references=references or (), mouthings=mouthings or ()
    )
    encode_video(
        video=annotated.permute(0, 2, 3, 1).contiguous(),
        fps=FPS,
        audio=None,
        output_path=f"{stem}_preview.mp4",
        video_chunks_number=chunks,
        crf=qe.CRF_PREVIEW,
    )
    encode_video(
        video=frames, fps=FPS, audio=None, output_path=f"{stem}.part.mp4", video_chunks_number=chunks, crf=qe.CRF_CLEAN
    )
    Path(f"{stem}.part.mp4").replace(f"{stem}.mp4")


def resolve_cond_idx(arg: str, num_frames: int) -> int | None:
    if arg == "auto":
        return num_frames + 169
    if arg == "none":
        return None
    idx = int(arg)
    if idx < num_frames:
        logger.warning("cond_frame_idx %d is INSIDE the %d-frame clip", idx, num_frames)
    return idx


def pick_reference(gloss: str, roots: list[Path], source: str) -> str:
    """Absolute path of the gloss's preferred reference from the first store that holds one."""
    for root in roots:
        index = _reference_index(root)
        dictionary, segments = index.eligible(gloss, "")
        pool = dictionary or segments if source == "bsldict" else segments or dictionary
        if pool:
            return str((index.root / pool[0].path).resolve())
    raise SystemExit(f"no reference for {gloss!r} under {[str(r) for r in roots]}")


@functools.lru_cache(maxsize=None)
def _reference_index(root: Path) -> "ReferenceIndex":
    from ltx_trainer.datasets import ReferenceIndex  # noqa: PLC0415

    return ReferenceIndex.load(root, keep_signbank=True)


def build_clips(args: argparse.Namespace, vocab: dict) -> list[dict]:
    """The clip plan: fixed sequence x cond images, or --random N sampled scenarios."""
    clips = []
    if args.random is None:
        if args.spans:
            spans = [[int(v) for v in sp.split("-")] for sp in args.spans]
            if len(spans) != len(args.glosses):
                raise SystemExit(f"{len(args.spans)} spans for {len(args.glosses)} glosses")
            num_frames = args.num_frames or round_frames(max(e for _, e in spans) + args.tail + 1)
            scale = 1.0
        else:
            spans, num_frames, scale = layout(
                [vocab[g]["span_len"] for g in args.glosses],
                args.gap,
                args.start,
                args.tail,
                args.num_frames,
                args.dense,
            )
        if args.each:  # one single-gloss clip per (gloss, cond image), all in one process
            for g in args.glosses:
                sp, nf, sc = layout(
                    [vocab[g]["span_len"]], args.gap, args.start, args.tail, args.num_frames, args.dense
                )
                for png in args.cond_image:
                    name = f"{g}__{png.stem.split('__')[0]}"
                    clips.append(
                        {
                            "name": name,
                            "glosses": [g],
                            "spans": sp,
                            "scale": sc,
                            "num_frames": nf,
                            "cond_image": str(png),
                            "prompt_seed": args.seed,
                            "seed": qe.clip_seed(name, args.seed),
                        }
                    )
            return clips
        for png in args.cond_image:
            clips.append(
                {
                    "name": png.stem,
                    "glosses": args.glosses,
                    "spans": spans,
                    "scale": scale,
                    "num_frames": num_frames,
                    "cond_image": str(png),
                    "prompt_seed": args.seed,
                    "seed": qe.clip_seed(png.stem, args.seed),
                }
            )
        return clips
    num_frames = args.num_frames or ep.NUM_FRAMES
    for i in range(args.random):
        rng = random.Random(args.seed ^ zlib.crc32(f"clip{i}".encode()))
        glosses = rng.sample(args.glosses, rng.choice(args.k))
        png = rng.choice(args.cond_image)
        spans, _, scale = layout([vocab[g]["span_len"] for g in glosses], args.gap, args.start, args.tail, num_frames)
        clips.append(
            {
                "name": f"{i:02d}__{'+'.join(glosses)}__{png.stem.split('__')[0]}",
                "glosses": glosses,
                "spans": spans,
                "scale": scale,
                "num_frames": num_frames,
                "cond_image": str(png),
                "prompt_seed": args.seed ^ zlib.crc32(f"prompt{i}".encode()),
                "seed": qe.clip_seed(f"clip{i}", args.seed),
            }
        )
    return clips


def main() -> None:  # noqa: PLR0912, PLR0915
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lora", type=Path, help="experiment dir (newest run) or .safetensors")
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--glosses", nargs="+", required=True, help="ordered vocab labels (the pool, with --random)")
    p.add_argument("--cond-image", nargs="+", type=Path, required=True, help="512x512 cutout PNG(s)")
    p.add_argument("--random", type=int, default=None, help="sample this many random clips instead")
    p.add_argument("--k", nargs="+", type=int, default=[2, 3], help="glosses per clip choices (--random)")
    p.add_argument(
        "--each", action="store_true", help="one single-gloss clip per (gloss, cond image) instead of one sequence"
    )
    p.add_argument("--num-frames", type=int, default=None, help="must be 8k+1; default: fit full spans (81 w/ random)")
    p.add_argument("--spans", nargs="+", default=None, help="explicit s0-s1 output-frame span per gloss (real timing)")
    p.add_argument("--gap", type=int, default=ep.PACK_GAP, help="min frames between spans")
    p.add_argument("--dense", action="store_true", help="keep every gap exactly --gap; slack goes to the end")
    p.add_argument("--start", type=int, default=ep.PACK_START, help="lead-in before the first span")
    p.add_argument("--tail", type=int, default=3, help="margin after the last span")
    p.add_argument("--cond-frame-idx", default="auto", help="int, or auto = num_frames + 169, or none (text-only)")
    p.add_argument("--seed", type=int, default=qe.SEED)
    p.add_argument("--precision", default="bf16", choices=["bf16", "int8-quanto", "fp8-quanto"])
    p.add_argument("--text-encoder-8bit", action="store_true", help="8-bit Gemma + CPU-staged build (48 GB card)")
    p.add_argument("--out", type=Path, default=None, help="default: <run dir>/sequence_gen/step<NNNNN>")
    p.add_argument("--tag", default=None, help="output subdir name; default: joined glosses / randomN")
    p.add_argument("--latent-root", type=Path, default=None, help="span-length source; default: the run's")
    p.add_argument("--vocab-json", type=Path, default=None, help="eval vocab json instead of the latent root")
    p.add_argument("--signfuse-src", type=Path, default=Path("signfuse/src").expanduser())
    p.add_argument("--icl", action="store_true", help="in-context references with the placeholder caption")
    p.add_argument(
        "--no-mouthing", action="store_true", help="default [SPEECH] line, no word (as in the eval's suites)"
    )
    p.add_argument("--ref-root", type=Path, action="append", default=None, help="reference store(s); default: run's")
    p.add_argument("--ref-source", default="bsldict", choices=["bsldict", "segment"], help="preferred reference")
    p.add_argument("--bg-drop", action="store_true", help="forward only the signer's tokens (as eval.py --bg-drop)")
    p.add_argument("--bg-drop-rule", default="auto", choices=["auto", "silhouette", "prior"], help="as in eval.py")
    p.add_argument("--bg-drop-tau", type=float, default=2.0)
    p.add_argument("--bg-drop-rings", type=int, default=3)
    p.add_argument("--pose-head", action="append", nargs="?", const="laststep", default=None,
                   help="pose out of the last distilled step, no extra pass: laststep or name=<pca.pt>,<models.pt>")
    p.add_argument("--dry-run", action="store_true", help="print the plan and manifest, no GPU work")
    args = p.parse_args()

    sys.path.insert(0, str(args.signfuse_src))
    from signfuse.data.prompts import build_spots_prompt  # noqa: PLC0415

    ckpt = qe.resolve_checkpoint(args.lora, args.step)
    run_dir = ckpt.parent.parent
    if args.vocab_json is not None:
        vocab = json.loads(args.vocab_json.read_text())
    else:
        vocab = ep.build_vocab(args.latent_root or qe.latent_root(run_dir))
    missing = [g for g in args.glosses if g not in vocab]
    if missing and not args.spans:  # explicit spans need no span_len, so any labelled gloss goes
        raise SystemExit(f"not in vocab: {missing}")
    if args.num_frames is not None and args.num_frames % 8 != 1:
        raise SystemExit(f"--num-frames must satisfy n % 8 == 1, got {args.num_frames}")
    clips = build_clips(args, vocab)
    icl_md = {}
    if args.icl:
        icl_md = qe.icl_metadata(ckpt) or {}
        roots = args.ref_root or [(args.latent_root or qe.latent_root(run_dir)) / "ref_latents"]
        for c in clips:
            c["refs"] = [pick_reference(g, roots, args.ref_source) for g in c["glosses"]]
    for c in clips:
        c["cond_frame_idx"] = resolve_cond_idx(args.cond_frame_idx, c["num_frames"])
        # A vocab `caption` (bsl1000 group word) reaches the prompt, label and mouthing verbatim, as in eval.py.
        c["words"] = [vocab[g].get("caption") or g for g in c["glosses"]]
        spots = [
            {"gloss": g, "start": s0, "end": s1, **({"caption": w} if w != g else {})}
            for g, w, (s0, s1) in zip(c["glosses"], c["words"], c["spans"], strict=True)
        ]
        # one prompted peak per span, half-way through it, shown as a single-frame tick
        c["mouthings"] = (
            []
            if args.no_mouthing
            else [
                {"word": w, "frame": (f := s0 + round(ep.MOUTH_PEAK_REL * (s1 - s0))), "start": f, "spot": i}
                for i, (w, (s0, s1)) in enumerate(zip(c["words"], c["spans"], strict=True))
            ]
        )
        reference = "placeholder" if args.icl else None
        c["prompt"] = build_spots_prompt(spots, seed=c["prompt_seed"], reference=reference, mouthings=c["mouthings"])
        logger.info(
            "%s: %d frames, scale %.3f, cond @ %s | %s",
            c["name"],
            c["num_frames"],
            c["scale"],
            c["cond_frame_idx"],
            " ".join(f"{g}[{s0}-{s1}]" for g, (s0, s1) in zip(c["glosses"], c["spans"], strict=True)),
        )

    tag = args.tag or (f"random{args.random}_seed{args.seed}" if args.random else "+".join(args.glosses))
    if args.icl and not args.tag:
        tag += "__icl_placeholder"
    out_dir = (args.out or run_dir / "sequence_gen" / ckpt.stem.replace("lora_weights_step_", "step")) / tag
    manifest = {
        "checkpoint": str(ckpt),
        "seed": args.seed,
        "resolution": RESOLUTION,
        "fps": FPS,
        "cond_images": [str(p) for p in args.cond_image],
        "icl": "placeholder" if args.icl else None,
        "in_context": icl_md,
        "clips": clips,
    }
    if args.dry_run:
        sys.stdout.write(json.dumps(manifest, indent=1) + "\n")
        return

    import torch  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    for png in args.cond_image:
        w, h = Image.open(png).size
        if (h, w) != (RESOLUTION, RESOLUTION):
            raise SystemExit(f"{png}: {w}x{h}, expected {RESOLUTION} square")

    out_dir.mkdir(parents=True, exist_ok=True)
    ep.write_json_atomic(out_dir / "manifest.json", manifest)
    pipe = qe.build_pipeline(ckpt, args.precision, args.text_encoder_8bit)
    tap = None
    if args.pose_head:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "readout"))
        from laststep import PoseTap, parse_heads  # noqa: PLC0415

        tap = PoseTap(parse_heads(args.pose_head))
        tap.attach(pipe)
    if args.bg_drop:
        from ltx_trainer.bg_tokens import install_token_drop  # noqa: PLC0415

        bg_state = install_token_drop()
        bg_state["cfg"] = qe.bg_sampling_config(ckpt, args)
    try:
        for c in clips:
            stem = out_dir / c["name"]
            if stem.with_suffix(".mp4").exists():
                logger.info("skip %s (exists)", stem.name)
                continue
            t0 = time.perf_counter()
            if args.bg_drop:
                bg_state["grid"] = ((c["num_frames"] - 1) // 8 + 1, RESOLUTION // 32, RESOLUTION // 32)
                bg_state["keep"] = qe.bg_keep(bg_state["cfg"], Path(c["cond_image"]), c["cond_frame_idx"])
            extra = qe.reference_conditionings(c["refs"], c["spans"], Path("/"), icl_md) if c.get("refs") else None
            if args.bg_drop:
                bg_state["ref_frames"] = [r.latent.shape[2] for r in extra] if extra else None
            shown = qe.reference_frames(c["refs"], Path("/"), icl_md) if c.get("refs") else None
            if tap:
                tap.start_clip(c["num_frames"], RESOLUTION)
            generate(
                pipe,
                c["prompt"],
                Path(c["cond_image"]),
                c["cond_frame_idx"],
                c["spans"],
                c["words"],
                c["num_frames"],
                stem,
                c["seed"],
                extra,
                shown,
                c["mouthings"],
            )
            if tap:
                meta = {"name": c["name"], "spans": c["spans"], "glosses": c["glosses"]}
                tap.save(stem.with_suffix(".pose.pt"), meta)
            logger.info("%s: %.1f s", stem.name, time.perf_counter() - t0)
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
