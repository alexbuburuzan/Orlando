#!/usr/bin/env python
"""Fill the signer-cutout cache: a lossless zstd array per clip, plus an mp4 preview beside it.

    read -> scale -> slowmo (BiT) -> matting -> bystander filter -> re-matte -> composite

Clip selection goes through ``build_dataset``.
Clips already cached are skipped, so a re-run resumes.

    python scripts/preview_preprocessing.py --config configs/data/bobsl.yaml \
        --num-clips 1000 load.latent=false load.require_latent=false
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from omegaconf import OmegaConf  # noqa: E402

import signfuse.data.datasets  # noqa: E402, F401  (registers the dataset builders)
from signfuse.data.datasets.clip_dataset import source_times  # noqa: E402
from signfuse.data.registry import build_dataset  # noqa: E402
from signfuse.data.slowmo import source_frames_for  # noqa: E402
from signfuse.data.video import read_clip  # noqa: E402
from signfuse.preprocessing.cache import cutout_key, cutout_path, find_cutout, save_cutout  # noqa: E402
from signfuse.preprocessing.colours import BG_COLOURS  # noqa: E402
from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline  # noqa: E402
from signfuse.utils.config import load_config  # noqa: E402
from signfuse.utils.paths import resolve_path  # noqa: E402


def source_frames(clip, num_frames: int, speed: int, video_root: Path,
                  bg: tuple[int, int, int]) -> list[np.ndarray]:
    """The clip's raw window as RGB uint8 frames, framed exactly as the loader frames it.

    Padding is dropped here: it must not reach the matte, and the pipeline holds the tail itself.
    """
    video, n_real = read_clip(
        clip.resolved_video_path(video_root),
        clip.start_frame,
        clip.end_frame,
        num_frames=source_frames_for(num_frames, speed) if speed >= 2 else num_frames,
        crop=clip.extra.get("crop"),
        crop_frac=clip.extra.get("crop_frac"),
        pad_color=bg,
        times=source_times(clip),
    )
    arr = (video[:n_real].clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
    return [np.ascontiguousarray(f) for f in arr]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="signfuse data config, for clip selection only")
    p.add_argument("--split", default="train")
    p.add_argument("--num-clips", type=int, default=10)
    p.add_argument("--clip-id", action="append", default=[], metavar="ID",
                   help="repeatable; process exactly these clips instead of sampling by stride")
    p.add_argument("--out", help="cutout cache dir; defaults to the config's cutout.dir")
    p.add_argument("--previews", metavar="DIR",
                   help="send the per-clip mp4s here instead of beside the cached array")
    p.add_argument("--matting-res", type=int, nargs=2, default=[512, 512],
                   help="matting input size; 512x512 is 2.8x faster than 1024x768 at IoU 0.996")
    p.add_argument("--expand", type=float, default=0.10,
                   help="dilate the signer instance mask before intersecting the matte")
    p.add_argument("--no-rematte", action="store_true",
                   help="skip the sapiens re-run on frames the bystander filter changed")
    p.add_argument("--no-bystander-filter", action="store_true",
                   help="keep the raw matte even on frames with more than one person")
    p.add_argument("--colour", choices=sorted(BG_COLOURS),
                   help="force this background instead of the clip's deterministic palette pick")
    p.add_argument("--source-bg", action="store_true",
                   help="force source-background fills; default follows cutout.source_bg per clip")
    p.add_argument("--shard", metavar="I/N", help="cut only shard I of N, to spread a set over GPUs")
    p.add_argument("--overwrite", action="store_true", help="re-cut clips already in the cache")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()

    if args.colour and args.source_bg:
        raise SystemExit("--colour and --source-bg both set the background; pick one")

    cfg = load_config(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    dataset = build_dataset(cfg, split=args.split)
    clips = dataset.clips
    if args.clip_id:
        want = set(args.clip_id)
        picked = [c for c in clips if str(c.clip_id) in want]
        missing = want - {str(c.clip_id) for c in picked}
        if missing:
            raise SystemExit(f"unknown clip ids: {sorted(missing)}")
    else:
        step = max(1, len(clips) // args.num_clips)
        picked = clips[::step][: args.num_clips]
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        picked = picked[i::n]

    out_root = resolve_path(args.out or OmegaConf.select(cfg, "cutout.dir"))
    previews = resolve_path(args.previews) if args.previews else None
    scratch = out_root / ".work"
    fps = float(OmegaConf.select(cfg, "clip.fps", default=25.0) or 25.0)
    speed = int(OmegaConf.select(cfg, "slowmo.playback_speed", default=1) or 1)
    pipeline = CutoutPipeline(
        CutoutConfig(resolution=int(dataset.resolution[0]), factor=max(speed, 1),
                     source_bg=args.source_bg or dataset.cutout_source_bg,
                     slowmo=str(OmegaConf.select(cfg, "slowmo.strategy", default="bit")),
                     fps=fps, matting_res=tuple(args.matting_res), expand=args.expand,
                     bystander=not args.no_bystander_filter, rematte=not args.no_rematte,
                     device=args.device),
        scratch=scratch)
    print(f"[cutout] {len(clips)} clips available, cutting {len(picked)} into {out_root}")

    summary = out_root / (f"summary_{args.shard.replace('/', '-')}.json" if args.shard else "summary.json")
    # Keyed by clip id and seeded from the previous run: a resume must extend the record, not replace it.
    records = ({r["clip_id"]: r for r in json.loads(summary.read_text())} if summary.exists() else {})
    t_start = time.perf_counter()
    for i, clip in enumerate(picked):
        key = cutout_key(clip)
        if not args.overwrite and find_cutout(out_root, clip.dataset, clip.video_id, key):
            continue
        try:
            clip_speed = max(int(clip.extra.get("slowmo_speed", speed)), 1)
            frames = source_frames(clip, dataset.num_frames, clip_speed, dataset.video_root,
                                   (105, 66, 140))
            colour = (args.colour, BG_COLOURS[args.colour]) if args.colour else None
            # Mixture clips carry their component's policy; the explicit flag wins for debugging.
            src_bg = None if args.source_bg else clip.extra.get("cutout_source_bg")
            cutout, rec = pipeline.run(frames, key, factor=clip_speed, colour=colour,
                                       target_len=dataset.num_frames,
                                       source_bg=None if src_bg is None else bool(src_bg))

            arr = np.stack(cutout)
            # A source background's colour is data dependent, so the name only exists after the run.
            path = cutout_path(out_root, clip.dataset, clip.video_id, key, rec["bg_colour"])
            save_cutout(arr, path, fps=fps, preview_dir=previews)
            rec["clip_id"], rec["array_mib"] = clip.clip_id, round(path.stat().st_size / 2**20, 2)
            records[clip.clip_id] = rec
        except Exception as exc:  # noqa: BLE001 -- one bad clip must not lose the rest
            print(f"[cutout] FAILED {clip.clip_id}: {type(exc).__name__}: {exc}", flush=True)
            records[clip.clip_id] = {"clip_id": clip.clip_id, "error": f"{type(exc).__name__}: {exc}"}
        done = i + 1
        rate = (time.perf_counter() - t_start) / done
        print(f"[cutout] {done}/{len(picked)} {rate:.1f}s/clip "
              f"eta {rate * (len(picked) - done) / 3600:.1f}h {clip.clip_id}", flush=True)
        summary.write_text(json.dumps(list(records.values()), indent=2))

    pipeline.close()
    print(f"[cutout] wrote {summary}")


if __name__ == "__main__":
    main()
