#!/usr/bin/env python
"""Fill the signer-cutout cache: an x264 4:4:4 mkv per clip (``--persist video``), or a lossless zstd array plus an
mp4 preview beside it.

    read -> scale -> slowmo (BiT) -> matting -> bystander filter -> re-matte -> composite

Beside every cutout: its soft matte ``<clip>__alpha.mkv`` (grey x264) and ``<clip>__signmatch.npz``, SignMatch
vectors per spotting on the raw crop and on the cutout (``scripts/signmatch_flags.py`` turns them into the drop list).
Clip selection goes through ``build_dataset``.
Clips already cached are skipped, so a re-run resumes; the cutout lands after its sidecars, so a cached one has them.
``--claims DIR --shards N`` hands shards out one at a time to whichever worker asks first (``utils.claims``), so arrays on
several partitions drain one pool and a preempted worker's shard is retaken.
``--backfill`` cuts nothing: for cached cutouts made before the sidecars existed (no ``__signmatch.npz``) it writes the
SignMatch sidecar from the cached frames and records the frames whose footprint (pixels off the background colour)
holds no signer, by the cut-out's own rule; ``scripts/face_prepass.py --from-cutout`` writes their ``__face.npz``.

    python scripts/preview_preprocessing.py --config configs/data/bsl_mix.yaml --num-clips 1000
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
from signfuse.data.registry import build_dataset  # noqa: E402
from signfuse.preprocessing.cache import (alpha_path, cutout_colour, cutout_key, cutout_path, face_path,  # noqa: E402
                                          find_cutout, save_cutout, signmatch_path)
from signfuse.preprocessing.faces import faces_path, load_faces, save_faces  # noqa: E402
from signfuse.preprocessing.arrays import load_video  # noqa: E402
from signfuse.preprocessing.colours import BG_COLOURS, colour_rgb  # noqa: E402
from signfuse.preprocessing.pipeline import COLLAPSE, MIN_SIGNER_AREA, CutoutConfig, CutoutPipeline  # noqa: E402
from signfuse.preprocessing.signmatch import SignMatchConfig, SignMatchEmbedder, save_sidecar  # noqa: E402
from signfuse.utils.claims import Claims  # noqa: E402
from signfuse.utils.config import load_config  # noqa: E402
from signfuse.utils.paths import resolve_path  # noqa: E402


SUMMARY_EVERY = 50
MAX_CONSECUTIVE_FAILURES = 20
FOOTPRINT_TOL = 24  # max channel distance from the background colour that is still background (x264 noise is ~2)


def footprint_gaps(arr: np.ndarray, colour: str, real_frames: int) -> tuple[list[int], float]:
    """Frames before the held tail whose footprint is under the cut-out's signer floor (``trim_and_hold``), and the
    median footprint share: a cached cutout's stand-in for the alpha it was not saved with."""
    bg = np.array(colour_rgb(colour), np.int16)
    sub = arr[:real_frames, ::4, ::4].astype(np.int16)  # every 4th pixel each way: a share, 16x less work
    area = (np.abs(sub - bg).max(-1) > FOOTPRINT_TOL).mean((1, 2))
    floor = max(MIN_SIGNER_AREA, COLLAPSE * float(np.median(area)))
    return [int(t) for t in np.flatnonzero(area < floor)], float(np.median(area))


def read_summary(path: Path) -> dict:
    """A truncated record from a killed run costs its records, never the resume — the cache does that."""
    if not path.exists():
        return {}
    try:
        return {r["clip_id"]: r for r in json.loads(path.read_text())}
    except (OSError, ValueError) as exc:
        print(f"[cutout] unreadable {path.name} ({type(exc).__name__}); starting a fresh record", flush=True)
        return {}


def write_summary(path: Path, records: dict) -> None:
    """Via a temp name, and never fatal: the record is advisory, the cached arrays are the output."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(list(records.values()), indent=2))
        tmp.replace(path)
    except OSError as exc:
        print(f"[cutout] summary write failed ({exc}); records kept in memory", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="signfuse data config, for clip selection only")
    p.add_argument("--split", default="train")
    p.add_argument("--num-clips", type=int, default=10)
    p.add_argument("--clip-id", action="append", default=[], metavar="ID",
                   help="repeatable; process exactly these clips instead of sampling by stride")
    p.add_argument("--out", help="cutout cache dir; defaults to the config's cutout.dir")
    p.add_argument("--persist", choices=["array", "video"], default="array",
                   help="payload written: lossless .npy.zst + mp4 preview, or the near-lossless x264 4:4:4 .mkv")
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
                   help="force this background instead of the clip's contrast pick")
    p.add_argument("--shard", metavar="I/N", help="cut only shard I of N, to spread a set over GPUs")
    p.add_argument("--claims", metavar="DIR", help="with --shards: claim shards here one at a time until none is left")
    p.add_argument("--shards", type=int, help="shard count for --claims")
    p.add_argument("--skip-ids", metavar="FILE", help="clip ids already cut elsewhere, one per line")
    p.add_argument("--overwrite", action="store_true", help="re-cut clips already in the cache")
    p.add_argument("--no-alpha", action="store_true", help="skip the soft matte stream beside each cutout")
    p.add_argument("--no-signmatch", action="store_true", help="skip the SignMatch sidecar beside each cutout")
    p.add_argument("--backfill", action="store_true",
                   help="cut nothing: SignMatch sidecar and signer-free frames of cached cutouts that have no sidecar")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()
    if bool(args.claims) != bool(args.shards) or (args.claims and args.shard):
        p.error("--claims needs --shards, and replaces --shard")
    if args.backfill and (args.overwrite or args.no_signmatch):
        p.error("--backfill writes the SignMatch sidecar of cutouts it leaves as they are")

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
    if args.skip_ids:
        skip = set(Path(args.skip_ids).read_text().split())
        picked = [c for c in picked if str(c.clip_id) not in skip]

    out_root = resolve_path(args.out or OmegaConf.select(cfg, "cutout.dir"))
    previews = resolve_path(args.previews) if args.previews else None
    scratch = out_root / ".work"
    fps = float(OmegaConf.select(cfg, "clip.fps", default=25.0) or 25.0)
    speed = int(OmegaConf.select(cfg, "slowmo.playback_speed", default=1) or 1)
    pipeline = None if args.backfill else CutoutPipeline(
        CutoutConfig(resolution=int(dataset.resolution[0]), factor=max(speed, 1),
                     slowmo=str(OmegaConf.select(cfg, "slowmo.strategy", default="bit")),
                     fps=fps, matting_res=tuple(args.matting_res), expand=args.expand,
                     bystander=not args.no_bystander_filter, rematte=not args.no_rematte,
                     device=args.device),
        scratch=scratch)
    embedder = None if args.no_signmatch else SignMatchEmbedder(SignMatchConfig(device=args.device))
    print(f"[cutout] {len(clips)} clips available, {'backfilling' if args.backfill else 'cutting'} {len(picked)} "
          f"{'in' if args.backfill else 'into'} {out_root}")

    def backfill(clip, path: Path) -> dict:
        """SignMatch sidecar and footprint check of a cached cutout (cut 1 frame per ``speed``, nothing trimmed)."""
        arr, real = load_video(path)
        real = int(real or len(arr))
        clip_speed = max(int(clip.extra.get("slowmo_speed", speed)), 1)
        empty, median = footprint_gaps(arr, cutout_colour(path), real)
        rec = {"backfill": True, "bg_colour": cutout_colour(path), "real_frames": real, "empty_frames": empty,
               "footprint_median": round(median, 4)}
        side = embedder.embed(dataset.window_frames(clip), list(arr), clip.extra.get("spots") or [],
                              float(clip.extra.get("seg_step") or 1 / fps), clip_speed, 0, real)
        save_sidecar(side, signmatch_path(path))
        rec["signmatch_spots"] = int(len(side["label"]))
        return rec

    def cut_one(clip, key: str) -> dict:
        """Cut one window into the cache, sidecars first; its record."""
        clip_speed = max(int(clip.extra.get("slowmo_speed", speed)), 1)
        frames, full = dataset.window_frames(clip, full=True)
        colour = (args.colour, BG_COLOURS[args.colour]) if args.colour else None
        faces = (load_faces(faces_path(dataset.cutout_faces, clip.dataset, clip.video_id, key))
                 if dataset.cutout_faces is not None else None)
        cutout, rec, alpha = pipeline.run(frames, key, factor=clip_speed, colour=colour,
                                          target_len=dataset.num_frames, full=full, with_alpha=True, faces=faces)

        arr = np.stack(cutout)
        # The colour is picked from the matte, so the name only exists after the run.
        path = cutout_path(out_root, clip.dataset, clip.video_id, key, rec["bg_colour"], fmt=args.persist)
        # Sidecars first: the cutout itself is what a resume counts as cached.
        if "signer_faces" in rec:
            save_faces(rec.pop("signer_faces"), face_path(path))
        if embedder is not None:
            side = embedder.embed(frames, cutout, clip.extra.get("spots") or [],
                                  float(clip.extra.get("seg_step") or 1 / fps),
                                  clip_speed, rec["lead_trim"], rec["real_frames"])
            save_sidecar(side, signmatch_path(path))
            rec["signmatch_spots"] = int(len(side["label"]))
        save_cutout(arr, path, fps=fps, preview_dir=previews, real_frames=rec["real_frames"],
                    alpha=None if args.no_alpha else alpha)
        rec["array_mib"] = round(path.stat().st_size / 2**20, 2)
        if not args.no_alpha:
            rec["alpha_kib"] = round(alpha_path(path).stat().st_size / 2**10, 1)
        return rec

    def cut(todo: list, summary: Path, beat=None) -> int:
        """Cut ``todo`` into the cache, recording into ``summary``; the consecutive failures it stopped at."""
        # Keyed by clip id and seeded from the previous run: a resume must extend the record, not replace it.
        records = read_summary(summary)
        t_start = time.perf_counter()
        fails = 0
        for i, clip in enumerate(todo):
            key = cutout_key(clip)
            cached = find_cutout(out_root, clip.dataset, clip.video_id, key, covering=not args.backfill)
            if args.backfill:
                if cached is None or signmatch_path(cached).exists():
                    continue
            elif cached is not None and not args.overwrite:
                continue
            try:
                rec = backfill(clip, cached) if args.backfill else cut_one(clip, key)
                rec["clip_id"] = clip.clip_id
                records[clip.clip_id] = rec
            except Exception as exc:  # noqa: BLE001 -- one bad clip must not lose the rest
                print(f"[cutout] FAILED {clip.clip_id}: {type(exc).__name__}: {exc}", flush=True)
                records[clip.clip_id] = {"clip_id": clip.clip_id, "error": f"{type(exc).__name__}: {exc}"}
                fails += 1
                # A storage outage fails every clip in turn; stop rather than burn the shard marking them bad.
                if fails >= MAX_CONSECUTIVE_FAILURES:
                    break
            else:
                fails = 0
            if beat is not None:
                beat()
            done = i + 1
            rate = (time.perf_counter() - t_start) / done
            print(f"[cutout] {done}/{len(todo)} {rate:.1f}s/clip "
                  f"eta {rate * (len(todo) - done) / 3600:.1f}h {clip.clip_id}", flush=True)
            if done % SUMMARY_EVERY == 0:
                write_summary(summary, records)
        write_summary(summary, records)
        print(f"[cutout] wrote {summary}", flush=True)
        return fails

    fails = 0
    prefix = "backfill_" if args.backfill else ""  # its records apart from the cut's, in the same cache
    if args.claims:
        claims = Claims(resolve_path(args.claims), args.shards)
        while (s := claims.take()) is not None:
            print(f"[cutout] shard {s}/{args.shards} ({claims.held.name})", flush=True)
            fails = cut(picked[s::args.shards], out_root / f"{prefix}summary_{s}-{args.shards}.json", claims.beat)
            if fails >= MAX_CONSECUTIVE_FAILURES:
                break  # unfinished: the claim goes stale and another worker retakes the shard
            claims.finish(s)
    else:
        fails = cut(picked, out_root / (prefix + (f"summary_{args.shard.replace('/', '-')}.json" if args.shard else "summary.json")))
    if pipeline is not None:
        pipeline.close()   # before any exit: the matting worker holds a GPU until it is told to quit
    if fails >= MAX_CONSECUTIVE_FAILURES:
        raise SystemExit(f"[cutout] stopped after {fails} consecutive failures — resume re-runs them")


if __name__ == "__main__":
    main()
