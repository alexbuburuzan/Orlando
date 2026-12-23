"""Signer cutouts of ASL-Citizen videos with the generator's own preprocessing (signfuse's CutoutPipeline).

Each video is motion-trimmed, centre-square cropped, resampled to 25 fps (at most --max-source frames, spread evenly),
BiT-interpolated 2x and matted onto a per-clip palette colour, then written as x264 4:4:4 <out>/<participant>/<stem>.mkv
(even frames are the source frames). aslcitizen_native.py --cutouts reads them; existing files are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_common import clip_rel, read_splits, source_frames

from ltx_trainer import logger

SIGNFUSE_SRC = Path("signfuse/src")


def cutout_path(out: Path, row: dict) -> Path:
    return out / clip_rel(row).replace(".pt", ".mkv")


class Sources(Dataset):
    def __init__(self, root: Path, rows: list[dict], args: argparse.Namespace):
        self.root, self.rows, self.args = root, rows, args

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        a = self.args
        try:
            frames, rec = source_frames(
                self.root / "videos" / self.rows[i]["video"], a.max_source, 25.0, a.trim_rel, a.trim_margin
            )
        except Exception as e:
            return i, None, repr(e)
        return i, frames, rec


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="the unzipped ASL_Citizen directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--glosses", type=Path, help="restrict to the glosses listed one per line")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-source", type=int, default=64, help="source frames per video before the 2x interpolation")
    ap.add_argument("--trim-rel", type=float, default=0.2)
    ap.add_argument("--trim-margin", type=int, default=2)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--no-bystander", action="store_true", help="skip the RF-DETR bystander filter")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N videos of the shard")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rows = read_splits(args.root, args.splits.split(","), args.glosses)[args.shard :: args.nshards]
    if args.limit:
        rows = rows[: args.limit]
    todo = [r for r in rows if not cutout_path(args.out, r).is_file()]
    logger.info(f"shard {args.shard}/{args.nshards}: {len(rows)} videos, {len(todo)} to cut")
    args.out.mkdir(parents=True, exist_ok=True)
    args.out.chmod(0o700)
    if not todo:
        return
    src = Sources(args.root, todo, args)  # identity collate: the default would turn the frame arrays into tensors
    loader = DataLoader(src, batch_size=None, num_workers=args.workers, prefetch_factor=4, collate_fn=lambda x: x)
    it = iter(loader)  # workers fork before CUDA is initialised below

    sys.path.insert(0, str(SIGNFUSE_SRC))
    from signfuse.preprocessing.arrays import save_video  # noqa: PLC0415
    from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline  # noqa: PLC0415

    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"aslcut_{os.getpid()}"
    pipe = CutoutPipeline(CutoutConfig(resolution=args.size, factor=2, bystander=not args.no_bystander), scratch)
    log = (args.out / f"records_shard{args.shard}of{args.nshards}.jsonl").open("a")
    failed, t0 = {}, time.time()
    try:
        for n, (i, frames, rec) in enumerate(it):
            row = todo[i]
            if frames is None:
                failed[row["video"]] = rec
                continue
            try:
                cut, prec = pipe.run(frames, clip_rel(row), factor=2, target_len=None)
            except Exception as e:
                failed[row["video"]] = repr(e)
                logger.warning(f"{row['video']}: {e!r}")
                continue
            save_video(np.stack(cut), cutout_path(args.out, row), fps=25.0, real_frames=len(cut))
            keep = {k: prec[k] for k in ("frames", "bg_colour", "lead_trim", "real_frames", "empty_frames")}
            log.write(json.dumps({**row, **rec, **keep}) + "\n")
            log.flush()
            if n % 50 == 0:
                logger.info(f"  {n + 1}/{len(todo)}  {(time.time() - t0) / (n + 1):.1f} s/video")
    finally:
        pipe.close()
        log.close()
    if failed:
        (args.out / f"failed_shard{args.shard}of{args.nshards}.json").write_text(json.dumps(failed, indent=1))
        logger.warning(f"{len(failed)} videos failed")
    logger.info("CUTOUT_DONE")


if __name__ == "__main__":
    main()
