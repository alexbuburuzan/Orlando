"""Signer cutouts of the SGNify mocap evaluation clips with the generator's matting (signfuse's CutoutPipeline).

Each sign's frames (`frames/<sign>/low_<n>.png`, every second frame of the 60 fps camera) are cropped to the centred
full-height square, matted onto a palette colour at 512² and saved as `<out>/<sign>.npy` [T, 512, 512, 3] uint8 with
`<sign>.json` (source frame numbers, record). `--factor 1` keeps the native rate, `--factor 2` adds BiT 2x (odd
output frames interpolated). Frames the matte trims would desync the mocap, so a trimmed clip raises.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ltx_trainer import logger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgnify_aug import augment

SIGNFUSE_SRC = Path("signfuse/src")
ROOT = Path("data/datasets/SGNify")


def sign_frames(root: Path, sign: str, aug: str = "") -> tuple[list[int], list[np.ndarray]]:
    paths = sorted((root / "frames" / sign).glob("low_*.png"), key=lambda p: int(p.stem.split("_")[1]))
    nums, frames = [int(p.stem.split("_")[1]) for p in paths], []
    for path in paths:
        im = Image.open(path).convert("RGB")
        w, h = im.size
        x0 = (w - h) // 2
        frames.append(np.asarray(im.crop((x0, 0, x0 + h, h))))
    return nums, augment(frames, aug)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--factor", type=int, default=1)
    ap.add_argument("--signs", nargs="*", default=None)
    ap.add_argument(
        "--aug", default="", help="frame degradation before matting, e.g. scale0.5,tblur,jpeg30 (sgnify_aug.py)"
    )
    ap.add_argument("--colour", default=None, help="palette name for every clip (default: the per-clip pick)")
    args = ap.parse_args()

    sys.path.insert(0, str(SIGNFUSE_SRC))
    from signfuse.preprocessing.colours import BG_COLOURS  # noqa: PLC0415
    from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline  # noqa: PLC0415

    colour = (args.colour, BG_COLOURS[args.colour]) if args.colour else None

    signs = args.signs or sorted(p.name for p in (args.root / "frames").iterdir() if p.is_dir())
    args.out.mkdir(parents=True, exist_ok=True)
    args.out.chmod(0o700)
    scratch = Path(os.environ.get("TMPDIR", "/tmp")) / f"sgnifycut_{os.getpid()}"
    pipe = CutoutPipeline(CutoutConfig(resolution=512, factor=args.factor), scratch)
    t0 = time.time()
    try:
        for n, sign in enumerate(signs):
            if (args.out / f"{sign}.npy").is_file():
                continue
            nums, frames = sign_frames(args.root, sign, args.aug)
            cut, rec = pipe.run(frames, sign, factor=args.factor, colour=colour, target_len=None)
            want = args.factor * (len(frames) - 1) + 1
            if rec["lead_trim"] or len(cut) != want:
                raise RuntimeError(f"{sign}: matte trimmed the clip ({rec['lead_trim']} lead, {len(cut)} of {want})")
            np.save(args.out / f"{sign}.npy", np.stack(cut))
            keep = {k: rec[k] for k in ("bg_colour", "content_box", "empty_frames", "alpha_mean")}
            (args.out / f"{sign}.json").write_text(json.dumps({"source_frames": nums, "factor": args.factor, **keep}))
            logger.info(f"{n + 1}/{len(signs)} {sign}: {len(cut)} frames, {(time.time() - t0) / (n + 1):.1f} s/clip")
    finally:
        pipe.close()
    logger.info("CUTOUT_DONE")


if __name__ == "__main__":
    main()
