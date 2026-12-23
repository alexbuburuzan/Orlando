"""NLF body + WiLoR hand tracks on the SGNify frames, with the HandMDM extraction code (vision env, not the LTX venv).

    python sgnify_trackers.py --out <dir>
Writes `<out>/<sign>.npz` (HandMDM `trackers.process` layout plus `source_frames`); sgnify_labels_eval.py scores them.
`--aug scale0.5,tblur,jpeg30` degrades the frames first (sgnify_aug.py). `--cutouts <dir>` reads the real frames of
sgnify_cutout.py's matted 512² cutouts instead of the raw frames (the input the DiT probe sees).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path("third_party/HandMDM")))
from extraction.trackers import load_nlf, load_wilor, run_nlf, run_wilor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgnify_aug import augment

ROOT = Path("data/datasets/SGNify")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--aug", default="", help="e.g. scale0.5,tblur,jpeg30 (sgnify_aug.py)")
    ap.add_argument("--cutouts", type=Path, default=None, help="sgnify_cutout.py output to read instead of raw frames")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.out.chmod(0o700)
    nlf, wilor = load_nlf(), load_wilor()
    signs = sorted(p.name for p in (ROOT / "frames").iterdir() if p.is_dir())
    t0 = time.time()
    for i, sign in enumerate(signs):
        dest = args.out / f"{sign}.npz"
        if dest.exists():
            continue
        if args.cutouts is not None:
            rec = json.loads((args.cutouts / f"{sign}.json").read_text())
            clip = np.load(args.cutouts / f"{sign}.npy", mmap_mode="r")
            nums = rec["source_frames"]
            frames = augment([np.asarray(clip[i * rec["factor"]]) for i in range(len(nums))], args.aug)
        else:
            paths = sorted((ROOT / "frames" / sign).glob("low_*.png"), key=lambda p: int(p.stem.split("_")[1]))
            nums = [int(p.stem.split("_")[1]) for p in paths]
            frames = augment([np.asarray(Image.open(p).convert("RGB")) for p in paths], args.aug)
        data = {"source_frames": np.array(nums), "image_size": np.array(frames[0].shape[:2])}
        data.update({f"nlf_{k}": v for k, v in run_nlf(nlf, frames).items()})
        data.update({f"wilor_{k}": v for k, v in run_wilor(*wilor, frames).items()})
        np.savez_compressed(dest, **data)
        print(  # noqa: T201
            f"[{i + 1}/{len(signs)}] {sign}: T={len(frames)} body={data['nlf_valid'].mean():.0%} "
            f"L={data['wilor_left_valid'].mean():.0%} R={data['wilor_right_valid'].mean():.0%} "
            f"{(time.time() - t0) / (i + 1):.0f} s/sign",
            flush=True,
        )
    print("TRACKS_DONE", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
