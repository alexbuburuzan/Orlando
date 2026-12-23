#!/usr/bin/env python
"""Still images -> 512x512 conditioning keyframes, raw and as signer cutouts (same matte as the clips).

    python scripts/cutout_keyframes.py data/open_world_keyframes/src/*.jpg --out data/open_world_keyframes/prepared

Writes ``<stem>__raw.png`` (landscape: centre crop; portrait: sides padded with the border's median
colour) and ``<stem>__<colour>.png`` (palette background), plus ``records.json`` (``content_box``
[top, left, h, w]: the unpadded area at ``--side``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline, composite  # noqa: E402

BORDER = 0.03


def to_square(img: np.ndarray, side: int) -> tuple[np.ndarray, list[int]]:
    h, w = img.shape[:2]
    content = [0, 0, side, side]
    if w >= h:
        x0 = (w - h) // 2
        sq = img[:, x0:x0 + h]
    else:
        b = max(1, int(round(BORDER * min(h, w))))
        border = np.concatenate([img[:b].reshape(-1, 3), img[-b:].reshape(-1, 3),
                                 img[:, :b].reshape(-1, 3), img[:, -b:].reshape(-1, 3)])
        sq = np.full((h, h, 3), np.median(border, axis=0).astype(np.uint8), np.uint8)
        x0 = (h - w) // 2
        sq[:, x0:x0 + w] = img
        content = [0, round(x0 * side / h), side, round(w * side / h)]
    return np.asarray(Image.fromarray(sq).resize((side, side), Image.LANCZOS)), content


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--side", type=int, default=512)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records_path = args.out / "records.json"
    records = json.loads(records_path.read_text()) if records_path.exists() else {}
    pipe = CutoutPipeline(CutoutConfig(resolution=args.side, factor=1), scratch=args.out / ".work")
    try:
        for src in args.images:
            stem = src.stem
            sq, content = to_square(np.asarray(Image.open(src).convert("RGB")), args.side)
            Image.fromarray(sq).save(args.out / f"{stem}__raw.png")
            alpha, frames, colour, rec = pipe.matte([sq], stem)
            cut = composite(frames, alpha, colour, pipe.cfg.device)[0]
            rec.update(source=str(src), content_box=content, signer_area=float((alpha[0] > 0.5).mean()),
                       alpha_mean=float(alpha.mean()))
            Image.fromarray(cut).save(args.out / f"{stem}__{rec['bg_colour']}.png")
            records[stem] = rec
            records_path.write_text(json.dumps(records, indent=1))
            print(f"{stem}: bg {rec['bg_colour']}, signer area {rec['signer_area']:.3f}, "
                  f"bystander-touched {rec.get('frames_filtered', 0)}", flush=True)
    finally:
        pipe.close()


if __name__ == "__main__":
    main()
