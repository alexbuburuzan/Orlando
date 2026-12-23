"""SGNify frame degradations shared by sgnify_trackers.py and sgnify_cutout.py (numpy + PIL only, either env).

`spec` is comma-separated, applied in order at the same frame size: `scale<f>` down- and back up-scales, `tblur`
averages neighbouring frames 1-2-1 (motion blur where the signer moves), `jpeg<q>` re-encodes at that quality.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def augment(frames: list[np.ndarray], spec: str) -> list[np.ndarray]:
    for op in filter(None, spec.split(",")):
        if op.startswith("scale"):
            f = float(op[5:])
            h, w = frames[0].shape[:2]
            small = (max(1, round(w * f)), max(1, round(h * f)))
            frames = [np.asarray(Image.fromarray(x).resize(small, Image.BILINEAR).resize((w, h), Image.BILINEAR))
                      for x in frames]  # fmt: skip
        elif op == "tblur":
            x = np.stack(frames).astype(np.float32)
            pad = np.concatenate([x[:1], x, x[-1:]])
            frames = list(np.rint((pad[:-2] + 2 * pad[1:-1] + pad[2:]) / 4).astype(np.uint8))
        elif op.startswith("jpeg"):
            out = []
            for x in frames:
                buf = io.BytesIO()
                Image.fromarray(x).save(buf, "JPEG", quality=int(op[4:]))
                out.append(np.asarray(Image.open(buf).convert("RGB")))
            frames = out
        else:
            raise ValueError(f"unknown augmentation {op}")
    return frames
