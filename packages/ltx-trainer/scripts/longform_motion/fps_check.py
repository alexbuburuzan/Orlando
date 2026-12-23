"""BT2 visual terms on tracks converted to one common rate (``--fps``, default 25) three ways, to check frame-rate handling.

Arms '<name>=<tracks glob>:<mode>'. Modes: ``as25`` tracks used at their stored rate; ``poly`` resampled to ``--fps`` with
an anti-aliasing polyphase filter; ``lin`` by linear interpolation; ``native`` the file's own rate. 1.6 s windows, HF cutoff 6 Hz.
Sliding windows of 1.6 s every 0.32 s, as bt2_fluency's slide windows.
"""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bt2_fluency import ARM, FPS, SLIDE, W, terms  # noqa: E402


def joints(track: Path) -> tuple[np.ndarray, float]:
    z = np.load(track)
    j = z["nlf_joints2d"][:, ARM].astype(np.float64)
    ok = z["nlf_valid"].astype(bool)
    idx = np.arange(len(j))
    sw = np.median(np.linalg.norm(j[ok, 0] - j[ok, 1], axis=-1))
    j = np.stack([np.interp(idx, idx[ok], j[ok, a, c]) for a in range(j.shape[1]) for c in range(2)], -1) / sw
    return j, float(z["fps"]) if "fps" in z else FPS


def convert(j: np.ndarray, fps: float, mode: str, out: float) -> tuple[np.ndarray, float]:
    if mode in ("as25", "native") or fps == out:
        return j, fps
    if mode == "poly":
        r = Fraction(out / fps).limit_denominator(1000)
        return resample_poly(j, r.numerator, r.denominator, axis=0, padtype="line"), out
    t = np.arange(int((len(j) - 1) * out / fps) + 1) / out
    return np.stack([np.interp(t, np.arange(len(j)) / fps, j[:, c]) for c in range(j.shape[1])], -1), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=FPS)
    a = ap.parse_args()
    arms: dict[str, list] = {}
    for spec in a.arms:
        name, rest = spec.split("=", 1)
        pat, mode = rest.rsplit(":", 1)
        rows = arms.setdefault(name, [])
        for tr in sorted(Path("/").glob(pat.lstrip("/"))):
            j, fps = convert(*joints(tr), mode, a.fps)
            w, step = round(W * fps / FPS), round(SLIDE * fps / FPS)
            rows += [terms(j[s : s + w], fps) for s in range(0, len(j) - w + 1, step)]
    res = {}
    for name, rows in arms.items():
        res[name] = {k: float(np.median([r[k] for r in rows])) for k in rows[0]} | {"n": len(rows)}
        print(name, json.dumps(res[name]), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
