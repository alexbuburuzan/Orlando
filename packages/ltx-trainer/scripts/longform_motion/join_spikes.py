"""Abrupt-movement bursts without join labels: wrist acceleration (or speed) relative to the video's own median, peaks counted.

Arms '<name>=<tracks glob>[@<spec.json>]'; with a spec the sign switch frames are known, so each join's peak ratio is
reported (splices) and the same frames serve as the control on windowed renders. 25 fps polyphase, 6 Hz low-pass.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bt2_fluency import FPS  # noqa: E402
from common import load_spec, switch_frames  # noqa: E402
from fps_check import convert, joints  # noqa: E402

WRIST_COLS = [8, 9, 10, 11]
THRESH = (3.0, 4.0, 6.0)
NEAR = 3  # frames either side of a join (25 fps)


def ratio(track: Path, b: np.ndarray, c: np.ndarray, signal: str) -> np.ndarray:
    j, fps = convert(*joints(track), "poly", FPS)
    p = filtfilt(b, c, j[:, WRIST_COLS], axis=0).reshape(len(j), 2, 2)
    n = 2 if signal == "acc" else 1
    x = np.linalg.norm(np.diff(p, n=n, axis=0), axis=-1).max(-1) * fps**n
    pad = [np.nan] if n == 2 else []
    return np.concatenate([pad, x / np.median(x), [np.nan]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--signal", choices=["acc", "speed"], default="acc")
    a = ap.parse_args()
    b, c = butter(4, 6.0 / (FPS / 2))
    arms: dict[str, dict] = {}
    for spec_arg in a.arms:
        name, rest = spec_arg.split("=", 1)
        pat, _, sp = rest.partition("@")
        specs = {s["name"]: s for s in load_spec(Path(sp))} if sp else {}
        e = arms.setdefault(name, {"seconds": 0.0, "peaks": {t: 0 for t in THRESH}, "join_peak": [], "r": []})
        for tr in sorted(Path("/").glob(pat.lstrip("/"))):
            if specs and tr.stem not in specs:
                continue
            r = ratio(tr, b, c, a.signal)
            ok = np.nan_to_num(r)
            e["seconds"] += len(r) / FPS
            e["r"].append(r[np.isfinite(r)])
            for t in THRESH:
                e["peaks"][t] += len(find_peaks(ok, height=t, distance=5)[0])
            if specs:
                for sw in switch_frames(specs[tr.stem]["spans"]):
                    k = sw // 2  # 50 fps timeline -> 25 fps track
                    e["join_peak"].append(float(np.nanmax(r[max(k - NEAR, 0) : k + NEAR + 1])))
    res = {}
    for name, e in arms.items():
        allr = np.concatenate(e["r"])
        row = {"seconds": e["seconds"], "p99_over_median": float(np.percentile(allr, 99)), "max_over_median": float(allr.max())}
        row |= {f"peaks_per_10s_gt{t:g}": 10 * e["peaks"][t] / e["seconds"] for t in THRESH}
        if e["join_peak"]:
            jp = np.array(e["join_peak"])
            row |= {"n_joins": len(jp), "join_peak_median": float(np.median(jp))}
            row |= {f"joins_gt{t:g}": float(np.mean(jp > t)) for t in THRESH}
        res[name] = row
        print(name, json.dumps(row), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
