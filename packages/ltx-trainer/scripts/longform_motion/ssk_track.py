"""NLF + WiLoR at 25 fps with every output kept (signspark_animate kf_track.py layout: SMPL-X / MANO poses), for SignSparK.

Run in the ``vision`` env. List lines '<key> <mp4> [fps of the file's timing, default 50]'.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "third_party/HandMDM")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extraction.trackers import load_nlf, load_wilor, run_nlf, run_wilor  # noqa: E402
from shubert_windows import frames_25  # noqa: E402


def nlf_safe(nlf, frames: list) -> dict:  # noqa: ANN001
    try:
        return run_nlf(nlf, frames)
    except KeyError:  # NLF drops 'boxes' on some batches: frame by frame, a failing frame stays invalid
        parts = []
        for f in frames:
            try:
                parts.append(run_nlf(nlf, [f]))
            except KeyError:
                parts.append(None)
        ok = next(p for p in parts if p is not None)
        out = {k: np.concatenate([p[k] if p is not None else np.zeros_like(ok[k]) for p in parts]) for k in ok}
        out["valid"] = np.concatenate([p["valid"] if p is not None else np.zeros(1, bool) for p in parts])
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument(
        "--native", action="store_true", help="track every frame at the file's own rate (no 25 fps resampling)"
    )
    a = ap.parse_args()
    k, m = map(int, a.shard.split("/"))
    rows = [ln.split() for ln in a.list.read_text().splitlines() if ln.strip()][k::m]
    nlf, (wilor, cfg, det) = load_nlf(), load_wilor()
    for i, (key, mp4, *fps) in enumerate(rows):
        dst = a.out / f"{key}.npz"
        if dst.exists():
            continue
        src_fps = float(fps[0]) if fps else 50.0
        frames = list(frames_25(Path(mp4), 25.0 if a.native else src_fps, 0, None))  # fps 25 keeps every frame
        data = {"num_frames": len(frames), "fps": src_fps if a.native else 25.0}
        data.update({f"nlf_{kk}": v for kk, v in nlf_safe(nlf, frames).items()})
        try:
            data.update({f"wilor_{kk}": v for kk, v in run_wilor(wilor, cfg, det, frames).items()})
        except Exception as e:  # noqa: BLE001
            print("FAILED", key, repr(e), flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst.with_suffix(".part.npz"), **data)
        dst.with_suffix(".part.npz").replace(dst)
        if i % 25 == 0:
            print(i, len(rows), key, flush=True)
    print("TRACK_DONE", flush=True)


if __name__ == "__main__":
    main()
