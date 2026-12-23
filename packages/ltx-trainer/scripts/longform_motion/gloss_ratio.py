"""Between-gloss vs within-gloss wrist jerk (and speed) per sequence, given the timed gloss sequence.

Boundary zone = +-3 frames (25 fps) around each sign switch (midpoint of sign i's end and sign i+1's start); interior =
sign frames more than 3 from any switch. Ratio = rms(boundary) / rms(interior), 6 Hz low-pass, shoulder-normalised.
Arms: ours (tracks + spec), SignSparK stitched sentences (FK, no tracker), real BOBSL CSLR2 test sentences (raw NLF).
"""

import argparse
import csv
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bt2_fluency import ARM, FPS  # noqa: E402
from common import load_spec  # noqa: E402
from fps_check import convert, joints  # noqa: E402

NEAR = 3
CSLR = "data/t2g/cslr2/bobsl/cslr/manual_glosses_extended_boundaries_fix_alignment/0/test/*.csv"
POSE_LABELS = Path("data/BOBSL/bobsl_run/out")
PAT = re.compile(r"([^\[\]]+)\[([\d.]+)--([\d.]+)\]")
B, C = butter(4, 6.0 / (FPS / 2))


def energies(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 4) wrists -> per-frame squared jerk and squared speed, summed over both wrists, on the T-frame grid."""
    p = filtfilt(B, C, w, axis=0, padlen=min(15, len(w) - 1)).reshape(len(w), 2, 2)
    v = (np.diff(p, axis=0) * FPS) ** 2
    j = (np.diff(p, n=3, axis=0) * FPS**3) ** 2
    pad = lambda x, a, b: np.concatenate([np.full(a, np.nan), x.sum((1, 2)), np.full(b, np.nan)])  # noqa: E731
    return pad(j, 1, 2), pad(v, 0, 1)


def zones(n: int, spans: list[tuple[int, int]]) -> tuple[list[np.ndarray], np.ndarray]:
    sw = [int(np.ceil((b + a1 + 1) / 2)) for (_, b), (a1, _) in zip(spans[:-1], spans[1:])]
    bounds = [np.arange(max(k - NEAR, 0), min(k + NEAR + 1, n)) for k in sw if NEAR <= k < n - NEAR]
    inside = np.zeros(n, bool)
    for a, b in spans:
        inside[max(a, 0) : min(b + 1, n)] = True
    for k in sw:
        inside[max(k - NEAR, 0) : k + NEAR + 1] = False
    return bounds, np.flatnonzero(inside)


def score(w: np.ndarray, spans: list[tuple[int, int]]) -> dict | None:
    ej, ev = energies(w)
    bounds, inner = zones(len(w), spans)
    inner = inner[np.isfinite(ej[inner])]
    if not bounds or len(inner) < 5:
        return None
    rms = lambda e, ix: float(np.sqrt(np.nanmean(e[ix])))  # noqa: E731
    out = {}
    for k, e in (("jerk", ej), ("speed", ev)):
        ref = rms(e, inner)
        per = [rms(e, b) / ref for b in bounds]
        out[k] = {"seq": rms(e, np.concatenate(bounds)) / ref, "per_boundary": per}
    return out


def ours(arms: list[str]):
    for spec_arg in arms:
        name, rest = spec_arg.split("=", 1)
        pat, _, sp = rest.partition("@")
        specs = {s["name"]: s for s in load_spec(Path(sp))}
        for tr in sorted(Path("/").glob(pat.lstrip("/"))):
            if tr.stem in specs:
                j, _ = convert(*joints(tr), "poly", FPS)
                yield name, j[:, 8:12], [(a // 2, b // 2) for a, b in specs[tr.stem]["spans"]]


def signspark():
    import torch  # noqa: PLC0415
    import smplx  # noqa: PLC0415

    sys.path.insert(0, "third_party/SignSparK/tools")
    from ssk_joins import SMPLX_DIR, SSK, layouts  # noqa: PLC0415
    from visualize import build_smplx_input  # noqa: PLC0415

    model = smplx.create(SMPLX_DIR, model_type="smplx", gender="neutral", use_pca=False, num_betas=10,
                         num_expression_coeffs=50).eval()  # fmt: skip
    lay = layouts()
    for d in [SSK / "animate/cslr/out/body.npy"] + [SSK / f"repro/dict_bobsl/out_{v}/body.npy" for v in ("gt2", "gemma2")]:
        bd = np.load(d, allow_pickle=True).item()
        pre = "" if "cslr" in str(d) else d.parent.name.removeprefix("out_") + "/"
        for i, vn in enumerate(bd["video_names"][0]):
            if pre + str(vn) not in lay:
                continue
            n = int(bd["lengths"][0][i])
            spans = [s for s in lay[pre + str(vn)] if s[1] < n]
            for arm, key in (("ssk_stitch_input", "gt_poses"), ("signspark", "pred_poses")):
                body = torch.from_numpy(bd[key][0][i][:, :n].T.copy()).float()
                z = torch.zeros(n, 90)
                with torch.no_grad():
                    j = model(**build_smplx_input(body, z, z, device="cpu")).joints[:, ARM].numpy()
                j2 = j[..., :2] / np.linalg.norm(j[0, 0] - j[0, 1])
                yield arm, j2[:, 4:6].reshape(n, 4), spans


def real(pad: int = 12):
    import h5py  # noqa: PLC0415
    import hdf5plugin  # noqa: F401, PLC0415

    for fp in sorted(glob.glob(CSLR)):
        h5 = POSE_LABELS / f"{Path(fp).stem}_nlf.h5"
        if not h5.exists():
            continue
        with h5py.File(h5) as h:
            idx = h["img_idx"][:]
            uniq, cnt = np.unique(idx, return_counts=True)
            single = set(uniq[cnt == 1].tolist())
            row = {int(f): r for r, f in enumerate(idx) if f in single}
            for r in csv.DictReader(open(fp)):
                g = [(float(a), float(b)) for _, a, b in PAT.findall(r["approx gloss sequence"])]
                if len(g) < 2:
                    continue
                f0, f1 = round(g[0][0] * FPS) - pad, round(g[-1][1] * FPS) + pad
                rows = [row.get(f) for f in range(f0, f1 + 1)]
                if any(x is None for x in rows):
                    continue
                j = h["joints2d"][rows[0] : rows[-1] + 1][:, ARM].astype(np.float64)
                if len(j) != len(rows):
                    continue
                j = j / np.median(np.linalg.norm(j[:, 0] - j[:, 1], axis=-1))
                spans = [(round(a * FPS) - f0, round(b * FPS) - f0 - 1) for a, b in g]
                yield "real_bobsl_cslr2", j.reshape(len(j), -1)[:, 8:12], spans


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-extra", action="store_true", help="only the --arms (skip SignSparK and real CSLR2)")
    a = ap.parse_args()
    acc: dict[str, dict[str, list]] = {}
    for src in (ours(a.arms),) if a.no_extra else (ours(a.arms), signspark(), real()):
        for name, w, spans in src:
            s = score(w, spans)
            if s is None:
                continue
            e = acc.setdefault(name, {"jerk_seq": [], "jerk_b": [], "speed_seq": [], "speed_b": []})
            for k in ("jerk", "speed"):
                e[f"{k}_seq"].append(s[k]["seq"])
                e[f"{k}_b"] += s[k]["per_boundary"]
    res = {}
    for name, e in acc.items():
        row = {"n_seq": len(e["jerk_seq"]), "n_boundaries": len(e["jerk_b"])}
        for k in ("jerk", "speed"):
            q = np.percentile(e[f"{k}_seq"], [25, 50, 75])
            b = np.array(e[f"{k}_b"])
            row |= {f"{k}_ratio_median": float(q[1]), f"{k}_ratio_iqr": [float(q[0]), float(q[2])],
                    f"{k}_boundary_gt2": float(np.mean(b > 2)), f"{k}_boundary_median": float(np.median(b))}  # fmt: skip
        res[name] = row
        print(name, json.dumps(row), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
