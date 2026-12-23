"""V-JEPA 2.1 Fréchet distance of 81-frame windows centred on each sign join, against real BOBSL cut-outs.

``extract`` reuses decoder_ft/realism.py's feature (mean last-block tokens of frames 8..71 at 384 px); ``score`` gives
FD and KID per arm against real_A, a same-n real_B floor, and paired bootstrap differences (windows matched by id).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "decoder_ft"))
from common import find_mp4, load_spec, read_mp4, switch_frames  # noqa: E402

NF = 81


def window_starts(spec: dict, n: int) -> list[tuple[str, int]]:
    return [(f"{spec['name']}__j{i:02d}", int(np.clip(c - NF // 2, 0, n - NF))) for i, c in enumerate(switch_frames(spec["spans"]))]


def extract(a: argparse.Namespace) -> None:
    from realism import Extractor  # noqa: PLC0415

    ex = Extractor({"vjepa21"})
    names, feats = [], []
    for spec in load_spec(a.spec):
        if not fnmatch.fnmatch(spec["name"], a.match):
            continue
        v = read_mp4(find_mp4(a.videos, spec["name"]))
        for wid, s in window_starts(spec, len(v)):
            names.append(wid)
            feats.append(ex(v[s:s + NF])["vjepa21"])
        print(spec["name"], len(names), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, names=np.array(names), vjepa21=np.stack(feats).astype(np.float32))


class Frechet:
    """FD against a fixed reference: tr sqrt(Cx Cr) = sum sqrt(eig(Cr^1/2 Cx Cr^1/2)), Cr^1/2 computed once."""

    def __init__(self, ref: np.ndarray) -> None:
        self.mu, c = ref.mean(0), np.cov(ref, rowvar=False)
        w, v = np.linalg.eigh(c)
        self.half, self.tr = (v * np.sqrt(np.clip(w, 0, None))) @ v.T, float(np.trace(c))

    def __call__(self, x: np.ndarray, _ref: object = None) -> float:
        cx = np.cov(x, rowvar=False)
        ev = np.linalg.eigvalsh(self.half @ cx @ self.half)
        return float(((x.mean(0) - self.mu) ** 2).sum() + np.trace(cx) + self.tr - 2 * np.sqrt(np.clip(ev, 0, None)).sum())


def score(a: argparse.Namespace) -> None:
    from realism import mmd_poly  # noqa: PLC0415

    ref = np.load(a.ref)["vjepa21"]
    frechet = Frechet(ref)
    floor = np.load(a.floor)["vjepa21"]
    arms: dict[str, dict] = {}
    for p in a.arms:
        z, k = np.load(p), Path(p).stem.split("__")[0]
        old = arms.get(k, {"names": np.array([], dtype=str), "vjepa21": np.zeros((0, z["vjepa21"].shape[1]), np.float32)})
        arms[k] = {"names": np.concatenate([old["names"], z["names"]]), "vjepa21": np.concatenate([old["vjepa21"], z["vjepa21"]])}
    rng = np.random.default_rng(0)
    res = {"ref": str(a.ref), "n_ref": len(ref), "arms": {}}
    base = arms.get(a.base)
    bidx = {n: i for i, n in enumerate(base["names"])} if base is not None else {}
    for k, z in arms.items():
        x = z["vjepa21"]
        n = len(x)
        e = {"n": n, "fd": frechet(x, ref), "kid_x1e3": 1e3 * mmd_poly(x, ref, size=min(1000, n))}
        fl = [frechet(floor[rng.choice(len(floor), n, replace=False)], ref) for _ in range(a.floor_draws)]
        e["floor_same_n_fd"] = [float(np.mean(fl)), float(np.percentile(fl, 2.5)), float(np.percentile(fl, 97.5))]
        bt = []
        for _ in range(a.boot):
            i = rng.integers(0, n, n)
            bt.append(frechet(x[i], ref))
        e["fd_ci95"] = [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
        if base is not None and k != a.base:
            common = [(i, bidx[nm]) for i, nm in enumerate(z["names"]) if nm in bidx]
            if common:
                ia, ib = np.array(common).T
                d = []
                for _ in range(a.boot):
                    r = rng.integers(0, len(ia), len(ia))
                    d.append(frechet(x[ia[r]], ref) - frechet(base["vjepa21"][ib[r]], ref))
                e[f"fd_minus_{a.base}"] = frechet(x[ia], ref) - frechet(base["vjepa21"][ib], ref)
                e[f"fd_minus_{a.base}_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                e["n_paired"] = len(ia)
        res["arms"][k] = e
        print(k, json.dumps({m: (round(v, 3) if isinstance(v, float) else v) for m, v in e.items()}), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--spec", type=Path, required=True)
    e.add_argument("--videos", type=Path, required=True)
    e.add_argument("--match", default="*", help="fnmatch pattern on clip names")
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--floor", type=Path, required=True)
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--base", default="windowed")
    s.add_argument("--boot", type=int, default=200)
    s.add_argument("--floor-draws", type=int, default=50)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else score(a)


if __name__ == "__main__":
    main()
