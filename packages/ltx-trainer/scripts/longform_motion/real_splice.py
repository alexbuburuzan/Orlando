"""Same-signer real splices of CSLR2 test sentences: each gloss replaced by another instance of it by the same verified
signer (CSLR2 manual glosses, any split; same episode preferred), raw NLF tracks joined by a hard cut or by
SignSparK's 7 cosine-eased frames; scored with gloss_ratio against the original sentence. Writes examples.json for the page.
"""

import argparse
import collections
import csv
import glob
import json
import re
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bt2_fluency import ARM, FPS  # noqa: E402
from gloss_ratio import score  # noqa: E402

R = "data/t2g/cslr2/bobsl/cslr/manual_glosses_extended_boundaries_fix_alignment/0/"
SIGNERS = "data/BOBSL/identities/episode2signer_verified.txt"
POSE_LABELS = Path("data/BOBSL/bobsl_run/out")
PAT = re.compile(r"([^\[\]]+)\[([\d.]+)--([\d.]+)\]")
BLEND = 7


class Tracks:
    def __init__(self) -> None:
        self.cache: dict[str, tuple] = {}

    def get(self, ep: str, f0: int, f1: int) -> np.ndarray | None:
        """ARM joints of frames f0..f1 (inclusive) in pixels, or None unless every frame has exactly one detection."""
        if ep not in self.cache:
            p = POSE_LABELS / f"{ep}_nlf.h5"
            if not p.exists():
                self.cache[ep] = None
            else:
                h = h5py.File(p)
                idx = h["img_idx"][:]
                uniq, cnt = np.unique(idx, return_counts=True)
                single = set(uniq[cnt == 1].tolist())
                self.cache[ep] = (h, {int(f): r for r, f in enumerate(idx) if f in single})
        if self.cache[ep] is None or f1 < f0:
            return None
        h, row = self.cache[ep]
        rows = [row.get(f) for f in range(f0, f1 + 1)]
        if any(x is None for x in rows) or rows[-1] - rows[0] != len(rows) - 1:
            return None
        return h["joints2d"][rows[0] : rows[-1] + 1][:, ARM].astype(np.float64)


def frames(a: float, b: float) -> tuple[int, int]:
    return round(a * FPS), round(b * FPS) - 1


def splice(parts: list[np.ndarray], gap: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    out, spans, o = [], [], 0
    for k, p in enumerate(parts):
        if k and gap:
            t = (1 - np.cos(np.linspace(0, np.pi, gap + 2)[1:-1])) / 2
            out.append(out[-1][-1] * (1 - t[:, None, None]) + p[0] * t[:, None, None])
            o += gap
        out.append(p)
        spans.append((o, o + len(p) - 1))
        o += len(p)
    return np.concatenate(out), spans


def wrists(j: np.ndarray) -> np.ndarray:
    return (j / np.median(np.linalg.norm(j[:, 0] - j[:, 1], axis=-1))).reshape(len(j), -1)[:, 8:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--min-glosses", type=int, default=3)
    a = ap.parse_args()
    sig = dict(line.strip().split(":") for line in open(SIGNERS) if ":" in line)
    inst, sents = collections.defaultdict(list), []
    for split in ("train", "val", "test"):
        for fp in sorted(glob.glob(R + split + "/*.csv")):
            ep = Path(fp).stem
            for i, r in enumerate(csv.DictReader(open(fp))):
                g = [(t.strip(), float(x), float(y)) for t, x, y in PAT.findall(r["approx gloss sequence"])]
                for t, x, y in g:
                    inst[(sig.get(ep), t)].append((ep, i, x, y))
                if split == "test" and len(g) >= a.min_glosses:
                    sents.append((ep, i, r["english sentence"], g))
    rng = np.random.default_rng(0)
    rng.shuffle(sents)
    tr = Tracks()
    acc = collections.defaultdict(lambda: {"seq": [], "b": []})
    examples, used = [], 0
    for ep, i, text, g in sents:
        if used >= a.max:
            break
        s = sig.get(ep)
        f0, f1 = frames(g[0][1], g[-1][2])
        real = tr.get(ep, f0, f1)
        if real is None:
            continue
        parts, picks = [], []
        for t, _, _ in g:
            cands = [x for x in inst[(s, t)] if x[:2] != (ep, i)]
            cands.sort(key=lambda x: (x[0] != ep, rng.random()))
            for c in cands:
                p = tr.get(c[0], *frames(c[2], c[3]))
                if p is not None and len(p) >= 3:
                    parts.append(p)
                    picks.append({"gloss": t, "ep": c[0], "start": c[2], "end": c[3], "same_episode": c[0] == ep})
                    break
            else:
                break
        if len(parts) != len(g):
            continue
        used += 1
        same = all(p["same_episode"] for p in picks)
        real_spans = [(frames(x, y)[0] - f0, frames(x, y)[1] - f0) for _, x, y in g]
        arms = {"real": (wrists(real), real_spans)}
        for name, gap in (("cut", 0), ("blend7", BLEND)):
            j, spans = splice(parts, gap)
            arms[name] = (wrists(j), spans)
        row = {}
        for name, (w, spans) in arms.items():
            sc = score(w, spans)
            if sc is None:
                continue
            row[name] = sc["jerk"]["seq"]
            for key in (name, f"{name}_{'same_ep' if same else 'other_ep'}"):
                acc[key]["seq"].append(sc["jerk"]["seq"])
                acc[key]["b"] += sc["jerk"]["per_boundary"]
        examples.append({"ep": ep, "text": text, "real": [f0, f1], "glosses": [t for t, _, _ in g],
                         "real_glosses": [[x, y] for _, x, y in g], "picks": picks, "ratio": row})  # fmt: skip
    res = {}
    for name, e in sorted(acc.items()):
        q = np.percentile(e["seq"], [25, 50, 75])
        b = np.array(e["b"])
        res[name] = {"n_seq": len(e["seq"]), "n_boundaries": len(b), "jerk_ratio_median": float(q[1]),
                     "jerk_ratio_iqr": [float(q[0]), float(q[2])], "boundary_gt2": float(np.mean(b > 2))}  # fmt: skip
        print(name, json.dumps(res[name]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))
    (a.out / "examples.json").write_text(json.dumps(examples, indent=1))


if __name__ == "__main__":
    main()
