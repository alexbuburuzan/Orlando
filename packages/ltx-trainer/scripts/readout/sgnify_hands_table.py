"""SGNify hands, clean vs degraded: NLF, WiLoR, the block-32 probe and any sgnify_native_eval.py heads, one table.

The 10.18 test's scoring : 42 two-handed
signs, one upper-body Kabsch rotation per method over all frames, hand-centred vertex error (mm), jump = a hand
moving > 10 mm beyond the mocap's own change between consecutive kept frames; each row on all frames and on the
frames WiLoR found that hand. Usage: sgnify_hands_table.py <out.json> [name=<sgnify_native_eval out dir> ...]
[trk:name=<clean eval dir>,<degraded eval dir> ...] (sgnify_labels_eval.py outputs: NLF + another hand tracker).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sgnify_eval import ROOT, kabsch, load_gt

DEG = "scale0.5_tblur_jpeg30"
E = ROOT / "eval"
reg = {k: np.array(v) for k, v in json.load(open(ROOT / "regions_official.json")).items()}
up = reg["upper"]
two = {ln.split()[0] for ln in open(ROOT / "signs.txt") if ln.split()[1:] and ln.split()[1].startswith("~")}
ref = torch.load(E / "nlf_wilor/preds.pt", weights_only=False)
signs, F = ref["signs"], ref["frames"]
gt = np.concatenate([load_gt(s, F[s]) for s in signs])
sg = np.array(sum([[s] * len(F[s]) for s in signs], []))
gc = gt - gt[:, up].mean(1, keepdims=True)
m2 = np.isin(sg, list(two))


def aligned(path: Path, key: str) -> np.ndarray:
    pp = torch.load(path, weights_only=False)
    assert pp["signs"] == signs and all(list(pp["frames"][s]) == list(F[s]) for s in signs), path
    p = np.concatenate([pp["preds"][key][s] for s in signs])
    pc = p - p[:, up].mean(1, keepdims=True)
    return pc @ kabsch(pc[:, up].reshape(-1, 3), gc[:, up].reshape(-1, 3)).T


def found_mask(tdir: str) -> dict[str, np.ndarray]:
    d = {"left": [], "right": []}
    for s in signs:
        t = np.load(ROOT / tdir / f"{s}.npz")
        src = t["source_frames"].tolist()
        idx = [src.index(n) for n in F[s]]
        for h in d:
            d[h].append(t[f"wilor_{h}_valid"][idx].astype(bool))
    return {h: np.concatenate(v) for h, v in d.items()}


def score(v: np.ndarray, keep: dict | None = None) -> dict:
    cent = lambda x, h: x[:, reg[h]] - x[:, reg[h]].mean(1, keepdims=True)  # noqa: E731
    step = lambda x: np.linalg.norm(np.diff(x, axis=0), axis=-1).mean(1) * 1000  # noqa: E731
    out = {}
    for h in ("left", "right"):
        k = m2 if keep is None else m2 & keep[h]
        a, b = cent(v, h), cent(gc, h)
        e = np.linalg.norm(a - b, axis=-1).mean(1) * 1000
        same = (sg[1:] == sg[:-1]) & k[1:] & k[:-1]
        out[h] = {"mm": float(e[k].mean()), "frames": int(k.sum()), "of": int(m2.sum()),
                  "jumps_pct": float(np.mean((step(a) - step(b))[same] > 10)) * 100}  # fmt: skip
    return out


def main() -> None:
    extra = dict(a.split("=", 1) for a in sys.argv[2:] if not a.startswith("trk:"))
    trk = {k[4:]: v.split(",") for k, v in (a.split("=", 1) for a in sys.argv[2:] if a.startswith("trk:"))}
    found = {"clean": found_mask("tracks_nlf_wilor"), "deg": found_mask(f"tracks_aug/{DEG}")}
    rows = {}
    for tag, ed in (("clean", "nlf_wilor"), ("deg", f"aug_{DEG}")):
        rows[f"{tag}/NLF"] = {"all": score(aligned(E / ed / "preds.pt", "nlf"))}
        v = aligned(E / ed / "preds.pt", "nlf_wilor")
        rows[f"{tag}/WiLoR (else NLF)"] = {"all": score(v), "wilor_found": score(v, found[tag])}
        pd = "f2_ltx25k_b32_t0.5_rot" + ("" if tag == "clean" else f"_aug_{DEG}")
        v = aligned(E / pd / "preds.pt", "s0_hw")
        rows[f"{tag}/DiT probe b32 (10.19)"] = {"all": score(v), "wilor_found": score(v, found[tag])}
        for name, (dc, dd) in trk.items():
            v = aligned(Path(dc if tag == "clean" else dd) / "preds.pt", "nlf_wilor")
            rows[f"{tag}/{name}"] = {"all": score(v), "wilor_found": score(v, found[tag])}
        for name, d in extra.items():
            sub = Path(d) / ("cutouts_f2" if tag == "clean" else f"cutouts_f2_aug_{DEG}")
            for key in ("pose", "pose_hw"):
                v = aligned(sub / "preds.pt", key)
                rows[f"{tag}/{name}{'' if key == 'pose' else ' hw'}"] = {"all": score(v), "wilor_found": score(v, found[tag])}
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1))
    for k, r in rows.items():
        for sub, s in r.items():
            print(f"{k:34s} {sub:12s} L {s['left']['mm']:6.2f} R {s['right']['mm']:6.2f} | frames "
                  f"{s['left']['frames']}/{s['left']['of']} {s['right']['frames']}/{s['right']['of']} | jumps "
                  f"{s['left']['jumps_pct']:.1f} / {s['right']['jumps_pct']:.1f}")  # fmt: skip


if __name__ == "__main__":
    main()
