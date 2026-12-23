"""Join bursts and BT2 visual terms on SignSparK's sentence outputs (dictionary stitching, SignSparK_Retrieval recipe).

Per sentence: the stitched input record (exemplar clips joined by 7 cosine-eased frames = their stitch.py) and
SignSparK's KF2P output on it. SMPL-X forward of the body stream (as signspark_smooth.py), wrists projected front-on,
shoulder-normalised, 25 fps; the join measure is join_spikes.ratio's (6 Hz low-pass wrist speed / the sequence's own
median), peak within +-3 frames of each transition centre; control = the same at each sign's middle frame, and real
BOBSL long stretches (real_long) at random centres. Run in the signspark env.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "third_party/SignSparK/tools")
from bt2_fluency import ARM, FPS, SLIDE, W, terms  # noqa: E402
from join_spikes import NEAR, THRESH, ratio  # noqa: E402

SMPLX_DIR = "checkpoints/models"
SSK = Path("checkpoints/signspark")
TRANSITION = 7


def layouts() -> dict[str, list[tuple[int, int]]]:
    """name -> sign spans [start, end] (inclusive) on the stitched timeline."""
    out = {}
    for s in json.loads((SSK / "animate/cslr/build.json").read_text()):
        out[f"{s['id']}__stitch"] = [tuple(x["frames"]) for x in s["signs"]]
    for v in ("gt2", "gemma2"):
        for s in json.loads((SSK / f"repro/dict_bobsl/stitched_{v}.json").read_text()):
            o, spans = 0, []
            for c in s["clips"]:
                spans.append((o, o + c["frames"] - 1))
                o += c["frames"] + TRANSITION
            out[f"{v}/bobsl_{s['word']}"] = spans
    return out


def speed_ratio(p: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    p = filtfilt(b, c, p, axis=0, padlen=min(3 * max(len(b), len(c)), len(p) - 1)).reshape(len(p), 2, 2)
    x = np.linalg.norm(np.diff(p, axis=0), axis=-1).max(-1) * FPS
    return np.concatenate([x / np.median(x), [np.nan]])


def peak(r: np.ndarray, k: int) -> float:
    return float(np.nanmax(r[max(k - NEAR, 0) : k + NEAR + 1]))


def summ(x: list[float]) -> dict:
    x = np.array(x)
    return {"n": len(x), "median": float(np.median(x))} | {f"gt{t:g}": float(np.mean(x > t)) for t in THRESH}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--real", default="data/longform_motion/real_long/tracks")
    a = ap.parse_args()
    import smplx  # noqa: PLC0415

    model = smplx.create(SMPLX_DIR, model_type="smplx", gender="neutral", use_pca=False, num_betas=10,
                         num_expression_coeffs=50).eval()  # fmt: skip
    b, c = butter(4, 6.0 / (FPS / 2))
    lay = layouts()
    acc = {k: {"join": [], "mid": [], "win": []} for k in ("stitch_input", "signspark")}
    per = {}
    dumps = [SSK / "animate/cslr/out/body.npy"] + [SSK / f"repro/dict_bobsl/out_{v}/body.npy" for v in ("gt2", "gemma2")]
    for d in dumps:
        bd = np.load(d, allow_pickle=True).item()
        pre = "" if "cslr" in str(d) else d.parent.name.removeprefix("out_") + "/"
        for i, vn in enumerate(bd["video_names"][0]):
            name = pre + str(vn)
            if name not in lay:
                continue
            n = int(bd["lengths"][0][i])
            spans = [s for s in lay[name] if s[1] < n]
            joins = [(e + s2) // 2 for (_, e), (s2, _) in zip(spans[:-1], spans[1:]) if s2 < n]
            for arm, key in (("stitch_input", "gt_poses"), ("signspark", "pred_poses")):
                body = torch.from_numpy(bd[key][0][i][:, :n].T.copy()).float()
                z = torch.zeros(n, 90)
                with torch.no_grad():
                    from visualize import build_smplx_input  # noqa: PLC0415

                    j = model(**build_smplx_input(body, z, z, device="cpu")).joints[:, ARM].numpy()
                j2 = j[..., :2] / np.linalg.norm(j[0, 0] - j[0, 1])
                r = speed_ratio(j2[:, 4:6].reshape(n, 4), b, c)
                jp = [peak(r, k) for k in joins]
                mp = [peak(r, (s + e) // 2) for s, e in spans]
                acc[arm]["join"] += jp
                acc[arm]["mid"] += mp
                for s in range(0, n - W + 1, SLIDE):
                    acc[arm]["win"].append(terms(j2[s : s + W].reshape(W, -1), FPS))
                per[f"{name}:{arm}"] = {"frames": n, "join_peaks": jp, "mid_peaks": mp}
    res = {}
    for arm, e in acc.items():
        res[arm] = {"joins": summ(e["join"]), "sign_middles": summ(e["mid"])}
        if e["win"]:
            res[arm]["bt2"] = {k: float(np.median([w[k] for w in e["win"]])) for k in e["win"][0]} | {"n": len(e["win"])}
    rng = np.random.default_rng(0)
    rp = []
    for tr in sorted(Path(a.real).glob("*.npz")):
        r = ratio(tr, b, c, "speed")
        rp += [peak(r, int(k)) for k in rng.integers(NEAR, len(r) - NEAR - 1, 20)]
    res["real_bobsl_random"] = {"centres": summ(rp)}
    res["per_sequence"] = per
    for k, v in res.items():
        if k != "per_sequence":
            print(k, json.dumps(v), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
