"""BackTranslation2.0-style motion fluency (Cory et al., ECCV 2026; code and supplement unreleased), rebuilt.

``bottleneck`` (signspark env, GPU): SignSparK body / hand U-Nets (the paper's ref. [31]) on clean 40-frame windows
(t = 1, no keyframes, no text), mid-bottleneck tensor averaged over time. ``score``: Gaussian log-likelihood of each
window under real BOBSL (Ledoit-Wolf), plus the four visual terms (high-frequency energy, jerk, activity, dominant
frequency) on shoulder-normalised NLF arm joints. Window choices, t, the reference and the terms' formulas are ours.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SSK = Path("third_party/SignSparK")
KF = Path("third_party/signspark_animate/kf")
CK = Path("checkpoints/signspark/ckpt")
W, SLIDE, FPS = 40, 8, 25.0  # 40 frames (U-Net downsamples by 8), 1.6 s at 25 fps
ARM = [16, 17, 18, 19, 20, 21]  # SMPL-X shoulders, elbows, wrists


def window_starts(n: int, spec: dict | None, kind: str) -> list[tuple[str, int]]:
    from common import switch_frames  # noqa: PLC0415

    if n < W:
        return []
    if kind == "join":
        return [
            (f"j{i:02d}", int(np.clip(c // 2 - W // 2, 0, n - W))) for i, c in enumerate(switch_frames(spec["spans"]))
        ]
    return [(f"s{s:04d}", s) for s in range(0, n - W + 1, SLIDE)]


def streams(track: Path) -> dict[str, np.ndarray]:
    sys.path.insert(0, str(KF))
    from kf_feats import features, left_to_right_frame  # noqa: PLC0415

    f = features(dict(np.load(track)))
    return {
        "body": f["body_features"][:, 66:],
        "left": left_to_right_frame(f["left_features"]),
        "right": f["right_features"],
    }


def bottleneck(a: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from hydra import compose, initialize_config_dir  # noqa: PLC0415

    sys.path.insert(0, str(SSK))
    from basic_utils import args_to_dict, create_model_and_flow  # noqa: PLC0415

    models = {}
    for st in ("body", "hand"):
        with initialize_config_dir(config_dir=str(SSK / "configs"), version_base=None):
            cfg = compose(
                "default",
                overrides=[
                    f"data_v2={st}",
                    "data_v2/common@common=inference",
                    f"eval.model_path={CK}/{st}/ema_0.9999_200000.pt",
                ],
            )
        m, _ = create_model_and_flow(**args_to_dict(cfg, cfg.keys()))
        m.load_state_dict(torch.load(cfg.eval.model_path, map_location="cpu"), strict=True)
        models[st] = m.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def enc(st: str, x: np.ndarray) -> np.ndarray:  # x [B, T, D] -> [B, 1024]
        xb = torch.from_numpy(x).float().cuda().permute(0, 2, 1)  # B, D, T
        b, _, t = xb.shape
        y = {"text": [""] * b, "uncond": True, "mask": torch.ones(b, 1, 1, t, dtype=torch.bool, device="cuda")}
        models[st](xb, torch.ones(b, device="cuda"), y, xb, torch.zeros_like(xb, dtype=torch.bool))
        return models[st].unet.bottleneck.float().mean(-1).cpu().numpy()

    for tr in sorted(a.tracks.rglob("*.npz")):
        if tr.name.endswith(".part.npz"):
            continue
        dst = a.out / tr.relative_to(a.tracks)
        if dst.exists():
            continue
        s = streams(tr)
        n = len(s["body"])
        starts = list(range(0, n - W + 1)) if n >= W else []
        if not starts:
            print("SHORT", tr, n, flush=True)
            continue
        out = {}
        for st, keys in (("body", ["body"]), ("hand", ["left", "right"])):
            for k in keys:
                win = np.stack([s[k][i : i + W] for i in starts]).astype(np.float32)
                out[k] = np.concatenate([enc(st, win[i : i + 64]) for i in range(0, len(win), 64)]).astype(np.float16)
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dst, frames=n, **out)
    print("BOTTLENECK_DONE", flush=True)


def visual(track: Path, s: int) -> dict[str, float]:
    z = np.load(track)
    j = z["nlf_joints2d"][s : s + W][:, ARM].astype(np.float64)
    ok = z["nlf_valid"][s : s + W]
    if ok.mean() < 0.8:
        return {}
    sw = np.median(np.linalg.norm(j[ok, 0] - j[ok, 1], axis=-1))
    idx = np.arange(W)
    j = np.stack([np.interp(idx, idx[ok], j[ok, a, c]) for a in range(j.shape[1]) for c in range(2)], -1) / sw
    return terms(j)


def terms(j: np.ndarray, fps: float = FPS) -> dict[str, float]:
    """j [T, joints * 2] shoulder-normalised 2D arm joints -> the four visual terms."""
    FPS = fps  # noqa: N806
    v = np.diff(j, axis=0) * FPS
    jerk = np.diff(v, n=2, axis=0) * FPS * FPS
    sp = np.linalg.norm(v.reshape(len(v), -1, 2), axis=-1)  # T-1 x joints
    psd = (np.abs(np.fft.rfft(v - v.mean(0), axis=0)) ** 2).sum(1)
    fr = np.fft.rfftfreq(len(v), 1 / FPS)
    spd = np.abs(np.fft.rfft(sp.mean(1) - sp.mean(1).mean())) ** 2
    return {"hf_energy": float(psd[fr > 6].sum() / max(psd[fr > 0].sum(), 1e-12)),
            "jerk": float(np.sqrt((jerk.reshape(len(jerk), -1, 2) ** 2).sum(-1).mean())),
            "activity": float(sp.mean()), "dom_freq": float(fr[1:][np.argmax(spd[1:])])}  # fmt: skip


def gauss(ref: np.ndarray):  # noqa: ANN201
    from sklearn.covariance import LedoitWolf  # noqa: PLC0415

    lw = LedoitWolf().fit(ref)
    sign, logdet = np.linalg.slogdet(lw.covariance_)
    prec, mu, d = lw.precision_, lw.location_, ref.shape[1]
    return lambda x: -0.5 * (np.einsum("nd,de,ne->n", x - mu, prec, x - mu) + logdet + d * np.log(2 * np.pi))


def score(a: argparse.Namespace) -> None:
    from common import load_spec  # noqa: PLC0415

    real = sorted((a.emb / "real").glob("*.npz"))
    perm = np.random.default_rng(0).permutation(len(real))
    half = len(real) // 2
    ref_files, floor_files = [real[i] for i in perm[:half]], [real[i] for i in perm[half:]]
    lp = {}
    for k in ("body", "left", "right"):
        ref = np.stack([np.load(f)[k][0].astype(np.float64) for f in ref_files])
        lp[k] = gauss(ref)
    hand = lambda e: 0.5 * (lp["left"](e["left"]) + lp["right"](e["right"]))  # noqa: E731
    arms: dict[str, list[dict]] = {}

    def add(arm: str, emb: Path, track: Path, spec: dict | None, kind: str) -> None:
        z = np.load(emb)
        e = {k: z[k].astype(np.float64) for k in ("body", "left", "right")}
        for wid, s in window_starts(int(z["frames"]), spec, kind) if kind != "clip" else [("c", 0)]:
            sel = {k: v[s : s + 1] for k, v in e.items()}
            row = {"id": f"{emb.parent.name}/{emb.stem}__{wid}", "kind": kind, "body_lp": float(lp["body"](sel["body"])[0]),
                   "hand_lp": float(hand(sel)[0]), **visual(track, s)}  # fmt: skip
            arms.setdefault(arm, []).append(row)

    for f in floor_files:
        add("real", f, a.tracks / "real" / f.name, None, "clip")
    for spec_arg in a.arms:
        arm, rest = spec_arg.split("=", 1)
        pat, _, sp = rest.partition("@")
        specs = {s["name"]: s for s in load_spec(Path(sp))} if sp else {}
        for emb in sorted(Path("/").glob(pat.lstrip("/"))):
            track = a.tracks / emb.relative_to(a.emb)
            for kind in ("join", "slide") if specs else ("slide",):
                if specs and emb.stem not in specs:
                    continue
                add(arm, emb, track, specs.get(emb.stem), kind)
    a.out.write_text(json.dumps(arms))
    keys = ["body_lp", "hand_lp", "hf_energy", "jerk", "activity", "dom_freq"]
    rr = {k: np.array([r[k] for r in arms["real"] if k in r]) for k in keys}
    print("arm kind n " + " ".join(keys))
    for arm, rows in arms.items():
        for kind in sorted({r["kind"] for r in rows}):
            rs = [r for r in rows if r["kind"] == kind]
            cells = []
            for k in keys:
                v = np.array([r[k] for r in rs if k in r])
                lo, hi = np.percentile(rr[k], [5, 95])
                cells.append(f"{np.median(v):.4g}({100 * np.mean((v < lo) | (v > hi)):.0f}%)")
            print(arm, kind, len(rs), " ".join(cells), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bottleneck")
    b.add_argument("--tracks", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--emb", type=Path, required=True)
    s.add_argument("--tracks", type=Path, required=True)
    s.add_argument("--arms", nargs="+", required=True, help="'<arm>=<emb npz glob>[@<spec.json>]'")
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"bottleneck": bottleneck, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
