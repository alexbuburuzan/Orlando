"""SHuBERT Fréchet distance of long-form windows (ours, splices, Signapse) against real BOBSL cut-out windows.

Each video is processed once at 25 fps (one YOLO crop per video, unlike the real store's per-window crop); every
41-frame window is then pooled per layer. ``realref`` samples the glossing SHuBERT store; ``score`` runs in any env.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
T = 41  # SHuBERT window: 41 frames at 25 fps = 81 frames at 50 fps
SLIDE = 8


def frames_25(path: Path, fps: float, size: int, band: tuple[float, float] | None) -> np.ndarray:
    import cv2  # noqa: PLC0415

    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    v = np.stack(fr)
    idx = np.round(np.arange(int((len(v) - 1) * 25 / fps) + 1) * fps / 25).astype(int)
    v = v[np.clip(idx, 0, len(v) - 1)]
    if band is not None:
        v = v.copy()
        h = v.shape[1]
        top, bot = int(round(band[0] * h)), int(round(band[1] * h))
        for f in v:
            col = np.median(np.concatenate([f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)]), 0).astype(np.uint8)
            f[:top], f[h - bot :] = col, col
    if not size:
        return v
    return np.stack([cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in v])


def extract(a: argparse.Namespace) -> None:
    import contextlib  # noqa: PLC0415
    import io  # noqa: PLC0415
    import os  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    sys.path.insert(0, str(HERE.parent / "readout"))
    import shubert_glossing_features as sg  # noqa: PLC0415  (sets the SHuBERT import paths)
    import torch  # noqa: PLC0415

    os.environ.setdefault("TORCH_HOME", str(sg.CK / "torch_home"))
    torch.zeros(1).cuda()  # CUDA before MediaPipe
    import dinov2_features  # noqa: PLC0415
    from examples.shubert.models.shubert import SHubertConfig, SHubertModel  # noqa: PLC0415
    from mediapipe.tasks import python as mpp  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    model = SHubertModel(SHubertConfig())
    r = model.load_state_dict(
        torch.load(sg.CK / "SHuBERT_ckpts/checkpoint_836_400000.pt", map_location="cpu")["model"], strict=False
    )
    assert not r.missing_keys and not r.unexpected_keys, r
    model = model.eval().cuda()
    with contextlib.redirect_stdout(io.StringIO()):
        dino = {k: dinov2_features.get_dino_finetuned_downloaded(str(sg.CK / f"SHuBERT_ckpts/{k}_dinov2_checkpoint.pth")).eval()
                for k in ("face", "hands")}  # fmt: skip
    dino["hand"] = dino.pop("hands")
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(sg.CK / "mediapipe/face_landmarker.task")),
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=6))  # fmt: skip
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(sg.CK / "mediapipe/hand_landmarker.task")),
        num_hands=6, min_hand_detection_confidence=0.05))  # fmt: skip
    work = Path(tempfile.mkdtemp(prefix="shublf_", dir=os.environ.get("TMPDIR", "/tmp")))
    band = tuple(a.mask_band) if a.mask_band else None
    lines = [ln.split() for ln in a.list.read_text().splitlines() if ln.strip()]
    k, n = map(int, a.shard.split("/"))
    for key, mp4, *fps in lines[k::n]:
        dst = a.out / f"{key}{a.suffix}.npz"
        if dst.exists():
            continue
        v = frames_25(Path(mp4), float(fps[0]) if fps else 50.0, sg.SIZE, band)
        feats, flags = sg.inputs(v, "v", (face, hand), dino, work)
        if feats["body"].ndim != 2:
            feats["body"] = feats["body"].reshape(len(feats["body"]), -1)
        lens = {kk: len(x) for kk, x in feats.items()}
        if set(lens.values()) != {len(v)}:
            print(f"FAILED {key}: lengths {lens} vs {len(v)}", flush=True)
            continue
        pooled = []
        for s in range(len(v) - T + 1):
            pooled.append(sg.layers(model, {kk: x[s : s + T] for kk, x in feats.items()}).mean(1))  # [12, 768]
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(".part.npz")
        np.savez(
            part,
            pooled=np.stack(pooled).astype(np.float16),
            frames=len(v),
            **{f"in_{kk}": np.asarray(x, np.float16) for kk, x in feats.items()},
            **{
                f"flag_{kk}": np.asarray(x)
                for kk, x in (flags.items() if isinstance(flags, dict) else [("all", flags)])
            },
        )
        part.replace(dst)
        print(key, len(v), "frames", len(pooled), "windows", flush=True)


def realref(a: argparse.Namespace) -> None:
    rows = []
    for done in sorted(a.store.glob("train-val_shard_*.done.npy")):
        m = np.load(done)
        if not m.any():
            continue
        x = np.load(done.with_name(done.name.replace(".done.npy", ".npy")), mmap_mode="r")
        paths = json.loads(done.with_name(done.name.replace(".done.npy", ".json")).read_text())["paths"]
        rows += [(done, i, paths[i]) for i in np.flatnonzero(m)]
    rng = np.random.default_rng(0)
    pick = rng.permutation(len(rows))[: a.n_ref + a.n_floor]
    out, names = [], []
    for j in pick:
        done, i, p = rows[j]
        x = np.load(done.with_name(done.name.replace(".done.npy", ".npy")), mmap_mode="r")[i, :, :, 0, 0].astype(
            np.float32
        )
        if not np.abs(x).sum():
            continue  # failed window stored as zeros
        out.append(x.mean(1))
        names.append(p)
    out = np.stack(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out,
        ref=out[: a.n_ref],
        floor=out[a.n_ref :],
        ref_names=np.array(names[: a.n_ref]),
        floor_names=np.array(names[a.n_ref :]),
    )
    print(f"{len(rows)} done rows; ref {min(len(out), a.n_ref)}, floor {max(len(out) - a.n_ref, 0)}")


def pick(x: np.ndarray, layer: int) -> np.ndarray:
    """[N, L, D] -> layer (1-based); [N, D] (one embedding per window) as is."""
    return (x[:, layer - 1] if x.ndim == 3 else x).astype(np.float64)


def windows_for(npz: Path, spec: dict | None, kind: str, t: int = T, slide: int = SLIDE) -> list[tuple[str, int]]:
    from common import switch_frames  # noqa: PLC0415

    nwin = int(np.load(npz)["pooled"].shape[0])
    if kind == "join":
        return [
            (f"j{i:02d}", int(np.clip(c // 2 - t // 2, 0, nwin - 1)))
            for i, c in enumerate(switch_frames(spec["spans"]))
        ]
    return [(f"s{s:04d}", s) for s in range(0, nwin, slide)]


def score(a: argparse.Namespace) -> None:
    from common import load_spec  # noqa: PLC0415
    from vjepa_windows import Frechet  # noqa: PLC0415

    rr = np.load(a.ref)
    ref, floor = pick(rr["ref"], a.layer), pick(rr["floor"], a.layer)
    fr = Frechet(ref)
    rng = np.random.default_rng(0)
    # arms: "<arm>=<glob of npz>[@<spec.json>]"
    res = {"layer": a.layer, "n_ref": len(ref), "kinds": {}}
    for kind in a.kinds:
        arms: dict[str, tuple[list[str], np.ndarray]] = {}
        for spec_arg in a.arms:
            arm, rest = spec_arg.split("=", 1)
            pat, _, sp = rest.partition("@")
            specs = {s["name"]: s for s in load_spec(Path(sp))} if sp else {}
            if kind == "join" and not specs:
                continue
            names, feats = arms.get(arm, ([], []))
            for p in sorted(Path("/").glob(pat.lstrip("/"))):
                if p.name.endswith(".part.npz"):
                    continue
                stem = p.stem
                spec = specs.get(stem.removesuffix(a.suffix_strip)) if specs else None
                if specs and spec is None:
                    continue
                pooled = pick(np.load(p)["pooled"], a.layer)
                for wid, s in windows_for(p, spec, kind, a.win, a.slide):
                    names.append(f"{p.parent.name}/{stem}__{wid}")
                    feats.append(pooled[s])
            arms[arm] = (names, feats)
        out = {}
        base = arms.get("windowed")
        bidx = {nm: i for i, nm in enumerate(base[0])} if base else {}
        bx = np.stack(base[1]) if base else None
        for arm, (names, feats) in arms.items():
            if not feats:
                continue
            x = np.stack(feats)
            n = len(x)
            e = {"n": n, "fd": fr(x)}
            fl = [fr(floor[rng.choice(len(floor), min(n, len(floor)), replace=False)]) for _ in range(a.floor_draws)]
            e["floor_same_n_fd"] = [float(np.mean(fl)), float(np.percentile(fl, 2.5)), float(np.percentile(fl, 97.5))]
            bt = [fr(x[rng.integers(0, n, n)]) for _ in range(a.boot)]
            e["fd_ci95"] = [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))]
            if base and arm != "windowed":
                common = [(i, bidx[nm]) for i, nm in enumerate(names) if nm in bidx]
                if common:
                    ia, ib = np.array(common).T
                    d = []
                    for _ in range(a.boot):
                        r = rng.integers(0, len(ia), len(ia))
                        d.append(fr(x[ia[r]]) - fr(bx[ib[r]]))
                    e["fd_minus_windowed"] = fr(x[ia]) - fr(bx[ib])
                    e["fd_minus_windowed_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                    e["n_paired"] = len(ia)
            out[arm] = e
            print(
                kind,
                arm,
                json.dumps({m: (round(v, 3) if isinstance(v, float) else v) for m, v in e.items()}),
                flush=True,
            )
        res["kinds"][kind] = out
    a.out.write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument(
        "--list", type=Path, required=True, help="lines '<key> <mp4> [fps]' (fps of the file's timing, default 50)"
    )
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--shard", default="0/1")
    e.add_argument("--mask-band", type=float, nargs=2, default=None, metavar=("TOP", "BOTTOM"))
    e.add_argument("--suffix", default="", help="appended to the output stem (e.g. _masked)")
    r = sub.add_parser("realref")
    r.add_argument("--store", type=Path, required=True, help="glossing SHuBERT store, generic/ folder")
    r.add_argument("--n-ref", type=int, default=3000)
    r.add_argument("--n-floor", type=int, default=1200)
    r.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--arms", nargs="+", required=True, help="'<arm>=<npz glob>[@<spec.json>]'")
    s.add_argument("--kinds", nargs="+", default=["join", "slide"])
    s.add_argument("--layer", type=int, default=7, help="1-based; 7 chosen on real BOBSL retrieval")
    s.add_argument("--win", type=int, default=T, help="window length in 25 fps frames")
    s.add_argument("--slide", type=int, default=SLIDE)
    s.add_argument("--suffix-strip", default="")
    s.add_argument("--boot", type=int, default=200)
    s.add_argument("--floor-draws", type=int, default=50)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"extract": extract, "realref": realref, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
