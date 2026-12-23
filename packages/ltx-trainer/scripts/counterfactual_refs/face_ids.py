"""InsightFace identity embeddings per cutout window, and their evaluation on BOBSL's verified signer ids.

Runs in its own venv (onnxruntime-gpu needs CUDA 12, the LTX venv is CUDA 13).
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SIGNER_IDS = "data/BOBSL/identities/episode2signer_verified.txt"


def load_cutout(path: str) -> np.ndarray:
    """RGB uint8 ``[T, H, W, 3]`` from a signfuse cutout (``.mkv`` or ``.npy.zst``)."""
    if path.endswith(".npy.zst"):
        import zstandard as zstd  # noqa: PLC0415

        with open(path, "rb") as f:
            return np.load(io.BytesIO(zstd.ZstdDecompressor().stream_reader(f).read()), allow_pickle=False)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        check=True,
    )
    s = json.loads(probe.stdout)["streams"][0]
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, s["height"], s["width"], 3)


def frame_ids(n_window: int, k: int) -> list[int]:
    """``k`` frames evenly spread over the window, middle first (so ``[:1]`` is the single-frame setting)."""
    even = np.linspace(0, n_window - 1, k + 2)[1:-1].round().astype(int).tolist()
    mid = n_window // 2
    return [mid, *[f for f in even if f != mid]][:k]


def sample_eval_items(items: list[dict], signer_ids: dict, per_signer: int, per_episode: int, seed: int) -> list[int]:
    """Up to ``per_signer`` episodes per verified signer, ``per_episode`` windows each, spread over the episode."""
    rng = random.Random(seed)
    by_ep = defaultdict(list)
    for i, it in enumerate(items):
        if it["dataset"] == "bobsl" and it["video_id"] in signer_ids:
            by_ep[it["video_id"]].append(i)
    by_signer = defaultdict(list)
    for ep in sorted(by_ep):
        by_signer[signer_ids[ep]].append(ep)
    out = []
    for eps in by_signer.values():
        for ep in rng.sample(eps, min(per_signer, len(eps))):
            ix = sorted(by_ep[ep], key=lambda i: items[i]["stem"])
            step = max(1, len(ix) // per_episode)
            out += ix[::step][:per_episode]
    return out


def embed(args: argparse.Namespace, items: list[dict], idx: list[int]) -> dict:
    import onnxruntime as ort  # noqa: PLC0415
    from insightface.app import FaceAnalysis  # noqa: PLC0415

    ort.preload_dlls()
    app = FaceAnalysis(
        name=args.pack,
        root=str(Path(args.model_root).expanduser()),
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0, det_size=(args.det_size, args.det_size), det_thresh=args.det_thresh)
    k = args.frames
    emb = np.zeros((len(idx), k, 512), np.float16)
    score = np.zeros((len(idx), k), np.float32)
    bbox = np.zeros((len(idx), k, 4), np.float32)
    kps = np.zeros((len(idx), k, 5, 2), np.float32)

    def load(i: int) -> np.ndarray:
        it = items[i]
        arr = load_cutout(it["path"])
        n = it.get("frames") or len(arr)
        return arr[frame_ids(min(n, len(arr)), k)]

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for r, frames in enumerate(pool.map(load, idx)):
            for j, rgb in enumerate(frames):
                faces = app.get(np.ascontiguousarray(rgb[..., ::-1]))
                if not faces:
                    continue
                f = max(faces, key=lambda f: f.det_score * (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                emb[r, j], score[r, j], bbox[r, j], kps[r, j] = f.normed_embedding, f.det_score, f.bbox, f.kps
            if r % 200 == 0:
                print(f"{r}/{len(idx)} windows, {time.time() - t0:.0f}s", flush=True)  # noqa: T201
    return {"index": np.array(idx), "emb": emb, "score": score, "bbox": bbox, "kps": kps}


def window_emb(d: dict, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the first ``k`` detected frames' embeddings, renormalised; and whether any frame had a face."""
    e = d["emb"][:, :k].astype(np.float32)
    ok = d["score"][:, :k] > 0
    m = (e * ok[..., None]).sum(1)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-8), ok.any(1)


def evaluate(d: dict, items: list[dict], signer_ids: dict, k: int) -> dict:
    """Window-pair verification across episodes and nearest-neighbour signer identification."""
    e, ok = window_emb(d, k)
    idx = d["index"][ok]
    e = e[ok]
    ep = np.array([items[i]["video_id"] for i in idx])
    sid = np.array([signer_ids[v] for v in ep])
    sim = e @ e.T
    cross = ep[:, None] != ep[None, :]
    same = sid[:, None] == sid[None, :]
    iu = np.triu_indices(len(e), 1)
    c = cross[iu]
    s, y = sim[iu][c], same[iu][c]
    order = np.argsort(-s)
    tp, fp = np.cumsum(y[order]), np.cumsum(~y[order])
    tpr, fpr = tp / y.sum(), fp / (~y).sum()
    auc = float(np.trapezoid(tpr, fpr))
    eer_i = int(np.argmin(np.abs((1 - tpr) - fpr)))

    def tpr_at(f: float) -> float:
        j = np.searchsorted(fpr, f, side="right") - 1
        return float(tpr[j]) if j >= 0 else 0.0

    nn_sim = np.where(cross, sim, -2.0)
    nn = nn_sim.argmax(1)
    gal = defaultdict(list)  # per-episode centroids, matched against other episodes
    for v in np.unique(ep):
        gal[v] = e[ep == v].mean(0)
    cent_v = np.array(list(gal))
    cent = np.stack([gal[v] / np.linalg.norm(gal[v]) for v in cent_v])
    cent_sid = np.array([signer_ids[v] for v in cent_v])
    csim = cent @ cent.T
    np.fill_diagonal(csim, -2.0)
    return {
        "frames": k,
        "windows": len(e),
        "no_face_windows": int((~ok).sum()),
        "episodes": len(cent_v),
        "signers": len(np.unique(sid)),
        "pairs_same": int(y.sum()),
        "pairs_diff": int((~y).sum()),
        "auc": round(auc, 5),
        "eer": round(float(fpr[eer_i]), 5),
        "eer_threshold": round(float(s[order][eer_i]), 4),
        "tpr@fpr1e-3": round(tpr_at(1e-3), 4),
        "tpr@fpr1e-4": round(tpr_at(1e-4), 4),
        "same_median": round(float(np.median(s[y])), 4),
        "diff_median": round(float(np.median(s[~y])), 4),
        "diff_p999": round(float(np.quantile(s[~y], 0.999)), 4),
        "diff_max": round(float(s[~y].max()), 4),
        "window_nn_acc": round(float((sid[nn] == sid).mean()), 4),
        "episode_nn_acc": round(float((cent_sid[csim.argmax(1)] == cent_sid).mean()), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items_json", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pack", default="buffalo_l")
    p.add_argument("--model-root", default="~/.insightface")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--det-thresh", type=float, default=0.5)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--eval-bobsl", type=int, nargs=2, metavar=("EPISODES", "WINDOWS"), default=None)
    p.add_argument("--signer-ids", default=SIGNER_IDS)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), default=(0, 1))
    args = p.parse_args()

    items = json.loads(args.items_json.read_text())
    signer_ids = dict(line.strip().split(":") for line in Path(args.signer_ids).read_text().splitlines() if line)
    idx = (
        sample_eval_items(items, signer_ids, *args.eval_bobsl, args.seed)
        if args.eval_bobsl
        else list(range(len(items)))[args.shard[0] :: args.shard[1]]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.pack}_det{args.det_size}" + (
        f"_shard{args.shard[0]:02d}of{args.shard[1]:02d}" if args.shard[1] > 1 else ""
    )
    npz = args.out / f"faces_{tag}.npz"
    d = dict(np.load(npz)) if npz.is_file() else embed(args, items, idx)
    if not npz.is_file():
        tmp = npz.with_name(npz.name + ".tmp.npz")
        np.savez(tmp, **d)
        tmp.replace(npz)
    if args.eval_bobsl:
        res = [evaluate(d, items, signer_ids, k) for k in sorted({1, min(4, args.frames), args.frames})]
        sizes = (d["bbox"][..., 2] - d["bbox"][..., 0])[d["score"] > 0]
        summary = {
            "pack": args.pack,
            "det_size": args.det_size,
            "frame_detect_rate": round(float((d["score"] > 0).mean()), 4),
            "face_width_px": [round(float(q), 1) for q in np.quantile(sizes, [0.05, 0.5, 0.95])],
            "results": res,
        }
        (args.out / f"eval_{tag}.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))  # noqa: T201


if __name__ == "__main__":
    main()
