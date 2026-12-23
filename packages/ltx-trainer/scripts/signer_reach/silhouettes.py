"""Signer silhouettes and faces of cutout windows sampled a few per sign, for the face-registered reach mask.

Runs in an insightface environment. Per window: every frame's signer pixels (differ from
the painted colour), its connected components, the union of clean frames' largest component, and SCRFD faces.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "counterfactual_refs"))
from face_ids import load_cutout

ITEMS = "outputs/counterfactual_refs/bsl1000_f161/embeddings/items.json"
SIGNER_IDS = "data/BOBSL/identities/episode2signer_verified.txt"
SIGNBANK_IDS = "packages/ltx-trainer/src/ltx_trainer/signbank_ids.txt"
CUTOUTS = Path("data/cutouts")
PALETTE = {"purple": (105, 66, 140), "gray": (245, 245, 245), "green": (146, 233, 96), "cyan": (196, 233, 231)}
FACE_FRAMES = 8
DOWN = 2  # stored masks are 256 x 256 (any-pooled 2 x 2)
COUNT_DOWN = 4


def colour_of(path: str) -> tuple[int, int, int]:
    name = Path(path).name.split("__")[-1].split(".")[0]
    if name in PALETTE:
        return PALETTE[name]
    return tuple(int(name[i : i + 2], 16) for i in (4, 6, 8))


def split_of(key: str, test_frac: float) -> str:
    return "test" if zlib.crc32(key.encode()) % 1000 < test_frac * 1000 else "train"


def sample(args: argparse.Namespace) -> list[dict]:  # noqa: PLR0912
    """A few windows per bsl1000 group from distinct videos (and BOBSL signers), every dictionary clip, SignBank."""
    rng = random.Random(args.seed)
    items = json.loads(Path(ITEMS).read_text())
    signer = dict(line.strip().split(":") for line in Path(SIGNER_IDS).read_text().splitlines() if line.strip())
    out = []
    for corpus, per_group in (("bobsl", args.per_group_bobsl), ("youtube_bsl", args.per_group_youtube)):
        by_group = defaultdict(list)
        for it in items:
            if it["dataset"] == corpus:
                for s in it["spots"]:
                    if s["target"]:
                        by_group[s["group"]].append(it)
        chosen = {}
        for g in sorted(by_group):
            cands = by_group[g][:]
            rng.shuffle(cands)
            seen_v, seen_s, picks = set(), set(), []
            for pass_ in (0, 1):  # distinct signers first, then distinct videos only
                for it in cands:
                    if len(picks) >= per_group:
                        break
                    sid = signer.get(it["video_id"], "v:" + it["video_id"])
                    if it["video_id"] in seen_v or (pass_ == 0 and sid in seen_s) or it["stem"] in chosen:
                        continue
                    picks.append(it)
                    seen_v.add(it["video_id"])
                    seen_s.add(sid)
            for it in picks:
                chosen[it["stem"]] = (it, g)
        for it, g in chosen.values():
            sid = signer.get(it["video_id"], "v:" + it["video_id"])
            label = next(s["label"] for s in it["spots"] if s["target"] and s["group"] == g)
            out.append({"corpus": corpus, "stem": it["stem"], "path": it["path"], "video_id": it["video_id"],
                        "signer": sid, "group": g, "label": label})  # fmt: skip
    for it in items:
        if it["dataset"] == "bsldict":
            g = it["spots"][0]["group"]
            out.append({"corpus": "bsldict", "stem": it["stem"], "path": it["path"], "video_id": it["video_id"],
                        "signer": "bsldict:" + it["video_id"], "group": g,
                        "label": it["spots"][0]["label"]})  # fmt: skip
    for sb in sorted(Path(SIGNBANK_IDS).read_text().split()):
        hits = sorted((CUTOUTS / "bsldict" / sb).glob("*.npy.zst"))
        if hits:
            out.append({"corpus": "signbank", "stem": "signbank-" + sb, "path": str(hits[0]), "video_id": sb,
                        "signer": "signbank:" + sb, "group": -1, "label": sb})  # fmt: skip
    for r in out:  # held-out by signer (BOBSL) or video (YouTube), by clip for the dictionaries
        r["split"] = split_of(r["signer"], args.test_frac)
    return out


def silhouettes(rec: dict, diff: int, gap: int, area: int) -> dict:
    """Per-frame signer = components within ``gap`` px of the largest; a frame with a farther blob of ``area`` px or
    more (another person, a matting failure) is left out of the union, smaller far blobs are dropped as glitches."""
    frames = load_cutout(rec["path"])
    t, h, w = frames.shape[:3]
    union = np.zeros((h, w), bool)
    union_all = np.zeros((h, w), bool)
    counts = np.zeros((h // COUNT_DOWN, w // COUNT_DOWN), np.uint16)  # frames covering each 4 px cell
    f0 = np.zeros((h, w), bool)
    near_k = np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)
    st = np.zeros((t, 6), np.int32)  # fg px, signer px, components, largest far blob px, touches (t,b,l,r bits), kept
    colour = np.ascontiguousarray(np.broadcast_to(np.array(colour_of(rec["path"]), np.uint8), (h, w, 3)))
    for i in range(t):
        c0, c1, c2 = cv2.split(cv2.absdiff(frames[i], colour))
        fg = (cv2.max(cv2.max(c0, c1), c2) > diff).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        if len(areas) == 0:
            continue
        if n == 2:
            signer, far_max = fg.astype(bool), 0
        else:
            big = int(np.argmax(areas)) + 1
            reach = cv2.dilate((lab == big).astype(np.uint8), near_k).astype(bool)
            near = np.bincount(lab[reach], minlength=n) > 0
            near[0] = False
            far_areas = areas[~near[1:]]
            far_max = int(far_areas.max()) if len(far_areas) else 0
            signer = near[lab]
        rows, cols = signer.any(1), signer.any(0)
        touch = int(rows[0]) | int(rows[-1]) << 1 | int(cols[0]) << 2 | int(cols[-1]) << 3
        kept = far_max < area
        st[i] = (int(areas.sum()), int(signer.sum()), len(areas), far_max, touch, int(kept))
        union_all |= fg.astype(bool)
        if kept:
            union |= signer
            counts += signer.reshape(h // COUNT_DOWN, COUNT_DOWN, w // COUNT_DOWN, COUNT_DOWN).any((1, 3))
        if i == 0:
            f0 = signer

    def down(m: np.ndarray) -> np.ndarray:
        return np.packbits(m.reshape(h // DOWN, DOWN, w // DOWN, DOWN).any((1, 3)), axis=-1)

    face_idx = sorted({0, *np.linspace(0, t - 1, FACE_FRAMES).round().astype(int).tolist()})[:FACE_FRAMES]
    return {
        "union": down(union),
        "union_all": down(union_all),
        "f0": down(f0),
        "counts": counts,
        "frame_stats": st,
        "face_idx": face_idx,
        "face_rgb": frames[face_idx],
    }


def main() -> None:  # noqa: PLR0915
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-group-bobsl", type=int, default=4)
    p.add_argument("--per-group-youtube", type=int, default=3)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--diff", type=int, default=24)
    p.add_argument("--gap", type=int, default=16, help="px from the largest component that still counts as signer")
    p.add_argument("--area", type=int, default=2000, help="a farther blob this large rejects the frame")
    p.add_argument("--limit", type=int, default=0, help="per corpus, for a smoke run")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    recs = sample(args)
    if args.limit:
        by = defaultdict(list)
        for r in recs:
            by[r["corpus"]].append(r)
        recs = [r for rs in by.values() for r in rs[: args.limit]]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "windows.json").write_text(json.dumps(recs))
    print({c: sum(r["corpus"] == c for r in recs) for c in ("bobsl", "youtube_bsl", "bsldict", "signbank")}, flush=True)  # noqa: T201

    import onnxruntime as ort  # noqa: PLC0415
    from insightface.app import FaceAnalysis  # noqa: PLC0415

    ort.preload_dlls()
    app = FaceAnalysis(name="buffalo_l", root=str(Path("~/.insightface").expanduser()),
                       allowed_modules=["detection", "landmark_3d_68"],
                       providers=["CUDAExecutionProvider", "CPUExecutionProvider"])  # fmt: skip
    app.prepare(ctx_id=0, det_size=(args.det_size, args.det_size), det_thresh=0.3)

    n = len(recs)
    union = np.zeros((n, 256, 32), np.uint8)
    union_all = np.zeros((n, 256, 32), np.uint8)
    f0 = np.zeros((n, 256, 32), np.uint8)
    counts = np.zeros((n, 128, 128), np.uint16)
    n_frames = np.zeros(n, np.int32)
    face_idx = np.full((n, FACE_FRAMES), -1, np.int16)
    score = np.zeros((n, FACE_FRAMES), np.float32)
    bbox = np.zeros((n, FACE_FRAMES, 4), np.float32)
    kps = np.zeros((n, FACE_FRAMES, 5, 2), np.float32)
    lmk68 = np.zeros((n, FACE_FRAMES, 68, 2), np.float16)
    n_faces = np.zeros((n, FACE_FRAMES), np.int8)
    stats, offsets, failed = [], [0], {}
    t0 = time.time()

    def job(i: int) -> tuple[int, dict | None, str | None]:
        try:
            return i, silhouettes(recs[i], args.diff, args.gap, args.area), None
        except Exception as e:
            return i, None, repr(e)

    def bounded(pool: ThreadPoolExecutor):  # noqa: ANN202
        for c in range(0, n, 4 * args.workers):  # a few windows in flight, each holds ~6 MB of face frames
            yield from pool.map(job, range(c, min(n, c + 4 * args.workers)))

    with ThreadPoolExecutor(args.workers) as pool:
        for k, (i, r, err) in enumerate(bounded(pool)):
            if r is None:
                failed[recs[i]["stem"]] = err
                stats.append(np.zeros((0, 6), np.int32))
            else:
                union[i], union_all[i], f0[i], counts[i] = r["union"], r["union_all"], r["f0"], r["counts"]
                n_frames[i] = len(r["frame_stats"])
                stats.append(r["frame_stats"])
                for j, (fi, rgb) in enumerate(zip(r["face_idx"], r["face_rgb"], strict=True)):
                    face_idx[i, j] = fi
                    faces = app.get(np.ascontiguousarray(rgb[..., ::-1]))
                    n_faces[i, j] = len(faces)
                    if faces:
                        f = max(faces, key=lambda f: f.det_score * (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                        score[i, j], bbox[i, j], kps[i, j] = f.det_score, f.bbox, f.kps
                        lmk68[i, j] = f.landmark_3d_68[:, :2]
            offsets.append(offsets[-1] + len(stats[-1]))
            if (k + 1) % 250 == 0:
                print(f"{k + 1}/{n} {time.time() - t0:.0f}s", flush=True)  # noqa: T201
    np.savez_compressed(
        args.out / "silhouettes.npz", union=union, union_all=union_all, f0=f0, counts=counts, n_frames=n_frames,
        face_idx=face_idx, score=score,
        bbox=bbox, kps=kps, lmk68=lmk68, n_faces=n_faces, frame_stats=np.concatenate(stats),
        offsets=np.array(offsets),
    )  # fmt: skip
    (args.out / "failed.json").write_text(json.dumps(failed, indent=1))
    print(f"done {n} windows, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
