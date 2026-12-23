"""InsightFace on every window's full frames before the cut-out: one ``faces.faces_path`` file per window, resumable.

    PYTHONPATH=src python scripts/face_prepass.py --config configs/data/asl1000_f161.yaml

``--from-cutout DIR`` is for cutouts cut before the face pass existed: it finds faces on the cached cutout instead (on the
source timeline, every ``step``-th source frame), where only the signer is left, keeps the largest face per frame and
writes the signer sidecar ``cache.face_path`` beside the cutout (boxes in cutout pixels, ``on_cutout`` set).
"""

from __future__ import annotations

import argparse
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import signfuse.data.datasets  # noqa: F401
from signfuse.data.registry import build_dataset
from signfuse.preprocessing.arrays import load_video
from signfuse.preprocessing.cache import cutout_key, face_path, find_cutout
from signfuse.preprocessing.faces import FaceConfig, FaceDetector, faces_path, save_faces
from signfuse.utils.config import load_config


def signer_face_sidecar(faces: dict) -> dict:
    """``faces.signer_faces``'s sidecar from faces found on a cutout: the largest face of each sampled frame."""
    keep = []
    for t in np.unique(faces["t"]):
        rows = np.flatnonzero(faces["t"] == t)
        h = faces["box"][rows, 3] - faces["box"][rows, 1]
        keep.append(rows[np.argmax(h)])
    keep = np.array(keep, np.int64)
    emb = faces["emb"][keep].astype(np.float32)
    mean = emb.mean(0) if len(emb) else np.zeros(512, np.float32)
    mean /= max(float(np.linalg.norm(mean)), 1e-8)
    out = {k: faces[k][keep] for k in ("t", "box", "score", "kps", "emb")}
    out.update(mean=mean.astype(np.float16), sampled=faces["sampled"], frame_hw=faces["frame_hw"], on_cutout=np.array(True))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--faces-dir", default="data/faces")
    p.add_argument("--shard", type=int, nargs=2, metavar=("I", "N"), default=(0, 1))
    p.add_argument("--clip-ids", type=Path, default=None, help="only these cutout keys, one per line")
    p.add_argument("--limit", type=int, default=None, help="a seeded random draw of this many windows")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--step", type=int, default=FaceConfig.step)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--from-cutout", metavar="DIR", help="faces on the cutouts cached here, written as their signer sidecar")
    args = p.parse_args()

    ds = build_dataset(load_config(args.config), split="train")
    clips = {cutout_key(c): c for c in ds.clips}
    keys = sorted(clips)
    if args.clip_ids:
        want = set(args.clip_ids.read_text().split())
        keys = [k for k in keys if k in want]
    if args.limit:
        keys = sorted(random.Random(args.seed).sample(keys, min(args.limit, len(keys))))
    keys = keys[args.shard[0]::args.shard[1]]
    if args.from_cutout:
        cached = {k: find_cutout(args.from_cutout, clips[k].dataset, clips[k].video_id, k, covering=False) for k in keys}
        keys = [k for k in keys if cached[k] is not None]
        out = {k: face_path(cached[k]) for k in keys}
    else:
        out = {k: faces_path(args.faces_dir, clips[k].dataset, clips[k].video_id, k) for k in keys}
    todo = [k for k in keys if not out[k].exists()]
    print(f"{len(keys)} windows, {len(keys) - len(todo)} done", flush=True)

    def from_cutout(k):
        """Every ``step``-th source frame of the window, as the cutout shows it (``speed`` cutout frames per source frame)."""
        arr, real = load_video(cached[k])
        n_src, speed = ds._source_len(clips[k]), max(int(clips[k].extra.get("slowmo_speed", ds.slowmo_speed)), 1)
        last = int(real or len(arr)) - 1
        return [arr[min(t * speed, last)] for t in range(0, n_src, args.step)], n_src

    def decode(k):
        try:
            return k, from_cutout(k) if args.from_cutout else ds.sampled_whole_frames(clips[k], args.step), None
        except Exception as e:  # noqa: BLE001
            return k, None, e

    def decoded(pool):
        """``decode`` over ``todo`` in order, at most 2 x workers windows ahead (``pool.map`` queues every window's frames)."""
        ahead = deque()
        for k in todo:
            ahead.append(pool.submit(decode, k))
            if len(ahead) > 2 * args.workers:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()

    det = FaceDetector(FaceConfig(step=args.step))
    t0, failed = time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (k, got, err) in enumerate(decoded(pool), 1):
            if err is not None:
                failed += 1
                print(f"{k}: decode failed: {err}", flush=True)
                continue
            faces = det.detect_sampled(*got)
            save_faces(signer_face_sidecar(faces) if args.from_cutout else faces, out[k])
            if n % 100 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {(time.time() - t0) / n:.2f} s/window, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
