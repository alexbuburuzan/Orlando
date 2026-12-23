"""Per spot of the f161 windows: SignMatch + face from the cut-out sidecars, three matted crops for DINOv3, bg colour.

A spot with no sidecar vector (span moved by ``remap_skip_repeats.py``, or a spotting added after the cut) keeps its
32 edge-fit and 32 ctx25 frames of the cut-out instead, embedded by ``embed_f161.py``. CPU only.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path("signfuse/src").expanduser()))
from signfuse.preprocessing.arrays import load_video
from signfuse.preprocessing.signmatch import ctx_indices, edge_indices, square224

APP_SIZE, GREY, MATTE_TOL, JPEG_Q = 224, 128, 24, 90


def background_rgb(frame: np.ndarray) -> np.ndarray:
    """The flat cut-out background: the most common colour on the frame border."""
    border = np.concatenate([frame[0], frame[-1], frame[:, 0], frame[:, -1]])
    colours, counts = np.unique(border, axis=0, return_counts=True)
    return colours[counts.argmax()]


def matted_crop(frame: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Signer on grey, square-cropped to the pixels that differ from the background colour (``embed_candidates``)."""
    mask = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).max(-1) > MATTE_TOL
    out = np.where(mask[..., None], frame, np.uint8(GREY))
    rows, cols = np.flatnonzero(mask.sum(1) > 2), np.flatnonzero(mask.sum(0) > 2)
    if len(rows) and len(cols):
        cy, cx = (rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2
        half = max(rows[-1] - rows[0], cols[-1] - cols[0]) * 0.55 + 4
        pad = int(np.ceil(half)) + 1
        out = cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(GREY, GREY, GREY))
        y0, x0 = round(cy - half) + pad, round(cx - half) + pad
        side = round(2 * half)
        out = out[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(out, (APP_SIZE, APP_SIZE), interpolation=cv2.INTER_AREA)


def jpeg(img: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])[1].tobytes()


def window_files(root: Path, dataset: str, unit: str, stem: str) -> dict[str, Path]:
    """``mkv`` (the cut-out, named by its background colour), ``sm`` and ``face`` sidecars of one window."""
    video = unit.split("_seg", maxsplit=1)[0] if dataset != "bobsl" else unit
    out = {}
    for f in (root / dataset / video).glob(f"{stem}__*"):
        tag = f.name[len(stem) + 2 :]
        if tag == "signmatch.npz":
            out["sm"] = f
        elif tag == "face.npz":
            out["face"] = f
        elif tag.endswith(".mkv") and tag != "alpha.mkv":
            out["mkv"], out["colour"] = f, tag[:-4]
    return out


def fetch(rows: list[dict], dataset: str, remote: str, stage: Path) -> None:
    """Copy one part's cut-outs and sidecars (no alpha) from ``host:root`` into ``stage`` with the same layout."""
    host, root = remote.split(":", 1)
    globs = " ".join(
        f"{dataset}/{r['unit'].split('_seg')[0] if dataset != 'bobsl' else r['unit']}/"
        f"{r['unit']}_{int(r['win_start']):08d}_{int(r['win_end']):08d}__*"
        for r in rows
    )
    for attempt in range(8):  # parallel shards hit sshd's MaxStartups; an unmarked reply is a failed connection
        res = subprocess.run(
            ["ssh", host, f"cd {root} && ls -1 {globs} 2>/dev/null; echo __OK__"],
            capture_output=True,
            text=True,
            check=False,
        )
        names = res.stdout
        if "__OK__" in names:
            break
        time.sleep(5 + 10 * random.random() * (attempt + 1))
    else:
        raise RuntimeError(f"ssh {host} failed: {res.stderr[-300:]}")
    keep = "\n".join(n for n in names.splitlines() if n != "__OK__" and not n.endswith("__alpha.mkv"))
    for attempt in range(8):
        r = subprocess.run(
            ["rsync", "-aL", "--trust-sender", "--files-from=-", f"{host}:{root}/", str(stage)],
            input=keep,
            text=True,
            check=False,
        )
        if r.returncode in (0, 23):
            return
        time.sleep(5 + 10 * random.random() * (attempt + 1))
    raise RuntimeError(f"rsync from {host} failed ({r.returncode})")


def gather_window(row: dict, dataset: str, root: Path, ignore_sidecar: bool = False) -> dict:
    ws, we = int(row["win_start"]), int(row["win_end"])
    unit = row["unit"]
    stem = f"{unit}_{ws:08d}_{we:08d}"
    files = window_files(root, dataset, unit, stem)
    if "mkv" not in files or "sm" not in files:
        return {"stem": stem, "error": f"missing {sorted({'mkv', 'sm'} - set(files))}"}
    side = dict(np.load(files["sm"]))
    step, speed = float(side["step"]), int(side["speed"])
    lead, real = int(side["lead_trim"]), int(side["real_frames"])
    stored = {
        (str(lab), int(a), int(b)): k
        for k, (lab, a, b) in enumerate(zip(side["label"], side["start"], side["end"], strict=True))
    } if not ignore_sidecar else {}
    face = None
    if "face" in files:
        f = np.load(files["face"])
        face = f["mean"].astype(np.float32) if (f["score"] > 0).any() else None
    frames, _ = load_video(files["mkv"])
    n_src = we - ws + 1

    def cut(j: int) -> np.ndarray:
        return frames[int(np.clip(j * speed - lead, 0, min(real, len(frames)) - 1))]

    bg = background_rgb(frames[0])
    src224 = None
    spots = []
    for s in json.loads(row["spots"]):
        a_full, b_full = int(s["start"]) - ws, int(s["end"]) - ws
        a, b = max(0, a_full), min(n_src - 1, b_full)
        if b < a:
            continue
        k = stored.get((s["label"], a, b))
        spot = {
            "key": f"{dataset}__{unit}__{int(s['start']):08d}",
            "label": s["label"],
            "group": None if s.get("group") is None else int(s["group"]),
            "target": bool(s["target"]),
            "csv_score": float(s.get("score") or 0.0),
            "start": a_full,
            "end": b_full,
            "partial": a_full < 0 or b_full > n_src - 1,
            "crops": [jpeg(matted_crop(cut(t), bg)) for t in (a, (a + b) // 2, b)],
        }
        if k is not None:
            spot["sm_edge"] = side["edge_cut"][k].astype(np.float16)
            spot["sm_ctx"] = side["ctx_cut"][k].astype(np.float16)
        else:  # no sidecar vector (moved or added span): embed_f161.py embeds both fits on the cut-out
            if src224 is None:
                src224 = square224([cut(j) for j in range(n_src)])
            spot["edge_frames"] = [jpeg(src224[j]) for j in edge_indices(a, b, step)]
            spot["ctx_frames"] = [jpeg(src224[j]) for j in ctx_indices(a, b, step, n_src)]
        spots.append(spot)
    return {
        "dataset": dataset,
        "unit": unit,
        "video_id": unit.split("_seg")[0] if dataset != "bobsl" else unit,
        "stem": stem,
        "colour": files["colour"],
        "bg_rgb": bg.tolist(),
        "face": face,
        "spots": spots,
    }


def pack(windows: list[dict]) -> dict:
    """One npz per shard: spot table + vectors + JPEG bytes in one buffer with offsets."""
    meta, sm_edge, sm_ctx, has_sm, faces, has_face, blobs, offsets, edge_off, ctx_off = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [0],
        [],
        [],
    )
    pos = 0
    for w in windows:
        for s in w["spots"]:
            crops = s.pop("crops")
            edge = s.pop("edge_frames", None)
            ctx = s.pop("ctx_frames", None)
            e, c = s.pop("sm_edge", None), s.pop("sm_ctx", None)
            meta.append({**s, **{k: w[k] for k in ("dataset", "unit", "video_id", "stem", "colour", "bg_rgb")}})
            has_sm.append(e is not None)
            sm_edge.append(e if e is not None else np.zeros(512, np.float16))
            sm_ctx.append(c if c is not None else np.zeros(512, np.float16))
            has_face.append(w["face"] is not None)
            faces.append(w["face"] if w["face"] is not None else np.zeros(512, np.float32))
            first = len(offsets) - 1
            for b in crops + (edge or []) + (ctx or []):
                blobs.append(b)
                pos += len(b)
                offsets.append(pos)
            edge_off.append((first + 3, len(edge)) if edge else (first + 3, 0))
            ctx_off.append((first + 3 + len(edge or []), len(ctx)) if ctx else (first + 3, 0))
    return {
        "meta": np.array(json.dumps(meta)),
        "sm_edge": np.stack(sm_edge) if meta else np.zeros((0, 512), np.float16),
        "sm_ctx": np.stack(sm_ctx) if meta else np.zeros((0, 512), np.float16),
        "has_sm": np.array(has_sm, bool),
        "face": np.stack(faces).astype(np.float16) if meta else np.zeros((0, 512), np.float16),
        "has_face": np.array(has_face, bool),
        "blob": np.frombuffer(b"".join(blobs), np.uint8),
        "offsets": np.array(offsets, np.int64),
        "edge": np.array(edge_off, np.int64).reshape(-1, 2),  # per spot: first blob index of its edge frames, count
        "ctx": np.array(ctx_off, np.int64).reshape(-1, 2),  # the same for its ctx25 frames
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--part-size", type=int, default=500, help="windows per saved part (resume granularity)")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--fetch", default=None, help="host:root to copy each part's cut-outs from (``--root`` = local stage)"
    )
    p.add_argument(
        "--ignore-sidecar", action="store_true",
        help="embed every spot from the cut-out as an added one would be (calibrates the new-spot scores)",
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    csv.field_size_limit(1 << 30)
    with open(args.csv) as f:
        rows = [r for i, r in enumerate(csv.DictReader(f)) if i % args.shards == args.shard][: args.limit]
    out = args.out / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    for part, lo in enumerate(range(0, len(rows), args.part_size)):
        path = out / f"s{args.shard:03d}of{args.shards:03d}_p{part:03d}.npz"
        if path.exists():
            continue
        windows, errors = [], []
        if args.fetch:
            shutil.rmtree(args.root, ignore_errors=True)
            args.root.mkdir(parents=True)
            fetch(rows[lo : lo + args.part_size], args.dataset, args.fetch, args.root)
        for r in rows[lo : lo + args.part_size]:
            try:
                w = gather_window(r, args.dataset, args.root, args.ignore_sidecar)
            except Exception as e:
                w = {"stem": r["unit"], "error": repr(e)}
            (errors if "error" in w else windows).append(w)
        if args.fetch and len(errors) > max(20, len(windows)):
            raise RuntimeError(f"part {part}: {len(errors)} windows failed, e.g. {errors[0]}")
        data = pack(windows)
        data["errors"] = np.array(json.dumps(errors))
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **data)
        tmp.replace(path)
        if args.fetch:
            shutil.rmtree(args.root, ignore_errors=True)
        print(f"{path.name}: {len(windows)} windows, {len(data['has_sm'])} spots, {len(errors)} errors", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
