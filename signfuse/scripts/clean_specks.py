"""Paint off-signer specks of finished cut-outs back to the background: pieces not joined to the signer, not inside
its convex hull and not on it a frame or two away. Dry run (JSONL per window); ``--write-root`` saves changed cut-outs
and mattes under a new root (the originals are never written)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signfuse.preprocessing.arrays import load_alpha, load_video, save_alpha, save_video  # noqa: E402
from signfuse.preprocessing.cache import alpha_path, cutout_colour, is_cutout  # noqa: E402
from signfuse.preprocessing.colours import colour_rgb  # noqa: E402

TOL = 24        # max-channel distance from the cut-out colour that counts as visible (as the speck survey and backfill)
MIN_PX = 8      # smaller pieces are x264 noise
NEAR = 2        # frames either side a split-off part may be on the signer
BIG = 2500      # without a matte, a piece this large is kept (reported) rather than painted
NEAR_PX = 55    # a solid piece this close to the signer is a split-off body part (fingers): alpha >= SOLID_A, else colour >= SOLID_D
SOLID_A, SOLID_D = 0.7, 90
FAINT = 6       # a removed piece grows into neighbours this far off the colour (its faint halo), up to GROW px
GROW = 20
GUARD = 4       # px around the signer's convex hull that are never painted

_K_GUARD = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GUARD + 1, 2 * GUARD + 1))
_K3 = np.ones((3, 3), np.uint8)


def _convex(mask: np.ndarray) -> np.ndarray:
    hull = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(cv2.findNonZero(mask.astype(np.uint8)))], 1)
    return hull.astype(bool)


def _solid_near(m: np.ndarray, core: np.ndarray, diff: np.ndarray, alpha: np.ndarray | None) -> bool:
    ring = cv2.dilate(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NEAR_PX + 1,) * 2))
    if not ring.astype(bool)[m].any():
        return False
    return alpha[m].mean() >= SOLID_A if alpha is not None else diff[m].mean() >= SOLID_D


def clean(frames: np.ndarray, bg: np.ndarray, alpha: np.ndarray | None, probe: bool = False):
    """``(frames, alpha, report)``: copies with the specks painted, or the inputs untouched when nothing goes;
    ``probe`` judges without the matte, keeping pieces of any size (only whether anything would go is trusted)."""
    plate = np.empty_like(frames[0]); plate[:] = bg.astype(np.uint8)
    labs, cores, cand, diffs = [], [], [], []
    for t in range(len(frames)):
        r, g, b = cv2.split(cv2.absdiff(frames[t], plate))
        diffs.append(cv2.max(cv2.max(r, g), b))
        vis = diffs[t] > TOL
        if alpha is not None:
            vis |= alpha[t] > 0.5
        n, lab, st, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
        if n <= 1:
            labs.append(None); cores.append(np.zeros(vis.shape, bool)); cand.append([]); continue
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        labs.append(lab); cores.append(lab == big)
        cand.append([(i, int(st[i, cv2.CC_STAT_AREA])) for i in range(1, n) if i != big and st[i, cv2.CC_STAT_AREA] >= MIN_PX])
    out_f, out_a = frames, alpha
    rep = {"frames": len(frames), "frames_changed": 0, "px_removed": 0, "largest_removed": 0,
           "kept_inside": 0, "kept_neighbour": 0, "kept_big": 0, "kept_solid": 0, "worst_frame": -1}
    worst = 0
    for t, pieces in enumerate(cand):
        if not pieces:
            continue
        hull = _convex(cores[t])
        near = np.zeros_like(hull)
        for s in range(max(0, t - NEAR), min(len(frames), t + NEAR + 1)):
            if s != t:
                near |= cores[s]
        gone = np.zeros_like(hull)
        for i, area in pieces:
            m = labs[t] == i
            if hull[m].mean() >= 0.5:
                rep["kept_inside"] += 1
            elif near[m].mean() >= 0.5:
                rep["kept_neighbour"] += 1
            elif alpha is None and area >= BIG and not probe:
                rep["kept_big"] += 1
            elif not probe and _solid_near(m, cores[t], diffs[t], None if alpha is None else alpha[t]):
                rep["kept_solid"] += 1
            else:
                gone |= m
                rep["largest_removed"] = max(rep["largest_removed"], area)
        if not gone.any():
            continue
        room = ((diffs[t] > FAINT) & ~cv2.dilate(hull.astype(np.uint8), _K_GUARD).astype(bool)).astype(np.uint8)
        grown = gone.astype(np.uint8) & room
        for _ in range(GROW):
            grown = cv2.dilate(grown, _K3) & room
        paint = grown.astype(bool)
        if not paint.any():
            continue
        if out_f is frames:
            out_f = frames.copy()
            out_a = None if alpha is None else alpha.copy()
        out_f[t][paint] = bg.astype(np.uint8)
        if out_a is not None:
            out_a[t][paint] = 0.0
        px = int(paint.sum())
        rep["frames_changed"] += 1
        rep["px_removed"] += px
        if px > worst:
            worst, rep["worst_frame"] = px, t
    return out_f, out_a, rep


def review(frames: np.ndarray, new: np.ndarray, k: int = 3, side: int = 256) -> np.ndarray:
    """Per changed frame (the ``k`` most changed, 6+ apart): thumbnail with the box | before | after | painted in red."""
    changed = np.any(new != frames, -1)
    px = changed.reshape(len(frames), -1).sum(1)
    picks = []
    for t in np.argsort(-px):
        if px[t] == 0 or len(picks) == k:
            break
        if all(abs(int(t) - q) >= 6 for q in picks):
            picks.append(int(t))
    rows = []
    for t in sorted(picks):
        ys, xs = np.nonzero(changed[t])
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        half = max(64, (max(ys.max() - ys.min(), xs.max() - xs.min()) + 80) // 2)
        y0, x0 = int(np.clip(cy - half, 0, max(0, 512 - 2 * half))), int(np.clip(cx - half, 0, max(0, 512 - 2 * half)))
        y1, x1 = min(512, y0 + 2 * half), min(512, x0 + 2 * half)
        thumb = frames[t].copy()
        cv2.rectangle(thumb, (x0, y0), (x1 - 1, y1 - 1), (255, 0, 0), 3)
        mark = frames[t].copy()
        mark[changed[t]] = (0.4 * mark[changed[t]] + 0.6 * np.array([255, 0, 0])).astype(np.uint8)
        zoom = [cv2.resize(im[y0:y1, x0:x1], (side, side), interpolation=cv2.INTER_NEAREST) for im in (frames[t], new[t], mark)]
        row = np.concatenate([cv2.resize(thumb, (side, side), interpolation=cv2.INTER_AREA)] + zoom, 1)
        cv2.putText(row, f"t={t}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        rows.append(row)
    return np.concatenate(rows, 0)


def cutouts(root: Path, dataset: str) -> list[Path]:
    base = root / dataset
    out = []
    for video in sorted(os.scandir(base), key=lambda e: e.name):
        if video.is_dir():
            out += [Path(f.path) for f in sorted(os.scandir(video.path), key=lambda e: e.name)
                    if f.name.endswith(".mkv") and is_cutout(f.name) and not f.name.endswith("__alpha.mkv")]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--keys", type=Path, help="only cut-outs whose file stem (before __colour) is listed")
    p.add_argument("--out", type=Path, required=True, help="JSONL reports and renders go here")
    p.add_argument("--write-root", type=Path, help="changed cut-out + alpha go to <this>/<dataset>/<video>/, same names")
    p.add_argument("--render", type=int, default=0, help="review JPEG (zoomed crops of the most-changed frames) for this many changed windows")
    a = p.parse_args()
    if a.write_root and a.write_root.resolve() == a.root.resolve():
        p.error("--write-root must differ from --root")
    files = cutouts(a.root, a.dataset)
    if a.keys:
        want = set(a.keys.read_text().split())
        files = [f for f in files if f.name.rsplit("__", 1)[0] in want]
    files = files[a.shard::a.shards]
    a.out.mkdir(parents=True, exist_ok=True)
    rows = a.out / f"{a.dataset}_{a.shard:04d}-{a.shards}.jsonl"
    done = set()
    if rows.exists():
        done = {json.loads(l)["path"] for l in rows.read_text().splitlines() if l.strip()}
    rendered, t0 = 0, time.time()
    with rows.open("a") as fh:
        for k, path in enumerate(files):
            if str(path) in done:
                continue
            try:
                frames, real = load_video(path)
                ap = alpha_path(path)
                bg = np.array(colour_rgb(cutout_colour(path)), np.int16)
                new_f, new_a, rep = clean(frames, bg, None, probe=True)
                alpha = None
                if rep["frames_changed"]:
                    alpha = load_alpha(ap)[0] if ap.exists() else None
                    new_f, new_a, rep = clean(frames, bg, alpha)
            except Exception as e:  # noqa: BLE001 - a bad file is reported, the shard goes on
                fh.write(json.dumps({"path": str(path), "error": repr(e)}) + "\n"); fh.flush()
                continue
            rep.update(path=str(path), has_alpha=alpha is not None, written=False)
            if rep["frames_changed"] and a.render > rendered:
                (a.out / "img").mkdir(exist_ok=True)
                cv2.imwrite(str(a.out / "img" / f"{a.dataset}__{path.name.rsplit('__', 1)[0]}.jpg"),
                            cv2.cvtColor(review(frames, new_f), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
                rendered += 1
            if rep["frames_changed"] and a.write_root:
                dst = a.write_root / a.dataset / path.parent.name
                if new_a is not None:
                    save_alpha(new_a, dst / ap.name, real_frames=real)
                save_video(new_f, dst / path.name, real_frames=real)
                rep["written"] = True
            fh.write(json.dumps(rep) + "\n"); fh.flush()
            if k % 200 == 0:
                print(f"{k}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(files)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
