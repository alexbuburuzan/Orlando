"""ASL-Citizen split reading and video decoding shared by the embedders."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np


def read_splits(root: Path, splits: list[str], glosses: Path | None = None) -> list[dict]:
    keep = set(glosses.read_text().split()) if glosses else None
    rows = []
    for split in splits:
        with open(root / "splits" / f"{split}.csv") as fh:
            for r in csv.DictReader(fh):
                if keep is None or r["Gloss"] in keep:
                    rows.append(
                        {
                            "video": r["Video file"],
                            "gloss": r["Gloss"],
                            "participant": r["Participant ID"],
                            "split": split,
                        }
                    )
    return rows


def clip_rel(row: dict) -> str:
    """Latent-leaf path of a video: <participant>/<file stem>.pt (spaces in stems become underscores)."""
    return f"{row['participant']}/{Path(row['video']).stem.replace(' ', '_')}.pt"


def _decode(path: Path, size: int) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
        frames.append(cv2.resize(cv2.cvtColor(f[y : y + s, x : x + s], cv2.COLOR_BGR2RGB), (size, size)))
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded: {path}")
    return frames, src_fps


def read_video(path: Path, fps: float, size: int) -> np.ndarray:
    """RGB frames [T, size, size, 3]: centre-square crop, resampled by time to `fps` (nearest frame)."""
    frames, src_fps = _decode(path, size)
    n_out = max(1, round(len(frames) / src_fps * fps))
    idx = np.minimum(np.round(np.arange(n_out) * src_fps / fps).astype(int), len(frames) - 1)
    return np.stack(frames)[idx]


def _decode_full(path: Path) -> tuple[np.ndarray, float]:
    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded: {path}")
    return np.stack(frames), src_fps


def motion_profile(frames: np.ndarray, side: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame motion energy [T] and per-pixel temporal activity [side, side] from greyscale frame differences."""
    g = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (side, side)) for f in frames]).astype(np.float32)
    d = np.abs(np.diff(g, axis=0))
    d = np.concatenate([d[:1], d])
    return d.mean((1, 2)), d.mean(0)


def active_span(energy: np.ndarray, rel: float = 0.2, margin: int = 2, min_len: int = 8) -> tuple[int, int]:
    """First and last frame (inclusive) whose smoothed motion exceeds `rel` of the peak, widened by `margin`."""
    k = np.ones(5) / 5
    e = np.convolve(energy, k, mode="same")
    above = np.nonzero(e > rel * e.max())[0]
    lo, hi = (int(above[0]), int(above[-1])) if len(above) else (0, len(e) - 1)
    lo, hi = max(0, lo - margin), min(len(e) - 1, hi + margin)
    if hi - lo + 1 < min_len:
        c = (lo + hi) // 2
        lo, hi = max(0, c - min_len // 2), min(len(e) - 1, c + min_len // 2)
    return lo, hi


def motion_box(activity: np.ndarray, h: int, w: int, rel: float = 0.2, pad: float = 0.15) -> tuple[int, int, int]:
    """Square crop (y, x, side) around the pixels whose temporal activity exceeds `rel` of its peak, padded by `pad`."""
    ys, xs = np.nonzero(activity > rel * activity.max())
    side = activity.shape[0]
    y0, y1 = ys.min() * h / side, (ys.max() + 1) * h / side
    x0, x1 = xs.min() * w / side, (xs.max() + 1) * w / side
    s = max(y1 - y0, x1 - x0) * (1 + 2 * pad)
    s = int(min(s, h, w))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    y = int(min(max(0, cy - s / 2), h - s))
    x = int(min(max(0, cx - s / 2), w - s))
    return y, x, s


def read_video_variant(
    path: Path,
    fps: float,
    size: int,
    crop: str = "centre",
    trim: bool = False,
    sampling: str = "time",
    trim_rel: float = 0.2,
    trim_margin: int = 2,
) -> np.ndarray:
    """Like read_video with the preprocessing choices exposed: crop centre | squash | motion, motion trimming,
    sampling time (resample to `fps`) | stride2 (every second native frame, SignMatch's default)."""
    frames, src_fps = _decode_full(path)
    energy, activity = motion_profile(frames)
    if trim:
        lo, hi = active_span(energy, rel=trim_rel, margin=trim_margin)
        frames = frames[lo : hi + 1]
    h, w = frames.shape[1:3]
    if crop == "centre":
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
    elif crop == "motion":
        y, x, s = motion_box(activity, h, w)
    elif crop == "squash":
        y, x, s = 0, 0, None
    else:
        raise ValueError(crop)
    if s is not None:
        frames = frames[:, y : y + s, x : x + s]
    frames = np.stack([cv2.resize(f, (size, size)) for f in frames])
    if sampling == "stride2":
        return frames[::2]
    n_out = max(1, round(len(frames) / src_fps * fps))
    idx = np.minimum(np.round(np.arange(n_out) * src_fps / fps).astype(int), len(frames) - 1)
    return frames[idx]


def read_video_n(path: Path, n: int, size: int, crop: str = "centre", trim: bool = False) -> tuple[np.ndarray, float]:
    """`n` RGB frames spread evenly over the whole video (or its motion span with `trim`), and the fps that implies.

    `crop` centre (square centre crop) or motion (square box around the moving pixels, the signer)."""
    if crop == "centre" and not trim:
        frames, src_fps = _decode(path, size)
        idx = np.round(np.linspace(0, len(frames) - 1, n)).astype(int)
        return np.stack(frames)[idx], n / (len(frames) / src_fps)
    full, src_fps = _decode_full(path)
    energy, activity = motion_profile(full)
    h, w = full.shape[1:3]
    if crop == "motion":
        y, x, s = motion_box(activity, h, w)
    else:
        s = min(h, w)
        y, x = (h - s) // 2, (w - s) // 2
    if trim:
        lo, hi = active_span(energy)
        full = full[lo : hi + 1]
    idx = np.round(np.linspace(0, len(full) - 1, n)).astype(int)
    out = np.stack([cv2.resize(f[y : y + s, x : x + s], (size, size)) for f in full[idx]])
    return out, n / (len(full) / src_fps)


def source_frames(
    path: Path, max_n: int, fps: float = 25.0, trim_rel: float = 0.2, trim_margin: int = 2
) -> tuple[list[np.ndarray], dict]:
    """Centre-square frames of the motion span at `fps`, at most `max_n` spread evenly: the cutout pipeline's input."""
    full, src_fps = _decode_full(path)
    energy, _ = motion_profile(full)
    lo, hi = active_span(energy, rel=trim_rel, margin=trim_margin)
    h, w = full.shape[1:3]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    n = max(2, round((hi - lo + 1) / src_fps * fps))
    idx = lo + np.round(np.linspace(0, hi - lo, min(n, max_n))).astype(int)
    rec = {"src_fps": round(src_fps, 3), "src_frames": len(full), "span": [lo, hi], "span_frames_25": n}
    return [np.ascontiguousarray(f[y : y + s, x : x + s]) for f in full[idx]], rec
