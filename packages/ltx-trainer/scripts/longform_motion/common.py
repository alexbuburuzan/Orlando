"""Shared helpers for the long-form smoothness study: spec loading, join frames, mp4 read."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_spec(path: Path) -> list[dict]:
    s = json.loads(path.read_text())
    return s if isinstance(s, list) else [s]


def switch_frames(spans: list[list[int]]) -> list[int]:
    """First frame owned by sign i+1: the midpoint between span i's last frame and span i+1's first (inclusive spans)."""
    return [int(np.ceil((b + a1 + 1) / 2)) for (_, b), (a1, _) in zip(spans[:-1], spans[1:], strict=True)]


def find_mp4(root: Path, name: str) -> Path:
    hits = [p for p in root.glob(f"*/{name}.mp4")] + [p for p in root.glob(f"{name}.mp4")]
    if len(hits) != 1:
        raise FileNotFoundError(f"{name}: {len(hits)} mp4s under {root}")
    return hits[0]


def read_mp4(path: Path) -> np.ndarray:
    import cv2  # noqa: PLC0415

    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f[..., ::-1])
    if not out:
        raise OSError(f"no frames in {path}")
    return np.ascontiguousarray(np.stack(out))
