"""Pick a clip's cutout background from the palette by contrast with the signer's outline: a clip-seeded
weighted draw among the colours that wash out at most ``MAX_WASHED`` of it (the least washed-out if none).
"""

from __future__ import annotations

import random

import cv2
import numpy as np

from .colours import BG_COLOURS, BG_WEIGHTS

WASHED_DE = 25.0    # CIELAB ΔE76 under which an outline pixel merges into the background
MAX_WASHED = 0.05   # share of the outline a colour may wash out (white hair, a white shirt rule out gray)
SAMPLE = 8          # evenly spaced frames the outline is read from
SIDE = 256          # the band's width is defined at this size
_K = np.ones((3, 3), np.uint8)


def lab(rgb: np.ndarray) -> np.ndarray:
    """``(N, 3)`` CIELAB of uint8-scale RGB."""
    x = np.asarray(rgb, np.float32).reshape(-1, 1, 3) / 255
    return cv2.cvtColor(x, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def outline_lab(frames: list[np.ndarray], alpha: np.ndarray) -> np.ndarray:
    """CIELAB of the pixels 1-3 px inside the confident matte (alpha > 0.95), so the blended edge never counts."""
    px = []
    for t in np.linspace(0, len(frames) - 1, min(SAMPLE, len(frames))).round().astype(int):
        f = cv2.resize(frames[t], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        a = cv2.resize(alpha[t].astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        core = cv2.erode((a > 0.95).astype(np.uint8), _K)
        px.append(f[core.astype(bool) & ~cv2.erode(core, _K, iterations=2).astype(bool)])
    return lab(np.concatenate(px))


def washed_out(frames: list[np.ndarray], alpha: np.ndarray) -> dict[str, float]:
    """Per palette colour, the share of the signer's outline it would merge with."""
    L = outline_lab(frames, alpha)
    if not len(L):
        return {c: 0.0 for c in BG_COLOURS}
    return {c: float((np.linalg.norm(L - lab(rgb), axis=1) < WASHED_DE).mean()) for c, rgb in BG_COLOURS.items()}


def pick_background(clip_id: str, frames: list[np.ndarray], alpha: np.ndarray,
                    max_washed: float = MAX_WASHED) -> tuple[str, tuple[int, int, int], dict[str, float]]:
    """``(name, rgb, washed-out share per colour)``; the same clip and matte always give the same colour."""
    share = washed_out(frames, alpha)
    cap = max(max_washed, min(share.values()))
    ok = [c for c in BG_COLOURS if share[c] <= cap]
    name = random.Random(str(clip_id)).choices(ok, weights=[BG_WEIGHTS[c] for c in ok])[0]
    return name, BG_COLOURS[name], share
