"""Pick a clip's cutout background: its own studio colour when the source background is clean.

A clean background is smooth, not flat — these studios carry a lighting gradient, so uniformity in
RGB is rare (3.5% of bsldict) while low high-frequency detail is the norm (88%). The gate is
therefore edge energy over the pixels the matte calls background, and the fill is their median.
"""

from __future__ import annotations

import cv2
import numpy as np

from .colours import pick_colour

EDGE_THRESH = 24.0      # Sobel magnitude counted as an edge
MAX_CLUTTER = 0.02      # above this the background is a room, not a studio
MIN_BG_LEVEL = 40       # a median darker than this on every channel is letterbox bars, not a studio
BG_ALPHA = 0.02         # a pixel the matte leaves this transparent is background
RIM = 9                 # erode by this, so the matte's soft edge never enters the sample
MIN_BG_PIXELS = 2000    # too little background left to judge


def background_mask(alpha: np.ndarray,
                    content: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Pixels the matte is confident hold no signer, pulled back off its soft rim.

    ``content`` is the squaring band's inner box; the band is flat and would otherwise be read as
    the cleanest background in the frame.
    """
    m = (alpha < BG_ALPHA).astype(np.uint8)
    m = cv2.erode(m, np.ones((RIM, RIM), np.uint8)) > 0
    if content is not None:
        top, left, h, w = content
        keep = np.zeros_like(m)
        keep[top:top + h, left:left + w] = True
        m &= keep
    return m


def clutter_score(frame: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of background pixels carrying an edge: flat studio ~0.006, a real room >0.02."""
    if mask.sum() < MIN_BG_PIXELS:
        return 1.0
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    mag = np.hypot(cv2.Sobel(blur, cv2.CV_32F, 1, 0, 3), cv2.Sobel(blur, cv2.CV_32F, 0, 1, 3)) / 4.0
    return float((mag[mask] > EDGE_THRESH).mean())


def choose_background(clip_id: str, frame: np.ndarray, alpha: np.ndarray,
                      content: tuple[int, int, int, int] | None = None,
                      max_clutter: float = MAX_CLUTTER) -> tuple[str, tuple[int, int, int], float]:
    """``(name, rgb, clutter)`` — the source's own colour when clean, else this clip's palette pick."""
    mask = background_mask(alpha, content)
    clutter = clutter_score(frame, mask)
    if clutter > max_clutter:
        name, rgb = pick_colour(clip_id)
        return name, rgb, clutter
    med = np.median(frame[mask].astype(np.int16), axis=0).astype(int)
    if med.max() < MIN_BG_LEVEL:
        name, rgb = pick_colour(clip_id)
        return name, rgb, clutter
    rgb = tuple(int(v) for v in med)
    return "src-%02x%02x%02x" % rgb, rgb, clutter
