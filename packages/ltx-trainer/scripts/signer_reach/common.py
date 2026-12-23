"""Face registration and the normalised canvas shared by the silhouette and mesh routes (numpy only)."""

from __future__ import annotations

import zlib

import numpy as np

U0, U1, V0, V1 = -10.0, 10.0, -8.0, 14.0  # canvas extent in face units (x right, y down, face box centre at 0)
DELTA = 0.05  # canvas cell, face units
W = round((U1 - U0) / DELTA)
H = round((V1 - V0) / DELTA)


def face_frame(bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SCRFD box ``[..., 4]`` (x0, y0, x1, y1) -> centre ``[..., 2]`` and scale ``[...]`` = sqrt(w * h)."""
    c = np.stack([(bbox[..., 0] + bbox[..., 2]) / 2, (bbox[..., 1] + bbox[..., 3]) / 2], -1)
    s = np.sqrt(np.clip(bbox[..., 2] - bbox[..., 0], 0, None) * np.clip(bbox[..., 3] - bbox[..., 1], 0, None))
    return c, s


def image_to_canvas(c: np.ndarray, s: float, px: float = 1.0) -> np.ndarray:
    """2x3 affine taking image cells of ``px`` source pixels to canvas cells, for cv2.warpAffine (cell centres at
    integer indices: image cell j spans pixels [j px, (j + 1) px), canvas cell i spans U0 + [i, i + 1) DELTA)."""
    k = px / (s * DELTA)
    return np.array([[k, 0, (0.5 * px - c[0]) / (s * DELTA) - U0 / DELTA - 0.5],
                     [0, k, (0.5 * px - c[1]) / (s * DELTA) - V0 / DELTA - 0.5]], np.float64)  # fmt: skip


def canvas_to_image(c: np.ndarray, s: float, px: float = 1.0) -> np.ndarray:
    """Inverse of :func:`image_to_canvas`."""
    m = np.vstack([image_to_canvas(c, s, px), [0, 0, 1]])
    return np.linalg.inv(m)[:2]


def split_of(key: str, test_frac: float = 0.2) -> str:
    return "test" if zlib.crc32(key.encode()) % 1000 < test_frac * 1000 else "train"


def reach_tokens(mask: np.ndarray, bbox: np.ndarray, size: int = 512, token: int = 32) -> np.ndarray:
    """Canvas reach mask + the conditioning frame's SCRFD box -> ``[size/token, size/token]`` tokens the signer can
    reach (a token is kept when any of its pixels is in the mask)."""
    import cv2  # noqa: PLC0415

    c, s = face_frame(np.asarray(bbox, np.float64))
    img = cv2.warpAffine(mask.astype(np.uint8), canvas_to_image(c, float(s)), (size, size),
                         flags=cv2.INTER_NEAREST, borderValue=0)  # fmt: skip
    g = size // token
    return img.reshape(g, token, g, token).any((1, 3))
