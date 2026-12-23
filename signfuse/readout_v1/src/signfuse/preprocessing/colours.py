"""Background colours for the signer cutout — one per clip, seeded by clip id so a rerun repeats it."""

from __future__ import annotations

import random

from ..data.datasets.clip_dataset import CUTOUT_BG_COLOR

BG_COLOURS: dict[str, tuple[int, int, int]] = {
    "purple": CUTOUT_BG_COLOR,  # the original (105, 66, 140)
    "gray": (245, 245, 245),
    "green": (146, 233, 96),    # chroma-green hue, saturated toward a key screen
    "cyan": (196, 233, 231),
}


def pick_colour(clip_id: str) -> tuple[str, tuple[int, int, int]]:
    """Deterministic per-clip choice — the same clip always gets the same background."""
    name = random.Random(str(clip_id)).choice(sorted(BG_COLOURS))
    return name, BG_COLOURS[name]
