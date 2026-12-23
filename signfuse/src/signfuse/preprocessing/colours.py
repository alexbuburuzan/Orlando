"""Background colours for the signer cutout: one palette for every corpus, picked per clip by contrast (``background.py``)."""

from __future__ import annotations

from ..data.datasets.clip_dataset import CUTOUT_BG_COLOR

BG_COLOURS: dict[str, tuple[int, int, int]] = {
    "gray": (245, 245, 245),    # near-white, for figures
    "green": (146, 233, 96),
    "orange": (240, 140, 40),
    "purple": CUTOUT_BG_COLOR,  # the original cutout purple 
    "teal": (0, 128, 128),
}
# gray is ruled out by contrast on ~28% of YouTube-ASL windows (purple 6%); 1.5 evens the five out (400 windows: 84 / 93 / 72 / 79 / 72)
BG_WEIGHTS: dict[str, float] = {"gray": 1.5, "green": 1.0, "orange": 1.0, "purple": 1.0, "teal": 1.0}
# the bystander filter and re-matte paint, whatever the output colour: fewest leaks over 22 windows (2026-10-24)
REMATTE_PAINT = BG_COLOURS["green"]
# names in caches cut before 2026-10-24, still readable
LEGACY_COLOURS: dict[str, tuple[int, int, int]] = {"cyan": (196, 233, 231)}


def colour_rgb(name: str) -> tuple[int, int, int]:
    """RGB of a colour name as baked into a cache filename: a palette entry, a legacy one or ``src-rrggbb``."""
    if name in BG_COLOURS:
        return BG_COLOURS[name]
    if name in LEGACY_COLOURS:
        return LEGACY_COLOURS[name]
    if name.startswith("src-") and len(name) == 10:
        r, g, b = (int(name[i:i + 2], 16) for i in (4, 6, 8))
        return r, g, b
    raise ValueError(f"unknown cutout colour {name!r}")
