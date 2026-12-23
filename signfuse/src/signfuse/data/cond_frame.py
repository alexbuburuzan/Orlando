"""Candidate conditioning frames (window-relative pixel indices) shown clean at train time.

Each is VAE-encoded individually downstream and injected as a keyframe, never as a slice of the
window latent. Always exactly ``k`` indices (ragged sets don't collate), and never frame 0.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

STRATEGIES = ("random", "outside_gloss")


def select_cond_frames(
    strategy: str,
    num_frames: int,
    spans: Sequence[tuple[int, int]],
    seed: int,
    present: Sequence[int] | None = None,
    k: int = 1,
) -> list[int]:
    """Pick exactly ``k`` window-relative conditioning-frame indices (``[]`` if none eligible).

    ``spans`` are the window's inclusive exclusion bounds (gloss spans and mouthing intervals);
    ``present`` restricts the pool to signer-visible frames. Distinct picks while the pool allows,
    then with replacement.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown cond_frame strategy {strategy!r}; expected one of {STRATEGIES}")
    rng = random.Random(seed)
    # Frame 0 is never offered — it is supplied separately as the latent-0 anchor.
    pool = [i for i in (sorted(present) if present else range(num_frames)) if i != 0]
    if strategy == "outside_gloss" and spans:
        outside = [i for i in pool if not any(s <= i <= e for s, e in spans)]
        # Annotations filling the window fall back to the frames nearest the outer borders, never
        # mid-sign ones; the exact border may be ineligible (frame 0 is the anchor, `present` can
        # drop it).
        if not outside and pool:
            lo, hi = min(s for s, _ in spans), max(e for _, e in spans)
            outside = sorted(
                {min(pool, key=lambda i: abs(i - lo)), min(pool, key=lambda i: abs(i - hi))}
            )
        pool = outside
    if not pool:
        return []
    picks = rng.sample(pool, min(k, len(pool)))
    return picks + [rng.choice(pool) for _ in range(k - len(picks))]


def select_clip_cond_frames(
    clip,
    num_frames: int,
    strategy: str = "outside_gloss",
    num_candidates: int = 8,
    present: Sequence[int] | None = None,
) -> list[int]:
    """A windowed clip's candidate conditioning frames, selected on demand from ``clip.extra``.

    ``num_frames`` is the **source** window length, as are the exclusion bounds and ``present``;
    under slow motion the picks are scaled by ``speed`` into output coords.
    """
    if num_candidates < 1:
        return []  # 0 disables conditioning entirely
    extra = clip.extra
    seed = int(extra["cond_seed"])
    idxs = select_cond_frames(strategy, num_frames, clip_exclusion_spans(extra), seed, present, k=num_candidates)
    speed = int(extra.get("slowmo_speed", 1))
    return [i * speed for i in idxs] if speed >= 2 else idxs


def clip_exclusion_spans(extra: dict) -> list[tuple[int, int]]:
    """Inclusive source-coord intervals a conditioning frame must avoid: every packed gloss span plus
    every mouthing interval (its ``interval`` when it has one, else ``start``..peak ``frame``, the 0.6 s convention)."""
    spans = [(int(s["start"]), int(s["end"])) for s in extra.get("spots") or ()]
    spans += [(int(m["interval"][0]), int(m["interval"][1])) if m.get("interval") else (int(m["start"]), int(m["frame"]))
              for m in extra.get("mouthings") or ()]
    return spans


def clip_gloss_spans(clip, clip_len: int) -> list[tuple[int, int]]:
    """One inclusive span per packed gloss, in the clip's **output** pixel-frame coords.

    Same source -> output scaling as :func:`select_clip_cond_frames`, clamped to
    ``[0, clip_len - 1]``. Empty for clips carrying no ``spots``.
    """
    extra = clip.extra
    speed = int(extra.get("slowmo_speed", 1))
    speed = speed if speed >= 2 else 1
    hi = max(0, clip_len - 1)
    spans = []
    for spot in extra.get("spots") or ():
        g0 = max(0, min(int(spot["start"]) * speed, hi))
        g1 = max(g0, min(int(spot["end"]) * speed, hi))
        spans.append((g0, g1))
    return spans


def clip_gloss_spans_full(clip) -> list[tuple[int, int]]:
    """:func:`clip_gloss_spans` before clamping: an edge-cut CSV spot keeps its ``full_start`` / ``full_end``."""
    speed = int(clip.extra.get("slowmo_speed", 1))
    speed = speed if speed >= 2 else 1
    return [(int(s.get("full_start", s["start"])) * speed, int(s.get("full_end", s["end"])) * speed)
            for s in clip.extra.get("spots") or ()]
