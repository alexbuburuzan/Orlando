"""Pick the fewest fixed-length windows covering every whitelisted spotting in a unit.

The per-spotting windowing in ``spottings.py`` emits one window per sign, so three nearby
spottings become three near-identical clips. Here a window is a point stabbing the feasible
start-intervals of the spottings it covers, so the minimum cover is the classic interval-stabbing
greedy — exact, not an approximation.
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

# Longest plausible spotting; bounds how far back a duplicate can start.
_MAX_SPAN = 600


class Spot(NamedTuple):
    start: int  # inclusive, in the unit's own frame numbering
    end: int    # inclusive
    label: str
    score: float


class Window(NamedTuple):
    start: int          # inclusive source frame
    covered: list[Spot]  # target spottings assigned to the window (truncated ones head-first)
    cuts: int            # pool spottings the window boundaries slice through
    oversize: bool       # some covered target does not fit the window (too long, or clamped at EOF)
    extras: tuple[Spot, ...] = ()  # non-target spottings the window happens to contain in full


def _iou(a: Spot, b: Spot) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start) + 1
    if inter <= 0:
        return 0.0
    return inter / ((a.end - a.start + 1) + (b.end - b.start + 1) - inter)


def sign_name(label: str, group_of: Mapping[str, int] | None = None) -> str:
    """The identity two spottings must share to be one sign: its merge group, else the plain word."""
    from .prompts import strip_variant

    if group_of is not None and label in group_of:
        return f"g{group_of[label]}"
    return strip_variant(label).lower()


def _overlap_of_shorter(a: Spot, b: Spot) -> float:
    inter = min(a.end, b.end) - max(a.start, b.start) + 1
    if inter <= 0:
        return 0.0
    return inter / min(a.end - a.start + 1, b.end - b.start + 1)


def _same_sign(a: Spot, b: Spot, group_of: Mapping[str, int] | None, min_overlap: float = 0.0) -> bool:
    """Overlapping spottings of one group or one plain word are one production annotated twice.

    ``min_overlap`` > 0 requires that share of the shorter span to overlap (a long 32-frame span hides containment from IoU).
    """
    from .prompts import strip_variant

    if (_overlap_of_shorter(a, b) < min_overlap) if min_overlap > 0 else _iou(a, b) <= 0:
        return False
    return sign_name(a.label, group_of) == sign_name(b.label, group_of) or (
        strip_variant(a.label).lower() == strip_variant(b.label).lower())


def dedup_spots(spots: Sequence[Spot], dup_iou: float = 0.5,
                group_of: Mapping[str, int] | None = None) -> list[Spot]:
    """Drop repeat annotations of one production, keeping the most confident.

    Same rule as ``spottings._distinct_signs``: without it a window captions one sign twice, telling
    the model two different signs occupy the same frames.
    """
    kept: list[Spot] = []
    starts: list[int] = []  # kept starts, sorted — only overlapping spots can be duplicates
    for spot in sorted(spots, key=lambda s: -s.score):
        lo = bisect.bisect_left(starts, spot.start - _MAX_SPAN)
        hi = bisect.bisect_right(starts, spot.end)
        if any(_iou(spot, k) >= dup_iou or _same_sign(spot, k, group_of) for k in kept[lo:hi]):
            continue
        at = bisect.bisect_left(starts, spot.start)
        kept.insert(at, spot)
        starts.insert(at, spot.start)
    return sorted(kept, key=lambda s: (s.start, s.end))


def feasible_starts(spot: Spot, win_frames: int, max_start: int | None) -> tuple[int, int]:
    """Inclusive range of window starts fully covering ``spot``, clamped to the unit."""
    lo = max(0, spot.end - win_frames + 1)
    hi = spot.start
    if max_start is not None:
        hi = min(hi, max_start)
    return (hi, hi) if lo > hi else (lo, hi)  # lo > hi: spot longer than the window


def _cut_ranges(spot: Spot, win_frames: int) -> list[tuple[int, int]]:
    """Window starts whose window slices ``spot`` — entering it, or ending inside it."""
    ranges = [(spot.start + 1, spot.end), (spot.start - win_frames + 1, spot.end - win_frames)]
    ranges = [(a, b) for a, b in ranges if a <= b]
    if len(ranges) == 2 and ranges[1][0] <= ranges[0][1] + 1 and ranges[0][0] <= ranges[1][1] + 1:
        return [(min(ranges[0][0], ranges[1][0]), max(ranges[0][1], ranges[1][1]))]
    return ranges


def _cut_counts(lo: int, hi: int, pool: Sequence[Spot], win_frames: int) -> list[int]:
    """Per-candidate count of pool spottings a window starting there would slice."""
    delta = [0] * (hi - lo + 2)
    for spot in pool:
        for a, b in _cut_ranges(spot, win_frames):
            a, b = max(a, lo), min(b, hi)
            if a <= b:
                delta[a - lo] += 1
                delta[b - lo + 1] -= 1
    counts, running = [], 0
    for i in range(hi - lo + 1):
        running += delta[i]
        counts.append(running)
    return counts


def _place(stabbed: Sequence[tuple[int, int]], targets: Sequence[Spot], pool: Sequence[Spot],
           win_frames: int, seed: int) -> int:
    """A start inside every interval in ``stabbed``, cutting fewest pool spottings.

    Ties are broken by coverage and then at random, so a window never sits flush against the
    spotting that forced it.
    """
    lo = max(a for a, _ in stabbed)
    hi = min(b for _, b in stabbed)
    cuts = _cut_counts(lo, hi, pool, win_frames)
    fewest = min(cuts)
    best = [lo + i for i, c in enumerate(cuts) if c == fewest]
    if len(best) > 1:
        covered = [sum(w0 <= s.start and s.end <= w0 + win_frames - 1 for s in targets) for w0 in best]
        most = max(covered)
        best = [w0 for w0, n in zip(best, covered) if n == most]
    return random.Random(seed).choice(best)


def _contained(spots: Sequence[Spot], starts: Sequence[int], w0: int, w1: int) -> list[Spot]:
    """Spots (start-sorted, ``starts`` parallel) lying fully inside ``[w0, w1]``."""
    i, j = bisect.bisect_left(starts, w0), bisect.bisect_right(starts, w1)
    return [s for s in spots[i:j] if s.end <= w1]


def _place_packed(stabbed: Sequence[tuple[int, int]], targets: Sequence[Spot],
                  extras: Sequence[Spot], extra_starts: Sequence[int], pool: Sequence[Spot],
                  win_frames: int, group_of: Mapping[str, int] | None, seed: int) -> int:
    """A start inside every interval in ``stabbed`` containing the most distinct signs.

    Targets and extras count alike, targets an earlier window already holds too (the window lists them again);
    ties go to more spottings, then fewer cuts, then random.
    """
    lo = max(a for a, _ in stabbed)
    hi = min(b for _, b in stabbed)
    cuts = _cut_counts(lo, hi, pool, win_frames)
    by_start = sorted(targets, key=lambda s: (s.start, s.end))
    target_starts = [s.start for s in by_start]
    best_key: tuple | None = None
    best: list[int] = []
    for k, w0 in enumerate(range(lo, hi + 1)):
        w1 = w0 + win_frames - 1
        inside = _contained(by_start, target_starts, w0, w1) + _contained(extras, extra_starts, w0, w1)
        key = (len({sign_name(s.label, group_of) for s in inside}), len(inside), -cuts[k])
        if best_key is None or key > best_key:
            best_key, best = key, [w0]
        elif key == best_key:
            best.append(w0)
    return random.Random(seed).choice(best)


# Per-window extras: a same-sign pair is one production at >= this share of the shorter span; a sign
# crossing the window edge is captioned (clamped by the loader) when this share of its frames is inside.
SAME_SIGN_OVERLAP = 0.25
MIN_INSIDE = 0.75


def near_window(spots: Sequence[Spot], starts: Sequence[int], w0: int, w1: int) -> Sequence[Spot]:
    """Spots (start-sorted, ``starts`` parallel) that can overlap ``[w0, w1]``."""
    return spots[bisect.bisect_left(starts, w0 - _MAX_SPAN):bisect.bisect_right(starts, w1)]


def window_extras(cands: Sequence[Spot], covered: Sequence[Spot], w0: int, w1: int,
                  group_of: Mapping[str, int] | None, min_inside: float = MIN_INSIDE,
                  same_overlap: float = SAME_SIGN_OVERLAP, dup_iou: float = 0.5) -> list[Spot]:
    """Extras of the window ``[w0, w1]``: ``cands`` (raw, not pre-deduped) with ``min_inside`` of their frames
    inside, deduped greedily by score against ``covered`` and each other within this window only."""
    kept = list(covered)
    out = []
    for spot in sorted(cands, key=lambda s: -s.score):
        inside = min(spot.end, w1) - max(spot.start, w0) + 1
        if inside <= 0 or inside < min_inside * (spot.end - spot.start + 1):
            continue
        if any(k == spot or _iou(spot, k) >= dup_iou or _same_sign(spot, k, group_of, same_overlap) for k in kept):
            continue
        kept.append(spot)
        out.append(spot)
    return sorted(out, key=lambda s: (s.start, s.end))


def _distinct_extras(extras: Sequence[Spot], covered: Sequence[Spot], group_of: Mapping[str, int] | None,
                     dup_iou: float = 0.5) -> list[Spot]:
    """Extras that are not a covered target, nor a repeat annotation of one (same sign overlapping)."""
    kept = list(covered)
    out = []
    for spot in sorted(extras, key=lambda s: -s.score):
        if any(k == spot or _iou(spot, k) >= dup_iou or _same_sign(spot, k, group_of) for k in kept):
            continue
        kept.append(spot)
        out.append(spot)
    return sorted(out, key=lambda s: (s.start, s.end))


def best_subwindow(targets: Sequence[Spot], others: Sequence[Spot], lo: int, hi: int, sub_frames: int,
                   group_of: Mapping[str, int] | None, seed: int) -> int:
    """The start in ``[lo, hi]`` of the ``sub_frames``-long window holding the most whole ``targets``; ties go to
    :func:`_place_packed`'s order (most distinct signs, targets and ``others`` alike, then most spottings, then fewest
    cuts), then random. A shorter window inside one already selected, so its spottings are the parent's."""
    pool = sorted((*targets, *others), key=lambda s: (s.start, s.end))
    cuts = _cut_counts(lo, hi, pool, sub_frames)
    by_start = sorted(targets, key=lambda s: (s.start, s.end))
    target_starts = [s.start for s in by_start]
    others = sorted(others, key=lambda s: (s.start, s.end))
    other_starts = [s.start for s in others]
    best_key: tuple | None = None
    best: list[int] = []
    for k, w0 in enumerate(range(lo, hi + 1)):
        w1 = w0 + sub_frames - 1
        held = _contained(by_start, target_starts, w0, w1)
        inside = held + _contained(others, other_starts, w0, w1)
        key = (len(held), len({sign_name(s.label, group_of) for s in inside}), len(inside), -cuts[k])
        if best_key is None or key > best_key:
            best_key, best = key, [w0]
        elif key == best_key:
            best.append(w0)
    return random.Random(seed).choice(best)


def select_windows(targets: Sequence[Spot], pool: Sequence[Spot], win_frames: int,
                   length: int | None = None, seed: int = 0, extras: Sequence[Spot] | None = None,
                   group_of: Mapping[str, int] | None = None, max_spots: int | None = None,
                   raw_extras: Sequence[Spot] | None = None, min_inside: float = MIN_INSIDE,
                   fixed: Sequence[int] = ()) -> list[Window]:
    """Fewest ``win_frames``-long windows covering every spotting in ``targets``.

    ``pool`` is every spotting in the unit, whitelisted or not — only used to avoid slicing signs
    at a window boundary. ``length`` is the unit's frame count, when known. With ``extras`` (other
    spottings) each window is placed to contain the most distinct signs, and the extras it holds
    are returned on the window; ``max_spots`` trims them by score. ``raw_extras`` (the same spots before the
    per-unit dedup) makes the held extras a per-window dedup that also admits edge-cut signs (:func:`window_extras`).
    ``fixed`` are starts of windows already cut (a reused cutout cache): greedily, the one holding the most targets
    not yet taken takes them, a fixed window with none left is not used, and the remaining targets are covered as usual.
    """
    if not targets:
        return []
    max_start = max(0, length - win_frames) if length is not None else None
    feas = [feasible_starts(s, win_frames, max_start) for s in targets]
    pack = extras is not None  # a unit with no extras still places by the spottings it holds
    extras = sorted(extras or (), key=lambda s: (s.start, s.end))
    extra_starts = [s.start for s in extras]
    raw = sorted(raw_extras, key=lambda s: (s.start, s.end)) if raw_extras is not None else []
    raw_starts = [s.start for s in raw]

    windows: list[Window] = []
    done = [False] * len(targets)

    def emit(w0: int, keep: set[int]) -> None:
        w1 = w0 + win_frames - 1
        for j in keep:
            done[j] = True
        spots = sorted((targets[j] for j in keep), key=lambda s: (s.start, s.end))
        cuts = _cut_counts(w0, w0, pool, win_frames)[0]
        truncated = any(s.start < w0 or w1 < s.end for s in spots)
        if raw_extras is not None:
            held = window_extras(near_window(raw, raw_starts, w0, w1), spots, w0, w1, group_of, min_inside)
        else:
            held = _distinct_extras(_contained(extras, extra_starts, w0, w1), spots, group_of) if extras else []
        if max_spots is not None and len(spots) + len(held) > max_spots:
            held = sorted(sorted(held, key=lambda s: -s.score)[: max(0, max_spots - len(spots))],
                          key=lambda s: (s.start, s.end))
        windows.append(Window(w0, spots, cuts, truncated, tuple(held)))

    holds = {w0: {j for j, t in enumerate(targets) if w0 <= t.start and t.end <= w0 + win_frames - 1}
             for w0 in set(fixed)}
    while holds:
        w0 = max(sorted(holds), key=lambda w: len(holds[w]))
        if not holds[w0]:
            break
        emit(w0, holds.pop(w0))
        for w in holds:
            holds[w] = {j for j in holds[w] if not done[j]}

    for i in sorted(range(len(targets)), key=lambda i: (feas[i][1], feas[i][0])):
        if done[i]:
            continue
        point = feas[i][1]
        stabbed = [j for j in range(len(targets)) if not done[j] and feas[j][0] <= point <= feas[j][1]]
        wseed = seed ^ (targets[i].start * 0x9E3779B1)
        if pack:
            w0 = _place_packed([feas[j] for j in stabbed], targets, extras, extra_starts, pool,
                               win_frames, group_of, wseed)
        else:
            w0 = _place([feas[j] for j in stabbed], targets, pool, win_frames, wseed)
        w1 = w0 + win_frames - 1
        covered = [j for j in range(len(targets)) if w0 <= targets[j].start and targets[j].end <= w1]
        # Stabbed targets that cannot be fully covered (too long, or clamped at EOF) are kept
        # head-first rather than dropped; the loader clamps their span to the window.
        emit(w0, set(covered) | set(stabbed))
    windows.sort(key=lambda w: w.start)
    return windows
