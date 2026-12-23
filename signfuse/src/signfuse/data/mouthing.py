"""BOBSL mouthing spottings (``mouthing_spottings_v2.pkl``) stamped per window as ``extra['mouthings']``.

One entry per annotation whose peak frame lies inside the window: ``word``, ``frame`` (the peak, window-relative
source coords), ``start`` (``window_s`` before the peak: the pkl carries peaks only, the interval is the BSL-1K
convention), ``prob``, ``spot`` (index of the packed spot whose span holds the peak and whose dictionary
keywords or base word name it, else ``None``) and ``interval`` (the annotation's ``[start, end]``, window-relative source
frames, inclusive, from ``intervals_csv``; ``None`` for a peak without one). An annotation whose interval misses
its peak is dropped, and so is one with less than ``MIN_INSIDE`` of its interval inside the window (the gloss
edge rule; the caption clamps its start to 0 and lets its end pass the last frame).
"""

from __future__ import annotations

import bisect
import csv
import logging
import pickle
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from omegaconf import DictConfig

from ..utils.paths import resolve_path
from .prompts import gloss_mouthing_name
from .window_select import MIN_INSIDE

_LOG = logging.getLogger(__name__)
_NORM = re.compile(r"[\s\-_']")
_SUFFIXES = ("ies", "es", "s", "ed", "d", "ing")


def _norm(word: str) -> str:
    return _NORM.sub("", word.strip().lower())


def _forms(word: str) -> set[str]:
    """The word plus every one-suffix strip, so ``mile`` meets ``miles`` and ``grow`` meets ``growing``."""
    w = _norm(word)
    return {w} | {w[: -len(s)] for s in _SUFFIXES if w.endswith(s) and len(w) - len(s) >= 3}


class MouthingIndex:
    def __init__(self, pkl: Path, keywords_csv: Path | None = None, min_prob: float = 0.0, window_s: float = 0.6,
                 intervals_csv: Path | None = None):
        self.window_s = window_s
        with pkl.open("rb") as f:
            d = pickle.load(f)
        best: dict[tuple[str, float, str], float] = {}  # the pkl repeats some (episode, time, word): keep one
        for ep, w, t, p in zip(d["episode_name"], d["annot_word"], d["annot_time"], d["annot_prob"]):
            key = (Path(ep).stem, float(t), str(w))
            if p >= min_prob and float(p) > best.get(key, -1.0):
                best[key] = float(p)
        by_unit: dict[str, list[tuple[float, str, float]]] = defaultdict(list)
        for (unit, t, w), p in best.items():
            by_unit[unit].append((t, w, p))
        self._by_unit = {u: sorted(v) for u, v in by_unit.items()}
        self._keywords: dict[str, list[str]] = {}
        self._words: dict[str, frozenset[str]] = {}
        if keywords_csv is not None:
            with keywords_csv.open(newline="") as f:
                for row in csv.DictReader(f):
                    self._keywords[row["id_gloss"].strip()] = [k for k in str(row["keywords"]).split(",") if k.strip()]
        self._intervals: dict[tuple[str, int, str], tuple[int, int]] = {}
        self._dropped: set[tuple[str, int, str]] = set()
        if intervals_csv is not None:
            with intervals_csv.open(newline="") as f:
                for row in csv.DictReader(f):  # an interval missing its peak sits off the sign: drop the annotation
                    key = (row["episode"], int(row["peak_frame"]), row["raw"])
                    a, b = int(row["start_frame"]), int(row["end_frame"])
                    if a <= key[1] <= b:
                        self._intervals[key] = (a, b)
                    else:
                        self._dropped.add(key)
        _LOG.info("mouthings: %d annotations over %d units, %d labels with keywords, %d intervals, %d dropped",
                  sum(len(v) for v in self._by_unit.values()), len(self._by_unit), len(self._keywords),
                  len(self._intervals), len(self._dropped))

    def words_for(self, label: str) -> frozenset[str]:
        """Word forms that count as mouthing ``label``: its dictionary keywords plus its base word."""
        words = self._words.get(label)
        if words is None:
            words = frozenset().union(*(_forms(k) for k in (*self._keywords.get(label, ()), gloss_mouthing_name(label))))
            self._words[label] = words
        return words

    def in_window(self, unit: str, w0: int, w1: int, fps: float) -> list[tuple[int, str, float]]:
        """``(frame, word, prob)`` of every annotation peaking in ``[w0, w1)``, frame relative to ``w0``."""
        rows = self._by_unit.get(unit)
        if not rows:
            return []
        out = []
        for t, w, p in rows[bisect.bisect_left(rows, ((w0 - 0.5) / fps,)):]:
            f = round(t * fps) - w0
            if f >= w1 - w0:
                break
            if f >= 0:
                out.append((f, w, p))
        return out

    def annotate(self, unit: str, w0: int, w1: int, fps: float, spots: list[dict]) -> list[dict]:
        out = []
        for f, w, p in self.in_window(unit, w0, w1, fps):
            if (unit, f + w0, w) in self._dropped:
                continue
            iv = self._intervals.get((unit, f + w0, w))
            if iv and min(iv[1], w1 - 1) - max(iv[0], w0) + 1 < MIN_INSIDE * (iv[1] - iv[0] + 1):
                continue
            spot = next((i for i, s in enumerate(spots)
                         if s["start"] <= f <= s["end"] and not _forms(w).isdisjoint(self.words_for(s["gloss"]))), None)
            out.append({"word": w, "frame": f, "start": f - round(self.window_s * fps), "prob": p, "spot": spot,
                        "interval": [iv[0] - w0, iv[1] - w0] if iv else None})
        return out


class WindowMouthings:
    """Final per-window mouthing labels (``label_assemble.py`` CSV: ``window`` = parent window key, ``word``, ``peak``,
    ``start``, ``end`` exclusive, ``pres``; frames are the window's source frames). A label is kept when the localiser's
    presence ``pres`` reaches ``min_pres``, or ``min_pres_outside`` when the reader's peak lies outside the interval."""

    def __init__(self, csv_path: Path, min_pres: float = 1.0, min_pres_outside: float = 4.5):
        self._by_window: dict[str, list[tuple[int, int, int, str, float]]] = defaultdict(list)
        n = 0
        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                n += 1
                a = int(row["start"])
                b = max(int(row["end"]), a + 1) - 1
                p, pres = int(row["peak"]), float(row["pres"])
                if pres >= (min_pres if a <= p <= b else min_pres_outside):
                    self._by_window[row["window"]].append((a, b, p, row["word"], pres))
        for v in self._by_window.values():
            v.sort()
        _LOG.info("mouthings %s: %d of %d labels kept (pres >= %s, peak outside >= %s) over %d windows", csv_path.name,
                  sum(len(v) for v in self._by_window.values()), n, min_pres, min_pres_outside, len(self._by_window))

    def annotate_window(self, key: str, offset: int, n_src: int, spots: list[dict]) -> list[dict]:
        """Labels of parent window ``key`` in the window starting ``offset`` source frames into it, ``n_src`` long;
        frames window-relative, kept when >= ``MIN_INSIDE`` of the interval is inside."""
        out = []
        for a, b, p, w, pres in self._by_window.get(key, ()):
            a, b, p = a - offset, b - offset, p - offset
            if min(b, n_src - 1) - max(a, 0) + 1 < MIN_INSIDE * (b - a + 1):
                continue
            spot = next((i for i, s in enumerate(spots)
                         if s["start"] <= p <= s["end"] and not _forms(w).isdisjoint(_forms(gloss_mouthing_name(s["gloss"])))),
                        None)
            out.append({"word": w, "frame": p, "start": a, "prob": pres, "spot": spot, "interval": [a, b]})
        return out


@lru_cache(maxsize=4)
def _window_labels(csv_path: Path, min_pres: float, min_pres_outside: float) -> WindowMouthings:
    return WindowMouthings(csv_path, min_pres, min_pres_outside)


@lru_cache(maxsize=4)
def _load(pkl: Path, keywords_csv: Path | None, min_prob: float, window_s: float,
          intervals_csv: Path | None) -> MouthingIndex:
    return MouthingIndex(pkl, keywords_csv, min_prob, window_s, intervals_csv)


def mouthing_index(cfg: DictConfig) -> MouthingIndex | WindowMouthings | None:
    """The ``mouthing`` block: ``labels_csv`` (final per-window labels, ``min_pres``, ``min_pres_outside``; takes
    precedence), else ``spottings_pkl`` (under ``root``), ``keywords_csv``, ``min_prob``, ``window_s``,
    ``intervals_csv`` (per-annotation intervals; absent: peaks only)."""
    mc = cfg.get("mouthing") or {}
    if not bool(mc.get("enabled", True)):
        return None
    if mc.get("labels_csv"):
        path = resolve_path(str(mc.labels_csv))
        if not path.is_file():
            raise FileNotFoundError(f"mouthing.labels_csv {path} not present; set mouthing.enabled: false to skip")
        return _window_labels(path, float(mc.get("min_pres", 1.0)), float(mc.get("min_pres_outside", 4.5)))
    pkl = mc.get("spottings_pkl")
    if not pkl:
        return None
    pkl_path = resolve_path(cfg.root) / str(pkl)
    if not pkl_path.is_file():  # a silent fallback would train captions without [SPEECH]
        raise FileNotFoundError(f"mouthing.spottings_pkl {pkl_path} not present; set mouthing.enabled: false to skip")
    kw = mc.get("keywords_csv")
    kw_path = resolve_path(str(kw)) if kw else None
    if kw_path is not None and not kw_path.is_file():
        _LOG.warning("mouthing.keywords_csv %s not present; matching on base words only", kw_path)
        kw_path = None
    iv = mc.get("intervals_csv")
    iv_path = resolve_path(str(iv)) if iv else None
    if iv_path is not None and not iv_path.is_file():  # without it the off-peak annotations would come back
        raise FileNotFoundError(f"mouthing.intervals_csv {iv_path} not present")
    return _load(pkl_path, kw_path, float(mc.get("min_prob", 0.0)), float(mc.get("window_s", 0.6)), iv_path)


def clip_mouthings(clip, clip_len: int) -> list[dict]:
    """``extra['mouthings']`` with ``frame`` / ``start`` in the clip's output coords (same scaling as gloss spans)."""
    speed = int(clip.extra.get("slowmo_speed", 1))
    speed = speed if speed >= 2 else 1
    hi = max(0, clip_len - 1)
    out = []
    for m in clip.extra.get("mouthings") or ():
        peak = min(int(m["frame"]) * speed, hi)
        out.append({**m, "frame": peak, "start": max(0, min(int(m.get("start", m["frame"])) * speed, peak))})
    return out
