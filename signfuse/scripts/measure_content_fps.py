"""Measure each video's content frame rate: how many *distinct* frames per second its file really holds.

A 60 fps file often carries 30 fps content with every frame doubled (or 24 fps film in a 2:3 cadence),
and a 30 fps file can hold 15 fps content. The container rate then lies about motion: "161 real frames,
no BiT" would stutter, and a 15 fps signer looks like a slide show. ``scripts/select_windows.py`` reads
this index (``content_fps`` in the data config) to window each video at its content rate and to drop
videos below ``slowmo.min_content_fps``.

Per video, up to ``--samples`` of its selected windows (``--windows``, spread over the video) are read,
``--frames`` consecutive frames each, at 160x90 grey from the rendition ``source_fps.json`` names. A step
repeats a frame when its mean absolute difference is under 0.1 grey levels, or under ``--dup-thresh`` and a
quarter of the largest step within two frames (slow signing makes every step small, a repeat is small
between steps that move). With ``m`` the
median duplicate share over the runs, every ``k = 1 / (1 - m)``-th frame is new:

- ``k`` within 0.2 of an integer: the content rate is ``file rate / round(k)`` (60 -> 30 for doubled
  frames, 60 -> 15 for 4x). Reading every ``round(k)``-th frame gives each content frame once.
- otherwise, or when reading every ``round(k)``-th frame still hits repeats at some phase (more than 5% of
  steps under 0.1 grey levels; e.g. a 3-4-3-4 pattern), or for 24 fps film in a 2:3 cadence and
  variable-rate sources: ``uneven``. No fixed stride avoids the
  repeats, so ``select_windows.py`` drops these videos.

A median under ``--unique-max`` (stills and compression make a few) counts as ``k = 1``. The median, not
the max, so one still window does not halve a video; ``spread`` reports videos whose runs disagree.

    python scripts/measure_content_fps.py --root data/YouTube-SL \
        --index data/YouTube-ASL/derived/source_fps.json \
        --out data/YouTube-ASL/derived/content_fps.json [--shard 0/16] [--videos ids.txt]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signfuse.data.source_index import SURE, repeats  # noqa: E402  (the reader skips copies by the same rule)

MAX_LEFT = 0.05  # repeats a strided read may still hit before the video counts as uneven
COMMON = (12.0, 12.5, 15.0, 20.0, 23.976, 24.0, 25.0, 29.97, 30.0, 48.0, 50.0, 59.94, 60.0)


def cadence(dup: np.ndarray) -> str:
    """The shortest period (2..6) whose phases are cleanly all-duplicate or all-new, for the record."""
    for period in range(2, 7):
        n = len(dup) // period * period
        if n < 4 * period:
            break
        phase = dup[:n].reshape(-1, period).mean(axis=0)
        hi, lo = phase >= 0.75, phase <= 0.25
        if (hi | lo).all() and 0 < hi.sum() < period:
            return f"{period}:{int(hi.sum())}"
    return ""


def rate(fps: float, m: float, unique_max: float) -> tuple[str, float, int]:
    """``(kind, content fps, stride)`` from the median duplicate share ``m``."""
    if m <= unique_max:
        return "unique", fps, 1
    if m >= 0.95:
        return "still", 0.0, 0
    k = 1.0 / (1.0 - m)
    if abs(k - round(k)) <= 0.2:
        stride = int(round(k))
        return ("unique" if stride == 1 else f"repeat{stride}"), snap(fps / stride), stride
    return "uneven", round(fps / k, 2), 0


def snap(r: float) -> float:
    best = min(COMMON, key=lambda c: abs(c - r))
    return best if abs(best - r) <= 0.03 * best else round(r, 2)


def measure(job: tuple) -> tuple[str, dict]:
    vid, path, fps, starts, n_frames, thresh, unique_max = job
    import decord

    try:
        vr = decord.VideoReader(path, width=160, height=90, num_threads=1)
        total = len(vr)
        runs = []
        if starts is None:
            starts = [int(q * total) for q in np.linspace(0.2, 0.8, 3)]
        for a in starts:
            a = max(0, min(int(a), total - n_frames - 1))
            fr = vr.get_batch(list(range(a, a + n_frames))).asnumpy().astype(np.float32).mean(axis=3)
            d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
            dup = repeats(d, thresh)
            # what the loader would see reading every s-th frame, at its worst phase (seg_t0 sets it)
            left = {s: max(float((np.abs(np.diff(fr[p::s], axis=0)).mean(axis=(1, 2)) < SURE).mean())
                           for p in range(s)) for s in (2, 3, 4)}
            runs.append({"at": a, "dup": round(float(dup.mean()), 3), "cadence": cadence(dup),
                         "left": {s: round(v, 3) for s, v in left.items()},
                         "diffs": [round(float(x), 3) for x in d]})
    except Exception as exc:  # noqa: BLE001
        return vid, {"fps": fps, "kind": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    dups = [r["dup"] for r in runs]
    m = float(np.median(dups))
    kind, content, stride = rate(fps, m, unique_max)
    # strides past 4 mean <= 15 fps content from a 60 fps file: dropped as slow, nothing to check
    if 2 <= stride <= 4 and float(np.median([r["left"][stride] for r in runs])) > MAX_LEFT:
        kind, content, stride = "uneven", round(fps * (1 - m), 2), 0   # no stride reads it cleanly
    return vid, {"fps": fps, "content_fps": content, "stride": stride, "kind": kind, "dup": round(m, 3),
                 "spread": round(max(dups) - min(dups), 3), "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the data config's raw_video_dir")
    ap.add_argument("--index", required=True, help="source_fps.json: video_id -> [relative path, fps]")
    ap.add_argument("--out", required=True, help="JSON video_id -> {fps, content_fps, kind, dup, runs}")
    ap.add_argument("--videos", help="only these video ids (one per line)")
    ap.add_argument("--shard", metavar="I/N", help="measure shard I of N; merge the shard files with --merge")
    ap.add_argument("--merge", nargs="+", metavar="JSON", help="merge shard outputs into --out and exit")
    ap.add_argument("--windows", required=False, help="windows CSV: sample where the selected windows sit")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--frames", type=int, default=61)
    ap.add_argument("--dup-thresh", type=float, default=0.3)
    ap.add_argument("--unique-max", type=float, default=0.15)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out).expanduser()
    if args.merge:
        merged: dict = {}
        for f in args.merge:
            merged.update(json.loads(Path(f).read_text()))
        out.write_text(json.dumps(merged, sort_keys=True))
        summarise(merged)
        return

    root = Path(args.root).expanduser()
    index = json.loads(Path(args.index).expanduser().read_text())
    vids = sorted(index)
    if args.videos:
        want = set(Path(args.videos).read_text().split())
        vids = [v for v in vids if v in want]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        vids = vids[i::n]
    starts = window_starts(args.windows, args.samples) if args.windows else {}
    vids = [v for v in vids if v in starts] if args.windows else vids
    jobs = []
    for v in vids:
        fps = float(index[v][1])
        at = starts.get(v)  # None: spread over the middle of the file
        jobs.append((v, str(root / index[v][0]), fps, at, args.frames, args.dup_thresh, args.unique_max))
    print(f"{len(jobs)} videos", flush=True)
    res: dict = {}
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (vid, rec) in enumerate(ex.map(measure, jobs, chunksize=4), 1):
            res[vid] = rec
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, sort_keys=True))
    summarise(res)


def window_starts(path: str, n: int) -> dict[str, list[int]]:
    """``video -> up to n window start frames``, spread over its windows, in the video's own frames."""
    import csv

    per: dict[str, list[int]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ex = json.loads(row["extra"])
            vid = Path(row["video_path"]).stem
            per.setdefault(vid, []).append(round(ex["seg_t0"] * ex["video_fps"]) + int(row["win_start"]))
    out = {}
    for vid, s in per.items():
        s = sorted(set(s))
        out[vid] = [s[int(i)] for i in np.linspace(0, len(s) - 1, min(n, len(s)))]
    return out


def summarise(res: dict) -> None:
    from collections import Counter

    kinds = Counter(r.get("kind", "error") for r in res.values())
    pairs = Counter((round(r["fps"]), r["kind"], r["content_fps"]) for r in res.values() if "content_fps" in r)
    print(f"{len(res)} videos; kinds {dict(kinds.most_common())}")
    print("file fps -> content fps:", dict(pairs.most_common(20)))


if __name__ == "__main__":
    main()
