"""Move the spots of ``skip_repeats`` windows onto the frames the cut-out actually read: the reader takes the next
distinct frames from the first time on (``distinct_indices``), so a window runs at the film's own rate, not the
nominal content rate its spots were numbered at. Writes a new window CSV (other rows unchanged) and the read
indices per window; a spot keeps ``MIN_INSIDE`` of its frames in the window or is dropped (reported)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signfuse.data.video import distinct_indices  # noqa: E402
from signfuse.data.window_select import MIN_INSIDE  # noqa: E402

csv.field_size_limit(1 << 30)


def _read(job):
    path, wins = job
    import decord  # type: ignore
    import torch

    torch.set_num_threads(1)
    decord.bridge.set_bridge("torch")
    try:
        vr = decord.VideoReader(path, num_threads=1)
        fps = float(vr.get_avg_fps())
        out = {}
        for key, t0, n in wins:
            idx = distinct_indices(vr, round(t0 * fps), n)
            out[key] = (idx, fps)
        return out, None
    except Exception as e:  # noqa: BLE001 - a bad video is reported, the rest go on
        return {}, f"{path}: {e!r}"


def remap(row: dict, idx: list[int], fps: float) -> tuple[list[dict], dict]:
    """Spots of ``row`` renumbered so frame ``win_start + k`` is the ``k``-th frame read, and the counts."""
    ex = json.loads(row["extra"])
    w0, w1 = int(row["win_start"]), int(row["win_end"])
    t0, step = ex["seg_t0"], ex["seg_step"]
    read = np.asarray(idx, np.float64) / fps                 # time of each frame in the cut-out
    n = len(read)
    kept, st = [], {"moved": 0, "dropped": 0, "dropped_target": 0, "max_shift": 0}
    for s in json.loads(row["spots"]):
        a, b = (t0 + f * step for f in (s["start"], s["end"]))
        ka, kb = (int(np.argmin(np.abs(read - t))) for t in (a, b))
        # a time past the last frame read lands outside the window, not on its last frame
        if b > read[-1] + step / 2:
            kb = n - 1 + round((b - read[-1]) / step)
        if a > read[-1] + step / 2:
            ka = n - 1 + round((a - read[-1]) / step)
        new = dict(s, start=w0 + ka, end=w0 + kb)
        inside = min(kb, n - 1) - max(ka, 0) + 1
        st["max_shift"] = max(st["max_shift"], abs(new["start"] - s["start"]), abs(new["end"] - s["end"]))
        if inside <= 0 or inside < MIN_INSIDE * (s["end"] - s["start"] + 1):
            st["dropped"] += 1
            st["dropped_target"] += bool(s.get("target"))
            continue
        st["moved"] += (new["start"], new["end"]) != (s["start"], s["end"])
        new["start"], new["end"] = max(new["start"], w0), min(new["end"], w1)
        kept.append(new)
    return kept, st


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--video-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new window CSV; <out stem>.indices.json beside it")
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    if a.out.resolve() == a.csv.resolve():
        p.error("--out must differ from --csv")
    with a.csv.open(newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    key = lambda r: f"{r['unit']}_{int(r['win_start']):08d}_{int(r['win_end']):08d}"  # noqa: E731
    jobs = defaultdict(list)
    for r in rows:
        ex = json.loads(r["extra"])
        if ex.get("skip_repeats"):
            jobs[str(a.video_root / r["video_path"])].append(
                (key(r), ex["seg_t0"] + int(r["win_start"]) * ex["seg_step"], int(r["win_end"]) - int(r["win_start"]) + 1))
    print(f"{sum(map(len, jobs.values()))} skip_repeats windows in {len(jobs)} videos", flush=True)
    got, errors = {}, []
    with Pool(a.workers) as pool:
        for k, (res, err) in enumerate(pool.imap_unordered(_read, sorted(jobs.items()), chunksize=1)):
            got.update(res)
            if err:
                errors.append(err)
            if k % 20 == 0:
                print(f"{k}/{len(jobs)} videos", flush=True)
    tot = defaultdict(int)
    shifts = []
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            k = key(r)
            if k in got:
                idx, fps = got[k]
                spots, st = remap(r, idx, fps)
                for s, v in st.items():
                    tot[s] = max(tot[s], v) if s == "max_shift" else tot[s] + v
                shifts.append(st["max_shift"])
                tot["windows"] += 1
                tot["windows_no_target"] += not any(s.get("target") for s in spots)
                r = dict(r, spots=json.dumps(spots), n_spots=len(spots), n_targets=sum(bool(s.get("target")) for s in spots),
                         n_groups=len({s.get("group") for s in spots}))
            w.writerow(r)
    a.out.with_suffix(".indices.json").write_text(json.dumps({k: {"idx": v[0], "fps": v[1]} for k, v in got.items()}))
    sh = np.asarray(shifts)
    summary = {**tot, "unread_windows": sum(map(len, jobs.values())) - len(got), "errors": errors,
               "max_shift_pctl": {q: int(np.percentile(sh, q)) for q in (50, 90, 99)} if len(sh) else {}}
    a.out.with_suffix(".stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}), len(errors), "errors", flush=True)


if __name__ == "__main__":
    main()
