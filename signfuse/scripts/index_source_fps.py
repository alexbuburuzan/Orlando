"""Index which rendition of each source video to read, and its frame rate.

Renditions are tried in ``--video-dir`` order (best first, e.g. the 720p tree before the 360p one). A
rendition is taken only when its aspect matches the one the ``csv_segments_v2`` boxes were measured in
(``source_dims.json``): the crop is stored as fractions, which a re-framed copy would misplace.

The frame rate decides how ``scripts/select_windows.py`` windows the video: at ``slowmo.native_fps_min``
or above its own frames fill the window and BiT is skipped.

    python scripts/index_source_fps.py --root data/YouTube-SL \
        --video-dir youtube-sl-720p --video-dir youtube-sl-videos \
        --dims data/YouTube-ASL/derived/source_dims.json \
        --spottings-csv data/YouTube-ASL/final_youtubeasl_spottings.csv \
        --out data/YouTube-ASL/derived/source_fps.json
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ASPECT_TOL = 0.02


def probe(path: Path) -> tuple[float, int, int] | None:
    """``(fps, width, height)`` of the first video stream, or None when unreadable."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,width,height", "-of", "json", "--", str(path)],
        capture_output=True, text=True,
    ).stdout
    try:
        s = json.loads(out)["streams"][0]
        return float(Fraction(s["r_frame_rate"])), int(s["width"]), int(s["height"])
    except (KeyError, IndexError, ValueError, ZeroDivisionError):
        return None


def decodable(path: Path) -> bool:
    """Whether the loader's decoder (decord) can open the file and read a frame.

    ffprobe accepts AV1 and 10-bit VP9 files that decord's ffmpeg cannot decode, so a rendition is
    only taken when a real read succeeds; otherwise the next rendition is tried.
    """
    try:
        import decord

        vr = decord.VideoReader(str(path), num_threads=1)
        vr[min(10, len(vr) - 1)]
        return True
    except Exception:  # noqa: BLE001 -- any decoder error means "use the other copy"
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the data config's raw_video_dir; paths are written relative to it")
    ap.add_argument("--video-dir", action="append", required=True, help="rendition subdir under --root, best first; repeatable")
    ap.add_argument("--dims", required=True, help="source_dims.json: video_id -> [w, h] the boxes were measured in")
    ap.add_argument("--spottings-csv", action="append", required=True, help="index the videos these CSVs reference; repeatable")
    ap.add_argument("--out", required=True, help="JSON written as video_id -> [relative path, fps]")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    box_dims = json.loads(Path(args.dims).expanduser().read_text())
    wanted: set[str] = set()
    for f in args.spottings_csv:
        with Path(f).expanduser().open(newline="") as fh:
            wanted |= {row["id"] for row in csv.DictReader(fh)}
    vids = sorted(v for v in wanted if v in box_dims)
    print(f"{len(vids)} videos referenced with a box size", flush=True)

    def pick(vid: str) -> tuple[str, list | None, str]:
        bw, bh = box_dims[vid]
        why = "missing"
        for d in args.video_dir:
            rel = f"{d}/{vid}.mp4"
            if not (root / rel).exists():
                continue
            p = probe(root / rel)
            if p is None:
                why = "unreadable"
                continue
            fps, w, h = p
            if abs(w / h - bw / bh) > ASPECT_TOL * bw / bh:
                why = "aspect"
                continue
            if not decodable(root / rel):
                why = "undecodable"
                continue
            return vid, [rel, round(fps, 4)], d
        return vid, None, why

    index: dict[str, list] = {}
    tally: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (vid, entry, how) in enumerate(pool.map(pick, vids), 1):
            tally[how] = tally.get(how, 0) + 1
            if entry is not None:
                index[vid] = entry
            if i % 2000 == 0:
                print(f"  {i}/{len(vids)}", flush=True)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, sort_keys=True))
    print(f"wrote {out}: {len(index)} videos; by rendition {tally}; "
          f">=40 fps: {sum(e[1] >= 40 for e in index.values())}", flush=True)


if __name__ == "__main__":
    main()
