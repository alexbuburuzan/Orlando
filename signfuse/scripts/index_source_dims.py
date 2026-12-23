"""Index each source video's frame size: the pixel space ``csv_segments_v2`` boxes are measured in.

Boxes are absolute pixels in the rendition the tracker ran on, so a clip read from any other
rendition needs this to turn them into fractions. The tree is not one size -- 188/200 sampled files
are 360 tall, the rest 350-1080 -- so the size cannot be assumed.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def dims(path: Path) -> tuple[str, tuple[int, int] | None]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    w, _, h = out.partition("x")
    return path.stem, (int(w), int(h)) if w.isdigit() and h.isdigit() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video-dir", required=True, help="tree of <video_id>.mp4 the boxes came from")
    ap.add_argument("--out", required=True, help="JSON written as video_id -> [width, height]")
    ap.add_argument("--spottings-csv", action="append",
                    help="index only the videos this CSV references; repeatable")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    paths = sorted(Path(args.video_dir).expanduser().glob("*.mp4"))
    print(f"{len(paths)} videos under {args.video_dir}", flush=True)

    if args.spottings_csv:
        wanted: set[str] = set()
        for f in args.spottings_csv:
            with Path(f).expanduser().open(newline="") as fh:
                wanted |= {row["id"] for row in csv.DictReader(fh)}
        paths = [p for p in paths if p.stem in wanted]
        print(f"{len(paths)} referenced by the spottings CSVs", flush=True)

    sizes: dict[str, tuple[int, int]] = {}
    unreadable = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (stem, wh) in enumerate(pool.map(dims, paths), 1):
            if wh is None:
                unreadable += 1
            else:
                sizes[stem] = wh
            if i % 2000 == 0:
                print(f"  {i}/{len(paths)}", flush=True)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(sizes))
    print(f"wrote {len(sizes)} sizes to {out} ({unreadable} unreadable)")


if __name__ == "__main__":
    main()
