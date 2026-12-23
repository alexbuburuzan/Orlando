"""Index each track segment's frame count, the divisor of the segment -> raw-video time map.

A segment mp4's declared 25 fps is nominal: its true grid is the track span split into
``nb_frames`` steps, so reading a spotting out of the raw video needs this count.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def nb_frames(path: Path) -> tuple[str, int | None]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip()
    return path.stem, int(out) if out.isdigit() else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--segment-dir", required=True, help="tree of <video_id>/<video_seg_id>.mp4")
    ap.add_argument("--out", required=True, help="JSON written as video_seg_id -> frame count")
    ap.add_argument("--spottings-csv", help="index only the segments this CSV references")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    seg_dir = Path(args.segment_dir).expanduser()
    paths = sorted(seg_dir.glob("*/*.mp4"))
    print(f"{len(paths)} segments under {seg_dir}", flush=True)

    if args.spottings_csv:
        import csv

        with Path(args.spottings_csv).expanduser().open(newline="") as f:
            wanted = {row["video_seg_id"] for row in csv.DictReader(f)}
        paths = [p for p in paths if p.stem in wanted]
        print(f"{len(paths)} referenced by {args.spottings_csv}", flush=True)

    counts: dict[str, int] = {}
    unreadable = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (stem, n) in enumerate(pool.map(nb_frames, paths), 1):
            if n is None:
                unreadable += 1
            else:
                counts[stem] = n
            if i % 5000 == 0:
                print(f"  {i}/{len(paths)}", flush=True)

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(counts))
    print(f"wrote {len(counts)} counts to {out} ({unreadable} unreadable)")


if __name__ == "__main__":
    main()
