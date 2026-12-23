#!/usr/bin/env python
"""Preview the detected signing span: one mp4 per gloss, whole entry, span marked.

Everything drawn comes off the ``SignClip`` that ``build_dataset`` produced — the window and the
gloss bounds are read back, never recomputed — so a wrong frame here is a wrong frame in training.

    python scripts/preview_dictionary_spans.py --num-clips 12 --out /tmp/spans
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from omegaconf import OmegaConf  # noqa: E402

import signfuse.data.datasets  # noqa: E402, F401  (registers the dataset builders)
from signfuse.data.registry import build_dataset  # noqa: E402
from signfuse.utils.config import load_config  # noqa: E402
from signfuse.utils.paths import resolve_path  # noqa: E402

GREEN, RED, BLUE, WHITE = (60, 220, 60), (220, 60, 60), (80, 160, 255), (255, 255, 255)


def annotate(frame: np.ndarray, i: int, span: tuple[int, int], window: tuple[int, int],
             total: int) -> np.ndarray:
    """Border = inside the gloss span; the bar underneath is the whole entry, ticked at frame i."""
    bar = 34
    out = np.full((frame.shape[0] + bar, frame.shape[1], 3), 24, np.uint8)
    out[:frame.shape[0]] = frame
    inside = span[0] <= i <= span[1]
    cv2.rectangle(out, (1, 1), (frame.shape[1] - 2, frame.shape[0] - 2),
                  GREEN if inside else RED, 3)

    w, y = frame.shape[1], frame.shape[0] + bar // 2
    def x(f: int) -> int:
        return int(round(f / max(total - 1, 1) * (w - 9))) + 4

    cv2.line(out, (x(0), y), (x(total - 1), y), (70, 70, 70), 3)
    cv2.line(out, (x(window[0]), y), (x(window[1] - 1), y), BLUE, 3)
    cv2.line(out, (x(span[0]), y), (x(span[1]), y), GREEN, 3)
    cv2.circle(out, (x(i), y), 5, WHITE, -1)
    cv2.putText(out, f"{i}/{total - 1}", (6, frame.shape[0] + bar - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
    label = f"sign {span[0]}-{span[1]}  window {window[0]}-{window[1] - 1}"
    cv2.putText(out, label, (w - 250, frame.shape[0] + bar - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/data/bsldict.yaml")
    p.add_argument("--out", required=True, help="directory for the mp4s")
    p.add_argument("--num-clips", type=int, default=12)
    p.add_argument("--gloss", action="append", default=[], metavar="ID",
                   help="repeatable; preview exactly these glosses instead of sampling by stride")
    p.add_argument("overrides", nargs="*")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    ds = build_dataset(cfg, split="train")

    if args.gloss:
        # Matched on the gloss, not clip_id: clip ids are namespaced (`bsldict-<gloss>`).
        want = set(args.gloss)
        picked = [c for c in ds.clips if str(c.extra["spots"][0]["gloss"]) in want]
        missing = want - {str(c.extra["spots"][0]["gloss"]) for c in picked}
        if missing:
            raise SystemExit(f"unknown glosses: {sorted(missing)}")
    else:
        step = max(1, len(ds.clips) // args.num_clips)
        picked = ds.clips[::step][: args.num_clips]

    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from signfuse.viz.tensor_video import write_video

    import decord  # type: ignore
    import torch

    for clip in picked:
        vr = decord.VideoReader(str(clip.resolved_video_path(ds.video_root)), num_threads=1)
        frames = vr[:].asnumpy()
        spot = clip.extra["spots"][0]  # dictionary entries carry exactly one
        span = (clip.start_frame + int(spot["start"]), clip.start_frame + int(spot["end"]))
        window = (clip.start_frame, clip.end_frame)
        drawn = np.stack([annotate(f, i, span, window, len(frames))
                          for i, f in enumerate(frames)])
        arr = torch.from_numpy(drawn).permute(0, 3, 1, 2).float() / 255.0
        write_video(arr, out / f"{clip.clip_id}.mp4", clip.fps)
        print(f"{clip.clip_id}: {len(frames)} frames, sign {span[0]}-{span[1]}, "
              f"window {window[0]}-{window[1] - 1}")


if __name__ == "__main__":
    main()
