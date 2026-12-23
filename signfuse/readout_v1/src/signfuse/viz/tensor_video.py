from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import torch


def write_video(frames: torch.Tensor, path: str | Path, fps: float) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if frames.ndim != 4 or frames.shape[1] not in (1, 3):
        raise ValueError(f"expected [T,C,H,W] with C in (1,3); got {tuple(frames.shape)}")

    if frames.shape[1] == 1:
        frames = frames.repeat(1, 3, 1, 1)

    arr = (
        frames.clamp(0, 1).mul(255).to(torch.uint8)
        .permute(0, 2, 3, 1).contiguous().cpu().numpy()
    )
    _, h, w, _ = arr.shape

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", f"{fps}",
        "-i", "-",
        "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        proc.stdin.write(arr.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {shlex.join(cmd)}")
    return path
