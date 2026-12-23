from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import torch


def write_gif(frames: torch.Tensor, path: str | Path, fps: float, colors: int = 256) -> Path:
    """``[T,3,H,W]`` in [0, 1] straight to a looping GIF (no lossy video in between), for slides.

    One palette for the whole clip and ordered (Bayer) dithering: a pixel that does not change keeps its exact colour
    from frame to frame, so there is no dither crawl or palette flicker, and ffmpeg's encoder can store only the changed
    rectangle of each frame, which keeps the file small. Frame delays are whole centiseconds (25 fps = 4 cs).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = frames.clamp(0, 1).mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
    _, h, w, _ = arr.shape
    vf = (f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full:reserve_transparent=0[p];"
          "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}",
           "-i", "-", "-vf", vf, "-loop", "0", str(path)]
    subprocess.run(cmd, input=arr.tobytes(), check=True)
    return path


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
