"""The two cutout payloads: zstd ``.npy`` (lossless archive) and x264 4:4:4 ``.mkv`` (near-lossless, far smaller)."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np

SUFFIX = ".npy.zst"
DEFAULT_LEVEL = 3   # 9 saves a further 14% for 2.5x the write cost

VIDEO_SUFFIX = ".mkv"
VIDEO_CRF = 10      # x264 4:4:4: moves the VAE latent less than the VAE's own decode round trip does
_SWS = "accurate_rnd+full_chroma_int+full_chroma_inp"

ALPHA_SUFFIX = "__alpha.mkv"
ALPHA_CRF = 18      # 8-bit grey x264: 66 KB per 161 frames at 512², mean |Δα| 0.0017, IoU@0.5 0.9996 against the float matte


def save_zst(arr: np.ndarray, path: str | Path, level: int = DEFAULT_LEVEL) -> Path:
    import zstandard as zstd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    # Via a temp name: a killed job must not leave a truncated file that `exists()` calls cached.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(zstd.ZstdCompressor(level=level, threads=-1).compress(buf.getvalue()))
    tmp.replace(path)
    return path


def load_zst(path: str | Path) -> np.ndarray:
    import zstandard as zstd

    raw = zstd.ZstdDecompressor().stream_reader(Path(path).open("rb"))
    return np.load(io.BytesIO(raw.read()), allow_pickle=False)


def save_video(arr: np.ndarray, path: str | Path, crf: int = VIDEO_CRF, fps: float = 25.0,
               real_frames: int | None = None) -> Path:
    """RGB uint8 ``[T, H, W, 3]`` -> x264 4:4:4 Matroska; ``real_frames`` rides along as a container tag."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t, h, w, _ = arr.shape
    tmp = path.with_name(path.name + ".tmp")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-an", "-sws_flags", _SWS, "-c:v", "libx264", "-preset", "slower",
           "-crf", str(crf), "-pix_fmt", "yuv444p",
           "-metadata", f"real_frames={t if real_frames is None else int(real_frames)}",
           "-f", "matroska", str(tmp)]
    subprocess.run(cmd, input=np.ascontiguousarray(arr).tobytes(), check=True)
    tmp.replace(path)
    return path


def save_alpha(alpha: np.ndarray, path: str | Path, crf: int = ALPHA_CRF, fps: float = 25.0,
               real_frames: int | None = None) -> Path:
    """The soft matte ``[T, H, W]`` in 0..1 -> 8-bit grey x264 Matroska (``ALPHA_SUFFIX`` beside the cutout)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.clip(np.rint(np.asarray(alpha, np.float32) * 255), 0, 255).astype(np.uint8)
    t, h, w = u8.shape
    tmp = path.with_name(path.name + ".tmp")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slower", "-crf", str(crf),
           "-pix_fmt", "gray", "-metadata", f"real_frames={t if real_frames is None else int(real_frames)}",
           "-f", "matroska", str(tmp)]
    subprocess.run(cmd, input=np.ascontiguousarray(u8).tobytes(), check=True)
    tmp.replace(path)
    return path


def load_alpha(path: str | Path) -> tuple[np.ndarray, int | None]:
    """``(alpha [T, H, W] float32 in 0..1, real_frames tag or None)``."""
    h, w, tags = probe_video(path)
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    real = tags.get("real_frames")
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32) / 255, (int(real) if real is not None else None)


def probe_video(path: str | Path) -> tuple[int, int, dict[str, str]]:
    """``(height, width, container tags)`` with tag names lower-cased (Matroska upper-cases them)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format_tags",
         "-of", "json", str(path)], capture_output=True, check=True).stdout
    info = json.loads(probe)
    tags = {k.lower(): v for k, v in (info.get("format", {}).get("tags") or {}).items()}
    return int(info["streams"][0]["height"]), int(info["streams"][0]["width"]), tags


def load_video(path: str | Path) -> tuple[np.ndarray, int | None]:
    """``(frames [T, H, W, 3] uint8, real_frames tag or None)``."""
    h, w, tags = probe_video(path)
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path), "-sws_flags", _SWS,
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    real = tags.get("real_frames")
    return arr, (int(real) if real is not None else None)
