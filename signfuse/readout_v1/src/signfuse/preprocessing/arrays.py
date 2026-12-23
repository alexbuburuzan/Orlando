"""zstd-compressed ``.npy`` — the archival cutout format; the payload carries its own dtype/shape."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

SUFFIX = ".npy.zst"
DEFAULT_LEVEL = 3   # 9 saves a further 14% for 2.5x the write cost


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
