"""The cutout cache: one zstd array per clip, sharded by video id, filled on miss.

The background colour is in the filename but derivable from the cutout key, so a lookup is one
``exists()`` — no globbing, no index. Each array is written with an mp4 preview beside it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.schema import SignClip
from ..utils.paths import resolve_path
from .arrays import SUFFIX, load_zst, save_zst
from .colours import pick_colour


def cutout_key(clip: SignClip) -> str:
    """What the cached array actually depends on — the window, not the spotting that asked for it.

    A windowed ``clip_id`` also carries its target spotting's span and label, so several packed
    spottings would each matte the same pixels under their own name.
    """
    return str(clip.extra.get("cutout_key") or clip.clip_id)


def cutout_dir(root: str | Path, dataset: str, video_id: str) -> Path:
    """``<root>/<dataset>/<video_id>/`` — one root for every corpus, so a mixture needs no merge.

    ``dataset`` is the registered config name (``youtube_asl``, ``bobsl``, ``bsldict``, …), which
    also keeps two corpora that share a gloss id from colliding.
    """
    return resolve_path(root) / str(dataset) / str(video_id)


def cutout_path(root: str | Path, dataset: str, video_id: str, clip_id: str,
                colour_name: str | None = None) -> Path:
    """``<root>/<dataset>/<video_id>/<clip_id>__<colour>.npy.zst``, sharded so no directory
    holds 100k+.

    ``colour_name`` is required for clips that keep their source background, whose colour is data
    dependent and so cannot be derived from the id.
    """
    if colour_name is None:
        colour_name, _ = pick_colour(clip_id)
    return cutout_dir(root, dataset, video_id) / f"{str(clip_id).replace('/', '_')}__{colour_name}{SUFFIX}"


def find_cutout(root: str | Path, dataset: str, video_id: str, clip_id: str) -> Path | None:
    """The cached entry whatever colour it carries, or ``None``. One ``exists()`` on the fast path;
    the glob is only for clips that kept their source background, whose colour is data dependent."""
    path = cutout_path(root, dataset, video_id, clip_id)
    if path.exists():
        return path
    stem = str(clip_id).replace("/", "_")
    found = sorted(cutout_dir(root, dataset, video_id).glob(f"{stem}__*{SUFFIX}"))
    return found[0] if found else None


def load_cutout(path: str | Path, shape: tuple[int, int, int, int]) -> np.ndarray:
    """Read a cached cutout, refusing one whose geometry doesn't match the config's."""
    arr = load_zst(path)
    if arr.shape != shape:
        raise ValueError(
            f"cutout cache {Path(path).name} is {arr.shape}, config wants {shape} — the leaf was "
            f"written under different geometry; encode to a new cutout.dir rather than mixing")
    return arr


def preview_path(path: str | Path, preview_dir: str | Path | None = None) -> Path:
    """The mp4 twin of a cached array: same name, ``.mp4``, beside it unless ``preview_dir`` says else."""
    path = Path(path)
    name = path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.stem
    return (resolve_path(preview_dir) if preview_dir else path.parent) / f"{name}.mp4"


def save_cutout(arr: np.ndarray, path: str | Path, level: int = 3, fps: float = 25.0,
                preview_dir: str | Path | None = None) -> Path:
    """Write the array, then its lossy mp4 preview. The array lands first, so a failed encode
    (no ffmpeg, say) costs the preview and not the ~22 s of GPU that produced the cutout."""
    from .pipeline import write_frames  # lazy: pipeline pulls in the matting stack

    out = save_zst(arr, path, level)
    write_frames(list(arr), preview_path(out, preview_dir), fps)
    return out


def held_tail_start(cutout: np.ndarray) -> int:
    """Real length of a cutout whose tail holds the closing pose.

    The hold is an exact copy, and two distinct matted frames never are — the background is
    bit-flat but the signer carries sensor noise — so equality recovers the boundary. A signer
    frozen at the very end would under-count, which only makes the loss mask conservative.
    """
    n = len(cutout)
    while n > 1 and np.array_equal(cutout[n - 2], cutout[-1]):
        n -= 1
    return n
