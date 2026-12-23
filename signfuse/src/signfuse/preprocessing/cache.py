"""The cutout cache: one array (or near-lossless video) per clip, sharded by video id, filled on miss.

The background colour is in the filename and picked from the matte, so a lookup is one glob per
video directory — no index. Each array is written with an mp4 preview beside it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

from ..data.schema import SignClip
from ..utils.paths import resolve_path
from .arrays import (ALPHA_SUFFIX, SUFFIX, VIDEO_SUFFIX, load_video, load_zst, probe_video, save_alpha, save_video,
                     save_zst)

SUFFIXES = (SUFFIX, VIDEO_SUFFIX)
FORMAT_SUFFIX = {"array": SUFFIX, "video": VIDEO_SUFFIX}
SIGNMATCH_SUFFIX = "__signmatch.npz"
FACE_SUFFIX = "__face.npz"
_WINDOW_KEY = re.compile(r"^(?P<video>.+)_(?P<start>\d{8})_(?P<end>\d{8})$")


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


def _stem(name: str) -> str:
    for s in SUFFIXES:
        if name.endswith(s):
            return name[: -len(s)]
    return Path(name).stem


def is_cutout(name: str) -> bool:
    """A cutout payload, not the alpha stream or SignMatch sidecar that share its key."""
    return name.endswith(SUFFIXES) and not name.endswith(ALPHA_SUFFIX)


def alpha_path(cutout: str | Path) -> Path:
    """``<clip>__alpha.mkv`` beside ``<clip>__<colour>.npy.zst`` / ``.mkv``: the soft matte of that cutout."""
    cutout = Path(cutout)
    return cutout.with_name(_stem(cutout.name).rsplit("__", 1)[0] + ALPHA_SUFFIX)


def signmatch_path(cutout: str | Path) -> Path:
    """``<clip>__signmatch.npz`` beside the cutout: SignMatch vectors per spotting (``preprocessing.signmatch``)."""
    cutout = Path(cutout)
    return cutout.with_name(_stem(cutout.name).rsplit("__", 1)[0] + SIGNMATCH_SUFFIX)


def face_path(cutout: str | Path) -> Path:
    """``<clip>__face.npz`` beside the cutout: the signer's InsightFace rows and mean ArcFace vector (``faces.signer_faces``)."""
    cutout = Path(cutout)
    return cutout.with_name(_stem(cutout.name).rsplit("__", 1)[0] + FACE_SUFFIX)


def cutout_path(root: str | Path, dataset: str, video_id: str, clip_id: str,
                colour_name: str, fmt: str = "array") -> Path:
    """``<root>/<dataset>/<video_id>/<clip_id>__<colour>.npy.zst`` (``fmt="video"``: ``.mkv``), sharded so
    no directory holds 100k+."""
    return cutout_dir(root, dataset, video_id) / f"{str(clip_id).replace('/', '_')}__{colour_name}{FORMAT_SUFFIX[fmt]}"


def find_cutout(root: str | Path, dataset: str, video_id: str, clip_id: str, covering: bool = True) -> Path | None:
    """The cached entry whatever colour or format it carries, or ``None``. ``covering`` also accepts a longer
    cutout of the same window start, whose leading frames are this window's."""
    stem = str(clip_id).replace("/", "_")
    found = sorted(p for s in SUFFIXES for p in cutout_dir(root, dataset, video_id).glob(f"{stem}__*{s}") if is_cutout(p.name))
    if found:
        return found[0]
    return covering_cutout(root, dataset, video_id, clip_id) if covering else None


def covering_cutout(root: str | Path, dataset: str, video_id: str, clip_id: str) -> Path | None:
    """The shortest cached cutout that starts where window key ``<video>_<start>_<end>`` starts and ends at or
    past its end (a longer window of the same start); ``None`` for keys of another shape."""
    m = _WINDOW_KEY.match(str(clip_id).replace("/", "_"))
    if m is None:
        return None
    end = int(m["end"])
    hits = []
    for s in SUFFIXES:
        for p in cutout_dir(root, dataset, video_id).glob(f"{m['video']}_{m['start']}_*{s}"):
            if not is_cutout(p.name):
                continue
            mm = _WINDOW_KEY.match(_stem(p.name).rsplit("__", 1)[0])
            if mm is not None and int(mm["end"]) >= end:
                hits.append((int(mm["end"]), p))
    return min(hits)[1] if hits else None


def remove_cutout(path: str | Path) -> None:
    """Delete a cache entry with its alpha stream, SignMatch and face sidecars and, for an array, the mp4 preview."""
    path = Path(path)
    path.unlink(missing_ok=True)
    if not path.name.endswith(VIDEO_SUFFIX):
        preview_path(path).unlink(missing_ok=True)
    alpha_path(path).unlink(missing_ok=True)
    signmatch_path(path).unlink(missing_ok=True)
    face_path(path).unlink(missing_ok=True)


def cached_video_ids(root: str | Path, dataset: str) -> set[str]:
    """Video ids with a cache directory under ``<root>/<dataset>/``; empty when the tree is absent."""
    tree = resolve_path(root) / str(dataset)
    return {p.name for p in tree.iterdir() if p.is_dir()} if tree.is_dir() else set()


def cached_keys(root: str | Path, dataset: str) -> set[str]:
    """Every cutout key cached under ``<root>/<dataset>/``, whatever colour it carries: one listing, no per-clip stat."""
    tree = resolve_path(root) / str(dataset)
    if not tree.is_dir():
        return set()
    keys: set[str] = set()
    for video in os.scandir(tree):
        if video.is_dir():
            for entry in os.scandir(video.path):
                if is_cutout(entry.name):
                    keys.add(_stem(entry.name).rsplit("__", 1)[0])
    return keys


def cutout_colour(path: str | Path) -> str:
    """The colour name baked into a cache entry's file name, ``<clip>__<colour>.npy.zst``."""
    return _stem(Path(path).name).rsplit("__", 1)[1]


def load_cutout(path: str | Path, shape: tuple[int, int, int, int]) -> np.ndarray:
    """Read a cached cutout, refusing one whose geometry doesn't match the config's."""
    path = Path(path)
    arr = load_video(path)[0] if path.name.endswith(VIDEO_SUFFIX) else load_zst(path)
    if arr.shape[0] > shape[0] and arr.shape[1:] == shape[1:]:
        arr = arr[: shape[0]]  # a longer cutout of the same start: its head is this window
    if arr.shape != shape:
        raise ValueError(
            f"cutout cache {path.name} is {arr.shape}, config wants {shape} — the leaf was "
            f"written under different geometry; encode to a new cutout.dir rather than mixing")
    return arr


def cutout_real_frames(path: str | Path, arr: np.ndarray) -> int:
    """Where the held tail begins: the video's tag (a lossy hold need not be byte-exact), else off the frames."""
    if Path(path).name.endswith(VIDEO_SUFFIX):
        real = probe_video(path)[2].get("real_frames")
        if real is not None:
            return min(int(real), len(arr))
    return held_tail_start(arr)


def preview_path(path: str | Path, preview_dir: str | Path | None = None) -> Path:
    """The mp4 twin of a cached array: same name, ``.mp4``, beside it unless ``preview_dir`` says else."""
    path = Path(path)
    return (resolve_path(preview_dir) if preview_dir else path.parent) / f"{_stem(path.name)}.mp4"


def save_cutout(arr: np.ndarray, path: str | Path, level: int = 3, fps: float = 25.0,
                preview_dir: str | Path | None = None, real_frames: int | None = None,
                alpha: np.ndarray | None = None) -> Path:
    """Write the cutout in the format ``path`` names, and its soft matte as ``alpha_path(path)`` when given (held and
    trimmed like the frames). An array gets its lossy mp4 preview after it lands, so a failed encode (no ffmpeg, say)
    costs the preview and not the ~22 s of GPU that produced the cutout. The matte lands first: the payload is what
    a resume counts as cached, so a job killed between the two re-cuts the clip instead of keeping it matte-less."""
    from .pipeline import write_frames  # lazy: pipeline pulls in the matting stack

    if alpha is not None:
        if len(alpha) != len(arr):
            raise ValueError(f"{Path(path).name}: {len(alpha)} alpha frames for {len(arr)} cutout frames")
        save_alpha(alpha, alpha_path(path), fps=fps, real_frames=real_frames)
    if Path(path).name.endswith(VIDEO_SUFFIX):
        return save_video(arr, path, fps=fps, real_frames=real_frames)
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
