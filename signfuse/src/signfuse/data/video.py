from __future__ import annotations

from pathlib import Path

import torch


def video_num_frames(path: str | Path) -> int:
    """Total frame count of a video (decord ``len``; no frames decoded)."""
    import decord  # type: ignore

    return len(decord.VideoReader(str(path), num_threads=1))


def _crop_padded(
    frames: torch.Tensor, crop: tuple[int, int, int, int], pad_color: tuple[int, int, int]
) -> torch.Tensor:
    """Crop ``[T,C,H,W]`` to ``(x0,y0,x1,y1)``, filling any out-of-frame part with ``pad_color``."""
    x0, y0, x1, y1 = (int(v) for v in crop)
    _, _, h, w = frames.shape
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return frames[:, :, y0:y1, x0:x1]

    fill = torch.tensor(pad_color, dtype=frames.dtype).view(1, -1, 1, 1) / 255.0
    out = fill.expand(frames.shape[0], -1, y1 - y0, x1 - x0).clone()
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[:, :, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frames[:, :, sy0:sy1, sx0:sx1]
    return out


def square_pads(h: int, w: int) -> tuple[int, int]:
    """Top and left offsets placing an ``h`` x ``w`` frame in a ``max(h, w)`` square.

    A height shortfall all goes on top (the frame sits on the bottom edge); a width shortfall is split evenly.
    """
    side = max(h, w)
    return side - h, (side - w) // 2


def _pad_square(frames: torch.Tensor, colour: tuple[int, int, int]) -> torch.Tensor:
    """Pad ``[T,C,H,W]`` out to a square of ``colour``; a no-op on frames that already are one."""
    _, _, h, w = frames.shape
    if h == w:
        return frames
    top, left = square_pads(h, w)
    side = max(h, w)
    fill = torch.tensor(colour, dtype=frames.dtype).view(1, -1, 1, 1) / 255.0
    out = fill.expand(frames.shape[0], -1, side, side).clone()
    out[:, :, top:top + h, left:left + w] = frames
    return out


def distinct_indices(vr, first: int, n: int) -> list[int]:
    """File frames from ``first`` on, skipping copies of the previous frame, until ``n`` are found (fewer at
    the file's end). Copies are judged at 160x90 grey by :func:`signfuse.data.source_index.repeats`, the rule
    ``scripts/measure_content_fps.py`` measured the video with."""
    import torch.nn.functional as F

    from .source_index import repeats

    total = len(vr)
    first = max(0, min(first, total - 1))
    keep: list[int] = []
    end = first
    while len(keep) < n and end < total:
        # 30/24 more file frames than content frames, plus a margin; extend if a scene runs slower
        stop = min(total, end + max(8, round((n - len(keep)) * 1.3) + 6))
        idx = list(range(max(first, end - 3), stop))  # 3 frames of context so the rule sees neighbours
        g = vr.get_batch(idx).to(torch.float32).mean(dim=3)[:, None]
        g = F.interpolate(g, size=(90, 160), mode="area")[:, 0]
        d = (g[1:] - g[:-1]).abs().mean(dim=(1, 2)).numpy()
        rep = repeats(d)
        for j, i in enumerate(idx):
            if i < end:
                continue
            if i == first or not rep[j - 1]:
                keep.append(i)
                if len(keep) == n:
                    break
        end = stop
    return keep


def clip_indices(path, total: int, fps: float, start_frame: int, end_frame: int, num_frames: int,
                 times: list[float] | None = None, indices: list[int] | None = None) -> list[int]:
    """The file frames :func:`read_clip` decodes (all but the ``skip_repeats`` case), for a file of ``total`` frames."""
    if indices is not None:  # pre-resolved frames (a clip store's ``idxs_rel``)
        idxs = [i for i in indices if 0 <= i < total]
        if not idxs:
            raise ValueError(f"none of the {len(indices)} requested indices exist in {path}")
    elif times is not None:
        # Frames numbered in another timeline (a track segment). The file's own rate is the only
        # correct divisor: a re-encode at a different fps makes the annotation's rate wrong.
        idxs = [i for i in (round(t * fps) for t in times) if 0 <= i < total]
        if not idxs:
            raise ValueError(f"none of the {len(times)} requested times exist in {path}")
    else:
        end_frame = min(end_frame, total, start_frame + num_frames)
        if start_frame >= end_frame:
            raise ValueError(f"empty span [{start_frame}, {end_frame}) in {path}")
        idxs = list(range(start_frame, end_frame))
    return idxs


def video_rate(path: str | Path) -> tuple[float, int]:
    """``(average fps, frame count)`` from the container header (PyAV), what decord reports on these files."""
    import av

    with av.open(str(path)) as ct:
        st = ct.streams.video[0]
        return float(st.average_rate), int(st.frames)


def decode_frames(path: str | Path, idxs: list[int]):
    """RGB uint8 ``[len(idxs), H, W, 3]`` of these file frames (ascending) with PyAV: one seek, then decode forward.

    Frame ``i`` is the one at ``i / fps`` past the stream start, decord's numbering on a constant-rate file;
    ``None`` when the decoded frames do not follow that numbering (a variable-rate file): read it with decord.
    """
    import av
    import numpy as np

    with av.open(str(path)) as ct:
        st = ct.streams.video[0]
        st.thread_type = "AUTO"
        fps, tb = float(st.average_rate), st.time_base
        t0 = float(st.start_time * tb) if st.start_time is not None else 0.0
        want, got, last = set(idxs), {}, None
        ct.seek(int((idxs[0] / fps + t0) / tb), stream=st, backward=True)
        for fr in ct.decode(st):
            i = round((float(fr.pts * tb) - t0) * fps)
            if last is not None and i != last + 1:
                return None
            last = i
            if i in want:
                got[i] = fr.to_ndarray(format="rgb24")
            if i >= idxs[-1]:
                break
    return np.stack([got[i] for i in idxs]) if len(got) == len(want) else None


def read_clip(
    path: str | Path,
    start_frame: int,
    end_frame: int,
    num_frames: int,
    resize: tuple[int, int] | None = None,
    crop: tuple[int, int, int, int] | None = None,
    pad_color: tuple[int, int, int] = (0, 0, 0),
    times: list[float] | None = None,
    crop_frac: tuple[float, float, float, float] | None = None,
    indices: list[int] | None = None,
    skip_repeats: bool = False,
) -> tuple[torch.Tensor, int]:
    """Decode a clip. With ``times`` and ``skip_repeats`` (a video whose copied frames come at no fixed step,
    e.g. 24 fps film in a 30 fps file), frames are read from the first time on and copies of the previous
    frame are skipped until ``len(times)`` distinct frames are in hand: :func:`distinct_indices`."""
    import decord  # type: ignore

    decord.bridge.set_bridge("torch")
    vr = decord.VideoReader(str(path), num_threads=1)
    if times is not None and skip_repeats and indices is None:
        idxs = distinct_indices(vr, round(times[0] * float(vr.get_avg_fps())), len(times))
    else:
        idxs = clip_indices(path, len(vr), float(vr.get_avg_fps()), start_frame, end_frame, num_frames, times, indices)

    frames = vr.get_batch(idxs).to(torch.float32) / 255.0
    frames = frames.permute(0, 3, 1, 2).contiguous()

    if crop_frac is not None:  # fractions of the frame the box was measured in, so any rendition
        _, _, h, w = frames.shape
        box = (max(0, round(crop_frac[0] * w)), max(0, round(crop_frac[1] * h)),
               min(w, round(crop_frac[2] * w)), min(h, round(crop_frac[3] * h)))
        # The track box only; the cutout pipeline squares it itself, before BiT, so that it knows
        # where the band is. This fallback has no pipeline, so it squares here.
        frames = _crop_padded(frames, box, pad_color)
        if resize is not None:
            frames = _pad_square(frames, pad_color)
    elif crop is not None:  # source pixels, applied before resize: (x0, y0, x1, y1)
        frames = _crop_padded(frames, crop, pad_color)

    if resize is not None and tuple(frames.shape[-2:]) != tuple(resize):
        frames = torch.nn.functional.interpolate(
            frames, size=resize, mode="bilinear", align_corners=False
        )

    n_real = int(frames.shape[0])
    if n_real < num_frames:
        pad = torch.zeros(num_frames - n_real, *frames.shape[1:], dtype=frames.dtype)
        frames = torch.cat([frames, pad], dim=0)
    return frames, n_real
