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

    Vertical shortfall sits at the top, so the signer stays bottom-anchored; horizontal is split.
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
) -> tuple[torch.Tensor, int]:
    import decord  # type: ignore

    decord.bridge.set_bridge("torch")
    vr = decord.VideoReader(str(path), num_threads=1)
    total = len(vr)
    if indices is not None:  # pre-resolved frames (a clip store's ``idxs_rel``)
        idxs = [i for i in indices if 0 <= i < total]
        if not idxs:
            raise ValueError(f"none of the {len(indices)} requested indices exist in {path}")
    elif times is not None:
        # Frames numbered in another timeline (a track segment). The file's own rate is the only
        # correct divisor: a re-encode at a different fps makes the annotation's rate wrong.
        fps = float(vr.get_avg_fps())
        idxs = [i for i in (round(t * fps) for t in times) if 0 <= i < total]
        if not idxs:
            raise ValueError(f"none of the {len(times)} requested times exist in {path}")
    else:
        end_frame = min(end_frame, total, start_frame + num_frames)
        if start_frame >= end_frame:
            raise ValueError(f"empty span [{start_frame}, {end_frame}) in {path}")
        idxs = list(range(start_frame, end_frame))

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
