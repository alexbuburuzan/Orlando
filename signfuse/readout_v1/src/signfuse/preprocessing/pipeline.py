"""The signer-cutout pipeline: scale -> slowmo -> matting -> bystander filter -> re-matte -> composite.

Holds the two resident GPU workers, so build one and reuse it across clips. CUDA is initialised
lazily inside :meth:`CutoutPipeline.run`, so any DataLoader over this must use ``num_workers=0``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..data.slowmo import build_interpolator
from ..data.video import square_pads
from . import segment as S
from .background import choose_background
from .colours import pick_colour

_LOG = logging.getLogger(__name__)

# Alpha area below this is a collapsed matte, not a signer: real frames measure 0.19 (letterboxed
# 640x640, the tightest framing in bsldict) to ~0.3, a frame with no person ~0.
MIN_SIGNER_AREA = 0.10

PAD_COLOUR = (0, 0, 0)  # squaring band before the matte; the composite paints over it


@dataclass
class CutoutConfig:
    """Every choice baked into a cached array — change one and the cache leaf is invalid."""

    resolution: int = 512               # long side before slowmo, and the square output
    source_bg: bool = False             # keep a clean source background's own colour
    factor: int = 2                     # slowmo factor; source_frames * factor - 1 = window length
    slowmo: str = "bit"
    fps: float = 25.0
    matting_res: tuple[int, int] = (512, 512)
    expand: float = 0.10                # dilation of the signer mask before intersecting the matte
    bystander: bool = True
    rematte: bool = True
    device: str = "cuda:0"
    matting: S.MattingConfig = field(default_factory=S.MattingConfig)


def scale_long_side(frames: list[np.ndarray], target: int) -> list[np.ndarray]:
    """Isotropic — the aspect ratio must survive intact into BiT.

    The long side, so a non-square crop still fits the ``target`` square it is padded out to; on a
    square frame this is the short side too.
    """
    h, w = frames[0].shape[:2]
    s = target / max(h, w)
    size = (int(round(w * s)), int(round(h * s)))
    if size == (w, h):
        return frames
    return [cv2.resize(f, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            for f in frames]


def pad_square(frames: list[np.ndarray],
               colour: tuple[int, int, int]) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """Pad out to a square of ``colour``, with the content box it was placed in.

    Done before BiT and the matte so every clip is one shape: batching survives, and a flat band
    troubles neither model. The colour never reaches the output — the composite paints it over.
    """
    h, w = frames[0].shape[:2]
    if h == w:
        return frames, (0, 0, h, w)
    top, left = square_pads(h, w)
    side = max(h, w)
    out = []
    for f in frames:
        canvas = np.full((side, side, 3), colour, np.uint8)
        canvas[top:top + h, left:left + w] = f
        out.append(canvas)
    return out, (top, left, h, w)


def write_frames(frames: list[np.ndarray], path: Path, fps: float) -> Path:
    """RGB uint8 frames through the repo's h264 writer, so players can decode them."""
    import torch

    from ..viz.tensor_video import write_video

    arr = np.stack(frames).transpose(0, 3, 1, 2)
    return write_video(torch.from_numpy(arr).float() / 255.0, path, fps)


def dump_frames(frames: list[np.ndarray], path: Path) -> Path:
    """Hand frames to the matting worker, which runs in its own env and so can only take a file.

    Lossless: h264 would have sapiens matte its own compression artefacts, and its even-side
    padding would return an alpha larger than the frames it belongs to.
    """
    np.save(path, np.stack(frames))
    return path


def composite(frames: list[np.ndarray], alpha: np.ndarray,
              colour: tuple[int, int, int]) -> list[np.ndarray]:
    """Paint outside the matte ``colour``. No feather — the alpha is already soft.

    Rounded, not truncated: sapiens leaves ~1e-7 alpha on the background, so truncation painted it
    a level below ``colour`` everywhere.
    """
    bg = np.array(colour, np.float32)
    return [np.rint((f * a[..., None] + bg * (1 - a[..., None])).clip(0, 255)).astype(np.uint8)
            for f, a in zip(frames, alpha)]


class CutoutPipeline:
    """Frames in, cutout frames out. The sapiens/rf-detr workers stay resident across clips."""

    def __init__(self, cfg: CutoutConfig | None = None, scratch: Path | None = None) -> None:
        self.cfg = cfg or CutoutConfig()
        self.scratch = Path(scratch) if scratch else Path.cwd() / ".cutout_work"
        self.scratch.mkdir(parents=True, exist_ok=True)
        matting_cfg = S.MattingConfig(**{**self.cfg.matting.__dict__,
                                         "res": tuple(self.cfg.matting_res),
                                         "device": self.cfg.device})
        self._matting = S.MattingWorker(matting_cfg)
        self._interp = None  # cached across clips: a fresh build reloads the checkpoint (~2 s/clip)
        self._bystander = (S.BystanderFilter(S.BystanderConfig(expand=self.cfg.expand,
                                                              device=self.cfg.device))
                           if self.cfg.bystander else None)

    def _rematte(self, frames: list[np.ndarray], alpha: np.ndarray, touched: list[int],
                 colour: tuple[int, int, int], name: str) -> tuple[list[np.ndarray], np.ndarray]:
        """Paint the bystander out, matte those frames again, splice back."""
        cleaned = composite([frames[t] for t in touched], alpha[touched], colour)
        sub = self.scratch / f"{name}__rematte.npy"
        npz = self.scratch / f"{name}__rematte.npz"
        dump_frames(cleaned, sub)
        try:
            alpha2 = self._matting.alpha(sub, npz)
        finally:
            sub.unlink(missing_ok=True)
            npz.unlink(missing_ok=True)

        frames = list(frames)
        for i, t in enumerate(touched):
            frames[t] = cleaned[i]      # the composite must use the frames the alpha was cut from
            alpha[t] = alpha2[i]
        return frames, alpha

    def matte(self, frames: list[np.ndarray], clip_id: str,
              colour: tuple[str, tuple[int, int, int]] | None = None,
              content: tuple[int, int, int, int] | None = None,
              source_bg: bool | None = None,
              ) -> tuple[np.ndarray, list[np.ndarray], tuple[int, int, int], dict]:
        """Alpha for already-scaled, already-interpolated frames, plus this clip's colour.

        ``colour`` overrides the palette pick, so a clean source background can keep its own.
        ``source_bg`` overrides the config per clip — a mixture holds both policies.
        """
        name = str(clip_id).replace("/", "_")
        rec: dict = {}
        src = dump_frames(frames, self.scratch / f"{name}.npy")
        try:
            alpha = self._matting.alpha(src, self.scratch / f"{name}.npz")
        finally:
            src.unlink(missing_ok=True)
            (self.scratch / f"{name}.npz").unlink(missing_ok=True)

        source_bg = self.cfg.source_bg if source_bg is None else source_bg
        if colour is None and source_bg:
            # Which pixels are background is the matte's answer, not a guess at where the signer is
            # not — and it is read before the re-matte paints anything of ours into the frames.
            k = int(alpha.reshape(len(alpha), -1).mean(axis=1).argmax())
            src_name, rgb, clutter = choose_background(clip_id, frames[k], alpha[k], content)
            colour, rec["clutter"] = (src_name, rgb), round(clutter, 4)
        colour_name, colour = colour if colour is not None else pick_colour(clip_id)
        if self._bystander is not None:
            alpha, touched = self._bystander.apply(frames, alpha, colour)
            rec["frames_filtered"] = len(touched)
            if touched and self.cfg.rematte:
                frames, alpha = self._rematte(frames, alpha, touched, colour, name)
        rec["bg_colour"], rec["bg_rgb"] = colour_name, list(colour)
        return alpha, frames, colour, rec

    def run(self, frames: list[np.ndarray], clip_id: str, factor: int | None = None,
            colour: tuple[str, tuple[int, int, int]] | None = None,
            target_len: int | None = None,
            source_bg: bool | None = None) -> tuple[list[np.ndarray], dict]:
        """Raw RGB uint8 source frames -> cutout frames, with a stats record.

        ``factor`` and ``source_bg`` override the config per clip — a mixture holds components at
        different speeds and background policies. ``target_len`` is the window the result is held
        out to, as the very last step.
        """
        factor = self.cfg.factor if factor is None else factor
        rec: dict = {"source_frames": len(frames), "source_size": list(frames[0].shape[:2])}
        frames = scale_long_side(frames, self.cfg.resolution)
        rec["scaled_size"] = list(frames[0].shape[:2])
        frames, content = pad_square(frames, PAD_COLOUR)
        rec["content_box"] = list(content)
        if factor > 1:
            if self._interp is None:
                self._interp = build_interpolator(self.cfg.slowmo)
            frames = self._interp.interpolate(frames, factor=factor, fps=self.cfg.fps)
        rec["frames"] = len(frames)

        alpha, frames, colour, matte_rec = self.matte(frames, clip_id, colour, content, source_bg)
        rec.update(matte_rec)
        rec["alpha_mean"] = float(alpha.mean())
        rec["soft_frac"] = float(((alpha > 0.02) & (alpha < 0.98)).mean())
        cut = composite(frames, alpha, colour)   # the band is alpha 0, so it becomes ``colour``
        rec["output_size"] = list(cut[0].shape[:2])
        return self.trim_and_hold(cut, alpha, clip_id, target_len, rec), rec

    def trim_and_hold(self, cut: list[np.ndarray], alpha: np.ndarray, clip_id: str,
                      target_len: int | None, rec: dict) -> list[np.ndarray]:
        """Drop frames the matte found no signer in, then hold the closing pose out to the window."""
        area = (alpha > 0.5).reshape(len(alpha), -1).mean(axis=1)
        present = np.flatnonzero(area >= MIN_SIGNER_AREA)
        rec["empty_frames"] = [int(t) for t in np.flatnonzero(area < MIN_SIGNER_AREA)]
        if not len(present):
            raise RuntimeError(f"{clip_id}: the matte found no signer in any of {len(alpha)} frames")
        lo, hi = int(present[0]), int(present[-1]) + 1
        if len(present) < hi - lo:
            # Interior dropouts would desync the sign, so they stay and are reported, not cut.
            _LOG.warning("%s: %d signer-free frames inside the clip", clip_id,
                         hi - lo - len(present))
        if lo:
            # The caption's frame numbers were fixed at enumeration and do not know about this.
            _LOG.warning("%s: trimmed %d leading signer-free frames", clip_id, lo)
        out = cut[lo:hi][:target_len] if target_len else cut[lo:hi]
        rec["lead_trim"], rec["real_frames"] = lo, len(out)
        if target_len:
            out = out + [out[-1]] * (target_len - len(out))
        return out

    def close(self) -> None:
        self._matting.close()
        if self._bystander is not None:
            self._bystander.close()
