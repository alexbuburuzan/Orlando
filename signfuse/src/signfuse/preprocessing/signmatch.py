"""SignMatch vectors per spotting, written beside each cutout so the drop rule is a post-processing step.

Nothing is decided here: ``scripts/signmatch_flags.py`` scores the sidecars against a dictionary and a group file,
which can change after the cut. Four 512-d vectors per spotting: two 32-frame fits (``edge``: the spotting's own
interval at 25 fps, first and last frames repeated out to 32; ``ctx``: 32 consecutive 25 fps frames centred on it,
the fit that reproduces the spotting CSV's score best), each on the raw crop and on the cutout.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.paths import resolve_path

WINDOW, SIZE, RATE = 32, 224, 25.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FITS = ("edge", "ctx")


@dataclass
class SignMatchConfig:
    checkpoint: str = "checkpoints/signmatch_oxford/signmatch_rgb.pt"
    src: str = "third_party/signmatch_oxford"
    device: str = "cuda:0"


def square224(frames) -> np.ndarray:
    """Each frame letterboxed to a square and resized to 224: SignMatch's own framing of a dictionary clip."""
    import cv2

    out = []
    for f in frames:
        h, w = f.shape[:2]
        s = max(h, w)
        c = np.zeros((s, s, 3), np.uint8)
        c[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = f
        out.append(cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def edge_indices(a: int, b: int, step: float) -> np.ndarray:
    """Source indices of the span ``[a, b]`` resampled to 25 fps, centre-cropped or edge-repeated to 32."""
    idx = np.round(np.linspace(a, b, max(1, round((b - a + 1) * step * RATE)))).astype(int)
    n = len(idx)
    if n > WINDOW:
        s = (n - WINDOW) // 2
        idx = idx[s:s + WINDOW]
    left = max(WINDOW - n, 0) // 2
    return np.array([idx[0]] * left + list(idx) + [idx[-1]] * (max(WINDOW - n, 0) - left))


def ctx_indices(a: int, b: int, step: float, n_frames: int) -> np.ndarray:
    """Source indices of 32 consecutive 25 fps frames centred on ``[a, b]``, clamped to the window."""
    t = (a + b) / 2 + (np.arange(WINDOW) - 15.5) / RATE / step
    return np.clip(np.round(t).astype(int), 0, n_frames - 1)


class SignMatchEmbedder:
    """Embeds the spottings of a window on its raw crop and its cutout; the model loads on first use."""

    def __init__(self, cfg: SignMatchConfig | None = None) -> None:
        self.cfg = cfg or SignMatchConfig()
        self._model = None

    def _load(self):
        if self._model is None:
            src = str(Path(self.cfg.src).expanduser())
            if src not in sys.path:
                sys.path.insert(0, src)
            from signmatch import SignMatch

            self._model = SignMatch.from_checkpoint(resolve_path(self.cfg.checkpoint), self.cfg.device)
        return self._model

    def embed(self, raw: list[np.ndarray], cut: list[np.ndarray], spots: list[dict], step: float,
              speed: int, lead_trim: int, real_frames: int) -> dict:
        """``raw``: the window's source frames (the crop the dataset frames); ``cut``: the pipeline's output frames,
        ``speed`` per source frame, ``lead_trim`` of them dropped, ``real_frames`` before the held tail. ``spots``
        are the clip's ``extra["spots"]`` (source-frame spans). Arrays keyed by ``<fit>_<raw|cut>`` ``[N, 512]``
        float16 plus ``label``, ``start``, ``end``, ``target``, ``csv_score``, ``n25``; empty arrays with no spot.
        """
        import torch

        spans = []
        for s in spots or []:
            a, b = max(0, int(s["start"])), min(len(raw) - 1, int(s["end"]))
            if b >= a:
                spans.append((s, a, b))
        out = {"label": np.array([str(s["gloss"]) for s, _, _ in spans]),
               "start": np.array([a for _, a, _ in spans], np.int32), "end": np.array([b for _, _, b in spans], np.int32),
               "target": np.array([bool(s.get("target", True)) for s, _, _ in spans]),
               "csv_score": np.array([float(s.get("score") if s.get("score") is not None else np.nan) for s, _, _ in spans], np.float32),
               "n25": np.array([max(1, round((b - a + 1) * step * RATE)) for _, a, b in spans], np.int32),
               "step": np.float32(step), "speed": np.int32(speed), "lead_trim": np.int32(lead_trim),
               "real_frames": np.int32(real_frames)}
        for fit in FITS:
            for side in ("raw", "cut"):
                out[f"{fit}_{side}"] = np.zeros((len(spans), 512), np.float16)
        if not spans:
            return out
        raw224 = square224(raw)
        to_cut = np.clip(np.arange(len(raw)) * speed - lead_trim, 0, real_frames - 1)
        cut224 = square224([cut[j] for j in to_cut])     # the cutout on the source timeline, one frame per source frame
        clips = []
        for _, a, b in spans:
            for idx in (edge_indices(a, b, step), ctx_indices(a, b, step, len(raw))):
                for frames in (raw224, cut224):
                    x = (frames[idx].astype(np.float32) / 255 - MEAN) / STD
                    clips.append(torch.from_numpy(x).permute(3, 0, 1, 2))
        q = self._load().encode_continuous(torch.stack(clips).to(self.cfg.device)).cpu().numpy().astype(np.float16)
        q = q.reshape(len(spans), len(FITS), 2, -1)
        for i, fit in enumerate(FITS):
            out[f"{fit}_raw"], out[f"{fit}_cut"] = q[:, i, 0], q[:, i, 1]
        return out

    def close(self) -> None:
        self._model = None


def save_sidecar(data: dict, path: str | Path) -> Path:
    """``embed``'s arrays as one compressed npz, via a temp name like every other cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)
    return path


def load_sidecar(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
