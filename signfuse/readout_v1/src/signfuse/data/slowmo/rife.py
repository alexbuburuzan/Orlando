"""``rife`` strategy — learned coarse-to-fine flow + fusion mask (ECCV2022-RIFE).

Midpoint-only, so higher factors bisect recursively (powers of 2). Wraps the non-vendored cloned
repo and its ``flownet.pkl`` (``weights_dir`` = the ``train_log`` folder); GPU required.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np

from ...utils.paths import resolve_path

RIFE_DEFAULT_REPO = "slow_motion/ECCV2022-RIFE"
RIFE_DEFAULT_WEIGHTS = "checkpoints/rife_models/train_log"


@dataclass
class RIFEConfig:
    repo_dir: str = RIFE_DEFAULT_REPO
    weights_dir: str = RIFE_DEFAULT_WEIGHTS  # dir containing flownet.pkl
    scale: float = 1.0  # <1 for 4k (0.5); >1 rarely useful


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _make_inference(model, i0, i1, n: int, scale: float) -> list:
    """Recursive midpoint bisection: ``n = 2^k - 1`` intermediates, ordered t=1/(n+1)..n/(n+1)."""
    middle = model.inference(i0, i1, scale)
    if n == 1:
        return [middle]
    first = _make_inference(model, i0, middle, n // 2, scale)
    second = _make_inference(model, middle, i1, n // 2, scale)
    return [*first, middle, *second] if n % 2 else [*first, *second]


@dataclass
class RIFEInterpolator:
    """Learned (ECCV2022-RIFE) frame interpolator."""

    cfg: RIFEConfig = field(default_factory=RIFEConfig)
    name: str = "rife"
    _model: object = field(default=None, repr=False)

    def _load(self):
        repo_dir = str(resolve_path(self.cfg.repo_dir))
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from model.RIFE import Model

        model = Model()
        model.load_model(str(resolve_path(self.cfg.weights_dir)), -1)
        model.eval()
        model.device()
        self._model = model
        return model

    def interpolate(
        self, frames: list[np.ndarray], factor: int = 2, fps: float = 25.0
    ) -> list[np.ndarray]:
        """Return ``factor * (len(frames) - 1) + 1`` frames. ``fps`` unused. Factor must be 2^k."""
        if factor < 2 or len(frames) < 2:
            return [f.copy() for f in frames]
        if not _is_pow2(factor):
            raise ValueError(f"rife supports power-of-2 factors (2, 4, 8, ...), got {factor}")

        import torch
        import torch.nn.functional as F

        model = self._model or self._load()
        device = next(model.flownet.parameters()).device
        h, w = frames[0].shape[:2]
        tmp = max(32, int(32 / self.cfg.scale))
        ph = ((h - 1) // tmp + 1) * tmp
        pw = ((w - 1) // tmp + 1) * tmp
        pad = (0, pw - w, 0, ph - h)

        def to_tensor(fr: np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(fr.transpose(2, 0, 1))).to(device).float() / 255.0
            return F.pad(t.unsqueeze(0), pad)

        tensors = [to_tensor(f) for f in frames]
        out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(len(frames) - 1):
                out.append(frames[i])
                for mid in _make_inference(model, tensors[i], tensors[i + 1], factor - 1, self.cfg.scale):
                    arr = (mid[0].clamp(0, 1) * 255.0).byte().cpu().numpy().transpose(1, 2, 0)[:h, :w]
                    out.append(np.ascontiguousarray(arr))
        out.append(frames[-1])
        return out

    def debug_pairs(
        self, frames: list[np.ndarray], timestep: float = 0.5
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per-consecutive-pair ``(flow img0->t, fusion mask)`` at ``timestep`` for diagnostics.

        Finest-scale flow in px; ``mask~1`` means the output pixel is taken from frame0.
        """
        import torch
        import torch.nn.functional as F

        if len(frames) < 2:
            return []
        model = self._model or self._load()
        device = next(model.flownet.parameters()).device
        h, w = frames[0].shape[:2]
        tmp = max(32, int(32 / self.cfg.scale))
        ph = ((h - 1) // tmp + 1) * tmp
        pw = ((w - 1) // tmp + 1) * tmp
        pad = (0, pw - w, 0, ph - h)
        scale_list = [4.0 / self.cfg.scale, 2.0 / self.cfg.scale, 1.0 / self.cfg.scale]

        def to_tensor(fr: np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(fr.transpose(2, 0, 1))).to(device).float() / 255.0
            return F.pad(t.unsqueeze(0), pad)

        out: list[tuple[np.ndarray, np.ndarray]] = []
        with torch.no_grad():
            for i in range(len(frames) - 1):
                imgs = torch.cat((to_tensor(frames[i]), to_tensor(frames[i + 1])), 1)
                flow_list, mask, *_ = model.flownet(imgs, scale_list, timestep=timestep)
                flow = flow_list[2][0, :2].cpu().numpy().transpose(1, 2, 0)[:h, :w]
                m = mask[0, 0].cpu().numpy()[:h, :w]
                out.append((np.ascontiguousarray(flow), np.ascontiguousarray(m)))
        return out
