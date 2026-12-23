"""``bit`` strategy — Blur Interpolation Transformer (CVPR2023), a *deblur* interpolator.

Reconstructs sharp sub-frames within a blurred ``(prev, cur, next)`` triplet's centre exposure at
arbitrary ``t``, so any factor works and no frame passes through verbatim. GPU only, fp16 default.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np

from ...utils.paths import resolve_path
from ._runtime import autocast_ctx, chunked

BIT_DEFAULT_REPO = "slow_motion/BiT"
BIT_DEFAULT_CKPT = "slow_motion/BiT/checkpoints/bit++_rbi_adobe240_pretrain"


@dataclass
class BiTConfig:
    repo_dir: str = BIT_DEFAULT_REPO
    ckpt_dir: str = BIT_DEFAULT_CKPT  # dir holding cfg.yaml + latest.ckpt
    cfg_path: str | None = None  # override cfg.yaml location
    ckpt_path: str | None = None  # override latest.ckpt location
    batch_size: int = 0  # triplets per forward; <=0 = whole window (A100: 5.2s vs 6.9s at 8, <6 GiB peak)
    precision: str = "fp16"  # inference autocast: fp16 | bf16 | fp32


@dataclass
class BiTInterpolator:
    """Learned (CVPR2023-BiT) blur interpolator."""

    cfg: BiTConfig = field(default_factory=BiTConfig)
    name: str = "bit"
    _model: object = field(default=None, repr=False)

    def _load(self):
        import torch
        import yaml

        repo_dir = str(resolve_path(self.cfg.repo_dir))
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        import importlib

        ckpt_dir = resolve_path(self.cfg.ckpt_dir)
        cfg_path = resolve_path(self.cfg.cfg_path) if self.cfg.cfg_path else ckpt_dir / "cfg.yaml"
        ckpt_path = str(resolve_path(self.cfg.ckpt_path) if self.cfg.ckpt_path else ckpt_dir / "latest.ckpt")
        cfgs = yaml.full_load(open(cfg_path))

        _orig_load = torch.load  # BiT calls bare torch.load; force weights_only=False (torch>=2.6)
        torch.load = lambda *a, **k: _orig_load(*a, **{**k, "weights_only": False})
        try:
            model_cls = getattr(importlib.import_module("model"), cfgs["model_args"]["name"])
            model = model_cls(
                **cfgs["model_args"]["args"],
                optimizer_args=cfgs["optimizer_args"],
                scheduler_args=cfgs["scheduler_args"],
                loss_args=cfgs["loss_args"],
                local_rank=0,
                load_from=ckpt_path,
                ddp=False,
            )
        finally:
            torch.load = _orig_load
        model.model.eval()
        self._model = model
        return model

    def interpolate(
        self, frames: list[np.ndarray], factor: int = 2, fps: float = 25.0
    ) -> list[np.ndarray]:
        """Return ``factor * (len(frames) - 1) + 1`` sharp frames. ``fps`` unused.

        Each frame expands into ``factor`` sub-frames from its own triplet, batched in chunks.
        """
        if factor < 2 or len(frames) < 2:
            return [f.copy() for f in frames]

        import torch

        model = self._model or self._load()
        device = next(model.model.parameters()).device
        ts = torch.linspace(0.0, 1.0, factor + 1, device=device)[:-1]
        n = len(frames)
        h, w = frames[0].shape[:2]

        # One H2D copy for the whole window (BGR, as the checkpoint expects); triplets are
        # gathered per chunk from end-clamped neighbour indices, so only the chunk is materialized.
        bgr = np.ascontiguousarray(np.stack([f[:, :, :3][:, :, ::-1] for f in frames]))
        window = torch.from_numpy(bgr).to(device).float().div_(255.0).permute(0, 3, 1, 2)
        idx = torch.arange(n, device=device)
        prev_idx, next_idx = (idx - 1).clamp_(min=0), (idx + 1).clamp_(max=n - 1)

        def forward(start: int, stop: int):
            trip = torch.stack(  # [b, 3, C, H, W]
                [window[prev_idx[start:stop]], window[start:stop], window[next_idx[start:stop]]],
                dim=1,
            )
            with torch.no_grad(), autocast_ctx(self.cfg.precision, device, strategy="bit"):
                pred = model.inference(trip, ts)  # [b, factor, C, H, W]
            return pred.float()

        pred = torch.cat(chunked(forward, n, self.cfg.batch_size)).flatten(0, 1)
        pred = pred[: factor * (n - 1) + 1]
        arr = (pred.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return [np.ascontiguousarray(f) for f in arr[:, :h, :w, ::-1]]  # crop pad, BGR -> RGB
