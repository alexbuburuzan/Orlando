"""``amt`` strategy — All-Pairs Multi-Field Transforms (CVPR2023), midpoint interpolation.

Multi-field flows hold up better than RIFE on fast thin finger motion. Midpoint-only, so factors
are powers of 2, one batched pass per level. Non-vendored repo + ckpt; GPU only, fp16 default.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np

from ...utils.paths import resolve_path
from ._runtime import autocast_ctx, chunked

AMT_DEFAULT_REPO = "slow_motion/AMT"
AMT_DEFAULT_CKPT = "slow_motion/AMT/checkpoints/amt-g.pth"
AMT_DEFAULT_CFG = "cfgs/AMT-G.yaml"  # relative to repo_dir; must match the checkpoint


@dataclass
class AMTConfig:
    repo_dir: str = AMT_DEFAULT_REPO
    ckpt: str = AMT_DEFAULT_CKPT
    cfg: str = AMT_DEFAULT_CFG  # network yaml, relative to repo_dir unless absolute
    scale: float = 1.0  # <1 downsamples the flow estimation for very large frames
    batch_size: int = 4  # max pairs per forward; <=0 = one forward per bisection level
    precision: str = "fp16"  # autocast dtype for inference: fp16 | bf16 | fp32


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


@dataclass
class AMTInterpolator:
    """Learned (CVPR2023-AMT) frame interpolator."""

    cfg: AMTConfig = field(default_factory=AMTConfig)
    name: str = "amt"
    _model: object = field(default=None, repr=False)
    _device: object = field(default=None, repr=False)

    def _load(self):
        import os

        import torch
        from omegaconf import OmegaConf

        repo_dir = str(resolve_path(self.cfg.repo_dir))
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from utils.build_utils import build_from_cfg

        cfg_path = self.cfg.cfg
        if not os.path.isabs(cfg_path):
            cfg_path = os.path.join(repo_dir, cfg_path)
        network_cfg = OmegaConf.load(cfg_path).network

        model = build_from_cfg(network_cfg)
        ckpt = torch.load(resolve_path(self.cfg.ckpt), map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model.to(device).eval()
        self._device = device
        return self._model

    def _midpoints(self, i0, i1, scale: float, batch_size: int):
        """Midpoint of every ``(i0[b], i1[b])`` pair, in chunks of ``batch_size``."""
        import torch

        def forward(start: int, stop: int):
            a, b = i0[start:stop], i1[start:stop]
            embt = torch.full((a.shape[0], 1, 1, 1), 0.5, device=a.device, dtype=a.dtype)
            with torch.no_grad(), autocast_ctx(self.cfg.precision, self._device, strategy="amt"):
                pred = self._model(a, b, embt, scale_factor=scale, eval=True)["imgt_pred"]
            return pred.to(i0.dtype)

        return torch.cat(chunked(forward, int(i0.shape[0]), batch_size))

    def interpolate(
        self, frames: list[np.ndarray], factor: int = 2, fps: float = 25.0
    ) -> list[np.ndarray]:
        """Return ``factor * (len(frames) - 1) + 1`` frames. ``fps`` unused. Factor must be 2^k.

        One batched pass per bisection level; original frames are copied back verbatim.
        """
        if factor < 2 or len(frames) < 2:
            return [f.copy() for f in frames]
        if not _is_pow2(factor):
            raise ValueError(f"amt supports power-of-2 factors (2, 4, 8, ...), got {factor}")

        import torch

        if self._model is None:
            self._load()
        device = self._device
        from utils.utils import InputPadder

        h, w = frames[0].shape[:2]
        padder = InputPadder((h, w), divisor=16)
        stacked = np.stack([f[:, :, :3] for f in frames])  # [N, H, W, 3] uint8 RGB
        chain = torch.from_numpy(stacked).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        chain = padder.pad(chain)

        for _ in range(factor.bit_length() - 1):  # log2(factor) levels
            mids = self._midpoints(chain[:-1], chain[1:], self.cfg.scale, self.cfg.batch_size)
            merged = torch.empty(
                (2 * chain.shape[0] - 1, *chain.shape[1:]), device=device, dtype=chain.dtype
            )
            merged[0::2], merged[1::2] = chain, mids
            chain = merged

        chain = padder.unpad(chain)  # one device->host copy for the whole chain
        arr = (chain.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        out = [np.ascontiguousarray(f) for f in arr]
        out[:: factor] = frames  # keep the real frames bit-exact
        return out
