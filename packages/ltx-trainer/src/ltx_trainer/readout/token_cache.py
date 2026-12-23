"""On-disk cache of native-window backbone tokens, shared by the gloss readout (native_gloss_probe.py) and the pose
readout (train_pose_readout.py): one fp16 tensor [T, H, W, D] per clip and feature set, under
`<root>/<set>/<clip>`, with `<root>/meta.json` recording the encoding settings. A reader whose settings differ from
the recorded ones refuses the cache instead of mixing features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor

# backbone settings that change the tokens (native_gloss_probe.py's argument names)
KEYS = (
    "backbone", "layer", "sigmas", "cond_sigma", "keep", "projector", "config", "lora", "extra_lora", "quantization",
    "extra_layers", "stop_after", "skip_blocks", "frame_stride", "input_res", "bg_drop", "bg_dilate", "caption_cache",
    "dinov3_model", "vjepa2_model", "spatial_pool",
)  # fmt: skip


def settings(args: argparse.Namespace) -> dict[str, str]:
    return {k: str(getattr(args, k, None)) for k in KEYS} | {"window": "native 64-frame sign window (window_frames)"}


class TokenCache:
    def __init__(self, root: Path, args: argparse.Namespace) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        meta, want = self.root / "meta.json", settings(args)
        if meta.exists():
            have = json.loads(meta.read_text())
            diff = {k: (have.get(k), v) for k, v in want.items() if have.get(k) != v}
            if diff:
                raise ValueError(f"token cache {self.root} was encoded with other settings: {diff}")
        else:
            meta.write_text(json.dumps(want, indent=1))
        self.sets = sorted(p.name for p in self.root.iterdir() if p.is_dir())

    def has(self, clip: str) -> bool:
        return bool(self.sets) and all((self.root / s / clip).exists() for s in self.sets)

    def load(self, clip: str) -> dict[str, Tensor]:
        return {s: torch.load(self.root / s / clip, map_location="cpu") for s in self.sets}

    def save(self, clip: str, tokens: dict[str, Tensor]) -> None:
        for s, x in tokens.items():
            path = self.root / s / clip
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            torch.save(x.half().contiguous().clone(), tmp)
            tmp.replace(path)
            if s not in self.sets:
                self.sets = sorted({*self.sets, s})
