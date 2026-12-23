from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class SignClip:
    clip_id: str
    dataset: str
    video_path: str
    start_frame: int
    end_frame: int
    fps: float
    text: str
    confidence: float | None = None
    pose_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def video_id(self) -> str:
        return Path(self.video_path).stem

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "SignClip":
        return cls(**json.loads(line))

    def resolved_video_path(self, root: Path | None = None) -> Path:
        p = Path(self.video_path)
        return p if p.is_absolute() or root is None else (root / p)


@dataclass
class ClipSample:
    clip_id: str
    video_id: str
    dataset: str
    text: str
    num_frames: int
    start_frame: int
    end_frame: int
    video: torch.Tensor | None = None
    # Window-relative pixel indices from cond_frame.py, already shuffled; consumers sample one.
    cond_frame_idxs: list[int] | None = None
    # One entry per sign packed into the window, frame-ordered; None for non-gloss clips. Spans are
    # in the encoded clip's output pixel-frame coords, INCLUSIVE, and pair with `glosses` by index.
    # The LTX preprocessor derives the covering latent-frame spans from these.
    glosses: list[str] | None = None
    gloss_spans: list[tuple[int, int]] | None = None
    gloss_spans_full: list[tuple[int, int]] | None = None  # unclamped: an edge-cut sign may run outside the clip
    # Per gloss: the window's target spotting (True) or a packed extra; pairs with `glosses`.
    gloss_targets: list[bool] | None = None
    # Per gloss: an auxiliary extra (outside the caption vocabulary, in-context when referenced); pairs `glosses`.
    gloss_aux: list[bool] | None = None
    # Cutout background colour name (palette key or ``src-rrggbb``); None when no cutout was read.
    bg_colour: str | None = None
    # The signer's ArcFace mean [512] from the cutout's face sidecar; None without one (LTX: same-signer siblings).
    face_mean: Any = None
    # In-context caption variants (prompts.REFERENCE_MODES -> caption); None unless enabled.
    text_variants: dict[str, str] | None = None


@dataclass
class ClipBatch:
    clip_id: list[str]
    video_id: list[str]
    dataset: list[str]
    text: list[str]
    num_frames: list[int]
    start_frame: list[int]
    end_frame: list[int]
    video: torch.Tensor | list[torch.Tensor] | None = None
    cond_frame_idxs: list[list[int]] | None = None
    glosses: list[list[str]] | None = None
    gloss_spans: list[list[tuple[int, int]]] | None = None
    gloss_spans_full: list[list[tuple[int, int]]] | None = None
    gloss_targets: list[list[bool]] | None = None
    gloss_aux: list[list[bool]] | None = None
    bg_colour: list[str | None] | None = None
    face_mean: list | None = None
    text_variants: list[dict[str, str] | None] | None = None
