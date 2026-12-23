"""Signer cutout: resident sapiens2 1B matting, then rf-detr removal of anyone who is not the signer."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.paths import resolve_path

PERSON_CLASS_ID = 1


def load_rfdetr(variant: str, checkpoint: str, rfdetr_src: str):
    """Import rf-detr from its checkout (never installed) and build one of its variants."""
    src = str(resolve_path(rfdetr_src))
    if src not in sys.path:
        sys.path.insert(0, src)
    from .rfdetr_compat import install

    install()
    import rfdetr

    return getattr(rfdetr, variant)(pretrain_weights=str(resolve_path(checkpoint)))


@dataclass
class MattingConfig:
    """sapiens2 human matting — soft alpha, 1B only (no smaller variant exists)."""

    sapiens_repo: str = "preprocessing/sapiens2"
    config: str = ("configs/matting/gss_p3m_metasim/"
                   "sapiens2_1b_matting_gss_p3m_metasim-1024x768.py")
    checkpoint: str = ("preprocessing/sapiens2/sapiens_models/sapiens2-matting-1b/"
                       "sapiens2_1b_matting.safetensors")
    res: tuple[int, int] = (512, 512)   # 2.8x faster than the native 1024x768 at IoU 0.996
    batch_size: int = 8  # 1 saturated an A6000; on an A100 8 is 7.3 -> 5.4 s per 81f clip (IoU 0.99998)
    python: str = "checkpoints/envs/sapiens/bin/python"
    device: str = "cuda:0"


@dataclass
class BystanderConfig:
    checkpoint: str = "checkpoints/RF-DETR/rf-detr-seg-large.pt"
    variant: str = "RFDETRSegLarge"
    rfdetr_src: str = "preprocessing/rf-detr/src"
    threshold: float = 0.5
    bottom_tol: float = 20.0    # a signer stands on the frame base; a bystander usually does not
    expand: float = 0.10        # grows the spill-test box *and* dilates the kept mask; see pipeline
    outside_frac: float = 0.005  # single box: alpha this far outside it is a leftover, not the signer
    batch_size: int = 8
    device: str = "cuda:0"


class BystanderFilter:
    """Intersect the matte with the signer's instance mask, on frames that hold someone else too."""

    def __init__(self, cfg: BystanderConfig | None = None) -> None:
        self.cfg = cfg or BystanderConfig()
        self._model = None

    def _spills(self, alpha_t: np.ndarray, box: np.ndarray, h: int, w: int) -> bool:
        """Matte mass outside this box grown by ``expand`` — a fragment the detector never boxed."""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        hw, hh = (box[2] - box[0]) / 2 * (1 + self.cfg.expand), (box[3] - box[1]) / 2 * (1 + self.cfg.expand)
        x0, y0 = int(max(cx - hw, 0)), int(max(cy - hh, 0))
        x1, y1 = int(min(cx + hw, w)), int(min(cy + hh, h))
        total = alpha_t.sum()
        if total <= 0:
            return False
        return (total - alpha_t[y0:y1, x0:x1].sum()) > self.cfg.outside_frac * total

    def _signer_mask(self, det, alpha_t: np.ndarray, h: int, w: int) -> np.ndarray | None:
        """The dilated instance mask to keep, or None when this frame needs no filtering."""
        import cv2

        if det.mask is None or len(det.xyxy) == 0:
            return None
        box = np.asarray(det.xyxy, np.float32)
        person = ((np.asarray(det.class_id, np.int64) == PERSON_CLASS_ID)
                  & (np.asarray(det.confidence, np.float32) >= self.cfg.threshold))
        grounded = person & (box[:, 3] >= h - self.cfg.bottom_tol)
        if not grounded.any():                                # no signer to anchor on
            return None
        idx = np.flatnonzero(grounded)
        pick = idx[int(np.argmax(box[idx, 2]))]               # rightmost of the grounded boxes
        if person.sum() < 2 and not self._spills(alpha_t, box[pick], h, w):
            return None                                       # one person, matte agrees: leave alone
        mask = det.mask[pick].astype(np.uint8)
        side = min(box[pick, 2] - box[pick, 0], box[pick, 3] - box[pick, 1])
        r = max(1, int(round(self.cfg.expand * side / 2)))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(mask, k).astype(bool)

    def apply(self, frames: list[np.ndarray], alpha: np.ndarray,
              bg: tuple[int, int, int]) -> tuple[np.ndarray, list[int]]:
        """Alpha with bystanders removed, and the frames that were filtered.

        Detects on the *matted* frames: one the matte already dropped must not count as a person.
        """
        if self._model is None:
            self._model = load_rfdetr(self.cfg.variant, self.cfg.checkpoint, self.cfg.rfdetr_src)
            import torch

            # 1.27 -> 1.02 s per clip on A100, identical detections.
            self._model.optimize_for_inference(compile=False, dtype=torch.float16)

        h, w = frames[0].shape[:2]
        colour = np.array(bg, np.float32)
        matted = [(f * a[..., None] + colour * (1 - a[..., None])).clip(0, 255).astype(np.uint8)
                  for f, a in zip(frames, alpha)]
        out, touched = alpha.copy(), []
        for s in range(0, len(frames), self.cfg.batch_size):
            dets = self._model.predict(matted[s : s + self.cfg.batch_size], threshold=self.cfg.threshold)
            if not isinstance(dets, list):
                dets = [dets]
            for i, det in enumerate(dets):
                keep = self._signer_mask(det, alpha[s + i], h, w)
                if keep is not None:
                    out[s + i] *= keep
                    touched.append(s + i)
        return out, touched

    def close(self) -> None:
        import gc

        import torch

        self._model = None
        gc.collect()
        torch.cuda.empty_cache()


class MattingWorker:
    """Resident sapiens2 matting process, one clip per request — the ~22 s build is paid once."""

    def __init__(self, cfg: MattingConfig | None = None) -> None:
        self.cfg = cfg or MattingConfig()
        self._proc = None

    def _reply(self) -> dict:
        """Next JSON line from the worker; sapiens2 prints its own banners to stdout, so skip those."""
        import json

        while True:
            line = self._proc.stdout.readline()
            if not line:
                self._proc = None   # dropped, not reused: the next clip starts a fresh worker
                raise RuntimeError("matting worker exited")
            try:
                return json.loads(line)
            except ValueError:
                continue

    def _start(self):
        repo = resolve_path(self.cfg.sapiens_repo)
        proc = subprocess.Popen(
            [str(resolve_path(self.cfg.python)),
             str(resolve_path("src/signfuse/preprocessing/matting_batch.py")),
             self.cfg.config, str(resolve_path(self.cfg.checkpoint)),
             "--serve", "--res", str(self.cfg.res[0]), str(self.cfg.res[1]),
             "--batch_size", str(self.cfg.batch_size), "--device", self.cfg.device],
            cwd=repo / "sapiens/dense", stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self._proc = proc
        if not self._reply().get("ready"):
            raise RuntimeError("matting worker failed to start")
        return proc

    def alpha(self, video: Path, out_npz: Path) -> np.ndarray:
        """``(T, H, W)`` float32 alpha for ``video``, via the resident worker."""
        import json

        if self._proc is None:
            self._proc = self._start()
        # the worker runs from sapiens/dense, so relative paths would resolve against its cwd
        req = {"video": str(Path(video).resolve()), "out": str(Path(out_npz).resolve())}
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        reply = self._reply()
        if not reply.get("ok"):
            raise RuntimeError(f"matting worker: {reply.get('error')}")
        return np.load(out_npz)["alpha"].astype(np.float32)

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.write("quit\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass    # already dead; still reap it
        self._proc.wait(timeout=30)
        self._proc = None
