"""Signer cutout: resident sapiens2 1B matting, then rf-detr removal of anyone who is not the signer, found on the raw frames."""

from __future__ import annotations

import os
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
    threshold: float = 0.5      # a person this confident may be the signer
    expand: float = 0.10        # grows the spill-test box *and* dilates the kept mask; see pipeline
    outside_frac: float = 0.005  # alpha this far outside the signer's box is a leftover, not the signer
    others_grow: int = 6        # px the other people's masks grow by (sapiens edges reach past them)
    # Asymmetric: the signer needs ``threshold``, anyone else is removed from this confidence on. A
    # neighbour cut by the crop edge (an arm, a sliver of torso) scores 0.3-0.5 on most frames; removing
    # pixels outside the signer's own mask is cheap. Duplicates of the signer are ignored (``dup_overlap``).
    others_threshold: float = 0.25
    dup_overlap: float = 0.5    # an "other" with this share of its mask on the signer's mask is the signer
    batch_size: int = 8
    device: str = "cuda:0"


class BystanderFilter:
    """Keep the person the matte holds and remove everyone else rf-detr finds on the raw frames."""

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

    def _load(self):
        if self._model is None:
            self._model = load_rfdetr(self.cfg.variant, self.cfg.checkpoint, self.cfg.rfdetr_src)
            import torch

            # 1.27 -> 1.02 s per clip on A100, identical detections.
            self._model.optimize_for_inference(compile=False, dtype=torch.float16)
        return self._model

    def _predict(self, frames: list[np.ndarray], threshold: float | None = None) -> list:
        out = []
        for s in range(0, len(frames), self.cfg.batch_size):
            d = self._load().predict(frames[s : s + self.cfg.batch_size],
                                     threshold=self.cfg.threshold if threshold is None else threshold)
            out += d if isinstance(d, list) else [d]
        return out

    def _persons(self, det, threshold: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(boxes, masks, confidences)`` of the people at or above ``threshold``."""
        if det.mask is None or len(det.xyxy) == 0:
            return np.zeros((0, 4), np.float32), np.zeros((0, 1, 1), bool), np.zeros(0, np.float32)
        conf = np.asarray(det.confidence, np.float32)
        keep = ((np.asarray(det.class_id, np.int64) == PERSON_CLASS_ID)
                & (conf >= (self.cfg.threshold if threshold is None else threshold)))
        return np.asarray(det.xyxy, np.float32)[keep], np.asarray(det.mask)[keep].astype(bool), conf[keep]

    def apply(self, frames: list[np.ndarray], alpha: np.ndarray, people: list | None = None,
              signer: list[int] | None = None, trace: dict | None = None) -> tuple[np.ndarray, list[int]]:
        """Alpha with everyone but the signer removed, and the frames that changed.

        ``signer[t]`` names the signer's instance in ``people[t]`` (``pipeline.signer_track`` + ``fill_signer``); a
        frame where it is ``-1`` (the signer is gone) or whose signer holds no matte is emptied. Without ``signer``,
        the frame's confident (``threshold``) instance with the most mask stands in, and a frame where nobody is
        confident or that instance holds no matte is left alone. Every other instance down to ``others_threshold`` that is not a duplicate of the signer,
        grown by ``others_grow``, is removed; matte left outside the signer's box grown by ``expand`` (a
        fragment no detector boxed) is cut to the signer's dilated mask. ``people`` gives the detections
        instead, per frame ``(boxes, masks, confidences)`` in these frames' coordinates down to
        ``others_threshold``: e.g. :meth:`detect` on the full video frame, mapped into the crop, where a
        neighbour cut by the crop edge is still whole. ``trace`` receives ``{t: (signer mask, removed)}``.
        """
        import cv2

        h, w = frames[0].shape[:2]
        low = min(self.cfg.threshold, self.cfg.others_threshold)
        if people is None:
            dets = self._predict(list(frames), threshold=low)
            weak = [self._persons(d, low) for d in dets]
        else:
            weak = people
        grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.cfg.others_grow + 1,) * 2)

        out, touched = alpha.copy(), []
        for t, (boxes, masks, conf) in enumerate(weak):
            if signer is not None:
                k = signer[t] if t < len(signer) else -1
                if k < 0 or (masks[k] & (alpha[t] > 0.5)).sum() <= 0:
                    out[t] = 0.0                            # the signer is gone or unmatted: keep nothing
                    continue
            else:
                ok = np.flatnonzero(conf >= self.cfg.threshold)
                if not len(ok):
                    continue                                # nobody confident: leave it to trim_and_hold
                k = int(ok[np.argmax([masks[i].sum() for i in ok])])
                if (masks[k] & (alpha[t] > 0.5)).sum() <= 0:
                    continue                                # the matte missed them: nothing to keep
            signer_mask = masks[k]
            new = alpha[t].copy()
            others = self.others(masks, k)
            if others.any():
                others = cv2.dilate(others.astype(np.uint8), grow).astype(bool) & ~signer_mask
                new *= ~others
            if self._spills(new, boxes[k], h, w):
                side = min(boxes[k, 2] - boxes[k, 0], boxes[k, 3] - boxes[k, 1])
                r = max(1, int(round(self.cfg.expand * side / 2)))
                keep = cv2.dilate(masks[k].astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)).astype(bool)
                new *= keep
            if (alpha[t] - new).sum() > self.cfg.outside_frac * max(float(alpha[t].sum()), 1.0):
                out[t] = new
                touched.append(t)
            if trace is not None:
                trace[t] = (signer_mask, (alpha[t] - new) > 0.05)
        return out, touched

    def others(self, masks: np.ndarray, k: int) -> np.ndarray:
        """Union of every instance but ``k`` that is not a duplicate of it (``dup_overlap``)."""
        out = np.zeros(masks.shape[1:], bool)
        for i, m in enumerate(masks):
            area = m.sum()
            if i != k and area and (m & masks[k]).sum() < self.cfg.dup_overlap * area:
                out |= m
        return out

    def detect(self, frames: list[np.ndarray]) -> list:
        """People per frame down to ``others_threshold``: ``(boxes, masks, confidences)``.

        Run on the full video frames, where a neighbour cut by the crop edge is whole, then mapped into
        the crop with ``pipeline.people_in_crop``.
        """
        low = min(self.cfg.threshold, self.cfg.others_threshold)
        return [self._persons(d, low) for d in self._predict(list(frames), threshold=low)]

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
             "--batch_size", str(self.cfg.batch_size), "--device", os.environ.get("SIGNFUSE_MATTING_DEVICE", self.cfg.device)],  # env: matting on a 2nd small GPU
            cwd=repo / "sapiens/dense", stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self._proc = proc
        if not self._reply().get("ready"):
            raise RuntimeError("matting worker failed to start")
        return proc

    def alpha(self, video: Path, out_npz: Path, lcc: bool | None = None) -> np.ndarray:
        """``(T, H, W)`` float32 alpha for ``video``, via the resident worker; ``lcc`` overrides its largest-blob step."""
        import json

        if self._proc is None:
            self._proc = self._start()
        # the worker runs from sapiens/dense, so relative paths would resolve against its cwd
        req = {"video": str(Path(video).resolve()), "out": str(Path(out_npz).resolve())}
        if lcc is not None:
            req["lcc"] = lcc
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
