"""InsightFace faces on a window's full frames, found by ``scripts/face_prepass.py`` before the cut-out (own venv:
onnxruntime-gpu needs CUDA 12); the cut-out links them to RF-DETR instances for the signer pick and identity."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils.paths import resolve_path

FACES_SUFFIX = ".faces.npz"
MIN_COVER = 0.3   # share of a face box an instance mask must cover to own the face
MIN_ID_FACE = 32  # px, face box height under which ArcFace cannot name a person (two 20 px background faces scored 0.69)


@dataclass
class FaceConfig:
    pack: str = "buffalo_l"           # SCRFD-10G detector + ArcFace R50 (WebFace600K)
    model_root: str = "~/.insightface"
    det_size: int = 640
    det_thresh: float = 0.5
    step: int = 2                     # every 2nd source frame
    device_id: int = 0
    rec_batch: int = 128
    cpu_threads: int = 2              # onnxruntime's own pool; unset it spans every core of the node


def faces_path(root: str | Path, dataset: str, video_id: str, key: str) -> Path:
    """``<root>/<dataset>/<video_id>/<cutout key>.faces.npz``, laid out like the cutout cache."""
    return resolve_path(root) / str(dataset) / str(video_id) / f"{str(key).replace('/', '_')}{FACES_SUFFIX}"


def save_faces(faces: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **faces)
    tmp.replace(path)
    return path


def load_faces(path: str | Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


class FaceDetector:
    """SCRFD boxes + ArcFace vectors on full frames; the model loads on first use."""

    def __init__(self, cfg: FaceConfig | None = None) -> None:
        self.cfg = cfg or FaceConfig()
        self._app = None

    def _load(self):
        if self._app is None:
            import onnxruntime as ort
            from insightface.app import FaceAnalysis

            ort.preload_dlls()
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = self.cfg.cpu_threads, 1
            self._app = FaceAnalysis(name=self.cfg.pack, root=str(Path(self.cfg.model_root).expanduser()),
                                     allowed_modules=["detection", "recognition"], sess_options=so,
                                     providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            self._app.prepare(ctx_id=self.cfg.device_id, det_size=(self.cfg.det_size,) * 2,
                              det_thresh=self.cfg.det_thresh)
        return self._app

    def detect(self, frames: list[np.ndarray]) -> dict:
        """RGB uint8 frames -> ``{sampled, t, box, score, kps, emb, frames, frame_hw}``: one row per face, in frame pixels."""
        return self.detect_sampled(frames[::self.cfg.step], len(frames))

    def detect_sampled(self, frames: list[np.ndarray], n_frames: int) -> dict:
        """:meth:`detect` given only every ``step``-th of ``n_frames`` frames; ArcFace runs once over the window's faces."""
        from insightface.utils import face_align

        app = self._load()
        rec = app.models["recognition"]
        sampled = list(range(0, n_frames, self.cfg.step))
        if len(sampled) != len(frames):
            raise ValueError(f"{len(frames)} frames for {len(sampled)} samples of {n_frames}")
        t, box, score, kps, crops = [], [], [], [], []
        for i, f in zip(sampled, frames):
            bgr = np.ascontiguousarray(f[..., ::-1])
            boxes, points = app.det_model.detect(bgr, max_num=0, metric="default")
            for b, k in zip(boxes, points):
                t.append(i), box.append(b[:4]), score.append(b[4]), kps.append(k)
                crops.append(face_align.norm_crop(bgr, landmark=k, image_size=rec.input_size[0]))
        emb = np.zeros((0, 512), np.float32)
        if crops:
            emb = np.concatenate([rec.get_feat(crops[s:s + self.cfg.rec_batch])
                                  for s in range(0, len(crops), self.cfg.rec_batch)])
            emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        return {"sampled": np.array(sampled, np.int16), "t": np.array(t, np.int16),
                "box": np.array(box, np.float32).reshape(-1, 4), "score": np.array(score, np.float32),
                "kps": np.array(kps, np.float32).reshape(-1, 5, 2), "emb": emb.astype(np.float16).reshape(-1, 512),
                "frames": np.array(n_frames), "frame_hw": np.array(frames[0].shape[:2])}


def face_owners(faces: dict, people: list) -> np.ndarray:
    """Per face row, the instance in ``people[t]`` that owns it (``-1``: none): faces and instances matched one to one
    per frame on the share of the face box each mask covers, at least ``MIN_COVER`` (a hand over a face loses)."""
    from scipy.optimize import linear_sum_assignment

    owner = np.full(len(faces["t"]), -1, np.int64)
    for t in np.unique(faces["t"]):
        rows = np.flatnonzero(faces["t"] == t)
        masks = people[int(t)][1]
        if not len(masks):
            continue
        H, W = masks.shape[1:]
        cover = np.zeros((len(rows), len(masks)))
        for a, r in enumerate(rows):
            x0, y0, x1, y1 = faces["box"][r].round().astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(max(x1, x0 + 1), W), min(max(y1, y0 + 1), H)
            if x1 > x0 and y1 > y0:
                cover[a] = masks[:, y0:y1, x0:x1].reshape(len(masks), -1).mean(1)
        for a, k in zip(*linear_sum_assignment(-cover)):
            if cover[a, k] >= MIN_COVER:
                owner[rows[a]] = k
    return owner


def faced_instances(faces: dict, owner: np.ndarray) -> dict[int, set[int]]:
    """``{sampled frame: instances holding a face}`` for ``signer_track``; a sampled frame with no face maps to ``set()``."""
    out = {int(t): set() for t in faces["sampled"]}
    for t, k in zip(faces["t"], owner):
        if k >= 0:
            out[int(t)].add(int(k))
    return out


def instance_embeddings(faces: dict, owner: np.ndarray, min_side: int = MIN_ID_FACE) -> dict[tuple[int, int], np.ndarray]:
    """``{(sampled frame, instance): ArcFace vector}`` of the faces large enough to identify someone, for ``signer_track``."""
    tall = faces["box"][:, 3] - faces["box"][:, 1] >= min_side
    return {(int(t), int(k)): faces["emb"][i].astype(np.float32)
            for i, (t, k) in enumerate(zip(faces["t"], owner)) if k >= 0 and tall[i]}


def signer_faces(faces: dict, owner: np.ndarray, signer: list[int]) -> dict:
    """The face rows the signer's instance owns, as a sidecar: ``{t, box, score, kps, emb, mean}`` (``mean``: the
    renormalised ArcFace mean, zeros when the signer showed no face)."""
    keep = np.array([k >= 0 and k == signer[int(t)] for t, k in zip(faces["t"], owner)], bool).reshape(-1)
    emb = faces["emb"][keep].astype(np.float32)
    mean = emb.mean(0) if len(emb) else np.zeros(512, np.float32)
    mean /= max(float(np.linalg.norm(mean)), 1e-8)
    out = {k: faces[k][keep] for k in ("t", "box", "score", "kps", "emb")}
    out.update(mean=mean.astype(np.float16), sampled=faces["sampled"], frame_hw=faces["frame_hw"])
    return out
