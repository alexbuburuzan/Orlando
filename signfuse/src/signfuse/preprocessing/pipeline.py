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
from .background import pick_background
from .colours import REMATTE_PAINT
from .faces import face_owners, faced_instances, instance_embeddings, signer_faces

_LOG = logging.getLogger(__name__)

# A frame has no signer when its alpha area is under this, or under COLLAPSE of the clip's median frame area:
# bsldict / BOBSL frames measure 0.19-0.3 but YouTube crops go down to 0.11 (asl1000 p1 0.135), a frame with no person ~0.
MIN_SIGNER_AREA = 0.02
COLLAPSE = 0.25

PAD_COLOUR = (0, 0, 0)  # squaring band before the matte; the composite paints over it
CUT_ALPHA = 0.05        # alpha the bystander filter took away for a pixel to count as cut
CUT_RIM = 2             # px of the cut region, along the kept alpha, the re-matte may draw a soft edge on
FACE_MIN = 0.5          # share of its sampled frames a track must hold a face on to compete, when any track does
ID_MIN = 0.5           # median ArcFace cosine to the signer's mean that names a later track as them (probe: same person p1 0.58, others p99 0.38)
MATTE_HELD = 0.5        # under this share of the signer's mask in the matte, the frame is matted again with the others painted out


def signer_component(alpha: np.ndarray, hi: float = 0.5, lo: float = 0.02) -> np.ndarray:
    """Alpha connected (above ``lo``) to its largest blob above ``hi``; soft islands go too."""
    num, cc, stats, _ = cv2.connectedComponentsWithStats((alpha > hi).astype(np.uint8), connectivity=8)
    if num <= 1:
        return alpha
    core = cc == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, soft = cv2.connectedComponents((alpha > lo).astype(np.uint8), connectivity=8)
    keep = np.unique(soft[core])
    return np.where(np.isin(soft, keep[keep > 0]), alpha, 0.0).astype(alpha.dtype)


@dataclass
class CutoutConfig:
    """Every choice baked into a cached array — change one and the cache leaf is invalid."""

    resolution: int = 512               # long side before slowmo, and the square output
    factor: int = 2                     # slowmo factor; source_frames * factor - 1 = window length
    slowmo: str = "bit"
    fps: float = 25.0
    matting_res: tuple[int, int] = (512, 512)
    expand: float = 0.10                # dilation of the signer mask before intersecting the matte
    crop_margin: float | None = 0.10    # crop to the signer's boxes over the window plus this margin of their long side (top, left, right); None: the track box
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


def people_in_crop(people: list, box: tuple[int, int, int, int], scaled: tuple[int, int],
                   pads: tuple[int, int]) -> list:
    """Full-frame detections in the pipeline's square frames: crop to ``box``, scale, pad.

    ``scaled`` is the crop's ``(h, w)`` after ``scale_long_side``, ``pads`` the ``(top, left)`` of
    ``pad_square``. Every instance is kept in order (an instance outside the crop gets an empty mask), so an
    index from ``signer_track`` still points at the same person.
    """
    x0, y0, x1, y1 = box
    sh, sw = scaled
    top, left = pads
    side = max(sh, sw)
    s = sw / (x1 - x0)
    out = []
    for boxes, masks, conf in people:
        kb, km, kc = [], [], []
        for b, m, c in zip(boxes, masks, conf):
            H, W = m.shape
            crop = np.zeros((y1 - y0, x1 - x0), np.uint8)       # the box may reach past the frame
            ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if ax1 > ax0 and ay1 > ay0:
                crop[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = m[ay0:ay1, ax0:ax1]
            canvas = np.zeros((side, side), bool)
            canvas[top:top + sh, left:left + sw] = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
            kb.append(np.array([(b[0] - x0) * s + left, (b[1] - y0) * s + top,
                                (b[2] - x0) * s + left, (b[3] - y0) * s + top], np.float32).clip(0, side - 1))
            km.append(canvas)
            kc.append(c)
        out.append((np.array(kb, np.float32).reshape(-1, 4), np.array(km, bool).reshape(-1, side, side),
                    np.array(kc, np.float32)))
    return out


def _box_iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def signer_track(people: list, box: tuple[int, int, int, int], threshold: float, iou_min: float = 0.3,
                 max_gap: int = 2, faced: dict[int, set[int]] | None = None, face_min: float = FACE_MIN,
                 face_emb: dict[tuple[int, int], np.ndarray] | None = None, id_min: float = ID_MIN) -> list[int]:
    """Per source frame, the index of the signer's instance in ``people[t]``, ``-1`` where their track has none.

    Instances are linked frame to frame into tracks by greedy box IoU (at least ``iou_min``, bridging up to ``max_gap``
    missed frames). The signer is whoever is on the first frame (generation is conditioned on it): every track detected
    on frame 0 is a candidate (a miss there is never filled: the window has no signer), and each candidate is first
    joined to its later pieces: a track that ends early is continued by one starting within ``max_gap + 1`` frames of its
    end, at box IoU ``iou_min`` (a duplicate box split it) or, with ``face_emb`` (``faces.instance_embeddings``), whose
    faces (at least two) have a median cosine of ``id_min`` to the candidate's mean so far (a camera cut to the same
    person); a longer absence ends the track. Faces only ever join tracks, never split one. Then, over each joined track, the one
    with the most confident (``threshold``) mask inside ``box`` summed over the window wins; with ``faced``
    (``faces.faced_instances``) only those holding a face on ``face_min`` of their sampled frames compete, when any does
    (a person seen from behind loses). Past the joined track the signer is gone (``-1``).
    """
    tracks: list[dict] = []
    active: list[dict] = []
    for t, (boxes, masks, conf) in enumerate(people):
        n = len(conf)
        inside = np.array([m[box[1]:box[3], box[0]:box[2]].sum() for m in masks], np.float64) if n else np.zeros(0)
        pairs = sorted(((_box_iou(tr["last"], boxes[k]), i, k) for i, tr in enumerate(active) for k in range(n)),
                       reverse=True)
        taken_t, taken_k = set(), set()
        for iou, i, k in pairs:
            if iou < iou_min or i in taken_t or k in taken_k:
                continue
            taken_t.add(i)
            taken_k.add(k)
            tr = active[i]
            tr["last"], tr["age"], tr["at"][t] = boxes[k], 0, k
            tr["pts"][t] = inside[k] if conf[k] >= threshold else 0.0
        new = [{"first": boxes[k], "last": boxes[k], "age": 0, "at": {t: k}, "pts": {t: inside[k] if conf[k] >= threshold else 0.0}}
               for k in range(n) if k not in taken_k]
        tracks += new
        for i, tr in enumerate(active):
            if i not in taken_t:
                tr["age"] += 1
        active = [tr for tr in active if tr["age"] <= max_gap] + new
    def joined(tr):
        """``(frame -> instance, frame -> confident mask in the box)`` of ``tr`` with every later piece joined to it."""
        at, pts, cur = dict(tr["at"]), dict(tr["pts"]), tr
        while True:
            end = max(at)
            near = [u for u in tracks if end <= min(u["at"]) <= end + max_gap + 1 and max(u["at"]) > end]
            nxt = [u for u in near if _box_iou(cur["last"], u["first"]) >= iou_min]
            if not nxt and face_emb:
                mine = [face_emb[t, k] for t, k in at.items() if (t, k) in face_emb]
                if len(mine) >= 2:
                    mean = np.sum(mine, axis=0)
                    mean /= np.linalg.norm(mean)

                    def same(u):
                        e = [face_emb[t, k] for t, k in u["at"].items() if (t, k) in face_emb]
                        return len(e) >= 2 and float(np.median([x @ mean for x in e])) >= id_min

                    nxt = [u for u in near if same(u)]
            if not nxt:
                return at, pts
            cur = max(nxt, key=lambda u: sum(u["pts"].values()))
            at.update({t: k for t, k in cur["at"].items() if t > end})
            pts.update({t: v for t, v in cur["pts"].items() if t > end})

    pool = [joined(tr) for tr in tracks if 0 in tr["at"]]
    if not pool:
        return [-1] * len(people)
    if faced is not None:
        def face_share(at):
            seen = [t for t in at if t in faced]
            return sum(at[t] in faced[t] for t in seen) / len(seen) if seen else 0.0
        pool = [(at, pts) for at, pts in pool if max(pts.values()) > 0 and face_share(at) >= face_min] or pool
    at, pts = max(pool, key=lambda c: sum(c[1].values()))
    if max(pts.values()) <= 0:
        return [-1] * len(people)
    return [at.get(t, -1) for t in range(len(people))]


def fill_signer(people: list, signer: list[int]) -> tuple[list, list[int]]:
    """Frames between two detections of the signer that their track misses get the nearest frame's instance appended, so
    a missed detection never cuts them; nothing before the first or after the last detection is filled."""
    present = [t for t, k in enumerate(signer) if k >= 0]
    if not present:
        return people, signer
    people, signer = list(people), list(signer)
    for t in range(present[0], present[-1]):
        if signer[t] >= 0:
            continue
        src = min(present, key=lambda u: abs(u - t))
        b, m, c = people[src]
        k = signer[src]
        boxes, masks, conf = people[t]
        people[t] = ((np.concatenate([boxes, b[k:k + 1]]), np.concatenate([masks, m[k:k + 1]]), np.concatenate([conf, c[k:k + 1]]))
                     if len(conf) else (b[k:k + 1], m[k:k + 1], c[k:k + 1]))
        signer[t] = len(conf)
    return people, signer


def signer_on_timeline(signer: list[int], people: list, factor: int) -> list[int]:
    """``signer_track`` indices on the slowed timeline of ``people_on_timeline``: a BiT frame between two source
    frames holds both frames' people in a row, so it takes the earlier frame's signer, else the later one's."""
    if factor <= 1:
        return list(signer)
    out = []
    for j in range((len(people) - 1) * factor + 1):
        i, r = divmod(j, factor)
        if r == 0 or signer[i] >= 0:
            out.append(signer[i])
        else:
            out.append(len(people[i][2]) + signer[i + 1] if signer[i + 1] >= 0 else -1)
    return out


def tight_box(people: list, signer: list[int], box: tuple[int, int, int, int],
              margin: float) -> tuple[int, int, int, int] | None:
    """``box`` shrunk to the union over frames of the signer's boxes (``signer_track``), padded on top, left and right by
    ``margin`` of its long side; a smaller crop is upscaled to the output.

    Shrink only: a person box also holds the legs the track leaves out, so the crop never grows past the track box.
    ``None`` when nothing changes or when the track has no frame.
    """
    found = [people[t][0][k] for t, k in enumerate(signer) if k >= 0]
    if not found:
        return None
    u = np.array(found)
    x0, y0, x1, y1 = u[:, 0].min(), u[:, 1].min(), u[:, 2].max(), u[:, 3].max()
    pad = margin * max(x1 - x0, y1 - y0)
    out = (int(max(np.floor(x0 - pad), box[0])), int(max(np.floor(y0 - pad), box[1])),
           int(min(np.ceil(x1 + pad), box[2])), int(min(np.ceil(y1), box[3])))
    return None if out == tuple(box) else out


def people_on_timeline(people: list, factor: int) -> list:
    """Source-frame detections on the slowed timeline: a frame BiT made between two gets both's people."""
    if factor <= 1:
        return people
    out = []
    for j in range((len(people) - 1) * factor + 1):
        i, r = divmod(j, factor)
        if r == 0:
            out.append(people[i])
        else:
            a, b = people[i], people[i + 1]
            out.append(tuple(np.concatenate([x, y]) for x, y in zip(a, b)))
    return out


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


def _box(x, r: int):
    import torch.nn.functional as Fn

    return Fn.avg_pool2d(Fn.pad(x, (r // 2, r - 1 - r // 2) * 2, mode="reflect"), r, stride=1)


def _fuse(img, a, F, B, r: int):
    ba = _box(a, r)
    bF = _box(F * a, r) / (ba + 1e-5)
    bB = _box(B * (1 - a), r) / (1 - ba + 1e-5)
    return (bF + a * (img - a * bF - (1 - a) * bB)).clamp(0, 255), bB


def foreground(frames: list[np.ndarray], alpha: np.ndarray, device: str, chunk: int = 32) -> list[np.ndarray]:
    """Signer colour under a soft alpha, without the old background bled in (blur fusion, Forte & Pitie 2021)."""
    import torch

    out, r1, r2 = [], max(3, round(90 * frames[0].shape[0] / 1024)), max(3, round(6 * frames[0].shape[0] / 1024))
    with torch.no_grad():
        for i in range(0, len(frames), chunk):
            img = torch.from_numpy(np.stack(frames[i:i + chunk])).to(device).permute(0, 3, 1, 2).float()
            a = torch.from_numpy(np.asarray(alpha[i:i + chunk], np.float32)).to(device)[:, None]
            F, B = _fuse(img, a, img, img, r1)
            out += list(_fuse(img, a, F, B, r2)[0].permute(0, 2, 3, 1).cpu().numpy())
    return out


def composite(frames: list[np.ndarray], alpha: np.ndarray, colour: tuple[int, int, int],
              fg_device: str | None = None) -> list[np.ndarray]:
    """Paint outside the matte ``colour``; with ``fg_device``, over the estimated foreground so no old background bleeds in.

    Rounded, not truncated: sapiens leaves ~1e-7 alpha on the background, so truncation painted it a level below.
    """
    bg = np.array(colour, np.float32)
    fg = foreground(frames, alpha, fg_device) if fg_device else frames
    return [np.rint((f * a[..., None] + bg * (1 - a[..., None])).clip(0, 255)).astype(np.uint8)
            for f, a in zip(fg, alpha)]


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
        self._bystander = (S.BystanderFilter(S.BystanderConfig(expand=self.cfg.expand, device=self.cfg.device))
                           if self.cfg.bystander else None)

    def _rematte(self, frames: list[np.ndarray], alpha: np.ndarray, before: np.ndarray, touched: list[int],
                 name: str) -> np.ndarray:
        """Paint the removed people out in ``REMATTE_PAINT``, matte those frames again, splice the alpha back.

        The re-matte may only lower alpha: never above the first matte ``before`` (sapiens fills painted holes
        inside the silhouette), and zero on the cut region except its ``CUT_RIM`` px rim, where it redraws the edge.
        The frames stay the originals: alpha is non-zero only where the first matte was, so no paint ever shows.
        """
        cleaned = composite([frames[t] for t in touched], alpha[touched], REMATTE_PAINT)
        sub = self.scratch / f"{name}__rematte.npy"
        npz = self.scratch / f"{name}__rematte.npz"
        dump_frames(cleaned, sub)
        try:
            alpha2 = self._matting.alpha(sub, npz, lcc=False)
        finally:
            sub.unlink(missing_ok=True)
            npz.unlink(missing_ok=True)

        rim = np.ones((2 * CUT_RIM + 1,) * 2, np.uint8)
        for i, t in enumerate(touched):
            cut = cv2.erode(((before[t] - alpha[t]) > CUT_ALPHA).astype(np.uint8), rim).astype(bool)
            alpha[t] = np.minimum(alpha2[i], before[t]) * ~cut
        return alpha

    def _paint_first(self, frames: list[np.ndarray], alpha: np.ndarray, people: list, signer: list[int],
                     name: str) -> tuple[np.ndarray, list[int]]:
        """Matte again, with everyone else painted out, the frames whose matte holds under ``MATTE_HELD`` of the signer.

        sapiens mattes the people in front and drops a signer they occlude (NqRYaO8ILpg: 1% of the signer kept).
        """
        missed = []
        for t, k in enumerate(signer):
            m = people[t][1][k] if k >= 0 else None
            if m is not None and m.any() and (m & (alpha[t] > 0.5)).sum() < MATTE_HELD * m.sum():
                missed.append(t)
        if not missed:
            return alpha, missed
        painted = [np.where((self._bystander.others(people[t][1], signer[t]) & ~people[t][1][signer[t]])[..., None],
                            REMATTE_PAINT, frames[t]).astype(np.uint8) for t in missed]
        sub, npz = self.scratch / f"{name}__painted.npy", self.scratch / f"{name}__painted.npz"
        dump_frames(painted, sub)
        try:
            alpha[missed] = self._matting.alpha(sub, npz, lcc=False)
        finally:
            sub.unlink(missing_ok=True)
            npz.unlink(missing_ok=True)
        return alpha, missed

    def matte(self, frames: list[np.ndarray], clip_id: str,
              colour: tuple[str, tuple[int, int, int]] | None = None,
              people: list | None = None, signer: list[int] | None = None,
              ) -> tuple[np.ndarray, list[np.ndarray], tuple[int, int, int], dict]:
        """Alpha for already-scaled, already-interpolated frames, plus this clip's colour.

        ``colour`` overrides the contrast pick, read off the final matte.
        """
        name = str(clip_id).replace("/", "_")
        rec: dict = {}
        src = dump_frames(frames, self.scratch / f"{name}.npy")
        try:
            alpha = self._matting.alpha(src, self.scratch / f"{name}.npz", lcc=False)
        finally:
            src.unlink(missing_ok=True)
            (self.scratch / f"{name}.npz").unlink(missing_ok=True)

        if self._bystander is not None:
            if people is not None and signer is not None:
                alpha, missed = self._paint_first(frames, alpha, people, signer, name)
                rec["frames_painted_first"] = len(missed)
            before = alpha
            alpha, touched = self._bystander.apply(frames, alpha, people=people, signer=signer)
            rec["frames_filtered"] = len(touched)
            if touched and self.cfg.rematte:
                alpha = self._rematte(frames, alpha, before, touched, name)
        # zero everything not joined to the signer, soft specks included, once the others are cut
        alpha = np.stack([signer_component(a) for a in alpha])
        if colour is None:
            bg, rgb, washed = pick_background(clip_id, frames, alpha)
            colour, rec["bg_washed"] = (bg, rgb), round(washed[bg], 4)
        colour_name, colour = colour
        rec["bg_colour"], rec["bg_rgb"] = colour_name, list(colour)
        return alpha, frames, colour, rec

    def run(self, frames: list[np.ndarray], clip_id: str, factor: int | None = None,
            colour: tuple[str, tuple[int, int, int]] | None = None,
            target_len: int | None = None,
            full: tuple[list[np.ndarray], tuple[int, int, int, int]] | None = None,
            with_alpha: bool = False, faces: dict | None = None):
        """Raw RGB uint8 source frames -> ``(cutout frames, stats record)``, plus the final soft alpha ``[T, H, W]``
        (trimmed and held like the frames) when ``with_alpha``.

        ``factor`` overrides the config per clip — a mixture holds components at different speeds. ``target_len`` is the window the result is held
        out to, as the very last step. ``full`` is ``(full video frames, crop box in their pixels)``: people are
        found once on the full frame, where a neighbour cut by the crop edge is whole, linked into tracks, and the
        signer's track (the person on the first frame, ``signer_track``; gaps filled by ``fill_signer``) names the signer
        on every frame, and frames after it are emptied; with ``crop_margin`` the crop is re-taken from the full frame around that track (``tight_box``).
        ``faces`` (``faces.load_faces``, same frames as ``full``) adds the face rule and ``rec["signer_faces"]``, the sidecar.
        """
        factor = self.cfg.factor if factor is None else factor
        rec: dict = {"source_frames": len(frames), "source_size": list(frames[0].shape[:2])}
        whole, box = full if full is not None else (frames, (0, 0, frames[0].shape[1], frames[0].shape[0]))
        people = signer = None
        if self._bystander is not None:
            people = self._bystander.detect(whole)
            signer = signer_track(people, box, self._bystander.cfg.threshold)
            if faces is not None:
                if int(faces["frames"]) != len(people):
                    raise ValueError(f"{clip_id}: faces found on {int(faces['frames'])} frames, the window has {len(people)}")
                owner = face_owners(faces, people)
                by_mask, signer = signer, signer_track(people, box, self._bystander.cfg.threshold,
                                                       faced=faced_instances(faces, owner),
                                                       face_emb=instance_embeddings(faces, owner))
                rec["face_rule_changed"] = signer != by_mask
                rec["signer_faces"] = signer_faces(faces, owner, signer)
                rec["signer_face_frames"] = len(set(rec["signer_faces"]["t"].tolist()))
            rec["track_box"] = list(map(int, box))
            rec["signer_track_frames"] = int(sum(k >= 0 for k in signer))
            if signer[0] < 0:
                raise RuntimeError(f"{clip_id}: no signer detected on the first frame")
            people, signer = fill_signer(people, signer)
            rec["signer_gone_frames"] = int(sum(k < 0 for k in signer))
            if rec["signer_gone_frames"]:  # emptied, so trim_and_hold would drop it after BiT and the matte
                raise RuntimeError(f"{clip_id}: the signer's track ends {rec['signer_gone_frames']} frames early")
            if self.cfg.crop_margin is not None:
                tight = tight_box(people, signer, box, self.cfg.crop_margin)
                if tight is not None:
                    box = tight
                    frames = [np.ascontiguousarray(f[box[1]:box[3], box[0]:box[2]]) for f in whole]
            rec["crop_box"] = list(map(int, box))
        frames = scale_long_side(frames, self.cfg.resolution)
        rec["scaled_size"] = list(frames[0].shape[:2])
        frames, content = pad_square(frames, PAD_COLOUR)
        if people is not None:
            signer = signer_on_timeline(signer, people, factor)
            people = people_on_timeline(people_in_crop(people, box, tuple(rec["scaled_size"]), content[:2]), factor)
        rec["content_box"] = list(content)
        if factor > 1:
            if self._interp is None:
                self._interp = build_interpolator(self.cfg.slowmo)
            frames = self._interp.interpolate(frames, factor=factor, fps=self.cfg.fps)
            import torch

            torch.cuda.empty_cache()  # BiT's cached blocks would otherwise sit beside the matting worker
        rec["frames"] = len(frames)
        if people is not None and len(people) != len(frames):
            raise ValueError(f"{clip_id}: {len(people)} frames of people for {len(frames)} frames")

        alpha, frames, colour, matte_rec = self.matte(frames, clip_id, colour, people, signer)
        rec.update(matte_rec)
        rec["alpha_mean"] = float(alpha.mean())
        rec["soft_frac"] = float(((alpha > 0.02) & (alpha < 0.98)).mean())
        cut = composite(frames, alpha, colour, self.cfg.device)   # the band is alpha 0, so it becomes ``colour``
        rec["output_size"] = list(cut[0].shape[:2])
        cut, alpha = self.trim_and_hold(cut, alpha, clip_id, target_len, rec)
        return (cut, rec, alpha) if with_alpha else (cut, rec)

    def trim_and_hold(self, cut: list[np.ndarray], alpha: np.ndarray, clip_id: str,
                      target_len: int | None, rec: dict) -> tuple[list[np.ndarray], np.ndarray]:
        """Hold the closing pose out to the window; the alpha follows. A window with any signer-free frame is dropped
        (raises): the same signer must be on every frame, from the first (it conditions generation) to the last."""
        area = (alpha > 0.5).reshape(len(alpha), -1).mean(axis=1)
        floor = max(MIN_SIGNER_AREA, COLLAPSE * float(np.median(area)))
        present = np.flatnonzero(area >= floor)
        rec["empty_frames"] = [int(t) for t in np.flatnonzero(area < floor)]
        if not len(present):
            raise RuntimeError(f"{clip_id}: the matte found no signer in any of {len(alpha)} frames")
        lo, hi = int(present[0]), int(present[-1]) + 1
        if len(present) < len(alpha):
            raise RuntimeError(f"{clip_id}: {len(alpha) - len(present)} signer-free frames ({lo} leading, "
                               f"{len(alpha) - hi} trailing)")
        out = cut[lo:hi][:target_len] if target_len else cut[lo:hi]
        a = alpha[lo:lo + len(out)]
        rec["lead_trim"], rec["real_frames"] = lo, len(out)
        if target_len:
            out = out + [out[-1]] * (target_len - len(out))
            a = np.concatenate([a, np.repeat(a[-1:], target_len - len(a), axis=0)])
        return out, a

    def close(self) -> None:
        self._matting.close()
        if self._bystander is not None:
            self._bystander.close()
