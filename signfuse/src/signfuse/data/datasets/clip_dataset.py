from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ...utils.paths import resolve_path
from .. import clip_store
from ..cond_frame import clip_gloss_spans, clip_gloss_spans_full, select_clip_cond_frames
from ..schema import ClipBatch, ClipSample, SignClip
from ..video import read_clip


_LOG = logging.getLogger(__name__)

CUTOUT_BG_COLOR = (105, 66, 140)  # crop padding on the no-cutout fallback, and the legacy cutout purple
CUTOUT_PERSIST = ("array", "video", "none")


class SkipClip(Exception):
    """A clip the fill policy declines to produce (no GPU spent); callers drop it rather than fail."""


def source_times(clip: SignClip) -> list[float] | None:
    """Source-video timestamps for a clip numbered in a track segment, else ``None``.

    A segment's declared fps is nominal: its grid is the track span split into its frame count,
    so ``seg_step`` seconds separate consecutive segment frames. Times, not indices, because only
    the file being decoded knows its own frame rate.
    """
    step = clip.extra.get("seg_step")
    if step is None:
        return None
    t0 = clip.extra["seg_t0"]
    return [t0 + i * step for i in range(clip.start_frame, clip.end_frame)]


def decode_source(clip: SignClip, store: str | Path | None, video_root: Path,
                  index_cache: dict[Path, dict[str, dict]]) -> dict:
    """``read_clip`` source args: the clip store when it holds the clip, else the video.

    Store frames are byte-identical to the source's, so the two paths are interchangeable;
    ``base`` shifts the window into the stored file's own frame numbering.
    """
    # A mixture clip carries its component's store; a plain dataset has one for all clips.
    store = clip.extra.get("clip_store") or store
    if store is not None:
        store = Path(store)
        index = index_cache.get(store)
        if index is None:
            index = index_cache[store] = clip_store.load_index(store)
        entry = index.get(clip.clip_id)
        if entry is not None:
            return dict(path=entry["path"],
                        start_frame=clip.start_frame - entry["base"],
                        end_frame=clip.end_frame - entry["base"],
                        times=None, indices=entry.get("idxs_rel"), skip_repeats=False)
    return dict(path=clip.resolved_video_path(video_root),
                start_frame=clip.start_frame, end_frame=clip.end_frame,
                times=source_times(clip), indices=None,
                skip_repeats=bool(clip.extra.get("skip_repeats", False)))


class ClipDataset(Dataset):
    def __init__(
        self,
        clips: list[SignClip],
        video_root: str | Path,
        num_frames: int,
        resolution: tuple[int, int],
        load_video: bool = True,
        cond_strategy: str = "outside_gloss",
        num_candidates: int = 8,
        cutout_dir: str | Path | None = None,
        fill_on_miss: bool = False,
        cutout_opts: dict | None = None,
        slowmo_speed: int = 1,
        slowmo_strategy: str = "bit",
        clip_store: str | Path | None = None,
        cutout_persist: str = "array",
        cutout_faces: str | Path | None = None,
    ):
        if not clips:
            raise RuntimeError("ClipDataset received zero clips after filtering")
        if load_video and cutout_dir is None:
            raise ValueError("load_video=True requires cutout_dir: the cutout cache is the video source")
        if fill_on_miss and cutout_dir is None:
            raise ValueError("fill_on_miss=True requires cutout_dir")
        if cutout_persist not in CUTOUT_PERSIST:
            raise ValueError(f"cutout.persist={cutout_persist!r} must be one of {CUTOUT_PERSIST}")
        # A miss under fill_on_miss cuts afresh; `persist` says whether the result is written back, and as which payload.
        self.cutout_persist = cutout_persist
        # Face pre-pass root (``scripts/face_prepass.py``); set, a fresh cut needs the window's faces file.
        self.cutout_faces = resolve_path(cutout_faces) if cutout_faces else None
        self.clips = clips
        self.video_root = resolve_path(video_root)
        self.num_frames = num_frames
        self.resolution = tuple(resolution)
        self.load_video = load_video
        self.cond_strategy = cond_strategy
        self.num_candidates = num_candidates
        # The cutout cache is the video source; a miss runs the pipeline only under fill_on_miss.
        self.cutout_dir = resolve_path(cutout_dir) if cutout_dir else None
        self.fill_on_miss = bool(fill_on_miss)
        self.cutout_opts = dict(cutout_opts or {})
        self._pipeline = None
        # slowmo_speed >= 2 builds the window from its first ~num_frames/speed real frames.
        self.slowmo_speed = int(slowmo_speed)
        self.slowmo_strategy = slowmo_strategy
        # Pre-extracted source clips (export_clip_cache.py); hits replace the source-video decode.
        self.clip_store = resolve_path(clip_store) if clip_store else None
        self._clip_store_indexes: dict[Path, dict[str, dict]] = {}

    def __len__(self) -> int:
        return len(self.clips)

    def _decode_source(self, clip: SignClip) -> dict:
        """``read_clip`` source args: the clip store when it holds the clip, else the video."""
        return decode_source(clip, self.clip_store, self.video_root, self._clip_store_indexes)

    def cond_frames(self, clip: SignClip, present: list[int] | None = None) -> list[int] | None:
        """Candidate conditioning-frame indices, or ``None`` for clips with no ``cond_seed``.

        ``present`` is in **output** coords (it comes off the cutout); a source frame counts as
        present when any of its output frames does.
        """
        if "cond_seed" not in clip.extra:
            return None
        speed = int(clip.extra.get("slowmo_speed", self.slowmo_speed))
        if present is not None and speed >= 2:
            present = sorted({i // speed for i in present})
        # clip.num_frames is the *source* window length: selection happens in source coords and
        # select_clip_cond_frames maps the result to output coords.
        return select_clip_cond_frames(
            clip, clip.num_frames, self.cond_strategy, self.num_candidates, present
        )

    def __getitem__(self, idx: int) -> ClipSample:
        clip = self.clips[idx]

        video: torch.Tensor | None = None
        present: list[int] | None = None
        bg_colour: str | None = None
        face_mean: np.ndarray | None = None
        n_real = min(clip.num_frames, self.num_frames)
        if self.load_video:
            video, n_real, present, bg_colour, face_mean = self._read_cutout(clip)

        cond_idxs = self.cond_frames(clip, present)
        gloss_spans = clip_gloss_spans(clip, n_real)
        glosses = [str(s["gloss"]) for s in clip.extra.get("spots") or ()]
        # A spot without the flag counts as a target: only packed extras are ever marked False.
        targets = [bool(s.get("target", True)) for s in clip.extra.get("spots") or ()]
        aux = [bool(s.get("aux", False)) for s in clip.extra.get("spots") or ()]
        return ClipSample(
            clip_id=clip.clip_id,
            video_id=clip.video_id,
            dataset=clip.dataset,
            text=clip.text,
            num_frames=n_real,
            start_frame=clip.start_frame,
            end_frame=clip.end_frame,
            video=video,
            cond_frame_idxs=cond_idxs,
            glosses=glosses or None,
            gloss_spans=gloss_spans or None,
            gloss_spans_full=clip_gloss_spans_full(clip) or None,
            gloss_targets=targets or None,
            gloss_aux=aux or None,
            bg_colour=bg_colour,
            face_mean=face_mean,
            text_variants=clip.extra.get("text_variants"),
        )

    def pipeline(self, root: Path):
        """The resident cutout pipeline, built on first use (~30 s: sapiens worker, BiT, rf-detr).

        Holds CUDA state once built, so a DataLoader over this dataset must run ``num_workers=0``.
        """
        from ...preprocessing.pipeline import CutoutConfig, CutoutPipeline

        if self._pipeline is None:
            self._pipeline = CutoutPipeline(
                CutoutConfig(resolution=self.resolution[0], slowmo=self.slowmo_strategy, **self.cutout_opts),
                scratch=Path(root) / ".work")
        return self._pipeline

    def close(self) -> None:
        """Release the pipeline's GPU workers (the matting subprocess outlives a plain exit otherwise)."""
        if self._pipeline is not None:
            self._pipeline.close()
            self._pipeline = None

    def _fill_cutout(self, clip: SignClip, root: Path) -> tuple[np.ndarray, str, int, np.ndarray | None]:
        """Cut the missing cutout afresh and write it back per ``cutout_persist``. ``(array, colour name, real frames,
        signer face mean)``; GPU-only, ~8-20 s."""
        from ...preprocessing.cache import cutout_key, cutout_path, face_path, save_cutout

        key = cutout_key(clip)
        arr, rec, alpha = self._cut_cutout(clip, root, key)
        if self.cutout_persist != "none":
            # A source background's colour is data dependent, so the name only exists after the run.
            save_cutout(arr, cutout_path(root, clip.dataset, clip.video_id, key, rec["bg_colour"],
                                         fmt=self.cutout_persist),
                        fps=self._pipeline.cfg.fps, real_frames=rec["real_frames"], alpha=alpha)
            if "signer_faces" in rec:
                np.savez(face_path(cutout_path(root, clip.dataset, clip.video_id, key, rec["bg_colour"])),
                         **rec["signer_faces"])
        mean = rec["signer_faces"]["mean"] if "signer_faces" in rec else None
        return arr, rec["bg_colour"], int(rec["real_frames"]), _face_mean(mean)

    def window_frames(self, clip: SignClip, full: bool = False):
        """The window's source frames as RGB uint8, framed as the loader frames them, with no padding.

        With ``full`` also ``(whole video frames, crop box in their pixels)`` for the full-frame bystander
        filter, or ``None`` when the clip has no box or the box leaves the frame; read in the same decode.
        """
        crop, crop_frac = clip.extra.get("crop"), clip.extra.get("crop_frac")
        boxed = crop is not None or crop_frac is not None
        whole, _ = self._decode_fast(clip)
        if whole is not None:
            if not boxed:
                return (whole, None) if full else whole
            box = _full_box(clip, *whole[0].shape[:2])
            if box is not None:
                x0, y0, x1, y1 = box
                cut = [np.ascontiguousarray(f[y0:y1, x0:x1]) for f in whole]
                return (cut, (whole, box)) if full else cut
        src = self._decode_source(clip)
        read = dict(path=src["path"], start_frame=src["start_frame"], end_frame=src["end_frame"], num_frames=self._source_len(clip),
                    times=src["times"], indices=src["indices"], skip_repeats=src["skip_repeats"])

        def frames_of(video, n_real):
            return [np.ascontiguousarray(f) for f in
                    (video[:n_real].clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()]

        if full and boxed:
            whole = frames_of(*read_clip(**read))
            box = _full_box(clip, *whole[0].shape[:2])
            if box is not None:
                x0, y0, x1, y1 = box
                return [np.ascontiguousarray(f[y0:y1, x0:x1]) for f in whole], (whole, box)
        frames = frames_of(*read_clip(**read, crop=crop, crop_frac=crop_frac))
        return (frames, None) if full else frames

    def sampled_whole_frames(self, clip: SignClip, step: int) -> tuple[list[np.ndarray], int]:
        """Every ``step``-th of the whole frames ``window_frames(clip, full=True)`` hands the cut-out, and their count;
        decodes only those frames when :meth:`_decode_fast` can."""
        sampled, n = self._decode_fast(clip, step)
        boxed = clip.extra.get("crop") is not None or clip.extra.get("crop_frac") is not None
        if sampled is not None and (not boxed or _full_box(clip, *sampled[0].shape[:2]) is not None):
            return sampled, n
        frames, full = self.window_frames(clip, full=True)
        whole = full[0] if full is not None else frames
        return whole[::step], len(whole)

    def _source_len(self, clip: SignClip) -> int:
        from ..slowmo import source_frames_for

        speed = max(int(clip.extra.get("slowmo_speed", self.slowmo_speed)), 1)
        return source_frames_for(self.num_frames, speed) if speed >= 2 else self.num_frames

    def _decode_fast(self, clip: SignClip, step: int = 1) -> tuple[list[np.ndarray] | None, int]:
        """Every ``step``-th whole frame of the window and the window's frame count, via one PyAV seek (bit-exact with
        decord, which indexes a whole BOBSL episode on open); ``(None, 0)`` for a clip store, a ``skip_repeats`` video or
        a variable-rate file."""
        from ..video import clip_indices, decode_frames, video_rate

        src = self._decode_source(clip)
        if src["indices"] is not None or src["skip_repeats"]:
            return None, 0
        fps, total = video_rate(src["path"])
        idxs = clip_indices(src["path"], total, fps, src["start_frame"], src["end_frame"], self._source_len(clip), src["times"])
        frames = decode_frames(src["path"], idxs[::step])
        return (None, 0) if frames is None else (list(frames), len(idxs))

    def _cut_cutout(self, clip: SignClip, root: Path, key: str) -> tuple[np.ndarray, dict, np.ndarray]:
        """Run the full pipeline over the window's source frames: ``(cutout, record, soft alpha)``."""
        speed = max(int(clip.extra.get("slowmo_speed", self.slowmo_speed)), 1)
        pipeline = self.pipeline(root)
        frames, full = self.window_frames(clip, full=True)
        faces = None
        if self.cutout_faces is not None:
            from ...preprocessing.faces import faces_path, load_faces

            faces = load_faces(faces_path(self.cutout_faces, clip.dataset, clip.video_id, key))
        cutout, rec, alpha = pipeline.run(frames, key, factor=speed, target_len=self.num_frames, full=full,
                                          with_alpha=True, faces=faces)
        return np.stack(cutout), rec, alpha

    def _read_cutout(self, clip: SignClip) -> tuple[torch.Tensor, int, list[int], str, np.ndarray | None]:
        """The cached cutout as ``[T, C, H, W]`` in [0, 1], its real length, present frames, colour name and the signer's
        ArcFace mean (``__face.npz``; ``None`` without one or when the signer showed no face).

        The signer-free frames were already dropped when the clip was cut, and the tail already
        holds the closing pose, so this only has to recover where that hold begins.
        """
        from ...preprocessing.cache import (cutout_colour, cutout_key, cutout_real_frames, face_path, find_cutout,
                                            load_cutout)

        root = clip.extra.get("cutout_dir") or self.cutout_dir
        path = find_cutout(root, clip.dataset, clip.video_id, cutout_key(clip))
        # A sub-window (scripts/select_subwindows.py) is frames [offset, offset + num_frames) of its parent's cutout.
        offset = int(clip.extra.get("cutout_offset", 0))
        shape = (self.num_frames, self.resolution[0], self.resolution[1], 3)
        if path is not None:
            arr, colour = load_cutout(path, (offset + shape[0], *shape[1:])), cutout_colour(path)
            n_real = min(max(cutout_real_frames(path, arr) - offset, 0), self.num_frames)
            arr = arr[offset:]
            fp = face_path(path)
            face_mean = _face_mean(np.load(fp)["mean"]) if fp.exists() else None
        elif "cutout_offset" in clip.extra:  # filling would cut the sub-window under its parent's key
            raise FileNotFoundError(f"no parent cutout {cutout_key(clip)} for sub-window {clip.clip_id} under {root}")
        elif self.fill_on_miss:
            arr, colour, n_real, face_mean = self._fill_cutout(clip, root)
        else:
            raise FileNotFoundError(
                f"no cutout for {clip.clip_id} under {root}; run scripts/preview_preprocessing.py "
                f"over this split or set cutout.fill_on_miss=true")
        speed = max(int(clip.extra.get("slowmo_speed", self.slowmo_speed)), 1)
        # Frame 0 is the latent anchor and never a candidate, so a clip that does not reach a whole
        # source step past it leaves the conditioning pool empty and aborts the encoder.
        if n_real <= speed:
            raise RuntimeError(
                f"cutout for {clip.clip_id} is {n_real} frames before the held tail, too few to "
                f"condition on at slowmo_speed={speed}; drop it with filter.exclude_glosses")
        video = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        return video, n_real, list(range(n_real)), colour, face_mean


def _full_box(clip: SignClip, h: int, w: int) -> tuple[int, int, int, int] | None:
    """The clip's crop box in an ``h`` x ``w`` source frame (as ``read_clip`` places it), ``None`` when it leaves the frame."""
    crop_frac = clip.extra.get("crop_frac")
    if crop_frac is not None:
        box = (max(0, round(crop_frac[0] * w)), max(0, round(crop_frac[1] * h)),
               min(w, round(crop_frac[2] * w)), min(h, round(crop_frac[3] * h)))
    else:
        box = tuple(int(v) for v in clip.extra["crop"])
    x0, y0, x1, y1 = box
    return box if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h else None


def _face_mean(mean: np.ndarray | None) -> np.ndarray | None:
    """A stored signer face mean as float32, ``None`` for the zeros ``signer_faces`` writes when no face was seen."""
    if mean is None or not np.any(mean):
        return None
    return np.asarray(mean, np.float32)


def collate(batch: list[ClipSample]) -> ClipBatch:
    have_video = batch[0].video is not None
    stackable = (
        have_video
        and all(b.video is not None and b.video.shape == batch[0].video.shape for b in batch)
    )
    if have_video and stackable:
        video: torch.Tensor | list[torch.Tensor] | None = torch.stack(
            [b.video for b in batch]
        )
    elif have_video:
        video = [b.video for b in batch]
    else:
        video = None

    have_cond_list = batch[0].cond_frame_idxs is not None
    have_gloss = batch[0].glosses is not None or batch[0].gloss_spans is not None
    return ClipBatch(
        clip_id=[b.clip_id for b in batch],
        video_id=[b.video_id for b in batch],
        dataset=[b.dataset for b in batch],
        text=[b.text for b in batch],
        num_frames=[b.num_frames for b in batch],
        start_frame=[b.start_frame for b in batch],
        end_frame=[b.end_frame for b in batch],
        video=video,
        cond_frame_idxs=[b.cond_frame_idxs for b in batch] if have_cond_list else None,
        glosses=[b.glosses or [] for b in batch] if have_gloss else None,
        gloss_spans=[b.gloss_spans or [] for b in batch] if have_gloss else None,
        gloss_spans_full=[b.gloss_spans_full or [] for b in batch] if have_gloss else None,
        gloss_targets=[b.gloss_targets or [] for b in batch] if have_gloss else None,
        gloss_aux=[b.gloss_aux or [] for b in batch] if have_gloss else None,
        bg_colour=[b.bg_colour for b in batch],
        face_mean=[b.face_mean for b in batch],
        text_variants=[b.text_variants for b in batch] if batch[0].text_variants is not None else None,
    )
