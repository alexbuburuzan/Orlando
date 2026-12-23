from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ...utils.paths import resolve_path
from .. import clip_store
from ..cond_frame import clip_gloss_spans, select_clip_cond_frames
from ..latents import LatentStore, open_latent_store
from ..schema import ClipBatch, ClipSample, SignClip
from ..video import read_clip


_LOG = logging.getLogger(__name__)

CUTOUT_BG_COLOR = (105, 66, 140)  # crop padding, and the cutout palette's purple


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


class ClipDataset(Dataset):
    def __init__(
        self,
        clips: list[SignClip],
        video_root: str | Path,
        num_frames: int,
        resolution: tuple[int, int],
        load_video: bool = True,
        load_latent: bool = False,
        latent_db_path: str | Path | None = None,
        cond_strategy: str = "outside_gloss",
        num_candidates: int = 8,
        cutout_dir: str | Path | None = None,
        fill_on_miss: bool = False,
        cutout_opts: dict | None = None,
        cutout_source_bg: bool = False,
        slowmo_speed: int = 1,
        slowmo_strategy: str = "amt",
        slowmo_opts: dict | None = None,
        clip_store: str | Path | None = None,
    ):
        if not clips:
            raise RuntimeError("ClipDataset received zero clips after filtering")
        if load_latent and latent_db_path is None:
            raise ValueError("load_latent=True requires latent_db_path")
        if fill_on_miss and cutout_dir is None:
            raise ValueError("fill_on_miss=True requires cutout_dir")
        self.clips = clips
        self.video_root = resolve_path(video_root)
        self.num_frames = num_frames
        self.resolution = tuple(resolution)
        self.load_video = load_video
        self.load_latent = load_latent
        self.latent_db_path = resolve_path(latent_db_path) if latent_db_path else None
        self._latent_db: LatentStore | None = None
        self.cond_strategy = cond_strategy
        self.num_candidates = num_candidates
        # The cutout cache is the video source when set: a hit skips decode, slowmo and matting.
        self.cutout_dir = resolve_path(cutout_dir) if cutout_dir else None
        self.fill_on_miss = bool(fill_on_miss)
        self.cutout_opts = dict(cutout_opts or {})
        self.cutout_source_bg = bool(cutout_source_bg)
        self._pipeline = None
        # slowmo_speed >= 2 rebuilds the window from its first ~num_frames/speed real frames.
        self.slowmo_speed = int(slowmo_speed)
        self.slowmo_strategy = slowmo_strategy
        self.slowmo_opts = dict(slowmo_opts or {})
        # Built on first slow-mo sample and reused. Holds CUDA state, so the DataLoader over this
        # dataset must run num_workers=0 — interpolators can't init CUDA in forked workers.
        self._interpolator = None
        # Pre-extracted source clips (export_clip_cache.py); hits replace the source-video decode.
        self.clip_store = resolve_path(clip_store) if clip_store else None
        self._clip_store_index: dict[str, dict] | None = None

    def __len__(self) -> int:
        return len(self.clips)

    def _record(self, video_id: str, clip_id: str) -> dict:
        if self._latent_db is None:
            self._latent_db = open_latent_store(self.latent_db_path, readonly=True)
        key = f"{video_id}/{clip_id}"
        record = self._latent_db.get(key)
        if record is None:
            raise KeyError(f"latent for key={key!r} not in {self.latent_db_path}")
        return record

    def _decode_source(self, clip: SignClip) -> dict:
        """``read_clip`` source args: the clip store when it holds the clip, else the video.

        Store frames are byte-identical to the source's, so the two paths are interchangeable;
        ``base`` shifts the window into the stored file's own frame numbering.
        """
        if self.clip_store is not None:
            if self._clip_store_index is None:
                self._clip_store_index = clip_store.load_index(self.clip_store)
            entry = self._clip_store_index.get(clip.clip_id)
            if entry is not None:
                return dict(path=entry["path"],
                            start_frame=clip.start_frame - entry["base"],
                            end_frame=clip.end_frame - entry["base"],
                            times=None, indices=entry.get("idxs_rel"))
        return dict(path=clip.resolved_video_path(self.video_root),
                    start_frame=clip.start_frame, end_frame=clip.end_frame,
                    times=source_times(clip), indices=None)

    def _read_video(self, clip: SignClip) -> tuple[torch.Tensor, int]:
        """Decode the clip's window. Framing is per-clip (``extra["crop"]``), never per-dataset."""
        src = self._decode_source(clip)
        return read_clip(
            src["path"],
            src["start_frame"],
            src["end_frame"],
            num_frames=self.num_frames,
            resize=self.resolution,
            crop=clip.extra.get("crop"),
            crop_frac=clip.extra.get("crop_frac"),
            pad_color=CUTOUT_BG_COLOR,
            times=src["times"],
            indices=src["indices"],
        )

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
        n_real = min(clip.num_frames, self.num_frames)
        if self.load_video and self.cutout_dir is not None:
            video, n_real, present = self._read_cutout(clip)
        elif self.load_video:
            video, n_real = self._read_video(clip)
            speed = int(clip.extra.get("slowmo_speed", self.slowmo_speed))
            if speed >= 2:
                from ..slowmo import apply_slowmo, build_interpolator, slowmo_output_len

                if self._interpolator is None:
                    self._interpolator = build_interpolator(self.slowmo_strategy, **self.slowmo_opts)
                video = apply_slowmo(
                    video,
                    speed,
                    self.slowmo_strategy,
                    fps=float(clip.fps),
                    target_len=self.num_frames,
                    num_real=n_real,
                    interpolator=self._interpolator,
                )
                n_real = slowmo_output_len(n_real, speed, self.num_frames)
            if n_real < self.num_frames:  # freeze on the closing pose rather than zero-padding
                video[n_real:] = video[n_real - 1]

        latent: torch.Tensor | None = None
        if self.load_latent:
            record = self._record(clip.video_id, clip.clip_id)
            latent = record["latent"]

        cond_idxs = self.cond_frames(clip, present)
        gloss_spans = clip_gloss_spans(clip, n_real)
        glosses = [str(s["gloss"]) for s in clip.extra.get("spots") or ()]
        return ClipSample(
            clip_id=clip.clip_id,
            video_id=clip.video_id,
            dataset=clip.dataset,
            text=clip.text,
            num_frames=n_real,
            start_frame=clip.start_frame,
            end_frame=clip.end_frame,
            video=video,
            latent=latent,
            cond_frame_idxs=cond_idxs,
            glosses=glosses or None,
            gloss_spans=gloss_spans or None,
        )

    def _fill_cutout(self, clip: SignClip, root: Path) -> np.ndarray:
        """Run the pipeline for one clip and write the cache entry. GPU-only, ~22 s."""
        from ...preprocessing.cache import cutout_key, cutout_path, save_cutout
        from ...preprocessing.pipeline import CutoutConfig, CutoutPipeline

        from ..slowmo import source_frames_for

        speed = int(clip.extra.get("slowmo_speed", self.slowmo_speed))
        if self._pipeline is None:
            self._pipeline = CutoutPipeline(
                CutoutConfig(resolution=self.resolution[0], slowmo=self.slowmo_strategy,
                             source_bg=self.cutout_source_bg, **self.cutout_opts),
                scratch=self.cutout_dir / ".work")
        src = self._decode_source(clip)
        source, n_src = read_clip(
            src["path"],
            src["start_frame"],
            src["end_frame"],
            num_frames=source_frames_for(self.num_frames, speed) if speed >= 2 else self.num_frames,
            crop=clip.extra.get("crop"),
            crop_frac=clip.extra.get("crop_frac"),
            pad_color=CUTOUT_BG_COLOR,
            times=src["times"],
            indices=src["indices"],
        )
        # Padding must not reach the matte: sapiens would spend its budget on signer-free frames.
        frames = [np.ascontiguousarray(f) for f in
                  (source[:n_src].clamp(0, 1) * 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()]
        key = cutout_key(clip)
        source_bg = bool(clip.extra.get("cutout_source_bg", self.cutout_source_bg))
        cutout, rec = self._pipeline.run(frames, key, factor=max(speed, 1),
                                         target_len=self.num_frames, source_bg=source_bg)
        arr = np.stack(cutout)
        # A source background's colour is data dependent, so the name only exists after the run.
        save_cutout(arr, cutout_path(root, clip.dataset, clip.video_id, key,
                                     rec["bg_colour"]), fps=self._pipeline.cfg.fps)
        return arr

    def _read_cutout(self, clip: SignClip) -> tuple[torch.Tensor, int, list[int]]:
        """The cached cutout as ``[T, C, H, W]`` in [0, 1], its real length, and present frames.

        The signer-free frames were already dropped when the clip was cut, and the tail already
        holds the closing pose, so this only has to recover where that hold begins.
        """
        from ...preprocessing.cache import cutout_key, find_cutout, held_tail_start, load_cutout

        root = clip.extra.get("cutout_dir") or self.cutout_dir
        path = find_cutout(root, clip.dataset, clip.video_id, cutout_key(clip))
        shape = (self.num_frames, self.resolution[0], self.resolution[1], 3)
        if path is not None:
            arr = load_cutout(path, shape)
        elif self.fill_on_miss:
            arr = self._fill_cutout(clip, root)
        else:
            raise FileNotFoundError(
                f"no cutout for {clip.clip_id} under {root}; run scripts/preview_preprocessing.py "
                f"over this split or set cutout.fill_on_miss=true")
        n_real = held_tail_start(arr)
        speed = max(int(clip.extra.get("slowmo_speed", self.slowmo_speed)), 1)
        # Frame 0 is the latent anchor and never a candidate, so a clip that does not reach a whole
        # source step past it leaves the conditioning pool empty and aborts the encoder.
        if n_real <= speed:
            raise RuntimeError(
                f"cutout for {clip.clip_id} is {n_real} frames before the held tail, too few to "
                f"condition on at slowmo_speed={speed}; drop it with filter.exclude_glosses")
        video = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
        return video, n_real, list(range(n_real))


def collate(batch: list[ClipSample]) -> ClipBatch:
    have_video = batch[0].video is not None
    have_latent = batch[0].latent is not None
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
    latent = [b.latent for b in batch] if have_latent else None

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
        latent=latent,
        cond_frame_idxs=[b.cond_frame_idxs for b in batch] if have_cond_list else None,
        glosses=[b.glosses or [] for b in batch] if have_gloss else None,
        gloss_spans=[b.gloss_spans or [] for b in batch] if have_gloss else None,
    )
