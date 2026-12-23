"""Keyframe-conditioning training strategy (Signfuse / BOBSL).

Mirrors ltx-core's inference-time keyframe conditioning instead of the stock first-latent-frame
slicing. Each step conditions on two frames: the window's own frame-0 tokens held clean in place
(``VideoConditionByLatentIndex``), plus one candidate from the precomputed ``cond_frame_idxs`` /
``cond_latents`` appended as a clean keyframe block (``VideoConditionByKeyframeIndex``). We never
slice the window latent for conditioning — that leaks ~8 pixel frames through the 8x causal VAE.

Not expressible with the stock ``flexible`` strategy: its intrinsic conditions act in place, and its
reference condition *prepends* tokens carrying their own coordinate frame starting at 0, whereas a
keyframe must be appended carrying the pixel-frame index it occupies inside *this* window's timeline.

When appended, the block lengthens every sample equally (``S + H'*W'``) so ``batch_size > 1``
collates without padding; dropping is therefore a whole-batch decision (see ``_inject_keyframe``).

``cross_clip_cond_p`` re-sources that appended block from a sibling clip of the same video id (same
signer and scene). Its frame index in this window is meaningless, so it is positioned at
``cross_clip_cond_frame_idx`` — past the window, hence outside the generated span — which is the only
signal separating "reference appearance" from "keyframe to hit at time t".

``in_context`` appends one more clean block per sign: a reference clip of that gloss (dictionary entry
or another signer's spotting), time-aligned with the sign's span and placed below the frame in RoPE
space, with the caption variant that points at it. The dataset draws it (`InContextBatchSampler`).

``caption_shift_p`` trains on the leaf's shifted caption twin: the row's window latents 1.. move by its stored
``shift_frames`` in RoPE time (frame 0 stays at 0, held clean), as do its own-clip keyframe and reference times,
and the cross-clip keyframe lands ``cross_clip_cond_gap`` past the shifted window's end.
"""

import json
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from pydantic import BaseModel, Field, model_validator
from torch import Tensor

from ltx_core.components.patchifiers import get_pixel_coords
from ltx_core.conditioning.types.in_context_reference_cond import reference_positions
from ltx_core.model.transformer.modality import Modality
from ltx_core.types import VideoLatentShape
from ltx_trainer import logger
from ltx_trainer.bg_tokens import (
    BgDropConfig,
    PriorRule,
    SamplingDropConfig,
    TokenBlocks,
    full_frame_step,
    gather_tokens,
    segment_keep,
)
from ltx_trainer.datasets import FaceOptions, InContextOptions
from ltx_trainer.timestep_samplers import TimestepSampler
from ltx_trainer.training_strategies.base_strategy import DEFAULT_FPS, ModelInputs
from ltx_trainer.training_strategies.text_to_video import TextToVideoConfig, TextToVideoStrategy


class FaceReferenceConfig(BaseModel):
    """In-context mouthing: another signer's face crop, placed on the target's face box over the mouthed gloss."""

    pairing_file: str = Field(description="mouth_refs.json from counterfactual_refs/select_mouth_refs.py")
    root: str = Field(description="Store root holding face_latents/ (counterfactual_refs/encode_face_refs.py)")
    p: float = Field(
        default=1.0, description="Probability that an in-context draw also carries its face references", ge=0.0, le=1.0
    )
    placement: Literal["level2", "face"] = Field(
        default="level2",
        description="level2: the target's face crop box on a second level below the frame, under the gloss "
        "references (y + 2 frame heights), so x/y line up with the target's face at its scale; face: on the face itself",
    )


class InContextConfig(BaseModel):
    """In-context references: per-clip caption mode and reference draws, appended below the frame."""

    reference_p: float = Field(
        default=0.5,
        description="Share of all clips per epoch served with the placeholder caption and references; the sampler "
        "scales it onto the clips that have a reference for every slot",
        ge=0.0,
        le=1.0,
    )
    dict_p: float = Field(
        default=0.5, description="Per-spot probability of the dictionary reference over a segment", ge=0.0, le=1.0
    )
    reference_spots: Literal["all", "extra"] = Field(
        default="extra",
        description="Which spots get a reference: every spot, or only the non-target (packed extra) spots, the "
        "targets keeping their plain named clause; 'extra' reads gloss_targets and the icl_extra_* captions",
    )
    drop_first_latent: bool = Field(
        default=True, description="Append a reference without its single-pixel-frame latent 0"
    )
    max_ref_frames: int | None = Field(
        default=24,
        description="Cap on appended reference latent frames per clip; a draw over it trains on the plain caption. "
        "None = uncapped.",
        ge=1,
    )
    y_offset_px: int | None = Field(
        default=None, description="Height-axis RoPE offset of the reference block; None = the target's pixel height"
    )
    ref_root: str | None = Field(
        default=None, description="Reference store; None = <preprocessed_data_root>/ref_latents"
    )
    dict_source: str = Field(default="bsldict", description="'source' tag of dictionary references")
    pairing: Literal["label", "counterfactual"] = Field(
        default="label",
        description="label: a random same-label reference from another video (dict_p); counterfactual: a uniform "
        "draw from the spot's list in pairing_file, and a spot with an empty list gets no reference",
    )
    pairing_file: str | None = Field(
        default=None, description="counterfactual_refs.json from counterfactual_refs/select_refs.py"
    )
    faces: FaceReferenceConfig | None = Field(default=None, description="In-context mouthing (face) references")

    @model_validator(mode="after")
    def _pairing_needs_file(self) -> "InContextConfig":
        if self.pairing == "counterfactual" and not self.pairing_file:
            raise ValueError("in_context.pairing 'counterfactual' needs in_context.pairing_file")
        return self


class KeyframeConditioningConfig(TextToVideoConfig):
    """Configuration for the keyframe-conditioning training strategy."""

    name: Literal["keyframe_conditioning"] = "keyframe_conditioning"

    cond_dropout_p: float = Field(
        default=0.0,
        description="Per-STEP (whole-batch) probability of dropping ALL conditioning (pure text-to-video step).",
        ge=0.0,
        le=1.0,
    )

    frame0_cond_p: float = Field(
        default=1.0,
        description=(
            "Per-SAMPLE probability of holding frame 0 clean, drawn independently of the appended keyframe; a row "
            "always keeps at least one of the two, so frame 0 stays held whenever no block is appended."
        ),
        ge=0.0,
        le=1.0,
    )

    frame0_drop_shifted: bool = Field(
        default=False,
        description=(
            "Let frame0_cond_p drop frame 0 on caption-shifted rows too (f81 anneal: keyframe-only "
            "steps at the 25k rate). Off: a shifted row always keeps frame 0 clean. On: a dropped frame 0 stays at "
            "RoPE time 0, noisy and supervised, far from its shifted window; the appended keyframe still conditions it."
        ),
    )

    outside_gloss_cond_p: float = Field(
        default=1.0,
        description=(
            "Per-STEP (whole-batch) probability of keeping the APPENDED outside-gloss keyframe; otherwise no "
            "block is appended at all, exactly as at inference. Frame-0 conditioning is unaffected."
        ),
        ge=0.0,
        le=1.0,
    )

    cross_clip_cond_p: float = Field(
        default=0.0,
        description=(
            "Per-SAMPLE probability of drawing the appended keyframe from a DIFFERENT clip of the same video id "
            "(same signer and scene) instead of this clip; falls back to this clip when there is no sibling."
        ),
        ge=0.0,
        le=1.0,
    )

    keyframe_outside_only: bool = Field(
        default=False,
        description=(
            "Never append a frame of the clip itself: every appended keyframe is a non-overlapping sibling's; a batch "
            "with a row lacking one, and the fixed eval, append nothing (frame 0 still conditions)."
        ),
    )

    cross_clip_cond_frame_idx: int = Field(
        default=250,
        description=(
            "Pixel frame index the cross-clip reference is positioned at — keep it past the window so RoPE puts it "
            "outside the generated span. 250 @ 25fps = 10s, mid-range of the model's 20s positional max_pos."
        ),
        ge=0,
    )

    cross_clip_cond_gap: tuple[int, int] | None = Field(
        default=None,
        description=(
            "Instead of the fixed index: place the cross-clip keyframe a uniform [min, max] pixel frames past the "
            "window's last frame (after any caption shift). Required with caption_shift_p when cross_clip_cond_p > 0."
        ),
    )

    caption_shift_p: float = Field(
        default=0.0,
        description=(
            "Per-SAMPLE probability of training on the leaf's shifted caption twin (shift_* keys): window latents "
            "1.., the own-clip keyframe and reference times move by its shift_frames; frame 0 stays at 0, held clean."
        ),
        ge=0.0,
        le=1.0,
    )

    text_only_sources: list[str] = Field(
        default_factory=list,
        description=(
            "Per-clip 'dataset' tags — the signfuse mixture component name, e.g. ['bsldict'] — trained as pure "
            "text-to-video: no frame-0 hold, no keyframe content, full loss over the window. Others are unaffected."
        ),
    )

    mask_padded_tail: bool = Field(
        default=False,
        description=(
            "Drop the loss on latent frames past `num_real_frames` — the zero-padded tail of a spotting shorter "
            "than the window. Off by default: it changes the supervised span of every existing run."
        ),
    )

    gloss_loss_weight: float = Field(
        default=1.0,
        description="Loss weight on the latent frames inside the gloss span (needs gloss metadata in the latents).",
        ge=0.0,
    )

    non_gloss_loss_weight: float = Field(
        default=1.0,
        description=(
            "Loss weight on supervised latent frames outside the gloss span; 0.0 supervises only the gloss window. "
            "Relative to gloss_loss_weight — compute_loss normalizes by the weight mean."
        ),
        ge=0.0,
    )

    in_context: InContextConfig | None = Field(default=None, description="In-context gloss references (off when None)")

    bg_drop: BgDropConfig | None = Field(
        default=None,
        description="Drop the flat-background tokens of every block from the DiT forward and the loss, by each "
        "clip's stored footprint (<preprocessed_data_root>/bg_masks from scripts/bg_token_masks.py) or, rule prior, "
        "the face-registered reach prior (<preprocessed_data_root>/bg_faces from scripts/signer_reach/face_boxes.py; "
        "ltx_trainer.bg_tokens); off when None. Sampling needs the matching eval.py --bg-drop.",
    )

    @model_validator(mode="after")
    def _shift_needs_gap(self) -> "KeyframeConditioningConfig":
        if self.caption_shift_p > 0 and self.cross_clip_cond_p > 0 and self.cross_clip_cond_gap is None:
            raise ValueError(
                "caption_shift_p with cross_clip_cond_p needs cross_clip_cond_gap (a fixed index collides)"
            )
        if self.keyframe_outside_only and self.cross_clip_cond_p <= 0:
            raise ValueError("keyframe_outside_only needs cross_clip_cond_p > 0 (it loads the sibling frames)")
        if self.cross_clip_cond_gap is not None and not (
            0 < self.cross_clip_cond_gap[0] <= self.cross_clip_cond_gap[1]
        ):
            raise ValueError("cross_clip_cond_gap must be 0 < min <= max")
        return self


@dataclass(frozen=True)
class FixedDraw:
    """Deterministic stand-ins for a step's random draws (fixed eval loss): no dropout, no cross-clip."""

    sigma: Tensor  # [B]
    noise: Tensor  # [B, C, F, H, W], same layout as the window latent
    cond_idx: int = 0  # which stored candidate is appended


def fixed_eval_noise(names: Sequence[str], shape: tuple[int, ...], seed: int) -> Tensor:
    """Fixed-eval noise, one draw per clip seeded by ``crc32(rel_path) ^ seed``."""
    return torch.stack(
        [
            torch.randn(shape, generator=torch.Generator().manual_seed((zlib.crc32(n.encode()) ^ seed) & 0xFFFFFFFF))
            for n in names
        ]
    )


@dataclass
class _VideoTokens:
    """The five per-token tensors that must stay the same length as each other."""

    latent: Tensor
    timesteps: Tensor
    positions: Tensor  # [B, 3, seq_len, 2] — the odd one out, concatenated on dim 2
    targets: Tensor
    loss_mask: Tensor
    grids: list[tuple[int, tuple[int, int, int], str]] = field(default_factory=list)  # (start, (F, H, W), role)
    cross_keyframe: Tensor | None = None  # [B] bool: the appended keyframe came from a sibling clip

    def append_clean_block(
        self, tokens: Tensor, positions: Tensor, grid: tuple[int, int, int] | None = None, role: str = "keyframe"
    ) -> None:
        """Append a conditioning block: timestep 0, zero velocity target, excluded from the loss."""
        batch_size, block_len, _ = tokens.shape
        if grid is not None:
            self.grids.append((self.latent.shape[1], grid, role))
        self.latent = torch.cat([self.latent, tokens], dim=1)
        self.timesteps = torch.cat([self.timesteps, self.timesteps.new_zeros(batch_size, block_len)], dim=1)
        self.positions = torch.cat([self.positions, positions], dim=2)
        self.targets = torch.cat([self.targets, self.targets.new_zeros(tokens.shape)], dim=1)
        self.loss_mask = torch.cat([self.loss_mask, self.loss_mask.new_zeros(batch_size, block_len)], dim=1)


class KeyframeConditioningStrategy(TextToVideoStrategy):
    """Inject one individually-encoded candidate frame as a clean keyframe (see module docstring).

    Reuses :class:`TextToVideoStrategy` for audio handling, loss, data sources and position/timestep
    helpers; only video-input preparation is overridden.
    """

    config: KeyframeConditioningConfig
    # The optimisation step the current micro-batch belongs to, set by the trainer before each training forward;
    # bg_drop.full_frame_p draws from it. None (fixed eval, validation, tests) never trains a full-frame step.
    opt_step: int | None = None

    def _full_frame(self, fixed: FixedDraw | None, n_tokens: int) -> bool:
        """Whether this training micro-batch keeps every token: its optimisation step drew a full-frame step
        (bg_drop.full_frame_p). Never in the fixed eval or outside the training loop (``opt_step`` None)."""
        bg = self.config.bg_drop
        if bg is None or fixed is not None or self.opt_step is None:
            return False
        if not full_frame_step(self.opt_step, bg.full_frame_p):
            return False
        self._full_frame_calls = getattr(self, "_full_frame_calls", 0) + 1
        self.bg_drop_stats = {"full_frame": 1, "kept": n_tokens, "tokens": n_tokens}
        if self._full_frame_calls in (1, 100):
            logger.info(
                f"bg_drop: full-frame step {self.opt_step} (p {bg.full_frame_p}): all {n_tokens} tokens kept "
                f"(full-frame micro-batch {self._full_frame_calls})"
            )
        return True

    def get_dataset_options(self) -> dict[str, Any]:
        """Ask the dataset for a sibling-clip cond frame only when cross-clip conditioning is on."""
        bg = self.config.bg_drop
        options: dict[str, Any] = {
            "sibling_cond_frames": self.config.cross_clip_cond_p > 0.0,
            "caption_shift_p": self.config.caption_shift_p,
            "bg_masks": self.config.bg_drop is not None,
            "bg_prior": None
            if bg is None or bg.rule != "prior"
            else PriorRule(bg.prior_k, bg.prior_mirror, bg.prior_min_score),
        }
        icl = self.config.in_context
        if icl is not None:
            options["in_context"] = InContextOptions(
                reference_p=icl.reference_p,
                dict_p=icl.dict_p,
                reference_spots=icl.reference_spots,
                drop_first_latent=icl.drop_first_latent,
                max_ref_frames=icl.max_ref_frames,
                root=icl.ref_root,
                dict_source=icl.dict_source,
                temporal_factor=self.video_scale_factors.time,
                pairing=icl.pairing,
                pairing_file=icl.pairing_file,
                sibling_buckets=self.config.keyframe_outside_only,
                faces=None
                if icl.faces is None
                else FaceOptions(pairing_file=icl.faces.pairing_file, root=icl.faces.root, p=icl.faces.p),
            )
        return options

    def get_checkpoint_metadata(self) -> dict[str, Any]:
        """Reference geometry an inference pipeline must reproduce (spatial scale follows the shapes)."""
        metadata = super().get_checkpoint_metadata()
        if self.config.bg_drop is not None:
            metadata["bg_drop"] = json.dumps(self.config.bg_drop.model_dump())
        icl = self.config.in_context
        if icl is not None:
            metadata["in_context_drop_first_latent"] = icl.drop_first_latent
            metadata["in_context_y_offset_px"] = "height" if icl.y_offset_px is None else icl.y_offset_px
            metadata["in_context_reference_spots"] = icl.reference_spots
            metadata["in_context_pairing"] = icl.pairing
            if icl.faces is not None:
                metadata["in_context_face_placement"] = icl.faces.placement
        return metadata

    def _inject_references(
        self, tokens: _VideoTokens, latents: dict[str, Any], height: int, fps: float, shift: Tensor
    ) -> None:
        """Append the batch's reference block (all rows carry the same number of reference latents)."""
        ref = latents.get("icl_ref_latents")
        if ref is None:
            return
        ref = ref.to(tokens.latent.dtype)
        shape = VideoLatentShape.from_torch_shape(ref.shape)
        icl = self.config.in_context
        y_offset = height * self.video_scale_factors.height if icl.y_offset_px is None else icl.y_offset_px
        times = latents["icl_ref_times"].to(torch.float32)  # [B, F, 2] pixel frames, shifted with the window
        positions = reference_positions(
            self._video_patchifier,
            shape,
            times + shift.to(times.device).view(-1, 1, 1),
            self.video_scale_factors,
            height / shape.height,
            y_offset,
            fps,
            ref.device,
        )
        tokens.append_clean_block(
            self._video_patchifier.patchify(ref),
            positions,
            grid=(shape.frames, shape.height, shape.width),
            role="reference",
        )

    def _inject_faces(
        self, tokens: _VideoTokens, latents: dict[str, Any], height: int, fps: float, shift: Tensor
    ) -> None:
        """Append the batch's face-crop block, each row's crop tokens laid over its own face crop box."""
        face = latents.get("icl_face_latents")
        if face is None:
            return
        face = face.to(tokens.latent.dtype)
        shape = VideoLatentShape.from_torch_shape(face.shape)
        box = latents["icl_face_box"].to(torch.float32)  # [B, 4] x0, y0, x1, y1 in target pixels
        crop_px = shape.width * self.video_scale_factors.width
        y_off = box[:, 1]
        if self.config.in_context.faces.placement == "level2":
            y_off = y_off + 2 * height * self.video_scale_factors.height
        times = latents["icl_face_times"].to(torch.float32)
        positions = reference_positions(
            self._video_patchifier,
            shape,
            times + shift.to(times.device).view(-1, 1, 1),
            self.video_scale_factors,
            (box[:, 2] - box[:, 0]) / crop_px,
            y_off,
            fps,
            face.device,
            x_offset_px=box[:, 0],
        )
        tokens.append_clean_block(
            self._video_patchifier.patchify(face),
            positions,
            grid=(shape.frames, shape.height, shape.width),
            role="face",
        )

    def _reference_keep(self, tokens: _VideoTokens, latents: dict[str, Any]) -> dict[int, Tensor]:
        """Each reference block's kept tokens: its own latent-rule foreground over its frames, as sampling does; with
        ``bg_drop.keyframe: own`` the keyframe's too (its own silhouette, as ``TokenDropDenoiser`` keeps it)."""
        own = {}
        for start, (f, h, w), role in tokens.grids:
            if role == "reference":
                segments = latents["icl_ref_segments"].to(tokens.latent.device)
            elif role == "keyframe" and self.config.bg_drop.keyframe == "own":
                segments = torch.zeros(tokens.latent.shape[0], f, dtype=torch.long, device=tokens.latent.device)
            else:
                continue
            own[start], _ = segment_keep(
                tokens.latent[:, start : start + f * h * w],
                segments,
                (h, w),
                SamplingDropConfig(),
                self.config.bg_drop.min_foreground,
            )
        return own

    def _build_keyframes(self, cond_latents: Tensor, frame_idxs: Tensor, fps: float) -> tuple[Tensor, Tensor]:
        """Patchify one ``[B, C, 1, H, W]`` conditioning latent per sample into tokens + positions.

        Mirrors ``VideoConditionByKeyframeIndex.apply_to``: offset by the candidate's pixel-frame
        index, narrow the temporal end to a single frame, scale to seconds. ``causal_fix`` is a
        no-op here — it would rewrite frame 0's span to ``[0, 1)``, which the narrowing below does
        unconditionally — so this is correct even for a frame-0 candidate.
        """
        tokens = self._video_patchifier.patchify(cond_latents)  # [B, H'*W', C]

        latent_coords = self._video_patchifier.get_patch_grid_bounds(
            output_shape=VideoLatentShape.from_torch_shape(cond_latents.shape),
            device=cond_latents.device,
        )
        positions = get_pixel_coords(
            latent_coords=latent_coords,
            scale_factors=self.video_scale_factors,
            causal_fix=False,
        ).to(torch.float32)

        offset = frame_idxs.to(positions.device, torch.float32).view(-1, 1, 1)
        positions[:, 0, ...] += offset
        # Single pixel frame: narrow the temporal end to [start, start + 1).
        positions[:, 0, ..., 1:] = positions[:, 0, ..., :1] + 1
        positions[:, 0, ...] /= fps

        return tokens, positions.to(cond_latents.dtype)

    def _text_only_rows(self, latents: dict[str, Any], batch_size: int, device: torch.device) -> Tensor:
        """``[B]`` bool: rows whose ``dataset`` tag is in ``text_only_sources`` (all False if unset)."""
        text_only = set(self.config.text_only_sources)
        sources = latents.get("dataset")
        if not text_only or sources is None:
            return torch.zeros(batch_size, dtype=torch.bool, device=device)
        return torch.tensor([s in text_only for s in sources], device=device)

    def _inject_keyframe(
        self,
        tokens: _VideoTokens,
        clean_window: Tensor,
        latents: dict[str, Any],
        hw: int,
        fps: float,
        shift: Tensor,
        fixed: FixedDraw | None = None,
    ) -> None:
        """Hold frame 0 clean in place + append one random candidate as a clean keyframe block.

        Both are timestep 0 and excluded from the loss, except for ``text_only_sources`` rows, which
        keep frame 0 noisy/supervised and suppress the appended block for the whole batch. A shifted
        row always keeps frame 0: alone at t=0, far from its window, it is never a frame to generate.
        """
        batch_size = tokens.latent.shape[0]
        device = tokens.latent.device
        is_text_only = self._text_only_rows(latents, batch_size, device)

        # Appending is all-or-nothing for the batch: inference appends a block with real content or
        # appends nothing, so every row must agree. A partly-dropped batch could only keep one
        # sequence length by inventing a filler the model never sees at inference. Two reasons to
        # append nothing — the per-step dropout draw, and any text-only row in this batch (which
        # must not be conditioned at all). Set `data.source_homogeneous_batches` to stop paying the
        # second one: it keeps each batch on one source, so no keyframe batch ever meets a text-only row.
        append = not bool(is_text_only.any()) and (
            fixed is not None or torch.rand(()).item() < self.config.outside_gloss_cond_p
        )
        if self.config.keyframe_outside_only and (
            fixed is not None or not bool(torch.as_tensor(latents.get("sibling_cond_valid", False)).all())
        ):
            append = False

        # --- Frame 0: hold the window's own first latent-frame tokens clean (no separate encode). ---
        # Dropped per row with 1 - frame0_cond_p, but only while the appended keyframe still conditions the row.
        keep_frame0 = ~is_text_only
        if append and fixed is None and self.config.frame0_cond_p < 1.0:
            keep_frame0 &= torch.rand(batch_size, device=device) < self.config.frame0_cond_p
        if not self.config.frame0_drop_shifted:  # default: a shifted row always keeps frame 0
            keep_frame0 |= (shift.to(device) > 0) & ~is_text_only
        tokens.latent[keep_frame0, :hw] = clean_window[keep_frame0, :hw].to(tokens.latent.dtype)
        tokens.timesteps[keep_frame0, :hw] = 0.0
        tokens.loss_mask[keep_frame0, :hw] = False

        if not append:
            return

        cond_idx = None if fixed is None else fixed.cond_idx
        num_frames = int(latents["num_frames"][0])
        cond_latents, frame_idxs, tokens.cross_keyframe = self._sample_cond_frames(
            latents, tokens.latent.dtype, shift, num_frames, cond_idx
        )
        tokens.append_clean_block(
            *self._build_keyframes(cond_latents, frame_idxs, fps), grid=(1, *cond_latents.shape[-2:]), role="keyframe"
        )

    def _sample_cond_frames(
        self, latents: dict[str, Any], dtype: torch.dtype, shift: Tensor, num_frames: int, cond_idx: int | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pick one stored candidate per row: ``([B, C, 1, H, W], [B], [B] bool)`` latent + pixel-frame index
        (moved by the row's caption ``shift``, like the window it belongs to) + whether it is a sibling's frame.

        With probability ``cross_clip_cond_p`` a row instead takes a sibling clip's frame, placed at
        ``cross_clip_cond_frame_idx`` or ``cross_clip_cond_gap`` past the (shifted) window's last frame.
        Rows alone in their ``video_id`` dir keep their own candidate, so the realised cross-clip share
        is ``p * (fraction with a sibling)``, not ``p``.
        """
        # Default collate gives a list of K tensors, each [B] (K is fixed by the preprocessor).
        cond_frame_idxs = latents["cond_frame_idxs"]
        idxs = torch.stack(cond_frame_idxs, dim=1) if isinstance(cond_frame_idxs, list) else cond_frame_idxs
        cond_latents = latents["cond_latents"]  # [B, K, C, 1, H, W]

        device = cond_latents.device
        rows = torch.arange(idxs.shape[0], device=idxs.device)
        if cond_idx is None:
            picked = torch.randint(idxs.shape[1], (idxs.shape[0],), device=idxs.device)
        else:
            picked = torch.full((idxs.shape[0],), cond_idx % idxs.shape[1], device=idxs.device)
        chosen = cond_latents[rows, picked].to(dtype=dtype)
        shift = shift.to(device=device, dtype=torch.long)
        frame_idxs = idxs[rows, picked].to(device) + shift

        sibling = latents.get("sibling_cond_latent")
        own = torch.zeros(idxs.shape[0], dtype=torch.bool, device=device)
        if cond_idx is not None or self.config.cross_clip_cond_p <= 0.0 or sibling is None:
            return chosen, frame_idxs, own

        use_cross = (torch.rand(idxs.shape[0], device=device) < self.config.cross_clip_cond_p) & latents[
            "sibling_cond_valid"
        ].to(device)
        if self.config.keyframe_outside_only:
            use_cross = latents["sibling_cond_valid"].to(device)
        if not bool(use_cross.any()):
            return chosen, frame_idxs, own

        chosen = chosen.clone()
        chosen[use_cross] = sibling[use_cross].to(device=device, dtype=dtype)
        gap = self.config.cross_clip_cond_gap
        if gap is None:
            cross_idx = torch.full_like(frame_idxs, self.config.cross_clip_cond_frame_idx)
        else:
            window_end = (num_frames - 1) * self.video_scale_factors.time + shift
            cross_idx = window_end + torch.randint(gap[0], gap[1] + 1, frame_idxs.shape, device=device)
        return chosen, torch.where(use_cross, cross_idx, frame_idxs), use_cross

    @staticmethod
    def _per_frame_to_tokens(per_frame: Tensor, hw: int, seq_len: int, pad_value: float | bool) -> Tensor:
        """``[B, F]`` per latent frame -> ``[B, seq_len]`` per token (tokens are frame-major).

        Any appended conditioning block sits past the window, so it is padded at ``pad_value``.
        """
        tokens = per_frame.repeat_interleave(hw, dim=1)
        if tokens.shape[1] < seq_len:
            pad = tokens.new_full((tokens.shape[0], seq_len - tokens.shape[1]), pad_value)
            tokens = torch.cat([tokens, pad], dim=1)
        return tokens[:, :seq_len]

    def _mask_padded_tail(self, video_loss_mask: Tensor, latents: dict[str, Any], hw: int) -> Tensor:
        """Unsupervise latent frames past ``num_real_frames`` — the zero-padded tail of a short clip.

        Latent ``f`` covers pixel 0 (``f == 0``) or ``[Tf-T+1 … Tf]``, so the last latent holding a
        real pixel (index ``num_real_frames - 1``) is ``ceil((num_real_frames - 1) / T)``; a latent
        that holds even one real pixel is kept, as in ``_gloss_latent_span``. No-op without the field.
        """
        num_real = latents.get("num_real_frames")
        if num_real is None:
            return video_loss_mask

        temporal = self.video_scale_factors.time
        last_real = (num_real.to(video_loss_mask.device).long() - 1).clamp(min=0)
        first_pad = (last_real + temporal - 1) // temporal + 1  # [B]
        frames = torch.arange(int(latents["latents"].shape[2]), device=video_loss_mask.device).unsqueeze(0)
        keep = frames < first_pad.view(-1, 1)
        # Appended tokens pad as True: they are conditioning, already excluded from the loss.
        return video_loss_mask & self._per_frame_to_tokens(keep, hw, video_loss_mask.shape[1], True)

    def _apply_gloss_weight(self, video_loss_mask: Tensor, latents: dict[str, Any], hw: int) -> Tensor:
        """Turn the boolean loss mask into a per-token float weight, in-gloss vs out-of-gloss.

        Conditioning and appended tokens stay at 0. No-op when both weights are 1.0 or gloss metadata
        is absent.
        """
        gloss_w, non_gloss_w = self.config.gloss_loss_weight, self.config.non_gloss_loss_weight
        if gloss_w == 1.0 and non_gloss_w == 1.0:
            return video_loss_mask

        supervised = video_loss_mask.float()
        per_frame = self._gloss_latent_mask(latents, supervised)
        if per_frame is None:
            return video_loss_mask

        weight = non_gloss_w + (gloss_w - non_gloss_w) * per_frame
        return supervised * self._per_frame_to_tokens(weight, hw, supervised.shape[1], non_gloss_w)

    @staticmethod
    def _gloss_latent_mask(latents: dict[str, Any], like: Tensor) -> Tensor | None:
        """``[B, F]``, 1.0 on latent frames holding a sign. ``None`` without gloss metadata."""
        mask = latents.get("gloss_latent_mask")
        return None if mask is None else mask.to(device=like.device, dtype=like.dtype)

    @staticmethod
    def region_losses(video_pred: Tensor, inputs: ModelInputs) -> dict[str, Tensor]:
        """Unweighted per-sample MSE ``[B]`` over all supervised tokens, the gloss tokens and the rest."""
        err = (video_pred.float() - inputs.video_targets.float()).pow(2).mean(dim=-1)  # [B, S]
        supervised = inputs.video_loss_mask > 0

        def mean_over(mask: Tensor) -> Tensor:
            return (err * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        out = {"all": mean_over(supervised)}
        if inputs.video_gloss_mask is not None:
            gloss = supervised & inputs.video_gloss_mask
            out["gloss"] = mean_over(gloss)
            out["nongloss"] = mean_over(supervised & ~gloss)
        return out

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        timestep_sampler: TimestepSampler,
        fixed: FixedDraw | None = None,
    ) -> ModelInputs:
        """Prepare video inputs with a clean keyframe; delegate audio to the parent strategy.

        ``fixed`` replaces every random draw (sigma, noise, candidate, dropout) for the fixed eval loss.
        """
        latents = batch["latents"]
        video_latents = latents["latents"]

        batch_size = video_latents.shape[0]
        num_frames = latents["num_frames"][0].item()
        height = latents["height"][0].item()
        width = latents["width"][0].item()

        # Patchify window latents: [B, C, F, H, W] -> [B, seq_len, C]
        video_latents = self._video_patchifier.patchify(video_latents)

        fps = latents.get("fps", None)
        fps = fps[0].item() if fps is not None else DEFAULT_FPS

        conditions = batch["conditions"]
        video_prompt_embeds = conditions["video_prompt_embeds"]
        audio_prompt_embeds = conditions["audio_prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]

        video_seq_len = video_latents.shape[1]
        device, dtype = video_latents.device, video_latents.dtype

        # Sample noise and sigmas (no first-frame mask: conditioning comes from the keyframe).
        if fixed is None:
            sigmas = timestep_sampler.sample_for(video_latents)
            video_noise = torch.randn_like(video_latents)
        else:
            sigmas = fixed.sigma.to(device=device, dtype=torch.float32)
            video_noise = self._video_patchifier.patchify(fixed.noise.to(device=device, dtype=dtype))

        hw = height * width
        positions = self._get_video_positions(
            num_frames=num_frames,
            height=height,
            width=width,
            batch_size=batch_size,
            fps=fps,
            device=device,
        )
        # Caption shift: the dataset served the shifted caption, so latents 1.. move with it; frame 0 stays at 0.
        shift = latents.get("caption_shift")
        shift = torch.zeros(batch_size) if shift is None or fixed is not None else shift.to(torch.float32)
        if bool((shift > 0).any()):
            positions[:, 0, hw:, :] += (shift.to(device) / fps).view(-1, 1, 1)
        tokens = _VideoTokens(
            latent=(1 - sigmas.view(-1, 1, 1)) * video_latents + sigmas.view(-1, 1, 1) * video_noise,
            timesteps=sigmas.view(-1, 1).expand(batch_size, video_seq_len).clone(),
            positions=positions,
            targets=video_noise - video_latents,  # velocity target
            loss_mask=torch.ones(batch_size, video_seq_len, dtype=torch.bool, device=device),
            grids=[(0, (num_frames, height, width), "target")],
        )

        # Inject the frame-0 hold + one candidate conditioning frame as a clean keyframe.
        if fixed is not None or torch.rand(()).item() >= self.config.cond_dropout_p:
            self._inject_keyframe(tokens, video_latents, latents, hw, fps, shift, fixed)
        if self.config.in_context is not None:
            self._inject_references(tokens, latents, height, fps, shift)
            self._inject_faces(tokens, latents, height, fps, shift)

        if self.config.mask_padded_tail:
            tokens.loss_mask = self._mask_padded_tail(tokens.loss_mask, latents, hw)
        video_loss_mask = self._apply_gloss_weight(tokens.loss_mask, latents, hw)
        gloss_frames = self._gloss_latent_mask(latents, tokens.loss_mask.float())
        video_gloss_mask = (
            None
            if gloss_frames is None
            else self._per_frame_to_tokens(gloss_frames > 0.5, hw, tokens.loss_mask.shape[1], False)
        )

        # Inference marks the target's first latent frame unconditionally (it covers one pixel frame
        # under the causal VAE); appended keyframes stay unmarked, matching `marked=False` there.
        keyframes_mask = torch.zeros(batch_size, tokens.latent.shape[1], 1, device=device, dtype=dtype)
        keyframes_mask[:, :hw] = 1.0

        if self._full_frame(fixed, int(tokens.latent.shape[1])):
            pass  # a full-frame step (bg_drop.full_frame_p): every token stays, background included
        elif self.config.bg_drop is not None:
            # Background tokens leave the sequence (forward and loss): the clip's kept set (footprint or prior), plus
            # the sibling clip's when the keyframe is a sibling's frame, in the target and keyframe blocks.
            foot = latents["bg_mask"].to(device)
            if self.config.bg_drop.keyframe == "footprint" and tokens.cross_keyframe is not None and bool(
                tokens.cross_keyframe.any()
            ):
                cross = tokens.cross_keyframe.view(-1, 1, 1)
                foot = foot | (cross & latents["sibling_bg_mask"].to(device))
            own = self._reference_keep(tokens, latents)
            idx, stats = TokenBlocks(tokens.grids).keep_indices(foot, self.config.bg_drop, tokens.latent.shape[1], own)
            stats["no_mask"] = int((~latents["bg_mask_valid"].to(device)).sum())  # rows that keep every token
            tokens.latent = gather_tokens(tokens.latent, idx)
            tokens.timesteps = gather_tokens(tokens.timesteps, idx)
            tokens.positions = gather_tokens(tokens.positions, idx, dim=2)
            tokens.targets = gather_tokens(tokens.targets, idx)
            video_loss_mask = gather_tokens(video_loss_mask, idx)
            keyframes_mask = gather_tokens(keyframes_mask, idx)
            if video_gloss_mask is not None:
                video_gloss_mask = gather_tokens(video_gloss_mask, idx)
            self._bg_drop_calls = getattr(self, "_bg_drop_calls", 0) + 1
            self.bg_drop_stats = stats
            if self._bg_drop_calls in (1, 100):
                logger.info(
                    f"bg_drop: {stats['kept']}/{stats['tokens']} tokens kept ({stats['foreground']:.2f} foreground, "
                    f"{stats['no_mask']} rows without a footprint)"
                )

        video_modality = Modality(
            enabled=True,
            sigma=sigmas,
            latent=tokens.latent,
            timesteps=tokens.timesteps,
            positions=tokens.positions,
            context=video_prompt_embeds,
            context_mask=prompt_attention_mask,
            keyframes_mask=keyframes_mask,
        )

        audio_modality = audio_targets = audio_loss_mask = None
        if self.config.with_audio:
            audio_modality, audio_targets, audio_loss_mask = self._prepare_audio_inputs(
                batch=batch,
                sigmas=sigmas,
                audio_prompt_embeds=audio_prompt_embeds,
                prompt_attention_mask=prompt_attention_mask,
                batch_size=batch_size,
                device=device,
            )

        return ModelInputs(
            video=video_modality,
            audio=audio_modality,
            video_targets=tokens.targets,
            audio_targets=audio_targets,
            video_loss_mask=video_loss_mask,
            audio_loss_mask=audio_loss_mask,
            video_gloss_mask=video_gloss_mask,
        )
