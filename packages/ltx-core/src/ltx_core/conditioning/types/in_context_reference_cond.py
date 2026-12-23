"""In-context reference conditioning: a reference clip appended time-aligned with a target span and
spatially offset below the frame, so RoPE addresses it by *when* it should be reproduced.

Shared by the keyframe training strategy and inference, so both build identical positions.
"""

import torch

from ltx_core.components.patchifiers import VideoLatentPatchifier, get_pixel_coords
from ltx_core.conditioning.item import ConditioningItem
from ltx_core.conditioning.mask_utils import extend_keyframes_mask, update_attention_mask
from ltx_core.tools import VideoLatentTools
from ltx_core.types import LatentState, SpatioTemporalScaleFactors, VideoLatentShape


def reference_time_bounds(
    num_latent_frames: int,
    span: tuple[int, int],
    temporal_factor: int = 8,
    drop_first_latent: bool = True,
) -> torch.Tensor:
    """``[F_kept, 2]`` target pixel-frame ``[start, end)`` of each kept reference latent frame.

    The reference's own causal pixel extent (latent 0 = pixel 0, latent k = pixels 8k-7..8k) is
    stretched linearly onto the inclusive target ``span``, so the sign lands where the caption says.
    """
    f = temporal_factor
    first = 1 if drop_first_latent else 0
    ks = torch.arange(first, num_latent_frames, dtype=torch.float32)
    start = torch.where(ks == 0, torch.zeros_like(ks), f * ks - (f - 1))
    end = torch.where(ks == 0, torch.ones_like(ks), f * ks + 1)
    lo, hi = float(first), float(f * (num_latent_frames - 1) + 1)
    s, e = float(span[0]), float(span[1]) + 1.0
    scale = (e - s) / (hi - lo)
    return torch.stack([s + (start - lo) * scale, s + (end - lo) * scale], dim=1)


def reference_positions(
    patchifier: VideoLatentPatchifier,
    latent_shape: VideoLatentShape,
    times: torch.Tensor,
    scale_factors: SpatioTemporalScaleFactors,
    spatial_scale: float | torch.Tensor,
    y_offset_px: float | torch.Tensor,
    fps: float,
    device: torch.device,
    x_offset_px: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    """``[B, 3, N, 2]`` positions of a reference block: time from ``times`` (``[B, F, 2]`` or ``[F, 2]``
    pixel frames, converted to seconds), space scaled by ``spatial_scale`` then shifted; scale and offsets
    may be per row (``[B]``), which places a face crop onto each target's face box."""
    coords = patchifier.get_patch_grid_bounds(output_shape=latent_shape, device=device)
    positions = get_pixel_coords(coords, scale_factors, causal_fix=False).to(torch.float32)
    frame_idx = coords[:, 0, :, 0].long()  # [B, N]: the latent frame each token sits in
    t = times.to(device=device, dtype=torch.float32)
    if t.dim() == 2:
        t = t.unsqueeze(0)
    t = t.expand(coords.shape[0], -1, -1)
    positions[:, 0] = torch.gather(t, 1, frame_idx.unsqueeze(-1).expand(-1, -1, 2)) / fps

    def per_row(v: float | torch.Tensor) -> float | torch.Tensor:
        return v.to(device=device, dtype=torch.float32).view(-1, 1, 1) if isinstance(v, torch.Tensor) else v

    scale = per_row(spatial_scale)
    positions[:, 1] = positions[:, 1] * scale + per_row(y_offset_px)
    positions[:, 2] = positions[:, 2] * scale + per_row(x_offset_px)
    return positions


def warp_time_bounds(bounds: torch.Tensor, span: tuple[int, int], ref_peak: float, target_peak: float) -> torch.Tensor:
    """Re-time ``reference_time_bounds(..., span)`` piecewise-linearly so the reference's peak (a fraction of its
    own span) lands on ``target_peak`` (pixel frame); the span's ends stay where they are."""
    s, e = float(span[0]), float(span[1]) + 1.0
    rp = min(max(ref_peak, 0.05), 0.95)
    tp = min(max(target_peak, s + rp * 0.1 * (e - s)), e - (1 - rp) * 0.1 * (e - s))
    u = (bounds - s) / (e - s)
    return torch.where(u <= rp, s + u / rp * (tp - s), tp + (u - rp) / (1 - rp) * (e - tp))


class VideoConditionByInContextReference(ConditioningItem):
    """Append a clean reference clip whose tokens sit at the target's time axis over ``times`` and
    below the frame in space (``y_offset_px``), scaled by ``spatial_scale`` to the target's extent.

    Args:
        latent: Reference latents ``[B, C, F, H, W]`` (already without latent 0 if trained so).
        times: ``[F, 2]`` target pixel-frame bounds per latent frame (:func:`reference_time_bounds`).
        spatial_scale: target latent height / reference latent height.
        y_offset_px: pixel offset added to the height axis (the target's pixel height puts it below).
        strength: 1.0 keeps the reference clean; 0.0 denoises it with the target.
    """

    def __init__(
        self,
        latent: torch.Tensor,
        times: torch.Tensor,
        spatial_scale: float,
        y_offset_px: float,
        strength: float = 1.0,
    ):
        self.latent = latent
        self.times = times
        self.spatial_scale = spatial_scale
        self.y_offset_px = y_offset_px
        self.strength = strength

    def apply_to(self, latent_state: LatentState, latent_tools: VideoLatentTools) -> LatentState:
        tokens = latent_tools.patchifier.patchify(self.latent)
        positions = reference_positions(
            latent_tools.patchifier,
            VideoLatentShape.from_torch_shape(self.latent.shape),
            self.times,
            latent_tools.scale_factors,
            self.spatial_scale,
            self.y_offset_px,
            latent_tools.fps,
            self.latent.device,
        )
        denoise_mask = torch.full(
            size=(*tokens.shape[:2], 1),
            fill_value=1.0 - self.strength,
            device=self.latent.device,
            dtype=self.latent.dtype,
        )
        new_attention_mask = update_attention_mask(
            latent_state=latent_state,
            attention_mask=None,
            num_noisy_tokens=latent_tools.target_shape.token_count(),
            num_new_tokens=tokens.shape[1],
            batch_size=tokens.shape[0],
            device=self.latent.device,
            dtype=self.latent.dtype,
        )
        return LatentState(
            latent=torch.cat([latent_state.latent, torch.zeros_like(tokens)], dim=1),
            denoise_mask=torch.cat([latent_state.denoise_mask, denoise_mask], dim=1),
            positions=torch.cat([latent_state.positions, positions.to(latent_state.positions.dtype)], dim=2),
            clean_latent=torch.cat([latent_state.clean_latent, tokens], dim=1),
            attention_mask=new_attention_mask,
            # Reference tokens are context, never keyframes: unmarked, as in training.
            keyframes_mask=extend_keyframes_mask(latent_state, tokens.shape[1], marked=False),
            generated_keyframe_layout=latent_state.generated_keyframe_layout,
            generated_keyframes=latent_state.generated_keyframes,
            frozen=latent_state.frozen,
        )
