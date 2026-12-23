"""Whole-body readout head over a frozen backbone's window tokens: MANO hands + SMPL-X upper body, one output per
pixel frame of the native 64-frame sign window.

The decoder is ACE-Ego-Hand's (arXiv 2608.20308, released inference code): every output frame owns query tokens that,
in each of `rounds` rounds, attend within the frame and cross-attend to the token grid of the backbone frame that
covers it, then attend over time to the same token of the other frames. Tokens per frame: one per hand (MANO 6D
rotations, identity-initialised; shape averaged over the clip), 21 per hand (direct wrist-relative 3D + 2D joints),
one body token (SMPL-X 6D rotations of the 22 body joints, the global orientation starting upright facing the camera;
shape averaged over the clip), one per upper-body joint (direct shoulder-rooted 3D + 2D) and 4 registers. Rotations
use the continuous 6D representation (Zhou et al., CVPR 2019); joints come out of the parametric models (MANO /
SMPL-X forward kinematics), the parametrisation that beat direct joint regression in our earlier hand runs, as in
HMR 2.0 / ACE.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ltx_trainer.readout.hand_heads import MAX_TOKENS, TokenNorm
from ltx_trainer.readout.mano import MIRROR, ManoLayer, rot6d_to_rotmat
from ltx_trainer.readout.pose_labels import UPPER, SmplxSkeleton

IMAGE = 512.0
SHOULDERS = (16, 17)
WRISTS = (20, 21)
PX_PER_M = 500.0  # weak-perspective scale at zero init: a 512 px cutout spans about 1 m of upper body


def window_index(num_frames: int, k: int, lead: bool = False) -> tuple[Tensor, Tensor]:
    """(backbone frame, slot) of each window frame: frame f is covered by backbone frame f // k (DiT latents k=8,
    V-JEPA 2 tubelets k=2, DINOv3 frames k=1). `lead`: frame 0 has a backbone frame of its own (causal latent 0)."""
    f = torch.arange(num_frames)
    if lead:
        g = (f - 1).clamp(min=0)
        return torch.where(f == 0, 0, 1 + g // k), torch.where(f == 0, 0, g % k)
    return f // k, f % k


class AceWholeBody(nn.Module):
    N_HAND, N_BODY, N_REG = 2 + 42, 1 + len(UPPER), 4

    def __init__(
        self, dim: int, k: int, num_frames: int = 64, width: int = 384, heads: int = 8, rounds: int = 4,
        lead: bool = False,
    ) -> None:
        super().__init__()
        self.k, self.num_frames, self.lead = k, num_frames, lead
        self.tokens = self.N_HAND + self.N_BODY + self.N_REG
        self.norm = TokenNorm(dim)
        self.proj = nn.Linear(dim, width)
        self.pos = nn.Parameter(torch.randn(1, MAX_TOKENS, width) * 0.02)
        self.queries = nn.Parameter(torch.randn(self.tokens, width) * 0.02)
        self.slot = nn.Parameter(torch.randn(k, 1, width) * 0.02)
        self.time = nn.Parameter(torch.randn(num_frames, 1, width) * 0.02)
        layer = {"d_model": width, "nhead": heads, "dim_feedforward": 4 * width, "dropout": 0.0, "batch_first": True,
                 "norm_first": True}  # fmt: skip
        self.frame_layers = nn.ModuleList(nn.TransformerDecoderLayer(**layer) for _ in range(rounds))
        self.time_layers = nn.ModuleList(nn.TransformerEncoderLayer(**layer) for _ in range(rounds))
        self.out_norm = nn.LayerNorm(width)
        mlp = lambda out: nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, out))  # noqa: E731
        self.hand_rot, self.hand_beta = mlp(16 * 6), nn.Linear(width, 10)
        self.body_rot, self.body_beta = mlp(22 * 6), nn.Linear(width, 10)
        self.joint_out = nn.Linear(width, 5)  # direct 3D (m) + 2D (normalised image coordinates) per joint token
        self.cam = nn.Linear(width, 3)  # weak perspective of the FK skeleton: log scale, shoulder-midpoint offset
        for lin in (self.hand_rot[-1], self.hand_beta, self.body_rot[-1], self.body_beta, self.cam):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.register_buffer("eye16", torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(16), persistent=False)
        self.register_buffer("eye22", torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(22), persistent=False)
        self.register_buffer("upright", torch.diag(torch.tensor([1.0, -1.0, -1.0])), persistent=False)  # camera y down
        self.mano, self.skel = ManoLayer(), SmplxSkeleton()

    def forward(self, feats: Tensor) -> dict[str, Tensor]:
        """feats [B, T, H, W, D] -> dict (F = num_frames):
        hand_rot [B, F, 2, 16, 3, 3] (MANO frame, left mirrored), hand_betas [B, 2, 10], hand_joints / hand_verts
        [B, F, 2, 21|778, 3] wrist-relative, un-mirrored; hand_j3d [B, F, 2, 21, 3] direct, hand_j2d [B, F, 2, 21, 2]
        px;
        body_rot [B, F, 22, 3, 3], body_betas [B, 10], body_joints [B, F, 14, 3] (UPPER, shoulder-rooted, FK),
        body_j3d [B, F, 14, 3] direct, body_j2d [B, F, 14, 2] px;
        hand_glob [B, F, 2, 21, 3] FK hand joints placed on the FK body wrists (shoulder-rooted), body_fk2d /
        hand_fk2d their weak-perspective projections, px."""
        b, t, h, w, _ = feats.shape
        f = self.num_frames
        t_idx, s_idx = (x.to(feats.device) for x in window_index(f, self.k, self.lead))
        mem = self.proj(self.norm(feats)).reshape(b, t, h * w, -1) + self.pos[:, None, : h * w]
        mem = mem[:, t_idx.clamp(max=t - 1)].reshape(b * f, h * w, -1)
        x = (self.queries[None] + self.slot[s_idx] + self.time[:f]).unsqueeze(0).expand(b, -1, -1, -1)
        x = x.reshape(b * f, self.tokens, -1)
        for frame_layer, time_layer in zip(self.frame_layers, self.time_layers, strict=True):
            x = frame_layer(x, mem)
            x = x.reshape(b, f, self.tokens, -1).transpose(1, 2).reshape(b * self.tokens, f, -1)
            x = time_layer(x)
            x = x.reshape(b, self.tokens, f, -1).transpose(1, 2).reshape(b * f, self.tokens, -1)
        x = self.out_norm(x).reshape(b, f, self.tokens, -1)
        hand, hjoint = x[:, :, :2], x[:, :, 2:44].reshape(b, f, 2, 21, -1)
        body, bjoint = x[:, :, 44], x[:, :, 45 : 45 + len(UPPER)]

        hand_rot = rot6d_to_rotmat((self.hand_rot(hand) + self.eye16).reshape(b, f, 2, 16, 6))
        hand_betas = self.hand_beta(hand.mean(1))
        hj, hv = self.mano(hand_rot.reshape(-1, 16, 3, 3), hand_betas[:, None].expand(b, f, 2, 10).reshape(-1, 10))
        mirror = torch.stack([MIRROR, torch.ones(3)]).to(feats.device)[None, None, :, None]
        hj, hv = hj.reshape(b, f, 2, 21, 3) * mirror, hv.reshape(b, f, 2, 778, 3) * mirror

        body_rot = rot6d_to_rotmat((self.body_rot(body) + self.eye22).reshape(b, f, 22, 6))
        body_rot = torch.cat([self.upright @ body_rot[:, :, :1], body_rot[:, :, 1:]], 2)
        body_betas = self.body_beta(body.mean(1))
        bj = self.skel(body_rot, body_betas[:, None].expand(b, f, 10))
        bj = bj - bj[:, :, list(SHOULDERS)].mean(2, keepdim=True)
        hg = hj + bj[:, :, list(WRISTS), None]

        hd, bd = self.joint_out(hjoint), self.joint_out(bjoint)
        to_px = lambda u: (u + 0.5) * IMAGE  # noqa: E731
        cam = self.cam(body)
        scale, centre = PX_PER_M * cam[..., :1].exp(), to_px(cam[..., 1:])

        def project(j: Tensor) -> Tensor:
            lead = (b, f, *[1] * (j.dim() - 3))
            return j[..., :2] * scale.view(*lead, 1) + centre.view(*lead, 2)

        return {"hand_rot": hand_rot, "hand_betas": hand_betas, "hand_joints": hj, "hand_verts": hv,
                "hand_j3d": hd[..., :3] - hd[..., :1, :3], "hand_j2d": to_px(hd[..., 3:]),
                "body_rot": body_rot, "body_betas": body_betas, "body_joints": bj[:, :, UPPER],
                "body_j3d": bd[..., :3], "body_j2d": to_px(bd[..., 3:]),
                "hand_glob": hg, "body_fk2d": project(bj[:, :, UPPER]), "hand_fk2d": project(hg)}  # fmt: skip
