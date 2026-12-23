"""SMPL-X upper-body meshes from 17 upper-body joints (hand_targets.UPPER) plus MANO hands, for visualisation.

The body (global orient, upper-body joint rotations, 10 betas per clip) is fitted by inverse kinematics to the
pelvis-relative joints; the legs stay at rest. The fingers take the MANO hand pose directly (SMPL-X uses the MANO pose
space; flat_hand_mean on both) and each wrist's local rotation is set so the hand's global orientation equals the MANO
global orient (left hands mirrored back from the right-hand frame). Everything is in the camera frame (y down).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ltx_trainer.readout.hand_targets import UPPER
from ltx_trainer.readout.mano import axis_angle_to_rotmat

SMPLX_DIR = Path(os.environ.get("SMPLX_DIR", "checkpoints/models"))
# SMPL-X kinematic parents of the first 22 body joints
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
FREE = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19]  # upper-body joints the fit may rotate (wrists come from the hands)
MIRROR = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))


class SmplxUpper:
    def __init__(self, device: torch.device) -> None:
        import smplx  # noqa: PLC0415

        self.model = smplx.create(str(SMPLX_DIR), model_type="smplx", gender="neutral", use_pca=False,
                                  flat_hand_mean=True, num_betas=10, ext="npz").to(device).eval()  # fmt: skip
        self.faces = np.asarray(self.model.faces, dtype=np.int64)
        self.device = device
        # vertices whose skinning is dominated by pelvis-and-above upper-body joints (drop legs for rendering)
        w = self.model.lbs_weights.detach().cpu().numpy()
        legs = [1, 2, 4, 5, 7, 8, 10, 11]
        keep_v = w[:, legs].sum(1) < 0.5
        self.upper_faces = self.faces[keep_v[self.faces].all(1)]

    def _forward(self, go: Tensor, pose: Tensor, betas: Tensor, hand_rot: Tensor) -> tuple[Tensor, Tensor]:
        """go [N,3], pose [N,21,3] axis-angle (wrists ignored), betas [N,10], hand_rot [N,2,16,3,3] MANO (right frame).
        Returns joints [N,55,3], verts [N,V,3], pelvis-relative."""
        n = go.shape[0]
        rl = torch.cat([go[:, None], pose], 1)  # [N, 22, 3] local axis-angle
        rot = axis_angle_to_rotmat(rl)  # [N, 22, 3, 3]
        glob = [None] * 22
        for j in range(22):
            glob[j] = rot[:, j] if PARENTS[j] < 0 else glob[PARENTS[j]] @ rot[:, j]
            if j in (20, 21):  # wrist: local rotation that gives the MANO global orientation
                h = hand_rot[:, 0 if j == 20 else 1, 0]
                if j == 20:
                    m = MIRROR.to(h)
                    h = m @ h @ m
                local = glob[PARENTS[j]].transpose(-1, -2) @ h
                rot = torch.cat([rot[:, :j], local[:, None], rot[:, j + 1 :]], 1)
                glob[j] = h
        m = MIRROR.to(hand_rot)
        left = m @ hand_rot[:, 0, 1:] @ m
        right = hand_rot[:, 1, 1:]
        from smplx.lbs import lbs  # noqa: PLC0415

        eye = torch.eye(3, device=go.device).expand(n, 3, 3, 3)  # jaw, left eye, right eye
        full = torch.cat([rot, eye, left, right], 1)  # [N, 55, 3, 3] in SMPL-X joint order
        md = self.model
        verts, joints = lbs(betas, full, md.v_template, md.shapedirs[..., :10], md.posedirs, md.J_regressor,
                            md.parents, md.lbs_weights, pose2rot=False)  # fmt: skip
        pelvis = joints[:, :1]
        return joints - pelvis, verts - pelvis

    def fit(self, joints17: Tensor, hand_rot: Tensor, steps: int = 300) -> tuple[Tensor, Tensor]:
        """joints17 [T,17,3] pelvis-relative (pelvis row 0) of ONE clip, hand_rot [T,2,16,3,3] -> verts [T,V,3],
        joints [T,55,3]. One betas for the clip."""
        t = joints17.shape[0]
        dev = self.device
        joints17, hand_rot = joints17.to(dev).float(), hand_rot.to(dev).float()
        go = torch.tensor([np.pi, 0.0, 0.0], device=dev).repeat(t, 1).requires_grad_(True)  # camera y down: flip
        pose = torch.zeros(t, 21, 3, device=dev, requires_grad=True)
        betas = torch.zeros(1, 10, device=dev, requires_grad=True)
        free = torch.zeros(21, 1, device=dev)
        free[[j - 1 for j in FREE]] = 1.0
        opt = torch.optim.Adam([go, pose, betas], lr=0.05)
        for step in range(steps):
            j, _ = self._forward(go, pose * free, betas.expand(t, -1), hand_rot)
            err = (j[:, UPPER] - joints17).norm(dim=-1).mean()
            loss = err + 1e-3 * (pose * free).square().sum(-1).mean() + 1e-3 * betas.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step == steps // 2:
                for g in opt.param_groups:
                    g["lr"] = 0.01
        with torch.no_grad():
            j, v = self._forward(go, pose * free, betas.expand(t, -1), hand_rot)
            self.last_err_mm = float((j[:, UPPER] - joints17).norm(dim=-1).mean() * 1000)
        return v, j
