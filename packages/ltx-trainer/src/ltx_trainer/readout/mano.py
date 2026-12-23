"""MANO (right hand, flat_hand_mean, no PCA) as a rotation-matrix-in, OpenPose-21-joints-out layer, the convention of
WiLoR and ACE-Ego-Hand. Left hands are handled mirrored: x -> -x on the joints, mirrored back on the outputs.

    layer = ManoLayer().cuda()
    joints, verts = layer(rotmats [N, 16, 3, 3], betas [N, 10])  # wrist-relative metres
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

MANO_DIR = Path(os.environ.get("MANO_DIR", "checkpoints/models"))
TIP_IDS = [744, 320, 443, 554, 671]  # thumb, index, middle, ring, pinky tip vertices
MANO_TO_OP = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
MIRROR = torch.tensor([-1.0, 1.0, 1.0])


def rot6d_to_rotmat(x: Tensor) -> Tensor:
    """[..., 6] -> [..., 3, 3] (Zhou et al. 2019, columns from Gram-Schmidt)."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.linalg.cross(b1, b2, dim=-1)], dim=-1)


def rotmat_to_rot6d(r: Tensor) -> Tensor:
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def axis_angle_to_rotmat(aa: Tensor) -> Tensor:
    angle = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = aa / angle
    kx, ky, kz = k.unbind(-1)
    zero = torch.zeros_like(kx)
    kmat = torch.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    s, c = angle.sin()[..., None], angle.cos()[..., None]
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).expand_as(kmat)
    return eye + s * kmat + (1 - c) * kmat @ kmat


class _Chumpy:
    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> type:
        return _Chumpy if module.startswith("chumpy") else super().find_class(module, name)


def load_mano(path: Path) -> dict:
    """MANO_RIGHT.pkl as downloaded: its `shapedirs` is a chumpy selection, and chumpy does not install on Python 3.13."""
    with open(path, "rb") as f:
        data = _Unpickler(f, encoding="latin1").load()
    sel = data["shapedirs"]
    if isinstance(sel, _Chumpy):
        data["shapedirs"] = np.asarray(sel.a.x).ravel()[sel.idxs].reshape(sel.preferred_shape)
    return data


class ManoLayer(nn.Module):
    """smplx MANO right-hand buffers with an lbs that takes rotation matrices directly (no acos round trip)."""

    def __init__(self, mano_dir: Path = MANO_DIR) -> None:
        super().__init__()
        import smplx  # noqa: PLC0415

        from smplx.utils import Struct  # noqa: PLC0415

        data = Struct(**load_mano(Path(mano_dir) / "mano" / "MANO_RIGHT.pkl"))
        m = smplx.create(str(mano_dir), model_type="mano", is_rhand=True, use_pca=False, flat_hand_mean=True, data_struct=data)
        for name in ("v_template", "shapedirs", "posedirs", "J_regressor", "lbs_weights"):
            self.register_buffer(name, getattr(m, name).detach().float().clone())
        self.register_buffer("parents", m.parents.detach().clone())
        self.register_buffer("hand_mean", m.hand_mean.detach().float().clone() if hasattr(m, "hand_mean") else torch.zeros(45))
        self.faces = np.asarray(m.faces, dtype=np.int64)

    def forward(self, rotmats: Tensor, betas: Tensor) -> tuple[Tensor, Tensor]:
        """rotmats [N, 16, 3, 3] (global orient first), betas [N, 10] -> joints [N, 21, 3] (OpenPose order),
        vertices [N, 778, 3], both relative to the wrist joint."""
        from smplx.lbs import lbs  # noqa: PLC0415

        verts, joints = lbs(betas, rotmats, self.v_template, self.shapedirs, self.posedirs, self.J_regressor,
                            self.parents, self.lbs_weights, pose2rot=False)  # fmt: skip
        joints = torch.cat([joints, verts[:, TIP_IDS]], dim=1)[:, MANO_TO_OP]
        wrist = joints[:, :1]
        return joints - wrist, verts - wrist
