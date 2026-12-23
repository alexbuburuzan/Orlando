"""Whole-body pose labels from the BOBSL NLF + WiLoR extractions: NLF SMPL-X upper body with WiLoR MANO hands.

Inputs per episode (`<ep>_{combined,wilor,nlf}.h5`): `combined` is the merged signer track (NLF body + one WiLoR hand
per side, joints only); `wilor` / `nlf` hold every detection with its MANO / SMPL-X parameters. For each frame the
merged hands are matched back to their detections (by joints, never by the handedness flag) to recover their real
parameters, then:

1. Hands are assigned to the NLF arms by position alone: a pair that fits the opposite arms better is swapped back, a
   lone hand nearer the other wrist moves there, and a hand far from its wrist is a stray detection and dropped. A
   hand reconstructed as the other hand type cannot sit on that arm (its fingers would be mirrored) and is dropped.
2. The arms are fitted to the hands: per side and frame, rotation offsets on collar / shoulder / elbow move the SMPL-X
   wrist onto WiLoR's 2D wrist (back-projected at NLF's wrist depth with NLF's own pinhole); the wrist takes WiLoR's
   global orientation. Sides without a hand keep NLF exactly; nothing else changes.

Conventions: SMPL-X neutral, flat hand mean, camera frame (y down), metres; MANO rotations are stored the way the
MANO (right-hand) layer consumes them, i.e. left hands mirrored; 2D in cutout pixels (512).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

SMPLX_DIR = Path(os.environ.get("SMPLX_DIR", "checkpoints/models"))
SRC_RES, OUT_RES = 444, 512
CHAIN = {"left": (13, 16, 18), "right": (14, 17, 19)}  # collar, shoulder, elbow
WRIST = {"left": 20, "right": 21}
# SMPL-X upper body: pelvis, spine1-3, neck, collars, head, shoulders, elbows, wrists (the readout's body joints)
UPPER = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
MIRROR = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))


def axis_angle_to_rotmat(aa: Tensor) -> Tensor:
    angle = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = aa / angle
    kx, ky, kz = k.unbind(-1)
    zero = torch.zeros_like(kx)
    kmat = torch.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    s, c = angle.sin()[..., None], angle.cos()[..., None]
    return torch.eye(3, dtype=aa.dtype, device=aa.device) + s * kmat + (1 - c) * kmat @ kmat


def orthonormalise(r: Tensor) -> Tensor:
    """Nearest proper rotations (WiLoR stores its matrices in fp16)."""
    u, _, vt = torch.linalg.svd(r.double())
    d = torch.linalg.det(u @ vt)
    ones = torch.ones_like(d)
    return (u @ torch.diag_embed(torch.stack([ones, ones, d], -1)) @ vt).to(r.dtype)


def geodesic(r: Tensor) -> Tensor:
    return torch.arccos(((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1 + 1e-6, 1 - 1e-6))


class SmplxSkeleton(torch.nn.Module):
    """SMPL-X joints without vertices: J(betas) is linear in the shape, and the posed joints are the forward-
    kinematics translations, exactly what smplx's lbs returns as joints (its pose blend shapes move vertices only)."""

    def __init__(self, num_betas: int = 10) -> None:
        super().__init__()
        import smplx  # noqa: PLC0415

        m = smplx.create(str(SMPLX_DIR), model_type="smplx", gender="neutral", use_pca=False, flat_hand_mean=True,
                         num_betas=num_betas, ext="npz")  # fmt: skip
        jr = m.J_regressor.detach().float()
        self.register_buffer("j_template", jr @ m.v_template.detach().float())  # [55, 3]
        self.register_buffer(
            "j_shapedirs", torch.einsum("jv,vcb->jcb", jr, m.shapedirs[..., :num_betas].detach().float())
        )
        self.parents = m.parents.tolist()

    def forward(self, rot: Tensor, betas: Tensor) -> Tensor:
        """rot [..., J, 3, 3] local rotations of joints 0..J-1 (J <= 55, a parent-closed prefix), betas [..., 10]
        -> joints [..., J, 3] relative to the model origin (add the translation for the camera frame)."""
        n = rot.shape[-3]
        rest = self.j_template[:n] + torch.einsum("jcb,...b->...jc", self.j_shapedirs[:n], betas)
        glob_r, glob_t = [], []
        for j in range(n):
            p = self.parents[j]
            if p < 0:
                glob_r.append(rot[..., j, :, :])
                glob_t.append(rest[..., j, :])
            else:
                glob_r.append(glob_r[p] @ rot[..., j, :, :])
                glob_t.append(glob_t[p] + (glob_r[p] @ (rest[..., j, :] - rest[..., p, :])[..., None])[..., 0])
        return torch.stack(glob_t, -2)

    def global_rots(self, rot: Tensor) -> Tensor:
        out = []
        for j in range(rot.shape[-3]):
            p = self.parents[j]
            out.append(rot[..., j, :, :] if p < 0 else out[p] @ rot[..., j, :, :])
        return torch.stack(out, -3)


def pinhole(joints3d: np.ndarray, joints2d: np.ndarray) -> np.ndarray:
    """(f, cx, cy) from NLF's own 3D joints (metres) and 2D joints (source pixels); NLF's 2D is an exact projection."""
    x, u = joints3d.reshape(-1, 3), joints2d.reshape(-1, 2)
    n = len(x)
    a = np.zeros((2 * n, 3))
    a[:n, 0], a[:n, 1] = x[:, 0] / x[:, 2], 1
    a[n:, 0], a[n:, 2] = x[:, 1] / x[:, 2], 1
    return np.linalg.lstsq(a, np.concatenate([u[:, 0], u[:, 1]]), rcond=None)[0]


def repair(rec: dict[str, np.ndarray], margin: float = 26.0, gate: float = 52.0) -> tuple[dict, dict]:
    """Assign the merged hands to the NLF arms by position (source pixels). rec holds per side `{s}_2d`, `{s}_ok`,
    `{s}_right` (how WiLoR stored the detection's MANO parameters) plus `{s}_rot`, `{s}_betas`, and `body_2d`.
    Returns the re-assigned hands and per-side counts {swapped, moved, stray, wrong_type}."""
    n = len(rec["body_2d"])
    keys = ("rot", "betas", "ok", "2d", "right")
    src = {s: {k: rec[f"{s}_{k}"].copy() for k in keys} for s in ("left", "right")}
    nl, nr = rec["body_2d"][:, 20], rec["body_2d"][:, 21]

    def d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.norm(a - b, axis=-1)

    lft, rgt = src["left"], src["right"]
    wl, wr = lft["2d"][:, 0], rgt["2d"][:, 0]
    swap = lft["ok"] & rgt["ok"] & (d(wl, nr) + d(wr, nl) + margin < d(wl, nl) + d(wr, nr))
    l2r = lft["ok"] & ~rgt["ok"] & (d(wl, nr) + margin < d(wl, nl))
    r2l = rgt["ok"] & ~lft["ok"] & (d(wr, nl) + margin < d(wr, nr))
    out = {s: {k: v.copy() for k, v in src[s].items()} for s in src}
    for k in keys:
        out["left"][k][swap], out["right"][k][swap] = src["right"][k][swap], src["left"][k][swap]
        out["right"][k][l2r] = src["left"][k][l2r]
        out["left"][k][r2l] = src["right"][k][r2l]
    out["left"]["ok"][l2r] = False
    out["right"]["ok"][r2l] = False
    stats = {}
    for s, wrist in (("left", nl), ("right", nr)):
        stray = out[s]["ok"] & (d(out[s]["2d"][:, 0], wrist) > gate)
        wrong = out[s]["ok"] & ~stray & (out[s]["right"] != (s == "right"))
        out[s]["ok"] &= ~(stray | wrong)
        moved = swap | (l2r if s == "right" else r2l)
        stats[s] = {"swapped": int(swap.sum()), "moved": int(moved.sum()), "stray": int(stray.sum()),
                    "wrong_type": int(wrong.sum()), "frames": n}  # fmt: skip
    return out, stats


def expm(v: Tensor) -> Tensor:
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / th
    z = torch.zeros_like(k[..., 0])
    kmat = torch.stack([z, -k[..., 2], k[..., 1], k[..., 2], z, -k[..., 0], -k[..., 1], k[..., 0], z], -1)
    kmat = kmat.reshape(*v.shape[:-1], 3, 3)
    s, c = th.sin()[..., None], th.cos()[..., None]
    return torch.eye(3, dtype=v.dtype) + s * kmat + (1 - c) * kmat @ kmat


def fit_arms(  # noqa: PLR0913, PLR0917
    skel: SmplxSkeleton,
    body_rot: Tensor,
    betas: Tensor,
    trans: Tensor,
    hand_glob: dict[str, Tensor],
    ok: dict[str, Tensor],
    wrist2d: dict[str, Tensor],
    cam: tuple[float, float, float],
    steps: int = 300,
    w_bend: float = 0.02,
    w_prior: float = 0.05,
    w_smooth: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    """body_rot [T, 22, 3, 3] NLF local rotations, betas [10], trans [T, 3]; hand_glob[s] [T, 3, 3] the hand's camera-
    frame orientation (un-mirrored), ok[s] [T], wrist2d[s] [T, 2] source px. Returns the fitted local rotations
    [T, 22, 3, 3] (arms and wrists changed only where ok) and fit statistics."""
    f, cx, cy = cam
    t = body_rot.shape[0]
    b = betas[None].expand(t, -1)
    with torch.no_grad():
        j0 = skel(body_rot, b) + trans[:, None]
    target = {}
    for s in ("left", "right"):
        z = j0[:, WRIST[s], 2]
        u = wrist2d[s]
        target[s] = torch.stack([(u[:, 0] - cx) * z / f, (u[:, 1] - cy) * z / f, z], -1)
    delta = {s: torch.zeros(t, 3, 3, requires_grad=True) for s in ("left", "right")}
    opt = torch.optim.Adam(list(delta.values()), lr=0.03)

    def pose(delta: dict[str, Tensor]) -> Tensor:
        loc = list(body_rot.unbind(1))
        for s in ("left", "right"):
            m = ok[s][:, None, None, None].float()
            dr = expm(delta[s]) * m + torch.eye(3) * (1 - m)
            for i, j in enumerate(CHAIN[s]):
                loc[j] = loc[j] @ dr[:, i]
        glob: list[Tensor] = []
        for j in range(22):
            p = skel.parents[j]
            if j in (20, 21):
                s = "left" if j == 20 else "right"
                loc[j] = torch.where(ok[s][:, None, None], glob[p].transpose(-1, -2) @ hand_glob[s], loc[j])
            glob.append(loc[j] if p < 0 else glob[p] @ loc[j])
        return torch.stack(loc, 1)

    for it in range(steps):
        rot = pose(delta)
        j = skel(rot, b) + trans[:, None]
        loss = rot.new_zeros(())
        for s in ("left", "right"):
            m = ok[s]
            if not m.any():
                continue
            loss = loss + ((j[m, WRIST[s]] - target[s][m]) * 100).square().sum(-1).mean()
            loss = loss + w_bend * geodesic(rot[m, WRIST[s]]).square().mean()
            loss = loss + w_prior * delta[s][m].square().sum((-1, -2)).mean()
            both = m[1:] & m[:-1]
            if both.any():
                loss = loss + w_smooth * (delta[s][1:] - delta[s][:-1])[both].square().sum((-1, -2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it == steps // 2:
            for g in opt.param_groups:
                g["lr"] = 0.01
    with torch.no_grad():
        rot = pose(delta)
        j = skel(rot, b) + trans[:, None]
        stats = {}
        for s in ("left", "right"):
            m = ok[s]
            if m.any():
                p = j[m, WRIST[s]]
                uv = torch.stack([f * p[:, 0] / p[:, 2] + cx, f * p[:, 1] / p[:, 2] + cy], -1)
                stats[f"{s}_wrist_px_after"] = float((uv - wrist2d[s][m]).norm(dim=-1).max())
                stats[f"{s}_arm_move_mm_max"] = float(
                    (j[m][:, [*CHAIN[s], WRIST[s]]] - j0[m][:, [*CHAIN[s], WRIST[s]]]).norm(dim=-1).max() * 1000
                )
    return rot.detach(), stats
