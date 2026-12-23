"""Dense (81-frame) hand + upper-body targets from label_hands_wilor.py dumps, standardised with train statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

NUM_FRAMES = 81
UPPER = [0, 3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]  # SMPL-X upper body, pelvis first
CENTRE_FRAMES = list(range(0, NUM_FRAMES, 8))  # the pixel frame each latent frame is scored at


@dataclass(frozen=True)
class Group:
    name: str
    start: int
    stop: int
    valid_key: str
    joints: int
    dims: int


def make_groups() -> list[Group]:
    """Target layout: left3d | right3d | left2d | right2d | body3d (wrist-/pelvis-relative, root joint dropped)."""
    layout = [("left3d", 20, 3, "left_valid"), ("right3d", 20, 3, "right_valid"), ("left2d", 21, 2, "left_valid"),
              ("right2d", 21, 2, "right_valid"), ("body3d", 16, 3, "body_valid")]  # fmt: skip
    groups, at = [], 0
    for name, j, d, key in layout:
        groups.append(Group(name, at, at + j * d, key, j, d))
        at += j * d
    return groups


GROUPS = make_groups()
OUT_DIM = GROUPS[-1].stop
HAND_GROUPS = [g for g in GROUPS if g.name in ("left3d", "right3d")]
# OpenPose joint order (verified on the labels: bone-length CV 3.6% vs 11% for MANO order): parent of joints 1..20,
# 0 = wrist; the 20 wrist-relative joints of a hand group are joints 1..20, bone b ends at joint b + 1.
HAND_PARENTS = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]


def hand_bones(joints: Tensor) -> Tensor:
    """[..., 20, 3] wrist-relative joints -> [..., 20, 3] bone vectors (child minus parent, wrist at the origin)."""
    wrist = torch.zeros_like(joints[..., :1, :])
    full = torch.cat([wrist, joints], dim=-2)
    return joints - full[..., HAND_PARENTS, :]


def bone_matrix() -> Tensor:
    """[20, 20] path matrix: joint j = sum of the bones on its path from the wrist (joints = M @ bones)."""
    m = torch.zeros(20, 20)
    for j in range(20):
        b = j
        while b >= 0:
            m[j, b] = 1.0
            b = HAND_PARENTS[b] - 1
    return m


def load_hand_target(path: Path) -> tuple[Tensor, Tensor, Tensor]:
    """Returns targets [81, OUT_DIM] (metres / pixels), group validity [81, G] and the real-frame mask [81]."""
    rec = torch.load(path)
    body = rec["body_3d"][:, UPPER] * 1e-3
    parts = [
        rec["left_3d"][:, 1:],
        rec["right_3d"][:, 1:],
        rec["left_2d"],
        rec["right_2d"],
        body[:, 1:] - body[:, :1],
    ]
    tgt = torch.cat([p.reshape(NUM_FRAMES, -1) for p in parts], dim=1).float()
    valid = torch.stack([rec[g.valid_key] for g in GROUPS], dim=1)
    valid &= (
        HandTargetStore.dim_mask(valid)
        .logical_not()
        .logical_or(tgt.isfinite())
        .reshape(NUM_FRAMES, -1)
        .all(-1, keepdim=True)
    )
    return torch.nan_to_num(tgt), valid, rec["real"]


class HandTargetStore:
    """Per-clip targets with a per-dimension standardisation fitted on the valid frames of the train clips."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.cache: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        self.mean = torch.zeros(OUT_DIM)
        self.std = torch.ones(OUT_DIM)

    def has(self, clip: str) -> bool:
        return (self.root / clip).exists()

    def get(self, clip: str) -> tuple[Tensor, Tensor, Tensor]:
        if clip not in self.cache:
            self.cache[clip] = load_hand_target(self.root / clip)
        return self.cache[clip]

    def fit(self, clips: list[str]) -> None:
        s = torch.zeros(OUT_DIM)
        s2 = torch.zeros(OUT_DIM)
        n = torch.zeros(OUT_DIM)
        for c in clips:
            tgt, valid, _ = self.get(c)
            m = self.dim_mask(valid).float()
            s += (tgt * m).sum(0)
            s2 += (tgt.square() * m).sum(0)
            n += m.sum(0)
        self.mean = s / n.clamp_min(1)
        self.std = (s2 / n.clamp_min(1) - self.mean.square()).clamp_min(1e-8).sqrt().clamp_min(1e-4)

    @staticmethod
    def dim_mask(valid: Tensor) -> Tensor:
        """[..., G] group validity -> [..., OUT_DIM] per-dimension validity."""
        return torch.cat(
            [valid[..., i : i + 1].expand(*valid.shape[:-1], g.dims * g.joints) for i, g in enumerate(GROUPS)], -1
        )

    def batch(self, clips: list[str], device: torch.device) -> dict[str, Tensor]:
        tgt = torch.stack([self.get(c)[0] for c in clips]).to(device)
        valid = torch.stack([self.get(c)[1] for c in clips]).to(device)
        real = torch.stack([self.get(c)[2] for c in clips]).to(device)
        return {
            "target": (tgt - self.mean.to(device)) / self.std.to(device),
            "raw": tgt,
            "mask": self.dim_mask(valid),
            "valid": valid,
            "real": real,
        }

    def denorm(self, pred: Tensor) -> Tensor:
        return pred * self.std.to(pred.device) + self.mean.to(pred.device)


def procrustes_error(pred: Tensor, ref: Tensor) -> Tensor:
    """PA-MPJPE as in the hand-pose literature (FreiHAND): per frame, align pred [..., J, 3] to ref with the optimal
    similarity transform (scale, rotation, translation; Umeyama, no reflection), then the mean joint distance [...]."""
    shape = pred.shape[:-2]
    x, y = pred.reshape(-1, *pred.shape[-2:]).double(), ref.reshape(-1, *ref.shape[-2:]).double()
    x0, y0 = x - x.mean(-2, keepdim=True), y - y.mean(-2, keepdim=True)
    u, sv, vt = torch.linalg.svd(y0.transpose(-1, -2) @ x0)
    d = torch.sign(torch.linalg.det(u @ vt))
    sv = torch.cat([sv[:, :2], (sv[:, 2] * d)[:, None]], 1)
    u = torch.cat([u[..., :2], u[..., 2:] * d[:, None, None]], -1)
    rot = u @ vt
    scale = sv.sum(-1) / x0.square().sum((-1, -2)).clamp_min(1e-12)
    aligned = scale[:, None, None] * x0 @ rot.transpose(-1, -2) + y.mean(-2, keepdim=True)
    return (aligned - y).norm(dim=-1).mean(-1).reshape(shape).to(pred.dtype)


@dataclass
class Errors:
    """Per-frame joint errors accumulated over a validation pass, in mm (3D) or px (2D)."""

    sums: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def add(self, pred: Tensor, raw: Tensor, valid: Tensor, real: Tensor) -> None:
        """pred/raw [B, 81, OUT_DIM], valid [B, 81, G], real [B, 81]."""
        centre = torch.zeros_like(real)
        centre[:, CENTRE_FRAMES] = True
        for i, g in enumerate(GROUPS):
            d = (pred[..., g.start : g.stop] - raw[..., g.start : g.stop]).reshape(*pred.shape[:2], g.joints, g.dims)
            per_frame = d.norm(dim=-1).mean(-1) * (1000.0 if g.dims == 3 else 1.0)  # [B, 81]
            extra = {}
            if g in HAND_GROUPS:  # bone-length error in mm, the metric the kinematic heads pin down
                p = pred[..., g.start : g.stop].reshape(*pred.shape[:2], g.joints, g.dims)
                r = raw[..., g.start : g.stop].reshape(*pred.shape[:2], g.joints, g.dims)
                extra["bone"] = (hand_bones(p).norm(dim=-1) - hand_bones(r).norm(dim=-1)).abs().mean(-1) * 1000.0
                wrist = torch.zeros_like(p[..., :1, :])  # PA-MPJPE over all 21 joints, wrist included
                extra["pa"] = procrustes_error(torch.cat([wrist, p], -2), torch.cat([wrist, r], -2)) * 1000.0
            for tag, sel in (
                ("real", real & valid[..., i]),
                ("interp", ~real & valid[..., i]),
                ("c11", centre & valid[..., i]),
            ):
                key = f"{g.name}_{tag}"
                self.sums[key] = self.sums.get(key, 0.0) + per_frame[sel].sum().item()
                self.counts[key] = self.counts.get(key, 0) + int(sel.sum().item())
                for name, val in extra.items():
                    self.sums[f"{g.name}_{name}_{tag}"] = self.sums.get(f"{g.name}_{name}_{tag}", 0.0) + val[sel].sum().item()
                    self.counts[f"{g.name}_{name}_{tag}"] = self.counts[key]

    def summary(self) -> dict[str, float]:
        out = {k: self.sums[k] / max(1, self.counts[k]) for k in self.sums}
        for tag in ("real", "interp", "c11"):
            out[f"hands3d_{tag}"] = 0.5 * (out[f"left3d_{tag}"] + out[f"right3d_{tag}"])
            out[f"hands2d_{tag}"] = 0.5 * (out[f"left2d_{tag}"] + out[f"right2d_{tag}"])
            out[f"bone_{tag}"] = 0.5 * (out[f"left3d_bone_{tag}"] + out[f"right3d_bone_{tag}"])
            out[f"hands3d_pa_{tag}"] = 0.5 * (out[f"left3d_pa_{tag}"] + out[f"right3d_pa_{tag}"])
        out["frames_real"] = self.counts.get("left3d_real", 0)
        return out


@dataclass
class Motion:
    """Temporal behaviour of the hand predictions on the real (native-rate) frames of a validation pass.

    jitter3d: mean |J[t+1] - 2 J[t] + J[t-1]| of the wrist-relative 3D joints, mm/frame^2 (ACE-Ego-Hand's Jitter, on
    real frames), with the labels' own value as jitter3d_gt. speed*_fast: predicted / label speed summed over the
    frames whose label speed is in the top 20 % (3D: mean joint speed of the wrist-relative joints, mm/frame; 2D: the
    wrist in the image, px/frame); 1 means no damping, < 1 the predictions under-shoot fast motion."""

    acc: dict[str, list[Tensor]] = field(default_factory=dict)

    def _push(self, key: str, x: Tensor) -> None:
        self.acc.setdefault(key, []).append(x.detach().float().cpu())

    def add(self, pred: Tensor, raw: Tensor, valid: Tensor, real: Tensor) -> None:
        keep = real[0]  # the real-frame pattern is the same for every clip
        names = [g.name for g in GROUPS]
        for side in ("left", "right"):
            g3, g2 = GROUPS[names.index(f"{side}3d")], GROUPS[names.index(f"{side}2d")]
            v = valid[:, keep][..., names.index(g3.name)]
            p = pred[:, keep, g3.start : g3.stop].reshape(pred.shape[0], -1, g3.joints, 3) * 1000.0
            r = raw[:, keep, g3.start : g3.stop].reshape(pred.shape[0], -1, g3.joints, 3) * 1000.0
            v3 = v[:, 2:] & v[:, 1:-1] & v[:, :-2]
            for tag, x in (("p", p), ("t", r)):
                self._push(f"jit_{tag}", (x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]).norm(dim=-1).mean(-1)[v3])
            v2 = v[:, 1:] & v[:, :-1]
            self._push("sp3_p", (p[:, 1:] - p[:, :-1]).norm(dim=-1).mean(-1)[v2])
            self._push("sp3_t", (r[:, 1:] - r[:, :-1]).norm(dim=-1).mean(-1)[v2])
            w = valid[:, keep][..., names.index(g2.name)]
            w2 = w[:, 1:] & w[:, :-1]
            p2, r2 = pred[:, keep, g2.start : g2.start + 2], raw[:, keep, g2.start : g2.start + 2]  # the wrist
            self._push("sp2_p", (p2[:, 1:] - p2[:, :-1]).norm(dim=-1)[w2])
            self._push("sp2_t", (r2[:, 1:] - r2[:, :-1]).norm(dim=-1)[w2])

    def summary(self) -> dict[str, float]:
        c = {k: torch.cat(v) for k, v in self.acc.items()}
        out = {"jitter3d": float(c["jit_p"].mean()), "jitter3d_gt": float(c["jit_t"].mean())}
        for d in ("3", "2"):
            p, t = c[f"sp{d}_p"], c[f"sp{d}_t"]
            fast = t > t.quantile(0.8)
            out[f"speed{d}d_fast"] = float(p[fast].sum() / t[fast].sum())
            out[f"speed{d}d_all"] = float(p.sum() / t.sum())
        return out

