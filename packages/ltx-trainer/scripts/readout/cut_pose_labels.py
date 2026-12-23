"""Cut whole-body pose labels (NLF SMPL-X upper body + WiLoR MANO hands, readout/pose_labels.py) onto each clip's
81-frame cutout timeline, one .pt per clip.

Output frame i of a BiT 2x cutout is source frame start + i // 2 when i is even; odd frames are interpolated, so
their rotations are slerped and their 2D / translation averaged from the two neighbours (valid only when both are),
and `real` is False there. Shapes are one per clip (mean over the valid frames). Per clip:

  real [81] | cam [3] (f, cx, cy) in cutout px
  body: rot [81, 22, 3, 3] SMPL-X local (arms fitted to the hands), betas [10], trans [81, 3],
        joints [81, 22, 3] camera frame (m), j2d [81, 22, 2] (px), valid [81]
  left / right: rot [81, 16, 3, 3] MANO (left mirrored, as the right-hand layer takes it), betas [10],
        joints [81, 21, 3] wrist-relative, camera frame, un-mirrored (OpenPose order), j2d [81, 21, 2], valid [81]
  stats: re-assignment counts and arm-fit residuals

    uv run --no-sync --with h5py --with hdf5plugin python cut_pose_labels.py --clip-list .../train.txt .../val.txt \
        --out-root data/readout/pose_nlf_wilor --shard 0 --num-shards 8
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ltx_trainer import logger
from ltx_trainer.readout.mano import ManoLayer
from ltx_trainer.readout.pose_labels import (
    MIRROR,
    OUT_RES,
    SRC_RES,
    SmplxSkeleton,
    axis_angle_to_rotmat,
    fit_arms,
    orthonormalise,
    pinhole,
    repair,
)

LABELS = Path("data/BOBSL/bobsl_run/out")
SPAN = re.compile(r"_(\d{8})_(\d{8})\.pt$")
N_SRC, NUM_FRAMES = 41, 81


def read_clip_list(path: Path) -> list[str]:
    return [line.split("\t")[0].strip() for line in path.read_text().splitlines() if line.strip()]


def match(idx: np.ndarray, frames: np.ndarray, key: np.ndarray, ref: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per frame, the detection whose `key` equals the merged `ref` (the merge copies one detection), else -1."""
    out = np.full(len(frames), -1)
    for t, f in enumerate(frames):
        if not valid[t]:
            continue
        cand = np.where(idx == f)[0]
        if len(cand):
            d = np.abs(key[cand] - ref[t]).reshape(len(cand), -1).mean(-1)
            if d.min() < 1e-2:
                out[t] = cand[int(np.argmin(d))]
    return out


def read_clip(c: h5py.File, w: h5py.File, n: h5py.File, start: int) -> dict[str, np.ndarray]:
    """Real frames of one clip: merged joints, the merged hands' WiLoR parameters, the body's NLF parameters."""
    src = np.arange(start, start + N_SRC)
    sl = slice(src[0], src[-1] + 1)
    rec = {
        k: np.nan_to_num(c[k][sl])
        for k in ("body_2d", "body_valid", "left_2d", "left_3d", "left_valid", "right_2d", "right_3d", "right_valid")
    }
    widx = w["img_idx"][:]
    sel = np.where((widx >= src[0]) & (widx <= src[-1]))[0]
    widx, wk2 = widx[sel], w["kpts_2d"][sel]
    wright = w["right"][sel]
    go, hp, be = (w[f"mano/{k}"][sel].astype(np.float32) for k in ("global_orient", "hand_pose", "betas"))
    for s in ("left", "right"):
        i = match(widx, src, wk2, rec[f"{s}_2d"], rec[f"{s}_valid"] & rec["body_valid"])
        ok = i >= 0
        rec[f"{s}_ok"] = ok
        rec[f"{s}_rot"] = np.where(
            ok[:, None, None, None], np.concatenate([go[i, :1], hp[i]], 1), np.eye(3, dtype=np.float32)
        )
        rec[f"{s}_betas"] = np.where(ok[:, None], be[i], 0).astype(np.float32)
        rec[f"{s}_right"] = np.where(ok, wright[i], s == "right")
    nidx = n["img_idx"][:]
    sel = np.where((nidx >= src[0]) & (nidx <= src[-1]))[0]
    nidx, nj2 = nidx[sel], n["joints2d"][sel]
    i = match(nidx, src, nj2[:, :25], rec["body_2d"], rec["body_valid"])
    rec["body_ok"] = i >= 0
    for k in ("global_orient", "body_pose", "betas", "trans"):
        rec[f"n_{k}"] = n[f"smplx/{k}"][sel][i].astype(np.float32)
    rec["n_joints3d"] = n["joints3d"][sel][i].astype(np.float32) / 1000.0  # mm -> m
    rec["n_joints2d"] = nj2[i].astype(np.float32)
    return rec


def to81(x: np.ndarray, ok: np.ndarray, rot: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """41 real-frame values -> 81 frames; odd frames slerped (rotations) or averaged, valid when both neighbours are."""
    out = np.zeros((NUM_FRAMES, *x.shape[1:]), np.float32)
    valid = np.zeros(NUM_FRAMES, bool)
    out[0::2], valid[0::2] = x, ok
    both = ok[:-1] & ok[1:]
    valid[1::2] = both
    if rot:
        flat = x.reshape(N_SRC, -1, 3, 3)
        mid = np.zeros_like(flat[:-1])
        for j in range(flat.shape[1]):
            for t in np.where(both)[0]:
                mid[t, j] = Slerp([0, 1], Rotation.from_matrix(flat[t : t + 2, j]))(0.5).as_matrix()
        out[1::2] = mid.reshape(N_SRC - 1, *x.shape[1:])
    else:
        out[1::2] = (x[:-1] + x[1:]) / 2
    out[1::2][~both] = 0 if not rot else np.eye(3)
    return out, valid


def build(rec: dict[str, np.ndarray], skel: SmplxSkeleton, mano: ManoLayer) -> dict:
    body_ok = rec["body_ok"] & rec["body_valid"]
    if body_ok.sum() < 2:
        return {}
    cam = pinhole(rec["n_joints3d"][body_ok], rec["n_joints2d"][body_ok])
    hands, counts = repair(rec)
    for s in hands:
        hands[s]["ok"] &= body_ok
    t = N_SRC
    body_rot = axis_angle_to_rotmat(
        torch.from_numpy(np.concatenate([rec["n_global_orient"][:, None], rec["n_body_pose"].reshape(t, 21, 3)], 1))
    )
    betas_b = torch.from_numpy(rec["n_betas"][body_ok].mean(0))
    trans = torch.from_numpy(rec["n_trans"])
    glob, ok, w2d = {}, {}, {}
    for s in ("left", "right"):
        r = orthonormalise(torch.from_numpy(hands[s]["rot"]))
        hands[s]["rot"] = r.numpy()
        g = r[:, 0]
        glob[s] = torch.where(torch.from_numpy(~hands[s]["right"])[:, None, None], MIRROR @ g @ MIRROR, g)
        ok[s] = torch.from_numpy(hands[s]["ok"])
        w2d[s] = torch.from_numpy(hands[s]["2d"][:, 0].astype(np.float32))
    rot, fit = fit_arms(skel, body_rot, betas_b, trans, glob, ok, w2d, tuple(cam))
    sc = OUT_RES / SRC_RES
    out: dict = {"real": torch.zeros(NUM_FRAMES, dtype=torch.bool), "cam": torch.tensor(cam * sc, dtype=torch.float32)}
    out["real"][0::2] = True
    r81, bv = to81(rot.numpy(), body_ok, rot=True)
    t81, _ = to81(trans.numpy(), body_ok)
    with torch.no_grad():
        joints = skel(torch.from_numpy(r81), betas_b[None].expand(NUM_FRAMES, -1)) + torch.from_numpy(t81)[:, None]
    f, cx, cy = out["cam"].tolist()
    j2d = torch.stack([f * joints[..., 0] / joints[..., 2] + cx, f * joints[..., 1] / joints[..., 2] + cy], -1)
    bvt = torch.from_numpy(bv)
    out["body"] = {"rot": torch.from_numpy(r81), "betas": betas_b, "trans": torch.from_numpy(t81), "joints": joints,
                   "j2d": torch.where(bvt[:, None, None], j2d, 0.0), "valid": bvt}  # fmt: skip
    for s in ("left", "right"):
        h = hands[s]
        hv = h["ok"]
        betas_h = torch.from_numpy(h["betas"][hv].mean(0) if hv.any() else np.zeros(10, np.float32))
        hr81, hv81 = to81(h["rot"], hv, rot=True)
        h2d, _ = to81(h["2d"].astype(np.float32) * sc, hv)
        with torch.no_grad():
            hj, _ = mano(torch.from_numpy(hr81), betas_h[None].expand(NUM_FRAMES, -1))
        if s == "left":
            hj = hj * torch.tensor([-1.0, 1.0, 1.0])
        out[s] = {"rot": torch.from_numpy(hr81), "betas": betas_h, "joints": hj, "j2d": torch.from_numpy(h2d),
                  "valid": torch.from_numpy(hv81)}  # fmt: skip
    out["stats"] = json.dumps({"assign": counts, "fit": fit, "body_frames": int(body_ok.sum())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip-list", type=Path, nargs="+", required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()
    import hdf5plugin  # noqa: F401, PLC0415  (LZ4 filter)

    torch.set_num_threads(1)
    clips = sorted({c for p in args.clip_list for c in read_clip_list(p)})
    videos = sorted({c.split("/", 1)[0] for c in clips})[args.shard :: args.num_shards]
    by_video = {v: [c for c in clips if c.startswith(v + "/")] for v in videos}
    skel, mano = SmplxSkeleton(), ManoLayer()
    t0, done, skipped, empty = time.time(), 0, 0, []
    for video, rels in by_video.items():
        todo = [r for r in rels if not (args.out_root / r).exists()]
        skipped += len(rels) - len(todo)
        if not todo:
            continue
        h5 = lambda kind, v=video: h5py.File(args.labels / f"{v}_{kind}.h5", "r")  # noqa: E731
        with (h5("combined") as c, h5("wilor") as w,
              h5py.File(args.labels / f"{video}_nlf.h5", "r") as n):  # fmt: skip
            for rel in todo:
                try:
                    rec = build(read_clip(c, w, n, int(SPAN.search(rel).group(1))), skel, mano)
                except (RuntimeError, IndexError, ValueError) as e:  # one bad window must not end the shard
                    logger.warning(f"{rel}: {type(e).__name__}: {e}")
                    rec = None
                if not rec:
                    empty.append(rel)
                    continue
                out = args.out_root / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".pt.tmp")
                torch.save(rec, tmp)
                tmp.replace(out)
                done += 1
                if done % 100 == 0:
                    logger.info(f"{done} written, {skipped} existed, {(time.time() - t0) / done:.2f}s/clip")
    logger.info(f"finished shard {args.shard}: {done} written, {skipped} existed, {len(empty)} without a body, "
                f"{time.time() - t0:.0f}s")  # fmt: skip
    if empty:
        (args.out_root / f"empty_shard{args.shard}.txt").write_text("\n".join(empty) + "\n")


if __name__ == "__main__":
    main()
