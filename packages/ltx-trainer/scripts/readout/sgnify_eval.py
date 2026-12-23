"""Zero-shot whole-body readout on the SGNify mocap benchmark (Forte et al., CVPR 2023): TR-V2V in mm.

A frozen backbone + a train_pose_readout.py head (trained on BOBSL WiLoR / NLF labels, never on SGNify) predicts each
cutout frame (sgnify_cutout.py) from the 64-frame windows covering the clip, a frame taking the window it is most
central in. Predictions become one SMPL-X mesh per frame: the head's 22 body rotations (the wrist carries the hand's
orientation, as in the labels), its MANO finger rotations as the SMPL-X hand pose (left un-mirrored), its body shape.

Protocol (SGNify released no evaluation code): the frames of each sign's start_end_central.txt range; vertices above
the pelvis, without the head, for "upper body", and the hand vertices for each hand (regions from the SMPL-X skinning
weights unless --regions gives the official correspondences); both meshes centred on their upper-body vertices
(TR); the mocap world frame is mapped to the camera by one rotation per method, fitted over all evaluated frames.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_gloss_probe import BACKBONES
from train_pose_readout import WIN, K

from ltx_trainer import logger
from ltx_trainer.readout.pose_heads import AceWholeBody
from ltx_trainer.readout.pose_labels import SMPLX_DIR

ROOT = Path("data/datasets/SGNify")
MIRROR = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
LOWER = (0, 1, 2, 4, 5, 7, 8, 10, 11)  # pelvis, hips, knees, ankles, feet
HEAD = (12, 15, 22, 23, 24)  # neck, head, jaw, eyes
HANDS = {"left": (20, *range(25, 40)), "right": (21, *range(40, 55))}


class Smplx(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import smplx  # noqa: PLC0415

        m = smplx.create(str(SMPLX_DIR), model_type="smplx", gender="neutral", use_pca=False, flat_hand_mean=True,
                         num_betas=10, ext="npz")  # fmt: skip
        for name in ("v_template", "shapedirs", "posedirs", "J_regressor", "lbs_weights"):
            self.register_buffer(name, getattr(m, name).detach().float().clone())
        self.register_buffer("parents", m.parents.detach().clone())

    def forward(self, rot: Tensor, betas: Tensor) -> Tensor:
        """rot [N, 55, 3, 3], betas [N, 10] -> vertices [N, 10475, 3]."""
        from smplx.lbs import lbs  # noqa: PLC0415

        verts, _ = lbs(betas, rot, self.v_template, self.shapedirs, self.posedirs, self.J_regressor, self.parents,
                       self.lbs_weights, pose2rot=False)  # fmt: skip
        return verts


def regions(model: Smplx, path: Path | None) -> dict[str, np.ndarray]:
    if path is not None:
        return {k: np.asarray(v) for k, v in json.loads(path.read_text()).items()}
    dom = model.lbs_weights.argmax(1).cpu().numpy()
    hands = {s: np.flatnonzero(np.isin(dom, j)) for s, j in HANDS.items()}
    upper = np.flatnonzero(~np.isin(dom, LOWER + HEAD))
    return {"upper": upper, **hands}


def to_smplx(out: dict[str, Tensor], parents: list[int] | None = None) -> tuple[Tensor, Tensor]:
    """Head outputs for F frames of one window -> SMPL-X rotations [F, 55, 3, 3] and betas [F, 10]. With `parents`
    the wrists take the hand head's global orientation (as the labels' fit_arms does) instead of the body head's."""
    f = out["body_rot"].shape[1]
    eye = torch.eye(3, device=out["body_rot"].device).expand(f, 3, 3, 3)
    m = MIRROR.to(eye.device)
    left = m @ out["hand_rot"][0, :, 0, 1:] @ m
    right = out["hand_rot"][0, :, 1, 1:]
    body = out["body_rot"][0].clone()
    if parents is not None:
        glob = [body[:, 0]]
        for j in range(1, 22):
            glob.append(glob[parents[j]] @ body[:, j])
        for side, j in ((0, 20), (1, 21)):
            go = out["hand_rot"][0, :, side, 0]
            go = m @ go @ m if side == 0 else go
            body[:, j] = glob[parents[j]].transpose(-1, -2) @ go
    rot = torch.cat([body, eye, left, right], 1)
    return rot, out["body_betas"][0].expand(f, -1)


def windows(n: int) -> list[int]:
    if n <= WIN:
        return [0]
    starts = list(range(0, n - WIN + 1, WIN // 2))
    return starts if starts[-1] == n - WIN else [*starts, n - WIN]


def load_gt(sign: str, frames: list[int]) -> np.ndarray:
    have = {int(p.stem): p for p in (ROOT / "smplx_gt" / sign).glob("*.obj")}
    out = []
    for n in frames:
        lines = have[2 * n].read_text().splitlines()
        out.append(np.array([ln.split()[1:4] for ln in lines if ln.startswith("v ")], np.float32))
    return np.stack(out)


def kabsch(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Rotation R minimising sum |R p - q|^2 over [N, 3] centred point sets."""
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def procrustes(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per frame similarity alignment of p [F, V, 3] onto q."""
    out = np.empty_like(p)
    for i in range(len(p)):
        a, b = p[i] - p[i].mean(0), q[i] - q[i].mean(0)
        r = kabsch(a, b)
        s = np.trace(r @ a.T @ b) / (a**2).sum()
        out[i] = s * a @ r.T + q[i].mean(0)
    return out


def score(p: np.ndarray, gt: np.ndarray, reg: dict[str, np.ndarray]) -> dict:
    """Predicted and mocap vertices [N, V, 3] -> TR-V2V (mm) per region, PA-V2V on the upper body, the fitted camera.

    `tr_v2v_own` centres each hand on itself (as the paper's Table 3 hands must be), `tr_v2v` on the upper body.
    """
    up = reg["upper"]
    gc = gt - gt[:, up].mean(1, keepdims=True)
    pc = p - p[:, up].mean(1, keepdims=True)
    r = kabsch(pc[:, up].reshape(-1, 3), gc[:, up].reshape(-1, 3))
    pr = pc @ r.T
    pa = procrustes(pc[:, up], gc[:, up])
    err = lambda a, b: float(np.linalg.norm(a - b, axis=-1).mean() * 1000)  # noqa: E731
    own = lambda x, k: x[:, reg[k]] - x[:, reg[k]].mean(1, keepdims=True)  # noqa: E731
    return {"tr_v2v": {k: err(pr[:, reg[k]], gc[:, reg[k]]) for k in ("upper", "left", "right")},
            "tr_v2v_own": {k: err(own(pr, k), own(gc, k)) for k in ("left", "right")},
            "pa_v2v_upper": err(pa, gc[:, up]), "camera_rotation": r.tolist(), "frames": len(gt)}  # fmt: skip


def central(sign: str, src: list[int]) -> list[int]:
    lo, hi = ast.literal_eval((ROOT / "frames" / sign / "start_end_central.txt").read_text())
    return [n for n in src if lo <= n <= hi]


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--head-dir", type=Path, required=True, help="train_pose_readout.py output (args.json, ckpt.pt)")
    ap.add_argument("--cutouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--regions", type=Path, default=None, help="JSON {upper, left, right: vertex ids}")
    ap.add_argument("--hand-wrist", action="store_true", help="also score each head as <head>_hw (see to_smplx)")
    ap.add_argument("--save-rot", action="store_true", help="also store each frame's SMPL-X rotations and betas")
    args = ap.parse_args()

    device = torch.device("cuda")
    hargs = argparse.Namespace(**json.loads((args.head_dir / "args.json").read_text()))
    for k, v in vars(hargs).items():
        if isinstance(v, str) and k in ("config", "lora", "extra_lora", "projector", "caption_cache") and v != "None":
            setattr(hargs, k, Path(v))
    hargs.cond_sigma = getattr(hargs, "cond_sigma", None)
    ck = torch.load(args.head_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    if ck["epoch"] != hargs.epochs - 1:
        raise RuntimeError(f"{args.head_dir}: head stopped at epoch {ck['epoch']} of {hargs.epochs}")
    backbone = BACKBONES[hargs.backbone](hargs, device)
    k = K[hargs.backbone] // hargs.frame_stride if hargs.backbone == "ltx" else K[hargs.backbone]
    heads = {}
    for name, sd in ck["heads"].items():
        dim = sd["proj.weight"].shape[1]
        heads[name] = AceWholeBody(dim, k, WIN, width=hargs.width, rounds=hargs.rounds).to(device).eval()
        missing, unexpected = heads[name].load_state_dict(sd, strict=False)
        if unexpected or set(missing) - {"cam.weight", "cam.bias"}:  # heads trained before the weak-perspective cam
            raise RuntimeError(f"{name}: missing {missing}, unexpected {unexpected}")
    model = Smplx().to(device)
    variants = {nm: (nm, None) for nm in heads}
    if args.hand_wrist:
        variants |= {f"{nm}_hw": (nm, model.parents.tolist()) for nm in heads}
    reg = regions(model, args.regions)
    logger.info(f"heads {list(heads)}; regions { {r: len(v) for r, v in reg.items()} }")

    signs = sorted(p.stem for p in args.cutouts.glob("*.npy"))
    preds: dict[str, dict[str, np.ndarray]] = {n: {} for n in variants}
    gts, frames_used, rots = {}, {}, {}
    for sign in signs:
        clip = np.load(args.cutouts / f"{sign}.npy")
        rec = json.loads((args.cutouts / f"{sign}.json").read_text())
        src, fac = rec["source_frames"], rec["factor"]
        keep = set(central(sign, src))
        real = {i * fac: n for i, n in enumerate(src) if n in keep}  # cutout index -> source frame
        n = len(clip)
        pad = max(0, WIN - n)
        x = np.concatenate([clip, np.repeat(clip[-1:], pad, 0)]) if pad else clip
        best: dict[int, tuple[int, int]] = {}
        for s in windows(len(x)):
            for t in range(WIN):
                if s + t < n:
                    margin = min(t, WIN - 1 - t)
                    if margin > best.get(s + t, (-1, 0))[0]:
                        best[s + t] = (margin, s)
        per: dict[str, dict[int, np.ndarray]] = {nm: {} for nm in variants}
        per_rot: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {nm: {} for nm in variants}
        for s in sorted({v[1] for v in best.values()}):
            feats = backbone([sign], torch.from_numpy(x[s : s + WIN])[None])
            with torch.no_grad():
                outs = {nm: head(feats[nm].float()) for nm, head in heads.items()}
            for nm, (hn, parents) in variants.items():
                with torch.no_grad():
                    rot, betas = to_smplx(outs[hn], parents)
                    verts = model(rot, betas).cpu().numpy()
                for i, (_, ws) in best.items():
                    if ws == s and i in real:
                        per[nm][i] = verts[i - s]
                        if args.save_rot:
                            per_rot[nm][i] = (rot[i - s].cpu().numpy(), betas[i - s].cpu().numpy())
        idx = sorted(real)
        frames_used[sign] = [real[i] for i in idx]
        gts[sign] = load_gt(sign, frames_used[sign])
        for nm in variants:
            preds[nm][sign] = np.stack([per[nm][i] for i in idx])
            if args.save_rot:
                rots.setdefault(nm, {})[sign] = {"rot": np.stack([per_rot[nm][i][0] for i in idx]).astype(np.float32),
                                                 "betas": np.stack([per_rot[nm][i][1] for i in idx])}  # fmt: skip
        logger.info(f"{sign}: {n} frames, {len(idx)} central")

    gt = np.concatenate([gts[s] for s in signs])
    results = {nm: score(np.concatenate([preds[nm][s] for s in signs]), gt, reg) for nm in variants}
    for nm, res in results.items():
        logger.info(f"{nm}: {json.dumps({k: v for k, v in res.items() if k != 'camera_rotation'})}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps({"head": str(args.head_dir), "cutouts": str(args.cutouts),
                                                        "regions": {r: len(v) for r, v in reg.items()},
                                                        "results": results}, indent=1))  # fmt: skip
    torch.save({"signs": signs, "frames": frames_used, "preds": preds, **({"rots": rots} if rots else {})},
               args.out / "preds.pt")  # fmt: skip
    logger.info("SGNIFY_DONE")


if __name__ == "__main__":
    main()
