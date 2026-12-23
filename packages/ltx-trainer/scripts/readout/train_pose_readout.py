"""Whole-body pose readout (MANO hands + SMPL-X upper body) on a frozen backbone, native-window protocol.

Every backbone sees exactly the 64 pixel frames of the clip's sign window and keeps its own tokens, encoded once and
held in RAM by native_gloss_probe.py's backbone classes, the same encodings as the gloss readout: LTX / CleanDIFT 8
latents x 16x16, V-JEPA 2 32 tubelets x 16x16, DINOv3 64 frames pooled to 16x16, VAE latents 8 x 16x16. The head is
pose_heads.AceWholeBody, trained on cut_pose_labels.py targets for all 64 window frames (interpolated BiT frames
down-weighted) and scored on the real frames only.

Losses (validity- and frame-weighted; joints in cm, 2D in px / 10): per hand and for the body, joint L1 on the
parametric (MANO / SMPL-X) joints, rotation-matrix L1 (body: upper-body joints), shape L2, direct 3D and 2D joint L1,
and 3D joint acceleration matched to the label's; optional (`--w-glob`, `--w-fk2d`, `--arm-weight`): FK hand joints
placed on the FK body wrists, weak-perspective 2D of the FK skeleton, elbows and wrists up-weighted. This is
ACE-Ego-Hand's loss family (arXiv 2608.20308) with our measured changes: label-matched acceleration rather than
the paper's smoothness penalty (+1.2 mm in our ablation), L1 rotations. Body joints are rooted at the shoulder
midpoint, the pelvis being a predicted joint.

Metrics, real frames with a label (literature definitions): hands per side, MPJPE (21 joints, wrist-aligned),
PA-MPJPE and PA-MPVPE (Procrustes: scale, rotation, translation; FreiHAND protocol), global-orientation error
(geodesic, degrees; ACE's GO), 2D end-point error (px) and Jitter (mm/frame^2 over real frames; ACE); body over the
14 upper-body joints incl. the pelvis, MPJPE (shoulder-rooted), PA-MPJPE, 2D end-point error and Jitter.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_gloss_probe import BACKBONES, window_frames

from ltx_trainer import logger
from ltx_trainer.readout.gloss_targets import GlossStore
from ltx_trainer.readout.hand_targets import procrustes_error
from ltx_trainer.readout.mano import ManoLayer
from ltx_trainer.readout.pose_heads import SHOULDERS, AceWholeBody
from ltx_trainer.readout.pose_labels import UPPER, geodesic
from ltx_trainer.readout.sources import find_cutout, load_cutout
from ltx_trainer.readout.token_cache import TokenCache

K = {"ltx": 8, "vae": 8, "vjepa2": 2, "dinov3": 1}
WIN = 64


def read_clip_list(path: Path) -> list[str]:
    return [ln.split("\t")[0].strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]


def load_labels(root: Path, clip: str, frames: list[int]) -> dict[str, Tensor]:
    """Window slice of a cut_pose_labels.py record; body joints shoulder-rooted, upper body only."""
    d = torch.load(root / clip, weights_only=False)
    idx = torch.tensor(frames)
    body = d["body"]
    j = body["joints"][idx]
    j = j - j[:, list(SHOULDERS)].mean(1, keepdim=True)
    out = {
        "real": d["real"][idx],
        "body_rot": body["rot"][idx],
        "body_betas": body["betas"],
        "body_joints": j[:, UPPER],
        "body_j2d": body["j2d"][idx][:, UPPER],
        "body_valid": body["valid"][idx],
    }
    for k in ("rot", "joints", "j2d", "valid"):
        out[f"hand_{k}"] = torch.stack([d[s][k][idx] for s in ("left", "right")], 1)
    out["hand_betas"] = torch.stack([d[s]["betas"] for s in ("left", "right")])
    return out


def warmup_cosine(opt: torch.optim.Optimizer, warmup: int, total: int) -> torch.optim.lr_scheduler.LRScheduler:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def wmean(x: Tensor, w: Tensor) -> Tensor:
    return (x * w).sum() / w.sum().clamp_min(1e-6)


def acc(x: Tensor) -> Tensor:
    return x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]


def hand_glob_target(tg: dict[str, Tensor]) -> Tensor:
    """Label hand joints [B, F, 2, 21, 3] placed on the label body's wrists, shoulder-rooted."""
    return tg["hand_joints"] + tg["body_joints"][:, :, [UPPER.index(20), UPPER.index(21)], None]


def losses(out: dict[str, Tensor], tg: dict[str, Tensor], a: argparse.Namespace) -> dict[str, Tensor]:
    fw = torch.where(tg["real"], 1.0, a.interp_weight)  # [B, F]
    hw = fw[..., None] * tg["hand_valid"].float()  # [B, F, 2]
    bw = fw * tg["body_valid"].float()
    cm = lambda p, q: (p - q).norm(dim=-1).mean(-1) * 100  # noqa: E731
    px = lambda p, q: (p - q).norm(dim=-1).mean(-1) / 10  # noqa: E731
    arm = torch.ones(len(UPPER), device=fw.device)
    arm[[UPPER.index(j) for j in (18, 19, 20, 21)]] = a.arm_weight  # elbows and wrists
    term = {
        "hand_joint": wmean(cm(out["hand_joints"], tg["hand_joints"]), hw),
        "hand_rot": wmean((out["hand_rot"] - tg["hand_rot"]).abs().mean((-1, -2, -3)), hw),
        "hand_beta": wmean((out["hand_betas"] - tg["hand_betas"]).square().mean(-1), tg["hand_valid"].any(1).float()),
        "hand_direct": wmean(cm(out["hand_j3d"], tg["hand_joints"]), hw),
        "hand_2d": wmean(px(out["hand_j2d"], tg["hand_j2d"]), hw),
        "body_joint": wmean(((out["body_joints"] - tg["body_joints"]).norm(dim=-1) * arm).mean(-1) * 100, bw),
        "body_rot": wmean((out["body_rot"][:, :, UPPER] - tg["body_rot"][:, :, UPPER]).abs().mean((-1, -2, -3)), bw),
        "body_beta": wmean((out["body_betas"] - tg["body_betas"]).square().mean(-1), tg["body_valid"].any(1).float()),
        "body_direct": wmean(cm(out["body_j3d"], tg["body_joints"]), bw),
        "body_2d": wmean(px(out["body_j2d"], tg["body_j2d"]), bw),
    }
    if a.w_glob or a.w_fk2d:
        gw = hw * tg["body_valid"][..., None].float()
        term["hand_glob"] = wmean(cm(out["hand_glob"], hand_glob_target(tg)), gw)
        term["hand_fk2d"] = wmean(px(out["hand_fk2d"], tg["hand_j2d"]), gw)
        term["body_fk2d"] = wmean(px(out["body_fk2d"], tg["body_j2d"]), bw)
    aw = hw[:, 2:] * hw[:, 1:-1] * hw[:, :-2]
    term["hand_acc"] = wmean((acc(out["hand_joints"]) - acc(tg["hand_joints"])).norm(dim=-1).mean(-1) * 100, aw)
    bw3 = bw[:, 2:] * bw[:, 1:-1] * bw[:, :-2]
    term["body_acc"] = wmean((acc(out["body_joints"]) - acc(tg["body_joints"])).norm(dim=-1).mean(-1) * 100, bw3)
    weights = {"joint": a.w_joint, "rot": a.w_rot, "beta": a.w_beta, "direct": a.w_direct, "2d": a.w_2d, "acc": a.w_acc,
               "glob": a.w_glob, "fk2d": a.w_fk2d}  # fmt: skip
    term["total"] = sum(weights[k.split("_", 1)[1]] * v for k, v in term.items())
    return term


class Metrics:
    """Sums over real, labelled frames; mm / px / degrees."""

    def __init__(self, mano: ManoLayer) -> None:
        self.mano, self.s, self.n = mano, {}, {}

    def _add(self, key: str, x: Tensor) -> None:
        self.s[key] = self.s.get(key, 0.0) + float(x.sum())
        self.n[key] = self.n.get(key, 0) + int(x.numel())

    @torch.no_grad()
    def add(self, out: dict[str, Tensor], tg: dict[str, Tensor]) -> None:
        real = tg["real"][0]  # the same frame pattern for every clip
        for i, side in enumerate(("left", "right")):
            v = tg["hand_valid"][:, :, i] & tg["real"]
            if v.any():
                p, q = out["hand_joints"][:, :, i][v], tg["hand_joints"][:, :, i][v]
                self._add(f"{side}_mpjpe", (p - q).norm(dim=-1).mean(-1) * 1000)
                self._add(f"{side}_pa_mpjpe", procrustes_error(p, q) * 1000)
                rot_t = tg["hand_rot"][:, :, i][v]
                betas_t = tg["hand_betas"][:, i][:, None].expand(-1, v.shape[1], -1)[v]
                _, vt = self.mano(rot_t, betas_t)
                if side == "left":  # the MANO layer returns left hands mirrored; predictions are un-mirrored
                    vt = vt * torch.tensor([-1.0, 1.0, 1.0], device=vt.device)
                self._add(f"{side}_pa_mpvpe", procrustes_error(out["hand_verts"][:, :, i][v], vt) * 1000)
                go = out["hand_rot"][:, :, i, 0][v].transpose(-1, -2) @ rot_t[:, 0]
                self._add(f"{side}_go_deg", geodesic(go).rad2deg())
                self._add(
                    f"{side}_epe2d", (out["hand_j2d"][:, :, i][v] - tg["hand_j2d"][:, :, i][v]).norm(dim=-1).mean(-1)
                )
            vb = v & tg["body_valid"]
            if vb.any():
                g = (out["hand_glob"][:, :, i] - hand_glob_target(tg)[:, :, i])[vb]
                self._add(f"{side}_glob_mpjpe", g.norm(dim=-1).mean(-1) * 1000)
            jr, vr = out["hand_joints"][:, real, i] * 1000, tg["hand_valid"][:, real, i]
            v3 = vr[:, 2:] & vr[:, 1:-1] & vr[:, :-2]
            if v3.any():
                self._add(f"{side}_jitter", acc(jr).norm(dim=-1).mean(-1)[v3])
                self._add(f"{side}_jitter_label", acc(tg["hand_joints"][:, real, i] * 1000).norm(dim=-1).mean(-1)[v3])
        v = tg["body_valid"] & tg["real"]
        if v.any():
            p, q = out["body_joints"][v], tg["body_joints"][v]
            self._add("body_mpjpe", (p - q).norm(dim=-1).mean(-1) * 1000)
            self._add("body_pa_mpjpe", procrustes_error(p, q) * 1000)
            self._add("body_epe2d", (out["body_j2d"][v] - tg["body_j2d"][v]).norm(dim=-1).mean(-1))
        jr, vr = out["body_joints"][:, real] * 1000, tg["body_valid"][:, real]
        v3 = vr[:, 2:] & vr[:, 1:-1] & vr[:, :-2]
        if v3.any():
            self._add("body_jitter", acc(jr).norm(dim=-1).mean(-1)[v3])
            self._add("body_jitter_label", acc(tg["body_joints"][:, real] * 1000).norm(dim=-1).mean(-1)[v3])

    def summary(self) -> dict[str, float]:
        out = {k: self.s[k] / max(self.n[k], 1) for k in self.s}
        for m in ("mpjpe", "glob_mpjpe", "pa_mpjpe", "pa_mpvpe", "go_deg", "epe2d", "jitter"):
            if f"left_{m}" in out and f"right_{m}" in out:
                out[f"hands_{m}"] = 0.5 * (out[f"left_{m}"] + out[f"right_{m}"])
        out["hand_frames"] = self.n.get("left_mpjpe", 0) + self.n.get("right_mpjpe", 0)
        out["body_frames"] = self.n.get("body_mpjpe", 0)
        return out


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # backbone: the same arguments and defaults as native_gloss_probe.py
    ap.add_argument("--backbone", choices=list(BACKBONES), required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--sigmas", default="0")
    ap.add_argument("--cond-sigma", type=float, default=None, help="ltx: AdaLN sigma decoupled from the input noise")
    ap.add_argument("--keep", default=None)
    ap.add_argument("--projector", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--extra-lora", type=Path, default=None)
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--extra-layers", default="")
    ap.add_argument("--stop-after", default="none")
    ap.add_argument("--skip-blocks", default="")
    ap.add_argument("--frame-stride", type=int, default=1)
    ap.add_argument("--input-res", type=int, default=0)
    ap.add_argument("--bg-drop", type=float, default=None)
    ap.add_argument("--bg-dilate", type=int, default=1)
    ap.add_argument("--caption-cache", type=Path, default=Path("outputs/readout/caption_generic.pt"))
    ap.add_argument("--dinov3-model", default="dinov3-vitl16-pretrain-lvd1689m")
    ap.add_argument("--vjepa2-model", default="vjepa2-vitl-fpc64-256")
    ap.add_argument("--spatial-pool", type=int, default=1)
    ap.add_argument("--encode-batch", type=int, default=2)
    ap.add_argument(
        "--token-cache", type=Path, default=None, help="token_cache.TokenCache root (shared with the gloss readout)"
    )
    # data
    ap.add_argument("--labels", type=Path, default=Path("data/readout/pose_nlf_wilor"))
    ap.add_argument("--meta-cache", type=Path, required=True)
    ap.add_argument("--latent-root", type=Path, required=True)
    ap.add_argument("--train-list", type=Path, required=True)
    ap.add_argument("--val-list", type=Path, required=True)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    # head and training
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--w-joint", type=float, default=1.0)
    ap.add_argument("--w-rot", type=float, default=1.0)
    ap.add_argument("--w-beta", type=float, default=0.05)
    ap.add_argument("--w-direct", type=float, default=1.0)
    ap.add_argument("--w-2d", type=float, default=1.0)
    ap.add_argument("--w-acc", type=float, default=1.0)
    ap.add_argument("--w-glob", type=float, default=0.0, help="hand joints placed on the body wrists, cm")
    ap.add_argument("--w-fk2d", type=float, default=0.0, help="weak-perspective 2D of the FK body and placed hands")
    ap.add_argument("--arm-weight", type=float, default=1.0, help="elbow and wrist weight in the body joint loss")
    ap.add_argument("--interp-weight", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    store = GlossStore(args.latent_root, args.meta_cache)

    def usable(path: Path) -> list[str]:
        return [c for c in store.usable(sorted(set(read_clip_list(path)))) if (args.labels / c).exists()]

    train = usable(args.train_list)
    random.Random(args.seed).shuffle(train)
    train = train[: args.limit_train] if args.limit_train else train
    val = [c for c in usable(args.val_list) if c not in set(train)]
    val = val[: args.limit_val] if args.limit_val else val
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(
        json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2)
    )
    logger.info(f"train {len(train)} / val {len(val)} clips with labels and a sign window")

    win = {c: window_frames(store[c].centre, store[c].num_latent) for c in train + val}
    labels = {c: load_labels(args.labels, c, win[c]) for c in train + val}

    # ---- encode every clip's window once (native_gloss_probe's encodings), fp16 tokens in RAM; with --token-cache
    # the tokens are also written to (and read back from) a cache the gloss readout shares
    cache = TokenCache(args.token_cache, args) if args.token_cache else None
    mem: dict[str, dict[str, Tensor]] = {}
    clips, t0 = train + val, time.time()
    todo = [c for c in clips if cache is None or not cache.has(c)]
    if cache is not None:
        hit = [c for c in clips if c not in set(todo)]
        with ThreadPoolExecutor(8) as pool:
            for c, toks in zip(hit, pool.map(cache.load, hit), strict=True):
                for k, tok in toks.items():
                    mem.setdefault(k, {})[c] = tok
        logger.info(f"token cache {args.token_cache}: {len(clips) - len(todo)} clips read, {len(todo)} to encode")
    if todo:
        backbone = BACKBONES[args.backbone](args, device)
        batches = [todo[i : i + args.encode_batch] for i in range(0, len(todo), args.encode_batch)]
        load = lambda ids: torch.stack([torch.from_numpy(load_cutout(find_cutout(c))[win[c]]) for c in ids])  # noqa: E731
        with ThreadPoolExecutor(8) as pool:
            ahead = [pool.submit(load, ids) for ids in batches[:16]]
            for n, ids in enumerate(batches):
                frames = ahead.pop(0).result()
                if n + 16 < len(batches):
                    ahead.append(pool.submit(load, batches[n + 16]))
                out = {k: tok.half().cpu() for k, tok in backbone(ids, frames).items()}
                for j, c in enumerate(ids):
                    toks = {k: v[j] for k, v in out.items()}
                    for k, tok in toks.items():
                        mem.setdefault(k, {})[c] = tok
                    if cache is not None:
                        cache.save(c, toks)
                if n == 0:
                    logger.info(
                        f"window {tuple(frames.shape)} -> { {k: tuple(v[ids[0]].shape) for k, v in mem.items()} }"
                    )
                if n % 200 == 0:
                    logger.info(
                        f"encoded {(n + 1) * args.encode_batch}/{len(todo)} "
                        f"{(time.time() - t0) / ((n + 1) * args.encode_batch):.2f}s/clip"
                    )
        del backbone
        torch.cuda.empty_cache()
    logger.info(f"tokens for {len(clips)} clips ready in {(time.time() - t0) / 3600:.2f} h")

    mano = ManoLayer().to(device)
    k = K[args.backbone] // args.frame_stride if args.backbone == "ltx" else K[args.backbone]
    heads, opts, scheds = {}, {}, {}
    total = args.epochs * math.ceil(len(train) / args.batch_size)
    for name, m in mem.items():
        dim = next(iter(m.values())).shape[-1]
        heads[name] = AceWholeBody(dim, k, WIN, width=args.width, rounds=args.rounds).to(device)
        opts[name] = torch.optim.AdamW(heads[name].parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheds[name] = warmup_cosine(opts[name], args.warmup_steps, total)
        logger.info(f"head {name}: {sum(p.numel() for p in heads[name].parameters()) / 1e6:.2f} M params, k={k}")

    def batch(ids: list[str]) -> dict[str, Tensor]:
        return {key: torch.stack([labels[c][key] for c in ids]).to(device) for key in labels[ids[0]]}

    ckpt, start, history = args.out_dir / "ckpt.pt", 0, []
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        for name, head in heads.items():
            head.load_state_dict(ck["heads"][name])
            opts[name].load_state_dict(ck["opts"][name])
            scheds[name].load_state_dict(ck["scheds"][name])
        start, history = ck["epoch"] + 1, ck["history"]
        logger.info(f"resumed at epoch {start}")

    for epoch in range(start, args.epochs):
        order = train[:]
        random.Random(args.seed + epoch).shuffle(order)
        t0, run = time.time(), {}
        for head in heads.values():
            head.train()
        for i in range(0, len(order), args.batch_size):
            ids = order[i : i + args.batch_size]
            tg = batch(ids)
            for name, head in heads.items():
                feats = torch.stack([mem[name][c] for c in ids]).to(device).float()
                term = losses(head(feats), tg, args)
                opts[name].zero_grad(set_to_none=True)
                term["total"].backward()
                nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                opts[name].step()
                scheds[name].step()
                for key, v in term.items():
                    run[f"{name}/{key}"] = run.get(f"{name}/{key}", 0.0) + float(v.detach()) * len(ids)
        row = {"epoch": epoch, "train": {key: v / len(order) for key, v in run.items()}, "val": {}}
        save_preds = epoch == args.epochs - 1
        preds: dict[str, dict[str, list[Tensor]]] = {}
        for name, head in heads.items():
            head.eval()
            met = Metrics(mano)
            with torch.no_grad():
                for i in range(0, len(val), args.batch_size):
                    ids = val[i : i + args.batch_size]
                    tg = batch(ids)
                    out = head(torch.stack([mem[name][c] for c in ids]).to(device).float())
                    met.add(out, tg)
                    if save_preds:
                        for key in (
                            "hand_joints",
                            "hand_rot",
                            "hand_betas",
                            "hand_j2d",
                            "body_joints",
                            "body_rot",
                            "body_betas",
                            "body_j2d",
                            "hand_glob",
                        ):
                            preds.setdefault(name, {}).setdefault(key, []).append(out[key].half().cpu())
            row["val"][name] = met.summary()
        history.append(row)
        shown = (
            "hands_mpjpe",
            "hands_glob_mpjpe",
            "hands_pa_mpjpe",
            "hands_go_deg",
            "hands_epe2d",
            "body_mpjpe",
            "body_pa_mpjpe",
            "body_epe2d",
        )
        brief = {n: {m: round(v[m], 2) for m in shown if m in v}
                 for n, v in row["val"].items()}  # fmt: skip
        logger.info(f"epoch {epoch} ({time.time() - t0:.0f}s) val {json.dumps(brief)}")
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=1))
        torch.save({"epoch": epoch, "history": history, "heads": {n: h.state_dict() for n, h in heads.items()},
                    "opts": {n: o.state_dict() for n, o in opts.items()},
                    "scheds": {n: s.state_dict() for n, s in scheds.items()}},
                   ckpt)  # fmt: skip
        if save_preds:
            torch.save({"clips": val, "windows": {c: win[c] for c in val},
                        "preds": {n: {key: torch.cat(v) for key, v in p.items()} for n, p in preds.items()}},
                       args.out_dir / "val_preds.pt")  # fmt: skip
    (args.out_dir / "summary.json").write_text(json.dumps(history[-1]["val"], indent=1))


if __name__ == "__main__":
    main()
