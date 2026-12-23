"""Fine-tune the LTX-2.5 conv video decoder on (latent, clean target) pairs from ``build_pairs.py``; the encoder stays frozen.

Checkpoints are whole VAE files (encoder and statistics copied, decoder replaced by the EMA weights), usable as
``video_vae_path``. Resumes from ``<out>/state.pt``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

sys.path.append(os.path.expanduser("signfuse/src"))

from signfuse.preprocessing.arrays import load_video

from ltx_core.model.video_vae.resnet import ResnetBlock3D
from ltx_core.model.video_vae.sampling import DepthToSpaceUpsample
from ltx_trainer.model_loader import load_video_vae_decoder

VAE = "checkpoints/LTX-2.5/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
BOBSL_LEAF = "data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25/latents"
BOBSL_PROBES = [
    ("ghost_a", "5754406202885067941/5754406202885067941_00009811_00009851.pt", 33, (216, 95)),
    ("ghost_b", "5212648906592359416/5212648906592359416_00006341_00006381.pt", 56, (166, 108)),
    ("ghost_c", "5216001558063619812/5216001558063619812_00033700_00033740.pt", 16, (146, 92)),
]
log = logging.getLogger("train_decoder")


class Pairs(torch.utils.data.Dataset):
    def __init__(self, root: Path, keys: list[dict], crop: int | None, native_p: float = 0.0) -> None:
        self.root, self.keys, self.crop, self.native_p = root, keys, crop, native_p

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.keys[i]
        base = self.root / r["vid"] / r["key"]
        src = "__native" if random.random() < self.native_p else ""
        lat = torch.load(f"{base}{src}.pt", map_location="cpu", weights_only=False)["latents"].float()
        y = torch.from_numpy(load_video(f"{base}__target.mkv")[0][:81].copy())
        if self.crop:
            s = self.crop
            ci, cj = random.randint(0, lat.shape[2] - s), random.randint(0, lat.shape[3] - s)
            lat = lat[:, :, ci:ci + s, cj:cj + s]
            y = y[:, ci * 32:(ci + s) * 32, cj * 32:(cj + s) * 32]
        return lat, y


class NLayerDiscriminator(torch.nn.Module):
    """Taming's pix2pix PatchGAN (3 layers, 64 filters, BatchNorm); ``video`` makes it 3D over consecutive frames."""

    def __init__(self, nc: int = 3, ndf: int = 64, n_layers: int = 3, video: bool = False) -> None:
        super().__init__()
        nn = torch.nn
        conv, bn = (nn.Conv3d, nn.BatchNorm3d) if video else (nn.Conv2d, nn.BatchNorm2d)
        k, p = ((3, 4, 4), (1, 1, 1)) if video else (4, 1)

        def s(n: int) -> int | tuple[int, int, int]:
            return (1, n, n) if video else n

        layers: list[nn.Module] = [conv(nc, ndf, k, s(2), p), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2**n, 8)
            stride = s(2 if n < n_layers else 1)
            layers += [conv(ndf * prev, ndf * mult, k, stride, p, bias=False), bn(ndf * mult), nn.LeakyReLU(0.2, True)]
        layers.append(conv(ndf * mult, 1, k, s(1), p))
        self.main = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, conv):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, bn):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x)


def haar3d(v: torch.Tensor) -> torch.Tensor:
    """One-level orthonormal 3D Haar DWT of [B, C, T, H, W] (even T/H/W): the 8 subbands stacked on dim 1."""
    for d in (2, 3, 4):
        a, b = v.narrow(d, 0, v.shape[d] // 2 * 2).unflatten(d, (-1, 2)).unbind(d + 1)
        v = torch.cat([(a + b), (a - b)], 1) / math.sqrt(2)
    return v


def adaptive_weight(nll: torch.Tensor, g: torch.Tensor, last: torch.Tensor, max_w: float = 1e4) -> torch.Tensor:
    """Taming's lambda = |grad nll| / (|grad g| + 1e-6) on the decoder's last layer, clamped to [0, max_w]."""
    gn = torch.autograd.grad(nll, last, retain_graph=True)[0].norm()
    gg = torch.autograd.grad(g, last, retain_graph=True)[0].norm()
    return (gn / (gg + 1e-6)).clamp(0.0, max_w).detach()


def disc_view(v: torch.Tensor, sel: torch.Tensor | slice) -> torch.Tensor:
    """Indexed frames as a 2D batch, or a slice of consecutive frames as one clip for the 3D discriminator."""
    return v[:, :, sel] if isinstance(sel, slice) else v[0, :, sel].transpose(0, 1)


def load_split(pairs: Path, windows: Path) -> tuple[list[dict], list[dict]]:
    split = {}
    for line in windows.open():
        w = json.loads(line)
        split[w["key"]] = w["split"]
    ok = []
    for f in sorted((pairs / "records").glob("*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r.get("ok") and (pairs / r["vid"] / f"{r['key']}__target.mkv").exists():
                ok.append(r)
    train = [r for r in ok if split.get(r["key"]) == "train"]
    val = [r for r in ok if split.get(r["key"]) == "val"]
    return train, val


def add_checkpointing(dec: torch.nn.Module) -> None:
    for m in dec.modules():
        if isinstance(m, (ResnetBlock3D, DepthToSpaceUpsample)):
            fwd = m.forward

            def wrapped(*a, _f=fwd, **k):
                return checkpoint(_f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else _f(*a, **k)

            m.forward = wrapped


def to_unit(y: torch.Tensor) -> torch.Tensor:
    return y.permute(0, 4, 1, 2, 3).float().div(127.5).sub(1.0)


def motion_weight(y: torch.Tensor, gain: float) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.zeros_like(y[:, :1])
    d[:, :, 1:] = (y[:, :, 1:] - y[:, :, :-1]).abs().amax(1, keepdim=True)
    b, _, t, h, w = d.shape
    d = F.avg_pool2d(d.reshape(b * t, 1, h, w), 9, 1, 4).reshape(b, 1, t, h, w)
    m = (d > 0.16).float()
    return 1.0 + gain * m, m


def bg_mask(y: torch.Tensor) -> torch.Tensor:
    corner = y[:, :, :, :6, :6].flatten(2).median(dim=2).values
    return (y - corner[:, :, None, None, None]).abs().amax(1, keepdim=True) > 0.06


def psnr(a: torch.Tensor, b: torch.Tensor, m: torch.Tensor | None = None) -> float:
    e = (a - b).pow(2)
    if m is not None:
        m = m.expand_as(e)
        if m.sum() == 0:
            return float("nan")
        e = e[m]
    return float(10 * torch.log10(4.0 / e.mean().clamp_min(1e-10)))


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))


def strip(rows: list[np.ndarray], path: Path) -> None:
    from PIL import Image

    Image.fromarray(np.concatenate([np.concatenate(list(r), axis=1) for r in rows], axis=0)).save(path)


@torch.no_grad()
def decode_full(dec: torch.nn.Module, lat: torch.Tensor) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return dec(lat.cuda()).float().clamp(-1, 1)


@torch.no_grad()
def evaluate(dec: torch.nn.Module, lp: torch.nn.Module, val: list[dict], root: Path, step: int, out: Path,
             baseline: dict | None, native: bool = False) -> dict:
    """PSNR / LPIPS / flicker on the val pairs; ``native`` decodes the native-frame latents and skips the visuals."""
    res = {"all": [], "signer": [], "moving": [], "lpips": [], "flicker": []}
    base = {"all": [], "signer": [], "moving": []} if baseline is None else None
    vis = out / "vis" / f"step{step:06d}"
    vis.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(val):
        stem = root / r["vid"] / r["key"]
        lat = torch.load(f"{stem}{'__native' if native else ''}.pt", map_location="cpu", weights_only=False)
        lat = lat["latents"].float()[None]
        y = to_unit(torch.from_numpy(load_video(f"{stem}__target.mkv")[0][:81].copy())[None]).cuda()
        p = decode_full(dec, lat)
        _, mov = motion_weight(y, 1.0)
        sig = bg_mask(y)
        res["all"].append(psnr(p, y))
        res["signer"].append(psnr(p, y, sig))
        res["moving"].append(psnr(p, y, mov.bool() & sig))
        still = ~mov[:, :, 1:].bool()
        dt = ((p[:, :, 1:] - p[:, :, :-1]) - (y[:, :, 1:] - y[:, :, :-1])).abs()
        res["flicker"].append(float(dt[still.expand_as(dt)].mean() * 127.5))
        idx = torch.linspace(0, y.shape[2] - 1, 12).long()
        res["lpips"].append(float(torch.cat([lp(p[0, :, j].transpose(0, 1), y[0, :, j].transpose(0, 1)).flatten()
                                             for j in idx.split(3)]).mean()))
        if base is not None:
            x = to_unit(torch.from_numpy(load_video(f"{stem}__input.mkv")[0].copy())[None]).cuda()
            base["all"].append(psnr(x, y))
            base["signer"].append(psnr(x, y, sig))
            base["moving"].append(psnr(x, y, mov.bool() & sig))
        if i < 4 and not native:
            t0 = int(mov[0, 0].flatten(1).sum(1)[3:-3].argmax()) + 3
            ys, xs = torch.nonzero(mov[0, 0, t0], as_tuple=True)
            cy, cx = (int(ys.float().mean()), int(xs.float().mean())) if len(ys) else (256, 256)
            y0, x0 = int(np.clip(cy - 96, 0, 512 - 192)), int(np.clip(cx - 96, 0, 512 - 192))

            def crops(v: torch.Tensor, t0: int = t0, y0: int = y0, x0: int = x0) -> list[np.ndarray]:
                v = ((v[0, :, t0 - 2:t0 + 4, y0:y0 + 192, x0:x0 + 192] + 1) * 127.5).round().clamp(0, 255)
                return list(v.permute(1, 2, 3, 0).byte().cpu().numpy())

            x = to_unit(torch.from_numpy(load_video(f"{stem}__input.mkv")[0].copy())[None]).cuda()
            strip([crops(y), crops(x), crops(p)], vis / f"val{i}_{r['key']}.png")
    out_m = {k: round(float(np.nanmean(v)), 3) for k, v in res.items()}
    if base is not None:
        out_m["input_vs_target"] = {k: round(float(np.nanmean(v)), 3) for k, v in base.items()}
    for name, rel, t_start, (cy, cx) in [] if native else BOBSL_PROBES:
        p = Path(BOBSL_LEAF) / rel
        if not p.exists():
            continue
        lat = torch.load(p, map_location="cpu", weights_only=False)["latents"].float()[None]
        v = decode_full(dec, lat)
        v = ((v[0, :, t_start:t_start + 6, cy:cy + 192, cx:cx + 192] + 1) * 127.5).round().clamp(0, 255)
        strip([list(v.permute(1, 2, 3, 0).byte().cpu().numpy())], vis / f"bobsl_{name}.png")
    return out_m


def save_vae(dec_state: dict[str, torch.Tensor], path: Path) -> None:
    f = safe_open(VAE, "pt")
    tensors = {}
    for k in f.keys():
        mk = k[len("decoder."):] if k.startswith("decoder.") else k
        tensors[k] = dec_state[mk].to(torch.bfloat16).contiguous().cpu() if k.startswith("decoder.") else f.get_tensor(k)
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata=f.metadata())
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--crop", type=int, default=8, help="latent cells per side (32 px each)")
    ap.add_argument("--motion-gain", type=float, default=4.0)
    ap.add_argument("--temporal-weight", type=float, default=0.5)
    ap.add_argument("--lpips-weight", type=float, default=0.5)
    ap.add_argument("--lpips-frames", type=int, default=8)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--gan", choices=["none", "taming", "rgan"], default="none",
                    help="taming: PatchGAN per frame; rgan: LTX-Video paired (original, reconstruction)")
    ap.add_argument("--pixel-loss", choices=["l1", "mse"], default="l1")
    ap.add_argument("--dwt-weight", type=float, default=0.0, help="L1 on the 3D Haar subbands (LTX-Video's Video-DWT)")
    ap.add_argument("--disc-start", type=int, default=1000)
    ap.add_argument("--disc-warmup", type=int, default=0, help="steps the discriminator trains alone from --disc-start")
    ap.add_argument("--disc-weight", type=float, default=0.8)
    ap.add_argument("--disc-max-weight", type=float, default=1e4, help="cap on the adaptive weight (Taming: 1e4)")
    ap.add_argument("--disc-lr", type=float, default=1e-4)
    ap.add_argument("--gan-frames", type=int, default=16, help="frames per clip shown to the discriminator")
    ap.add_argument("--disc-3d", action="store_true", help="3D PatchGAN on consecutive frames instead of per frame")
    ap.add_argument("--native-p", type=float, default=0.0,
                    help="share of steps whose input is the native frames' latent (encode_native.py) instead of BiT's")
    ap.add_argument("--init-vae", default="", help="VAE file whose decoder starts the run (default: the stock VAE)")
    ap.add_argument("--train-modules", default="", help="decoder module prefixes to train, comma-separated")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=3000)
    ap.add_argument("--state-every", type=int, default=1000)
    ap.add_argument("--val-max", type=int, default=48)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly (state saved) after this long")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    import lpips

    pairs = Path(a.pairs)
    train, val = load_split(pairs, Path(a.windows))
    val = sorted(val, key=lambda r: r["key"])[: a.val_max]
    if a.native_p:
        missing = [r["key"] for r in train + val if not (pairs / r["vid"] / f"{r['key']}__native.pt").exists()]
        if missing:
            raise SystemExit(f"--native-p needs encode_native.py output; {len(missing)} pairs lack it, e.g. {missing[0]}")
    log.info("pairs: %d train, %d val", len(train), len(val))
    json.dump({**vars(a), "n_train": len(train), "n_val": len(val)}, (out / "config.json").open("w"), indent=1)

    dec = load_video_vae_decoder(a.init_vae or VAE, device="cuda", dtype=torch.float32).train()
    add_checkpointing(dec)
    if a.train_modules:
        prefixes = tuple(m.strip() + "." for m in a.train_modules.split(","))
        for n, p in dec.named_parameters():
            p.requires_grad_(n.startswith(prefixes))
    ema = {k: v.detach().clone() for k, v in dec.state_dict().items()}
    params = [p for p in dec.parameters() if p.requires_grad]
    log.info("trainable %.2fM of %.2fM params", sum(p.numel() for p in params) / 1e6,
             sum(p.numel() for p in dec.parameters()) / 1e6)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    lp = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)
    disc = d_opt = last = None
    if a.gan != "none":
        last = dec.conv_out.conv.weight
        if not last.requires_grad:
            raise SystemExit("--gan needs conv_out trainable (the adaptive weight is taken on it)")
        disc = NLayerDiscriminator(nc=6 if a.gan == "rgan" else 3, video=a.disc_3d).cuda().train()
        d_opt = torch.optim.Adam(disc.parameters(), lr=a.disc_lr, betas=(0.5, 0.9))

    step = 0
    state = out / "state.pt"
    if state.exists():
        s = torch.load(state, map_location="cuda", weights_only=False)
        dec.load_state_dict(s["dec"])
        ema = s["ema"]
        opt.load_state_dict(s["opt"])
        if disc is not None and "disc" in s:
            disc.load_state_dict(s["disc"])
            d_opt.load_state_dict(s["d_opt"])
        step = s["step"]
        log.info("resumed at step %d", step)

    metrics = (out / "metrics.jsonl").open("a")
    baseline_done = (out / "baseline.json").exists()
    if step == 0 and not baseline_done:
        m = evaluate(dec.eval(), lp, val, pairs, 0, out, None)
        if a.native_p:
            m["native"] = evaluate(dec, lp, val, pairs, 0, out, {}, native=True)
        dec.train()
        json.dump(m, (out / "baseline.json").open("w"), indent=1)
        metrics.write(json.dumps({"step": 0, "eval": m}) + "\n")
        metrics.flush()
        log.info("baseline %s", m)

    loader = torch.utils.data.DataLoader(Pairs(pairs, train, a.crop, a.native_p), batch_size=1, shuffle=True,
                                         num_workers=a.workers, persistent_workers=True, drop_last=True)
    it = iter(loader)
    acc_keys = ["l1", "temporal", "lpips"] + (["dwt"] if a.dwt_weight else []) + \
        (["g", "d", "d_weight", "logit_real", "logit_fake"] if a.gan != "none" else [])
    t_start, t_log, acc = time.time(), time.time(), dict.fromkeys(acc_keys, 0.0)
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.lr, a.warmup, a.steps)
        for _ in range(a.accum):
            try:
                lat, y = next(it)
            except StopIteration:
                it = iter(loader)
                lat, y = next(it)
            y = to_unit(y).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = dec(lat.cuda(non_blocking=True)).float()
            w, _ = motion_weight(y, a.motion_gain)
            err = (p - y).abs() if a.pixel_loss == "l1" else (p - y).pow(2)
            l1 = (err * w).mean() / w.mean()
            tl = ((p[:, :, 1:] - p[:, :, :-1]) - (y[:, :, 1:] - y[:, :, :-1])).abs().mean()
            idx = torch.randperm(y.shape[2], device=y.device)[: a.lpips_frames]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lpl = lp(p[0, :, idx].transpose(0, 1).clamp(-1, 1), y[0, :, idx].transpose(0, 1)).mean().float()
            nll = l1 + a.temporal_weight * tl + a.lpips_weight * lpl
            if a.dwt_weight:
                dwt = (haar3d(p) - haar3d(y)).abs().mean()
                nll = nll + a.dwt_weight * dwt
                acc["dwt"] += float(dwt) / a.accum
            gan_on = disc is not None and step >= a.disc_start
            if gan_on:
                if a.disc_3d:
                    t0 = random.randint(0, y.shape[2] - a.gan_frames)
                    sel = slice(t0, t0 + a.gan_frames)
                else:
                    sel = torch.randperm(y.shape[2], device=y.device)[: a.gan_frames]
                fake = disc_view(p, sel).clamp(-1, 1)
                real = disc_view(y, sel)
                disc.requires_grad_(False)
                if a.gan == "rgan":
                    g = 0.5 * (disc(torch.cat([real, fake], 1)).mean() - disc(torch.cat([fake, real], 1)).mean())
                else:
                    g = -disc(fake).mean()
                dw = adaptive_weight(nll, g, last, a.disc_max_weight) * a.disc_weight
                if step < a.disc_start + a.disc_warmup:
                    dw = dw * 0.0
                (nll + dw * g).div(a.accum).backward()
                disc.requires_grad_(True)
                fk = fake.detach()
                if a.gan == "rgan":
                    lr_, lf_ = disc(torch.cat([real, fk], 1)), disc(torch.cat([fk, real], 1))
                else:
                    lr_, lf_ = disc(real), disc(fk)
                d_loss = 0.5 * (F.relu(1.0 - lr_).mean() + F.relu(1.0 + lf_).mean())
                (d_loss / a.accum).backward()
                for k, v in (("g", g), ("d", d_loss), ("d_weight", dw), ("logit_real", lr_.mean()),
                             ("logit_fake", lf_.mean())):
                    acc[k] += float(v) / a.accum
            else:
                (nll / a.accum).backward()
            acc["l1"] += float(l1) / a.accum
            acc["temporal"] += float(tl) / a.accum
            acc["lpips"] += float(lpl) / a.accum
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if disc is not None and step >= a.disc_start:
            d_opt.step()
            d_opt.zero_grad(set_to_none=True)
        step += 1
        with torch.no_grad():
            for k, v in dec.state_dict().items():
                if v.dtype.is_floating_point:
                    ema[k].mul_(a.ema).add_(v, alpha=1 - a.ema)
        if step % 50 == 0:
            n = 50
            rec = {"step": step, "lr": opt.param_groups[0]["lr"], "grad_norm": round(float(gn), 4),
                   "sec_per_step": round((time.time() - t_log) / n, 3), **{k: round(v / n, 5) for k, v in acc.items()},
                   "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
            metrics.write(json.dumps(rec) + "\n")
            metrics.flush()
            log.info("%s", rec)
            t_log, acc = time.time(), dict.fromkeys(acc, 0.0)
        if step % a.eval_every == 0 or step == a.steps:
            live = {k: v.detach().clone() for k, v in dec.state_dict().items()}
            dec.load_state_dict(ema)
            m = evaluate(dec.eval(), lp, val, pairs, step, out, {})
            if a.native_p:
                m["native"] = evaluate(dec, lp, val, pairs, step, out, {}, native=True)
            dec.load_state_dict(live)
            dec.train()
            metrics.write(json.dumps({"step": step, "eval": m}) + "\n")
            metrics.flush()
            log.info("eval step %d %s", step, m)
        if step % a.save_every == 0 or step == a.steps:
            save_vae(ema, out / f"vae_decoder_step{step:06d}.safetensors")
        out_of_time = a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes
        if step % a.state_every == 0 or step == a.steps or out_of_time:
            tmp = out / "state.tmp"
            extra = {"disc": disc.state_dict(), "d_opt": d_opt.state_dict()} if disc is not None else {}
            torch.save({"dec": dec.state_dict(), "ema": ema, "opt": opt.state_dict(), "step": step, **extra}, tmp)
            tmp.replace(state)
        if out_of_time:
            log.info("time budget reached at step %d", step)
            break


if __name__ == "__main__":
    main()
