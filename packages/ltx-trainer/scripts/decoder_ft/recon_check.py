"""Check exported decoder files: the training eval reproduced from the file, trainer vs pipeline decode, BOBSL recon.

``--pairs``: ``train_decoder.evaluate`` on the YouTube-SL val pairs per VAE file, and the max pixel gap between the
trainer's untiled decode and the pipeline's (channels-last, memory-efficient, AUTO tiling) on the first 8 latents.
``--clips``: real BOBSL cutouts against each VAE's pipeline decode of their stored latent. Even cutout frames are
source frames, odd ones BiT's, so every metric is split by parity. LPIPS (VGG) on 6 frames per parity, over the whole
frame and over moving signer pixels. Writes ``<out>/recon.json`` (``--per-clip``: every clip's values too).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_decoder import bg_mask, evaluate, load_split, motion_weight, psnr, to_unit

from ltx_trainer.model_loader import load_video_vae_decoder
from ltx_trainer.readout.sources import find_cutout, load_cutout

LEAF = Path("data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25/latents")


def name(vae: Path) -> str:
    return vae.stem if vae.parent.name == "vae" else vae.parent.name


def pipeline_decoder(vae: Path):  # noqa: ANN201
    from redecode import warm_decoder  # noqa: PLC0415

    return warm_decoder(vae)


def auto_tiling(vae: Path):  # noqa: ANN201
    from ltx_core.model.video_vae import AUTO_TILING  # noqa: PLC0415
    from ltx_core.types import VideoPixelShape  # noqa: PLC0415
    from ltx_pipelines.utils.helpers import ensure_tiling_config, tiling_scale_factors_for_vae  # noqa: PLC0415

    shape = VideoPixelShape(batch=1, frames=81, height=512, width=512, fps=25.0)
    return ensure_tiling_config(AUTO_TILING, scale_factors=tiling_scale_factors_for_vae(str(vae)), video_shape=shape,
                                vae_checkpoint_path=str(vae), device=torch.device("cuda"))


@torch.inference_mode()
def pipe_decode(dec, lat: torch.Tensor, tiling) -> torch.Tensor:  # noqa: ANN001
    """[1, 3, T, H, W] in [-1, 1], as eval.py's clean mp4 sees it before encoding."""
    v = torch.cat(list(dec(lat[None].cuda(), tiling, None, dtype=torch.bfloat16)), dim=0)
    return v.float().permute(3, 0, 1, 2)[None].mul(2).sub(1)


def check_pairs(vaes: list[Path], pairs: Path, windows: Path, out: Path) -> dict:
    import lpips  # noqa: PLC0415

    lp = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)
    _, val = load_split(pairs, windows)
    val = sorted(val, key=lambda r: r["key"])[:48]
    res = {}
    for vae in vaes:
        dec = load_video_vae_decoder(vae, device="cuda", dtype=torch.float32).eval()
        m = evaluate(dec, lp, val, pairs, 0, out / name(vae), {})
        m["native"] = evaluate(dec, lp, val, pairs, 0, out / name(vae), {}, native=True)
        pdec, tiling, gaps = pipeline_decoder(vae), auto_tiling(vae), []
        for r in val[:8]:
            lat = torch.load(pairs / r["vid"] / f"{r['key']}.pt", map_location="cpu", weights_only=False)["latents"]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                a = dec(lat.float()[None].cuda()).float().clamp(-1, 1)
            b = pipe_decode(pdec, lat, tiling)
            gaps.append(float((a - b).abs().max() * 127.5))
        m["trainer_vs_pipeline_max_8bit"] = round(max(gaps), 2)
        m["trainer_vs_pipeline_psnr"] = round(psnr(a, b), 2)
        m["tiling"] = repr(tiling)
        res[name(vae)] = m
        print(json.dumps({name(vae): m}), flush=True)
        del dec, pdec
        torch.cuda.empty_cache()
    return res


def check_clips(vaes: list[Path], clips: Path, n: int, seed: int, shard: str = "0/1", per_clip: Path | None = None) -> dict:
    import lpips  # noqa: PLC0415

    lp = lpips.LPIPS(net="vgg").cuda().eval().requires_grad_(False)
    lp_map = lpips.LPIPS(net="vgg", spatial=True).cuda().eval().requires_grad_(False)
    rows = [json.loads(line)["path"] for line in clips.open()]
    random.Random(seed).shuffle(rows)
    picked = []
    for rel in rows:
        if len(picked) == n:
            break
        cut = find_cutout(rel)
        if cut is not None and (LEAF / rel).exists():
            picked.append((rel, cut))
    k, m = (int(x) for x in shard.split("/"))
    picked = picked[k::m]
    res, clip_rows = {}, {}
    for vae in vaes:
        dec, tiling = pipeline_decoder(vae), auto_tiling(vae)
        acc: dict[str, list[float]] = {}
        for rel, cut in picked:
            y = to_unit(torch.from_numpy(load_cutout(cut).copy())[None]).cuda()
            lat = torch.load(LEAF / rel, map_location="cpu", weights_only=False)["latents"]
            p = pipe_decode(dec, lat, tiling)[:, :, : y.shape[2]]
            _, mov = motion_weight(y, 1.0)
            sig = bg_mask(y)
            for par, sl in (("even", slice(0, None, 2)), ("odd", slice(1, None, 2))):
                pp, yy, mm, ss = p[:, :, sl], y[:, :, sl], mov[:, :, sl].bool(), sig[:, :, sl]
                for k, v in (("all", psnr(pp, yy)), ("signer", psnr(pp, yy, ss)), ("moving", psnr(pp, yy, mm & ss)),
                             ("bg_err_8bit", float((pp - yy).abs()[(~ss).expand_as(pp)].mean() * 127.5))):
                    acc.setdefault(f"{par}/{k}", []).append(v)
                idx = torch.linspace(0, yy.shape[2] - 1, 6).long()
                d = lp(pp[0, :, idx].transpose(0, 1), yy[0, :, idx].transpose(0, 1)).mean()
                acc.setdefault(f"{par}/lpips", []).append(float(d))
                # the same frames' LPIPS map averaged over moving signer pixels (mostly the hands); nan if none move
                dm = lp_map(pp[0, :, idx].transpose(0, 1), yy[0, :, idx].transpose(0, 1))[:, 0]
                w = (mm & ss)[0, 0, idx].float()
                acc.setdefault(f"{par}/lpips_moving", []).append(float((dm * w).sum() / w.sum()) if w.sum() > 0 else float("nan"))
            still = ~mov[:, :, 1:].bool()
            dt = ((p[:, :, 1:] - p[:, :, :-1]) - (y[:, :, 1:] - y[:, :, :-1])).abs()
            acc.setdefault("flicker", []).append(float(dt[still.expand_as(dt)].mean() * 127.5))
        res[name(vae)] = {k: round(float(np.nanmean(v)), 4) for k, v in acc.items()} | {"n": len(picked)}
        clip_rows[name(vae)] = acc
        print(json.dumps({name(vae): res[name(vae)]}), flush=True)
        del dec
        torch.cuda.empty_cache()
    if per_clip:
        per_clip.write_text(json.dumps({"clips": [r for r, _ in picked], "metrics": clip_rows}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, default=None)
    ap.add_argument("--windows", type=Path, default=None)
    ap.add_argument("--clips", type=Path, default=None, help="jsonl with a 'path' per BOBSL clip of the bsl1007 leaf")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th picked clip, offset k (--clips)")
    ap.add_argument("--per-clip", type=Path, default=None, help="--clips: also write every clip's metrics here")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = {}
    if a.pairs:
        res["pairs"] = check_pairs(a.vae, a.pairs, a.windows, a.out)
    if a.clips:
        res["bobsl"] = check_clips(a.vae, a.clips, a.n, a.seed, a.shard, a.per_clip)
    (a.out / "recon.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
