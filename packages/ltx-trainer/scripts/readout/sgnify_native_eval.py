"""SGNify mocap benchmark for a train_native_readouts.py pose head: features encoded exactly as its store, 81-frame windows.

Each cut-out clip (sgnify_cutout.py, `--factor 2`) is covered by 81-frame windows at stride 40, a frame takes the window
it is most central in; the head's output becomes one SMPL-X mesh per frame (sgnify_eval.to_smplx, plain and `_hw`).
Writes `<out>/<tag>/preds.pt` in sgnify_eval's layout per `--cutouts` set, so sgnify_hands_table.py scores it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glossing_features import VJepa21Encoder, WindowEncoder, parse_blocks
from sgnify_eval import Smplx, central, to_smplx
from train_native_readouts import FRAMES, PoseHead

from ltx_trainer import logger

RUN = "outputs/ltx25_bsl1000_icl_r256_ffn_muon_eb64_lr2e-4_4xb200/run_20260920-125428"
ENC = {  # the store encodes (logs/glossing/feats-58460[24]_*.log)
    "ltx": {"config": Path(f"{RUN}/training_config.yaml"), "lora": Path(f"{RUN}/checkpoints/lora_weights_step_25000.safetensors"),
            "extra_lora": Path("outputs/readout/cleandift/bsl1000_25k_r64_win1500_skip5-17_exit36_allkept/clean_lora.safetensors"),
            "quantization": "int8-quanto", "sigma": 0.0, "cond_sigma": None, "blocks": "0-4,18-36", "skip_blocks": "5-17",
            "input_res": 384, "grid": 16, "pca_out": 1024, "latent_root": None, "ablate": "",
            "caption_cache": Path("outputs/readout/caption_generic.pt")},
    "vjepa21": {"vjepa_layers": "5,11,17,23"},
}  # fmt: skip


def windows(n: int) -> list[int]:
    if n <= FRAMES:
        return [0]
    starts = list(range(0, n - FRAMES + 1, FRAMES // 2))
    return starts if starts[-1] == n - FRAMES else [*starts, n - FRAMES]


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readout-dir", type=Path, required=True, help="train_native_readouts.py output (models.pt)")
    ap.add_argument("--store", type=Path, required=True, help="its feature store (pca.pt for the DiT)")
    ap.add_argument("--backbone", choices=("ltx", "vjepa21"), required=True)
    ap.add_argument("--cutouts", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lean", action="store_true", help="DiT built on CPU, only the blocks that run on the GPU (16 GB)")
    ap.add_argument("--vae-device", default=None, help="run the DiT's VAE encoder here (e.g. cuda:1)")
    args = ap.parse_args()
    if args.lean:
        from ltx_trainer.readout.features import DiTFeatureExtractor  # noqa: PLC0415

        DiTFeatureExtractor.lean = True

    device = torch.device("cuda")
    enc = argparse.Namespace(**ENC[args.backbone])
    if args.backbone == "ltx":
        enc.skip_blocks = parse_blocks(enc.skip_blocks)
        enc.blocks = [b for b in parse_blocks(enc.blocks) if b not in enc.skip_blocks]
        encoder = WindowEncoder(enc, device)
        if args.vae_device:  # frames and latents live on the VAE's card; dit.extract moves the batch to its own
            encoder.device = torch.device(args.vae_device)
            encoder.vae = encoder.vae.to(encoder.device)
            torch.cuda.empty_cache()
        pca = torch.load(args.store / "pca.pt", map_location="cpu", weights_only=False)
        assert pca["blocks"] == enc.blocks, (pca["blocks"], enc.blocks)
        mu, sd, v = (pca[k].to(device) for k in ("mu", "sd", "v"))
        w = v / sd[:, :, None]
        proj = (w, torch.einsum("ld,lde->le", mu, w))
    else:
        enc.vjepa_layers = parse_blocks(enc.vjepa_layers)
        encoder, proj = VJepa21Encoder(enc, device), None

    sd_all = torch.load(args.readout_dir / "models.pt", map_location="cpu", weights_only=False)
    psd = sd_all["pose"]
    nb, dim = psd["mix.proj"].shape[:2]
    k = 8 if args.backbone == "ltx" else 2
    head = PoseHead(dim, nb, k, psd["mix.proj"].shape[2], 4).to(device).eval()
    head.load_state_dict(psd)
    model = Smplx().to(device)
    variants = {"pose": None, "pose_hw": model.parents.tolist()}

    for cut_dir in args.cutouts:
        signs = sorted(p.stem for p in cut_dir.glob("*.npy"))
        preds: dict[str, dict[str, np.ndarray]] = {nm: {} for nm in variants}
        frames_used = {}
        for sign in signs:
            clip = np.load(cut_dir / f"{sign}.npy")
            rec = json.loads((cut_dir / f"{sign}.json").read_text())
            src, fac = rec["source_frames"], rec["factor"]
            keep = set(central(sign, src))
            real = {i * fac: n for i, n in enumerate(src) if n in keep}
            n = len(clip)
            x = np.concatenate([clip, np.repeat(clip[-1:], FRAMES - n, 0)]) if n < FRAMES else clip
            best: dict[int, tuple[int, int]] = {}
            for s in windows(len(x)):
                for t in range(FRAMES):
                    if s + t < n and min(t, FRAMES - 1 - t) > best.get(s + t, (-1, 0))[0]:
                        best[s + t] = (min(t, FRAMES - 1 - t), s)
            per: dict[str, dict[int, np.ndarray]] = {nm: {} for nm in variants}
            for s in sorted({b[1] for b in best.values()}):
                frames = torch.from_numpy(np.ascontiguousarray(x[s : s + FRAMES]))[None]
                feats = encoder([f"{cut_dir.name}/{sign}@{s}"], frames, None)
                if proj is not None:
                    feats = torch.stack([feats[:, li].float() @ proj[0][li] - proj[1][li] for li in range(feats.shape[1])], 1)
                feats = feats.half().float()  # the store keeps fp16
                with torch.no_grad():
                    out = head(feats)
                    for nm, parents in variants.items():
                        rot, betas = to_smplx(out, parents)
                        verts = model(rot, betas).cpu().numpy()
                        for i, (_, ws) in best.items():
                            if ws == s and i in real:
                                per[nm][i] = verts[i - s]
            idx = sorted(real)
            frames_used[sign] = [real[i] for i in idx]
            for nm in variants:
                preds[nm][sign] = np.stack([per[nm][i] for i in idx])
            logger.info(f"{cut_dir.name} {sign}: {n} frames, {len(idx)} central")
        out = args.out / cut_dir.name
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"signs": signs, "frames": frames_used, "preds": preds, "readout": str(args.readout_dir)}, out / "preds.pt")
    logger.info("SGNIFY_NATIVE_DONE")


if __name__ == "__main__":
    main()
