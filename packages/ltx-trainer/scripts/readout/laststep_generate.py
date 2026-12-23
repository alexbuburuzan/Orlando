"""Pose read out during generation: the paper's f0s8k188 render with its last forward (sigma 0.421875) hooked.

Each spec (length_probe `--custom` format, e.g. the isolated-sign table's spec852) renders once with the 8-step
distilled pipeline; the last forward's block outputs go through every `--head name=<pca.pt>,<models.pt>` (its PCA, its
`pose` head). Writes `<out>/<name>.mp4` (clean decode, for the extra-pass reference) and `<out>/<name>.pose.pt`
({head: pose dict, fp32 CPU}). `--compare-dir` reports PSNR against a stored render of the same spec (hooks change nothing).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from laststep import FRAMES, LastStep, spec_prompt
from train_native_readouts import PoseHead

from ltx_trainer import logger


def read_mp4(path: Path) -> torch.Tensor:
    import av  # noqa: PLC0415

    with av.open(str(path)) as c:
        return torch.stack([torch.from_numpy(f.to_ndarray(format="rgb24")) for f in c.decode(video=0)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", type=Path, nargs="+", required=True)
    ap.add_argument("--head", action="append", required=True, help="name=<pca.pt>,<models.pt>")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--compare-dir", type=Path, default=None, help="stored renders <dir>/<name>.mp4 of the same specs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    specs = [s for p in args.spec for s in json.loads(p.read_text())][: args.limit]

    heads, union = {}, set()
    for h in args.head:
        name, paths = h.split("=", 1)
        pca_path, models_path = paths.split(",")
        pca = torch.load(pca_path, map_location="cuda", weights_only=False)
        w = pca["v"] / pca["sd"][:, :, None]
        m = PoseHead(w.shape[-1], len(pca["blocks"]), 8, 384, 4).cuda().eval()
        m.load_state_dict(torch.load(models_path, map_location="cuda", weights_only=False)["pose"])
        heads[name] = (pca["blocks"], w, torch.einsum("ld,lde->le", pca["mu"], w), m)
        union |= set(pca["blocks"])
    blocks = sorted(union)
    model = LastStep(blocks)
    model.decoder.skip = False

    from ltx_core.model.video_vae import get_video_chunks_number  # noqa: PLC0415
    from ltx_pipelines.utils.media_io import encode_video  # noqa: PLC0415

    psnr = {}
    for k, spec in enumerate(specs):
        stem = args.out / spec["name"]
        if stem.with_suffix(".pose.pt").exists():
            continue
        feats = model.run(spec_prompt(spec), Path(spec["cond_image"]), int(spec["seed"]))
        if model.sigmas != sorted(model.sigmas, reverse=True) or len(model.sigmas) != 8:
            raise RuntimeError(f"{spec['name']}: forwards at {model.sigmas}, expected the 8-step schedule")
        poses = {}
        with torch.no_grad():
            for name, (hb, w, off, m) in heads.items():
                x = torch.stack([feats[blocks.index(b)].float() @ w[i] - off[i] for i, b in enumerate(hb)])
                poses[name] = {q: v[0].float().cpu() for q, v in m(x[None]).items()}
        vid, _, _, tiling = model.last_out
        with torch.inference_mode():  # the decoder yields lazily
            frames = torch.cat(list(vid), dim=0)  # [T, H, W, 3] in [0, 1]
        encode_video(video=frames, fps=25, audio=None, output_path=f"{stem}.part.mp4",
                     video_chunks_number=get_video_chunks_number(FRAMES, tiling), crf=0)  # fmt: skip
        Path(f"{stem}.part.mp4").replace(f"{stem}.mp4")
        torch.save({"spec": spec, "sigmas": model.sigmas, "pose": poses}, stem.with_suffix(".pose.pt"))
        if args.compare_dir and (args.compare_dir / f"{spec['name']}.mp4").is_file():
            ref = read_mp4(args.compare_dir / f"{spec['name']}.mp4").float()
            ours = (frames.float().cpu() * 255).round().clamp(0, 255)
            mse = ((ours[: len(ref)] - ref[: len(ours)]) ** 2).mean().item()
            psnr[spec["name"]] = 10 * math.log10(255**2 / max(mse, 1e-12))
        logger.info(f"{k + 1}/{len(specs)} {spec['name']}: forwards {[round(s, 4) for s in model.sigmas]}"
                    + (f", PSNR vs stored render {psnr[spec['name']]:.2f} dB" if spec["name"] in psnr else ""))  # fmt: skip
    if psnr:
        (args.out / "psnr_vs_stored.json").write_text(json.dumps(psnr, indent=1))
    logger.info(f"GENERATE_DONE {args.out}")


if __name__ == "__main__":
    main()
