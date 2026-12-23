"""Decode the latents an ``eval.py --save-latents`` render kept with another VAE file into a mirror step dir.

The mirror gets the source's manifest and keyframe images, so ``signmatch_eval.py <dst>`` scores it unchanged.
Each clip reuses the tiling its render resolved and ``eval.py``'s clean-mp4 settings.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_protocol as ep
from eval import CRF_CLEAN, FPS, NUM_FRAMES, _CachedBuilder, _passthrough_gpu_model


def warm_decoder(vae: Path):  # noqa: ANN201
    """The pipeline's video-decoder block, built once and kept resident as ``eval.py``'s ``_warm`` keeps it."""
    from ltx_pipelines.utils import blocks  # noqa: PLC0415

    blocks.gpu_model = _passthrough_gpu_model  # the stock one frees the decoder after every decode
    dec = blocks.VideoDecoder(str(vae), torch.bfloat16, torch.device("cuda"))
    dec._decoder_builder = _CachedBuilder(dec._decoder_builder)
    return dec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="step dir rendered with --save-latents")
    ap.add_argument("dst", type=Path)
    ap.add_argument("--vae", type=Path, required=True, help="whole VAE file (video_vae_path)")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th clip of the manifest, offset k")
    a = ap.parse_args()
    from ltx_core.model.video_vae import get_video_chunks_number  # noqa: PLC0415
    from ltx_pipelines.utils.media_io import encode_video  # noqa: PLC0415

    k, n = (int(x) for x in a.shard.split("/"))
    m = ep.load_manifest(a.src)
    a.dst.mkdir(parents=True, exist_ok=True)
    if k == 0:
        for png in a.src.glob("cond_*.png"):
            shutil.copy2(png, a.dst / png.name)
        clips = [{key: v for key, v in c.items() if key != "path"} for c in m["clips"]]
        ep.write_json_atomic(a.dst / "manifest.json", {**m, "clips": clips, "decoder": str(a.vae)})
    dec = warm_decoder(a.vae)
    shard = m["clips"][k::n]
    todo = [c for c in shard if ep.clip_path(a.src, c).with_suffix(".latent.pt").exists()]
    print(f"shard {k}/{n}: {len(shard) - len(todo)} of {len(shard)} clips have no saved latent", flush=True)
    todo = [c for c in todo if not ep.clip_path(a.dst, c).exists()]
    print(f"shard {k}/{n}: {len(todo)} clips to decode with {a.vae}", flush=True)
    for i, c in enumerate(todo):
        out = ep.clip_path(a.dst, c)
        out.parent.mkdir(exist_ok=True)
        z = torch.load(ep.clip_path(a.src, c).with_suffix(".latent.pt"), map_location="cpu", weights_only=False)
        with torch.inference_mode():
            frames = torch.cat(list(dec(z["latent"][None].cuda(), z["tiling"], None, dtype=torch.bfloat16)), dim=0)
        chunks = get_video_chunks_number(NUM_FRAMES, z["tiling"])
        part = out.with_suffix(".part.mp4")
        encode_video(video=frames, fps=FPS, audio=None, output_path=str(part), video_chunks_number=chunks, crf=CRF_CLEAN)
        part.replace(out)
        if i % 200 == 0:
            print(json.dumps({"done": i, "of": len(todo), "clip": c["name"]}), flush=True)


if __name__ == "__main__":
    main()
