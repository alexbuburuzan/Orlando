"""In-context clip for a sign Orlando never saw: a video of the sign -> ``<out>/<name>.pt``, the latents that
``orlando.py in_context --ref-root <out>`` reads (spec field ``"refs": ["<name>.pt"]``).

    python inference/encode_incontext_clip.py conversation.mp4 --name flow --out outputs/incontext --start 3120 --end 3141 --cutout --slowmo

Use a sign cut from continuous signing, such as a conversation, ideally not a dictionary video: every in-context clip in training
was one. ``--start`` / ``--end`` are the sign's first and last frame in the video (inclusive). Training clips show the
signer on a flat colour and at half speed: ``--cutout`` runs the data pipeline's matting (leave it out when the background
is already flat), ``--slowmo`` its frame interpolation (leave it out for videos of 40 frames per second or more). Their
models: docs/preprocessing.md, "Cut-out models". At most 41 source frames are kept, evenly spaced.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in ("packages/ltx-trainer/src", "packages/ltx-core/src", "packages/ltx-pipelines/src", "packages/ltx-trainer/scripts", "signfuse/src"):
    sys.path.insert(0, str(ROOT / p))
SIZE, MAX_FRAMES = 512, 41


def read(path: Path, start: int, end: int | None) -> list[np.ndarray]:
    """The frames of the sign only, so that it can sit anywhere in a long video."""
    cap, frames, i = cv2.VideoCapture(str(path)), [], 0
    while (end is None or i <= end) and cap.grab():
        if i >= start:
            frames.append(cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB))
        i += 1
    if not frames:
        raise SystemExit(f"{path}: no frames in [{start}, {end}]")
    return frames


def square(f: np.ndarray) -> np.ndarray:
    """Long side to 512, padded square with the frame's own corner colour."""
    h, w = f.shape[:2]
    s = SIZE / max(h, w)
    f = cv2.resize(f, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    h, w = f.shape[:2]
    out = np.empty((SIZE, SIZE, 3), np.uint8)
    out[:] = f[0, 0]
    y, x = (SIZE - h) // 2, (SIZE - w) // 2
    out[y: y + h, x: x + w] = f
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("video", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--cutout", action="store_true", help="put the signer on a flat colour")
    p.add_argument("--slowmo", action="store_true", help="double the frame rate, for videos under 40 frames per second")
    args = p.parse_args()
    import eval as qe  # noqa: A004, PLC0415
    from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415
    from signfuse.data.references import resample_indices  # noqa: PLC0415

    frames, factor = read(args.video, args.start, args.end), 2 if args.slowmo else 1
    if len(frames) > MAX_FRAMES:
        frames = [frames[i] for i in np.round(np.linspace(0, len(frames) - 1, MAX_FRAMES)).astype(int)]
    if args.cutout:
        from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline  # noqa: PLC0415

        pipe = CutoutPipeline(CutoutConfig(resolution=SIZE, factor=factor, device="cuda:0"), scratch=args.out / ".work")
        frames, _ = pipe.run(frames, args.name, factor=factor)
        pipe.close()
    else:
        frames = [square(f) for f in frames]
        if args.slowmo:
            from signfuse.data.slowmo import build_interpolator  # noqa: PLC0415

            frames = build_interpolator("bit").interpolate(frames, factor=2, fps=25.0)
    clip = np.stack(frames)
    clip = clip[resample_indices(len(clip), 8)]  # the VAE takes 8k + 1 frames
    ckpt = Path(os.environ.get("LTX_CKPT_DIR", ROOT / "checkpoints/LTX-2.5"))
    vae = load_video_vae_encoder(ckpt / qe.VIDEO_VAE, device="cuda", dtype=torch.bfloat16)
    x = torch.from_numpy(clip.copy()).permute(3, 0, 1, 2).unsqueeze(0).to("cuda", torch.bfloat16) / 255 * 2 - 1
    with torch.inference_mode():
        lat = vae(x.contiguous())[0].cpu()
    args.out.mkdir(parents=True, exist_ok=True)
    dst = args.out / f"{args.name}.pt"
    torch.save({"latents": lat.clone(), "num_frames": lat.shape[1], "height": 16, "width": 16, "num_pixel_frames": len(clip),
                "resolution": SIZE, "gloss": args.name}, dst)
    print(f"{dst}: {len(clip)} frames, latents {tuple(lat.shape)}")


if __name__ == "__main__":
    main()
