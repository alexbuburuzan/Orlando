"""fp16 sapiens2 matting over a video -> per-frame alpha npz.

Runs under sapiens2's own env, so it imports nothing from ``signfuse``.

    python matting_batch.py <config> <checkpoint> --video in.mp4 --out alpha.npz [--res H W]
    python matting_batch.py <config> <checkpoint> --serve      # resident; JSON lines on stdin
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch


def largest_blob(alpha: np.ndarray, thresh: float) -> np.ndarray:
    """Zero the alpha outside its largest 8-connected blob above ``thresh``."""
    num, cc, stats, _ = cv2.connectedComponentsWithStats((alpha > thresh).astype(np.uint8), connectivity=8)
    if num <= 2:
        return alpha
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(cc == keep, alpha, 0.0).astype(np.float32)


def matte_batch(model, frames_bgr, res_h, res_w, device, fp16=True):
    """Alpha for a batch of BGR frames in one forward; returns a list of HxW float32."""
    resized = []
    for f in frames_bgr:
        interp = cv2.INTER_AREA if res_w < f.shape[1] else cv2.INTER_CUBIC
        resized.append(cv2.resize(f, (res_w, res_h), interpolation=interp))
    batch = np.ascontiguousarray(np.stack(resized))
    nchw = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).contiguous()
    data = model.data_preprocessor(dict(inputs=nchw))
    with torch.no_grad():
        out = model(data["inputs"].half() if fp16 else data["inputs"])  # B x 4 x h x w: [fgr_rgb, alpha]
    alpha = out[:, 3].float().clamp(0, 1).cpu().numpy()
    return [cv2.resize(alpha[i], (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
            for i, f in enumerate(frames_bgr)]


def process_video(model, video, out, res, batch_size, device, fp16, lcc, lcc_thresh):
    """Matte every frame of ``video`` and save ``alpha [T,H,W] float16`` to ``out``."""
    if str(video).endswith(".npy"):  # lossless hand-off; h264 would matte compression artefacts
        frames = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in np.load(video)]
    else:
        import decord

        vr = decord.VideoReader(video, num_threads=4)
        frames = [cv2.cvtColor(vr[i].asnumpy(), cv2.COLOR_RGB2BGR) for i in range(len(vr))]

    t0 = time.perf_counter()
    alpha = []
    for s in range(0, len(frames), batch_size):
        alpha += matte_batch(model, frames[s : s + batch_size], res[0], res[1], device, fp16)
    torch.cuda.synchronize()
    infer = time.perf_counter() - t0

    if lcc:
        alpha = [largest_blob(a, lcc_thresh) for a in alpha]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, alpha=np.stack(alpha).astype(np.float16))  # a hand-off the pipeline deletes; zlib cost ~1 s
    return len(frames), infer


def serve(model, args) -> None:
    """One clip per stdin line: {"video": ..., "out": ..., "res": [h, w]}. Model stays resident."""
    import json

    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line or line == "quit":
            break
        try:
            req = json.loads(line)
            n, infer = process_video(
                model, req["video"], req["out"], req.get("res", args.res),
                req.get("batch_size", args.batch_size), args.device, args.fp16,
                req.get("lcc", args.lcc), args.lcc_thresh)
            print(json.dumps({"ok": True, "frames": n, "seconds": round(infer, 2)}), flush=True)
        except Exception as exc:  # noqa: BLE001 -- one bad clip must not kill the worker
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        finally:
            torch.cuda.empty_cache()  # idle between clips: the VAE encoder shares this GPU in the fused encode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("checkpoint")
    p.add_argument("--video", help="one-shot mode; omit with --serve")
    p.add_argument("--out", help="npz with alpha [T,H,W] float16")
    p.add_argument("--serve", action="store_true", help="stay resident, read JSON lines on stdin")
    p.add_argument("--res", type=int, nargs=2, metavar=("H", "W"), default=[1024, 768])
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--lcc", action="store_true", default=True,
                   help="keep only the largest connected blob of the alpha")
    p.add_argument("--no-lcc", dest="lcc", action="store_false")
    p.add_argument("--lcc-thresh", type=float, default=0.5)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    from sapiens.dense.models import init_model

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    t0 = time.perf_counter()
    model = init_model(args.config, args.checkpoint, device=args.device)
    if args.fp16:
        model.half()  # weights cast once: 8% faster than autocast, IoU@0.5 0.99996
    dummy = np.zeros((args.res[0], args.res[1], 3), np.uint8)
    matte_batch(model, [dummy], args.res[0], args.res[1], args.device, args.fp16)  # warm-up
    print(f"[matting] model ready in {time.perf_counter() - t0:.1f}s", file=sys.stderr, flush=True)

    if args.serve:
        return serve(model, args)

    n, infer = process_video(model, args.video, args.out, args.res, args.batch_size,
                             args.device, args.fp16, args.lcc, args.lcc_thresh)
    print(f"[matting] inference {infer:.1f}s ({infer / n:.3f}s/frame) -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
