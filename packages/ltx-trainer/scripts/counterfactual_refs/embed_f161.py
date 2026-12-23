"""DINOv3 appearance of every spot of ``gather_f161.py``'s parts, plus SignMatch for the spots without a sidecar vector.

Writes ``<part>.emb.npz`` beside each part (``app`` [N, 1024] f16, ``sm_edge`` refilled where ``has_sm`` was false, and
``sm_ctx`` too where the part stored ctx25 frames).
"""

from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DINOV3 = "facebook/dinov3-vitl16-pretrain-lvd1689m"


def decode(blob: np.ndarray, offsets: np.ndarray, i: int) -> np.ndarray:
    return cv2.imdecode(blob[offsets[i] : offsets[i + 1]], cv2.IMREAD_COLOR)[..., ::-1]


def normed(frames: list[np.ndarray], device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(np.stack(frames)).to(device).float().div_(255)
    return ((x - x.new_tensor(MEAN)) / x.new_tensor(STD)).permute(0, 3, 1, 2)


@torch.inference_mode()
def embed_part(path: Path, dino, sm, device: torch.device, batch: int) -> dict:  # noqa: ANN001
    d = np.load(path)
    blob, offsets, has_sm, edge = d["blob"], d["offsets"], d["has_sm"], d["edge"]
    n = len(has_sm)
    app = np.zeros((n, 1024), np.float16)
    for lo in range(0, n, batch):
        hi = min(n, lo + batch)
        crops = [decode(blob, offsets, edge[i, 0] - 3 + k) for i in range(lo, hi) for k in range(3)]
        cls = dino(pixel_values=normed(crops, device).to(torch.bfloat16)).pooler_output.float()
        cls = F.normalize(cls, dim=-1).view(hi - lo, 3, -1).mean(1)
        app[lo:hi] = F.normalize(cls, dim=-1).cpu().numpy().astype(np.float16)
    out = {"app": app, "has_sm": has_sm | (edge[:, 1] > 0)}
    fits = {"sm_edge": edge} | ({"sm_ctx": d["ctx"]} if "ctx" in d else {})
    for name, where in fits.items():
        vec = d[name].copy()
        todo = [i for i in range(n) if not has_sm[i] and where[i, 1] > 0]
        for lo in range(0, len(todo), 16):
            ids = todo[lo : lo + 16]
            clips = [normed([decode(blob, offsets, where[i, 0] + k) for k in range(where[i, 1])], device) for i in ids]
            x = torch.stack([c.permute(1, 0, 2, 3) for c in clips])  # [B, 3, 32, H, W]
            q = sm.encode_continuous(x)  # fp32, as the cut-time sidecars
            vec[ids] = F.normalize(q.float(), dim=-1).cpu().numpy().astype(np.float16)
        out[name] = vec
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gather", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--batch", type=int, default=64, help="spots per DINOv3 batch (3 crops each)")
    p.add_argument("--signmatch-repo", type=Path, default=Path("third_party/signmatch_oxford").expanduser())
    p.add_argument("--signmatch-ckpt", type=Path, default=Path("data/smws/ckpt/signmatch_rgb.pt"))
    p.add_argument("--dinov3", default=DINOV3, help="HF id or local snapshot")
    p.add_argument("--watch", type=float, default=0, help="keep polling for new parts for this many hours")
    args = p.parse_args()
    device = torch.device("cuda")
    sys.path.insert(0, str(args.signmatch_repo))
    from signmatch import SignMatch  # noqa: PLC0415
    from transformers import AutoModel  # noqa: PLC0415

    sm = SignMatch.from_checkpoint(args.signmatch_ckpt, device=device)
    dino = AutoModel.from_pretrained(args.dinov3, dtype=torch.bfloat16).to(device).eval()
    stop = time.time() + args.watch * 3600
    while True:
        parts = sorted(p for p in args.gather.glob("*/s*_p*.npz") if not p.name.endswith((".tmp.npz", ".emb.npz")))
        mine = [q for q in parts if zlib.crc32(q.name.encode()) % args.shards == args.shard]
        todo = [
            q
            for q in mine
            if not q.with_suffix(".emb.npz").exists() or q.with_suffix(".emb.npz").stat().st_mtime < q.stat().st_mtime
        ]
        for q in todo:
            t = time.time()
            try:
                out = embed_part(q, dino, sm, device, args.batch)
            except FileNotFoundError:  # part removed since the listing
                continue
            tmp = q.with_name(q.stem + ".emb.tmp.npz")
            np.savez(tmp, **out)
            tmp.replace(q.with_suffix(".emb.npz"))
            print(f"{q.parent.name}/{q.name}: {len(out['app'])} spots, {time.time() - t:.0f} s", flush=True)  # noqa: T201
        if not todo and time.time() > stop:
            break
        if not todo:
            time.sleep(60)


if __name__ == "__main__":
    main()
