"""Baseline feature sources sharing the DiT extractor's output shape: {name: [B, F', H', W', D]}."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ltx_trainer.readout.gloss_targets import latent_frame_index

DINOV3_ROOT = Path("checkpoints/dinov3")
VJEPA2_ROOT = Path("checkpoints/vjepa2")
CUTOUT_ROOT = Path("data/cutouts")
SIGNFUSE_SRC = Path("signfuse/src")


WINDOW_FRAMES = 81


def find_cutout(rel: str, cutout_root: Path = CUTOUT_ROOT) -> Path | None:
    """The clip's cutout in either format, or the longer one it was extended into (signfuse's lookup)."""
    if str(SIGNFUSE_SRC) not in sys.path:
        sys.path.insert(0, str(SIGNFUSE_SRC))
    from signfuse.preprocessing.cache import find_cutout as _find  # noqa: PLC0415

    video_id, name = rel.split("/")
    clip_id = name.removesuffix(".pt")
    for dataset in ("bobsl", "bsldict", "youtube_bsl", "youtube_asl"):
        hit = _find(cutout_root, dataset, video_id, clip_id)
        if hit is not None:
            return hit
    return None


def load_cutout(path: Path, num_frames: int = WINDOW_FRAMES) -> np.ndarray:
    """The cutout's frames ``[T, H, W, 3]`` uint8, cut to the window (an extended cutout's head is the window)."""
    from signfuse.preprocessing.arrays import load_video, load_zst  # noqa: PLC0415

    arr = load_video(path)[0] if path.name.endswith(".mkv") else load_zst(path)
    return arr[:num_frames]


BOBSL_VIDEOS = Path("data/BOBSL/spatial_crop_videos-25fps-18crf")
RAW_WINDOW_FRAMES = 32


def load_raw_window(rel: str, cut_start: int, size: int = 512, videos: Path = BOBSL_VIDEOS) -> np.ndarray:
    """The raw BOBSL source frames under a 64-frame cutout window, ``[32, size, size, 3]`` uint8: no slow motion, no matte.

    A window clip ``<video>/<video>_<w0>_<w1>.pt`` holds source frames w0..w1 (41, inclusive) and its cutout is their 2x
    BiT slow motion, cutout frame 2i = source frame w0 + i. The cutout window starting at (odd) cutout frame
    ``cut_start`` = 8(k-1)+1 spans source offsets (cut_start+1)/2 .. +31, so the raw window covers the same time in 32
    frames: 4 latents against the cutout's 8, raw latent m <-> cutout latents 2m-1, 2m. The signer-crop video is scaled
    to ``size`` as the cutout pipeline scales it (long side, cubic when enlarging) and padded square in black."""
    import cv2  # noqa: PLC0415
    import decord  # noqa: PLC0415

    if cut_start % 2 != 1:
        raise ValueError(f"cutout window must start on an odd (latent-aligned) frame, got {cut_start}")
    video_id, name = rel.split("/")
    w0 = int(name.removesuffix(".pt").split("_")[1])
    first = w0 + (cut_start + 1) // 2
    vr = decord.VideoReader(str(videos / f"{video_id}.mp4"), num_threads=1)
    idx = list(range(first, first + RAW_WINDOW_FRAMES))
    if idx[-1] >= len(vr):
        raise ValueError(f"{rel}: source frame {idx[-1]} past the video's {len(vr)}")
    batch = vr.get_batch(idx)
    frames = batch.asnumpy() if hasattr(batch, "asnumpy") else batch.numpy()  # decord's bridge may be torch
    h, w = frames.shape[1:3]
    s = size / max(h, w)
    nw, nh = round(w * s), round(h * s)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    out = np.zeros((len(frames), size, size, 3), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    for t, f in enumerate(frames):
        out[t, y0 : y0 + nh, x0 : x0 + nw] = f if (nw, nh) == (w, h) else cv2.resize(f, (nw, nh), interpolation=interp)
    return out


class LatentSource:
    """The VAE latents themselves, [F', H', W', 128]: controls for the tokenizer carrying the signal."""

    dim = 128
    layers = ("latent",)

    def __init__(self, latent_root: Path, device: torch.device) -> None:
        self.latent_root = Path(latent_root)
        self.device = device

    def iter_clips(self, clips: list[str], batch_size: int) -> Iterator[tuple[list[str], dict[str, Tensor]]]:
        for s in range(0, len(clips), batch_size):
            ids = clips[s : s + batch_size]
            lat = torch.stack([torch.load(self.latent_root / "latents" / c)["latents"] for c in ids])
            feats = lat.permute(0, 2, 3, 4, 1).to(self.device, torch.float32)
            yield ids, {"latent": feats}


class DinoV3Source:
    """Per-frame DINOv3 ViT patch tokens at the latent-centre pixel frames, pooled to the 16x16 DiT grid."""

    def __init__(
        self,
        device: torch.device,
        model_name: str = "dinov3-vitl16-pretrain-lvd1689m",
        layers: tuple[int, ...] = (12, 18, 24),
        image_size: int = 512,
        num_latent: int = 11,
        temporal_factor: int = 8,
        signfuse_src: Path = SIGNFUSE_SRC,
    ) -> None:
        from transformers import AutoModel  # noqa: PLC0415

        sys.path.insert(0, str(signfuse_src))
        self.model = AutoModel.from_pretrained(DINOV3_ROOT / model_name, dtype=torch.bfloat16).to(device).eval()
        self.layers = tuple(f"block{i}" for i in layers)
        self._layer_idx = layers
        self.dim = self.model.config.hidden_size
        self.device = device
        self.image_size = image_size
        self.centres = [g[-1] for g in latent_frame_index(num_latent, temporal_factor)]
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _frames(self, rel: str) -> Tensor:
        arr = load_cutout(find_cutout(rel))
        x = torch.from_numpy(arr[self.centres]).permute(0, 3, 1, 2).to(self.device).float() / 255.0
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", antialias=True)
        return ((x - self.mean) / self.std).to(torch.bfloat16)

    @torch.inference_mode()
    def iter_clips(self, clips: list[str], batch_size: int) -> Iterator[tuple[list[str], dict[str, Tensor]]]:
        for s in range(0, len(clips), batch_size):
            ids = clips[s : s + batch_size]
            x = torch.cat([self._frames(c) for c in ids])  # [B*F', 3, S, S]
            out = self.model(pixel_values=x, output_hidden_states=True)
            n_special = 1 + self.model.config.num_register_tokens
            g = self.image_size // self.model.config.patch_size
            feats = {}
            for name, i in zip(self.layers, self._layer_idx, strict=True):
                h = out.hidden_states[i][:, n_special:].float()  # [B*F', g*g, D]
                h = h.transpose(1, 2).reshape(h.shape[0], -1, g, g)
                h = F.adaptive_avg_pool2d(h, 16).permute(0, 2, 3, 1)  # [B*F', 16, 16, D]
                feats[name] = h.reshape(len(ids), len(self.centres), 16, 16, -1)
            yield ids, feats


class VJepa2Source:
    """V-JEPA 2 video encoder on pixel frames 1..8*(F'-1); tubelets regrouped to the F' latent frames on a 16x16 grid.

    Latent 0 (pixel frame 0 alone) gets latent 1's tokens so the layout matches the DiT dumps.
    """

    def __init__(
        self,
        device: torch.device,
        model_name: str = "vjepa2-vitl-fpc64-256",
        layers: tuple[int, ...] = (12, 18, 24),
        image_size: int = 256,
        num_latent: int = 11,
        temporal_factor: int = 8,
        signfuse_src: Path = SIGNFUSE_SRC,
    ) -> None:
        from transformers import VJEPA2Model  # noqa: PLC0415

        sys.path.insert(0, str(signfuse_src))
        model = VJEPA2Model.from_pretrained(VJEPA2_ROOT / model_name, dtype=torch.bfloat16).to(device).eval()
        self.encoder = model.encoder
        self.layers = tuple(f"block{i}" for i in layers)
        self._layer_idx = layers
        self.dim = model.config.hidden_size
        self.tubelet = model.config.tubelet_size
        self.patch = model.config.patch_size
        self.device = device
        self.image_size = image_size
        self.num_latent, self.temporal_factor = num_latent, temporal_factor
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _frames(self, rel: str) -> Tensor:
        arr = load_cutout(find_cutout(rel))
        x = torch.from_numpy(arr[1 : 1 + self.temporal_factor * (self.num_latent - 1)])
        x = x.permute(0, 3, 1, 2).to(self.device).float() / 255.0
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", antialias=True)
        return ((x - self.mean) / self.std).to(torch.bfloat16)

    @torch.inference_mode()
    def iter_clips(self, clips: list[str], batch_size: int) -> Iterator[tuple[list[str], dict[str, Tensor]]]:
        g = self.image_size // self.patch
        per_latent = self.temporal_factor // self.tubelet
        for s in range(0, len(clips), batch_size):
            ids = clips[s : s + batch_size]
            x = torch.stack([self._frames(c) for c in ids])  # [B, T, 3, S, S]
            h = self.encoder.embeddings(x)
            feats = {}
            for i, layer in enumerate(self.encoder.layer, start=1):
                h = layer(h, None)[0]
                if i in self._layer_idx:
                    t = h.float().reshape(len(ids), self.num_latent - 1, per_latent, g, g, -1).mean(2)
                    t = F.adaptive_avg_pool2d(t.flatten(0, 1).permute(0, 3, 1, 2), 16).permute(0, 2, 3, 1)
                    t = t.reshape(len(ids), self.num_latent - 1, 16, 16, -1)
                    feats[f"block{i}"] = torch.cat([t[:, :1], t], dim=1)  # [B, F', 16, 16, D]
                if i >= max(self._layer_idx):
                    break
            yield ids, feats


def cache_name(block: int | str, sigma: float) -> str:
    """Feature key of a cached tap: ``b32_s0.5`` for a block output, ``b32q_s0`` for its attention queries."""
    b = f"{int(block):02d}" if str(block).isdigit() else str(block)
    return f"b{b}_s{float(sigma):g}"


class PooledCacheSource:
    """extract_features.py --pool frame ([F', D]) or grid4 ([F', 4, 4, D]) dumps per block and sigma, in RAM as fp16."""

    def __init__(self, root: Path, device: torch.device, names: tuple[str, ...] | None = None, workers: int = 16):
        self.root, self.device, self.names, self.workers = Path(root), device, names, workers
        self._mem: dict[str, dict[str, Tensor]] = {}
        self._pca: dict[str, tuple[Tensor, Tensor, Tensor]] = {}

    def has(self, rel: str) -> bool:
        return rel in self._mem or (self.root / rel).exists()

    def _load(self, rel: str) -> dict[str, Tensor]:
        rec = torch.load(self.root / rel, map_location="cpu")["sigma"]
        out = {cache_name(b, s): x.half() for s, blocks in rec.items() for b, x in blocks.items()}
        return {k: v for k, v in out.items() if self.names is None or k in self.names}

    def preload(self, clips: list[str]) -> None:
        todo = [c for c in clips if c not in self._mem]
        with ThreadPoolExecutor(self.workers) as pool:
            self._mem.update(zip(todo, pool.map(self._load, todo), strict=True))

    @torch.no_grad()
    def fit_pca(self, clips: list[str], dim: int, chunk: int = 256) -> dict[str, float]:
        """Fixed projection to `dim` channels per feature, from these clips' tokens: channels standardised with their
        statistics, then the top principal components. Returns the variance share each projection keeps."""
        self.preload(clips)
        kept = {}
        for k in self._mem[clips[0]]:
            n, s1, s2 = 0, 0.0, 0.0
            for i in range(0, len(clips), chunk):
                x = torch.stack([self._mem[c][k] for c in clips[i : i + chunk]]).to(self.device).double()
                x = x.reshape(-1, x.shape[-1])
                n, s1, s2 = n + x.shape[0], s1 + x.sum(0), s2 + x.T @ x
            mu = s1 / n
            cov = s2 / n - torch.outer(mu, mu)
            sd = cov.diagonal().clamp_min(1e-12).sqrt()
            ev, vec = torch.linalg.eigh(cov / torch.outer(sd, sd))
            self._pca[k] = (mu.float(), sd.float(), vec[:, -dim:].flip(1).float())
            kept[k] = (ev[-dim:].sum() / ev.sum()).item()
        return kept

    def _project(self, k: str, x: Tensor) -> Tensor:
        if k not in self._pca:
            return x
        mu, sd, vec = self._pca[k]
        return ((x - mu) / sd) @ vec

    @staticmethod
    def _spatial(x: Tensor) -> Tensor:
        """[B, F', D] pooled → [B, F', 1, 1, D]; a grid cache is already [B, F', H', W', D]."""
        return x[:, :, None, None] if x.ndim == 3 else x

    def iter_clips(self, clips: list[str], batch_size: int) -> Iterator[tuple[list[str], dict[str, Tensor]]]:
        self.preload(clips)
        for s in range(0, len(clips), batch_size):
            ids = clips[s : s + batch_size]
            yield (
                ids,
                {
                    k: self._project(k, self._spatial(torch.stack([self._mem[c][k] for c in ids]).to(self.device).float()))
                    for k in self._mem[ids[0]]
                },
            )
