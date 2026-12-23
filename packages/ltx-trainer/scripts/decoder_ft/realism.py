"""Unpaired realism of rendered clips against real BOBSL cutouts: Frechet distance and polynomial MMD on video features.

``extract`` caches one npz per clip set: a rendered suite dir (``--mp4``), real cutouts of a clip jsonl (``--real``), or
those clips' stored latents decoded with ``--vae``. Features: I3D logits (the FVD detector) on the 41 even frames and
on all 81, V-JEPA 2 ViT-L (256 px) and V-JEPA 2.1 ViT-L (384 px) mean last-block tokens on frames 8..71, DINOv3 ViT-L CLS on 8 even and 8 odd frames (even = source
frames in a BiT 2x cutout). An existing ``--out`` keeps its features and gains only the missing ones. ``score``
compares sets with a bootstrap over clips, paired by clip name.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

I3D = Path("checkpoints/i3d/i3d_torchscript.pt")
VJEPA2 = Path("checkpoints/vjepa2/vjepa2-vitl-fpc64-256")
VJEPA21_REPO = Path("checkpoints/vjepa2/vjepa2_repo")
VJEPA21_HOME = Path("checkpoints/vjepa2/torch_home")
DINOV3 = Path("checkpoints/dinov3/dinov3-vitl16-pretrain-lvd1689m")
DINO_FRAMES = [2 * k for k in np.linspace(2, 38, 8).round().astype(int)]
FEATS = ("i3d_even", "i3d_all", "vjepa", "vjepa21", "dino_even", "dino_odd")


def read_mp4(path: Path) -> np.ndarray:
    import cv2  # noqa: PLC0415

    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return np.stack(out)[..., ::-1]
        out.append(f)


def real_clips(jsonl: Path, offset: int, n: int, seed: int) -> list[str]:
    """``n`` clips from position ``offset`` of the seeded shuffle, keeping only clips with a cutout and a latent."""
    from recon_check import LEAF  # noqa: PLC0415

    from ltx_trainer.readout.sources import find_cutout  # noqa: PLC0415

    rows = [json.loads(line)["path"] for line in jsonl.open()]
    random.Random(seed).shuffle(rows)
    ok = []
    for rel in rows:
        if len(ok) == offset + n:
            break
        if (LEAF / rel).exists() and find_cutout(rel) is not None:
            ok.append(rel)
    return ok[offset:]


class Extractor:
    def __init__(self, keys: set[str]) -> None:
        import os  # noqa: PLC0415

        from transformers import AutoModel, VJEPA2Model  # noqa: PLC0415

        self.keys = keys
        self.i3d = torch.jit.load(str(I3D)).eval().cuda() if {"i3d_even", "i3d_all"} & keys else None
        self.vjepa = VJEPA2Model.from_pretrained(VJEPA2, dtype=torch.bfloat16).cuda().eval() if "vjepa" in keys else None
        self.vjepa21 = None
        if "vjepa21" in keys:
            os.environ.setdefault("TORCH_HOME", str(VJEPA21_HOME))
            enc, _ = torch.hub.load(str(VJEPA21_REPO), "vjepa2_1_vit_large_384", source="local", pretrained=True)
            self.vjepa21 = enc.cuda().eval()  # fp32 weights under bf16 autocast, as block_sweep_probe runs it
        self.dino = AutoModel.from_pretrained(DINOV3, dtype=torch.bfloat16).cuda().eval() if "dino_even" in keys else None
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)

    def _vjepa21(self, x: torch.Tensor) -> np.ndarray:
        enc = self.vjepa21
        s, p, t = enc.img_height, enc.patch_size, enc.tubelet_size
        v = F.interpolate(x[8:72] / 255.0, size=s, mode="bilinear", antialias=True)
        v = ((v - self.mean) / self.std).transpose(0, 1)[None]  # [1, 3, 64, S, S]
        h = enc.patch_embed(v) + enc.video_mod_embed
        for blk in enc.blocks:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, _ = blk(h, mask=None, T=64 // t, H_patches=s // p, W_patches=s // p, return_attn=False, mode="video")
        if getattr(enc, "norm", None) is not None:
            h = enc.norm(h.float())
        return h.float().mean(1)[0].cpu().numpy()

    @torch.inference_mode()
    def __call__(self, v: np.ndarray) -> dict[str, np.ndarray]:
        """``v`` uint8 [81, H, W, 3] -> one feature vector (or [8, D] stack) per requested key."""
        x = torch.from_numpy(np.ascontiguousarray(v[:81])).cuda().permute(0, 3, 1, 2).float()  # [T, 3, H, W] 0..255
        out = {}
        for key, sl in (("i3d_even", slice(0, None, 2)), ("i3d_all", slice(None))) if self.i3d is not None else ():
            clip = x[sl].permute(1, 0, 2, 3)[None]  # [1, 3, T, H, W]; the detector rescales and resizes to 224
            out[key] = self.i3d(clip, rescale=True, resize=True, return_features=True)[0].float().cpu().numpy()
        if self.vjepa is not None:
            jv = F.interpolate(x[8:72] / 255.0, size=256, mode="bilinear", antialias=True)
            jv = ((jv - self.mean) / self.std).to(torch.bfloat16)[None]  # [1, 64, 3, 256, 256]
            out["vjepa"] = self.vjepa(pixel_values_videos=jv).last_hidden_state.float().mean(1)[0].cpu().numpy()
        if self.vjepa21 is not None:
            out["vjepa21"] = self._vjepa21(x)
        for key, idx in (("dino_even", DINO_FRAMES), ("dino_odd", [i + 1 for i in DINO_FRAMES])) if self.dino is not None else ():
            d = ((x[idx] / 255.0 - self.mean) / self.std).to(torch.bfloat16)
            out[key] = self.dino(pixel_values=d).pooler_output.float().cpu().numpy()
        return out


def extract(a: argparse.Namespace) -> None:
    names: list[str]
    if a.mp4:
        paths = sorted(p for p in a.mp4.glob("*.mp4") if not p.name.endswith(("_preview.mp4", ".part.mp4")))
        names = [p.stem for p in paths]

        def load(i: int) -> np.ndarray:
            return read_mp4(paths[i])
    else:
        from recon_check import LEAF, auto_tiling, pipe_decode, pipeline_decoder  # noqa: PLC0415

        from ltx_trainer.readout.sources import find_cutout, load_cutout  # noqa: PLC0415

        names = real_clips(a.real, a.offset, a.n, a.seed)
        if a.vae:
            dec, tiling = pipeline_decoder(a.vae), auto_tiling(a.vae)

        def load(i: int) -> np.ndarray:
            if not a.vae:
                return load_cutout(find_cutout(names[i]))
            lat = torch.load(LEAF / names[i], map_location="cpu", weights_only=False)["latents"]
            v = pipe_decode(dec, lat, tiling)[0].permute(1, 2, 3, 0)  # [T, H, W, 3] in [-1, 1]
            return ((v + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()

    keys = set(FEATS) - ({"i3d_even", "i3d_all"} if not I3D.exists() else set())
    kept = {}
    if a.out.exists():
        old = np.load(a.out)
        if list(old["names"]) != list(names):
            raise SystemExit(f"{a.out} holds another clip list; delete it or pick another --out")
        kept = {k: old[k] for k in old.files if k != "names"}
        keys -= set(kept)
    if not keys:
        print(f"{a.out}: nothing to add", flush=True)
        return
    print(f"{a.out}: extracting {sorted(keys)}, keeping {sorted(kept)}", flush=True)
    ex = Extractor(keys)
    feats: dict[str, list[np.ndarray]] = {}
    for i in range(len(names)):
        for k, v in ex(load(i)).items():
            feats.setdefault(k, []).append(v)
        if i % 250 == 0:
            print(json.dumps({"done": i, "of": len(names)}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    new = {k: np.stack(v).astype(np.float32) for k, v in feats.items()}
    tmp = a.out.with_suffix(".tmp.npz")
    np.savez(tmp, names=np.array(names), **kept, **new)
    tmp.replace(a.out)


def frechet(x: np.ndarray, y: np.ndarray) -> float:
    from scipy import linalg  # noqa: PLC0415

    mx, my = x.mean(0), y.mean(0)
    cx, cy = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    s = linalg.sqrtm(cx @ cy)
    return float(((mx - my) ** 2).sum() + np.trace(cx + cy - 2 * s.real))


def mmd_poly(x: np.ndarray, y: np.ndarray, subsets: int = 10, size: int = 1000) -> float:
    """KID: unbiased MMD^2 with the kernel (x.y / d + 1)^3, averaged over random subsets of ``size`` rows."""
    rng, d, out = np.random.default_rng(1), x.shape[1], []
    for _ in range(subsets):
        a = x[rng.choice(len(x), min(size, len(x)), replace=False)]
        b = y[rng.choice(len(y), min(size, len(y)), replace=False)]
        kaa, kbb, kab = (a @ a.T / d + 1) ** 3, (b @ b.T / d + 1) ** 3, (a @ b.T / d + 1) ** 3
        m, n = len(a), len(b)
        out.append((kaa.sum() - np.trace(kaa)) / (m * (m - 1)) + (kbb.sum() - np.trace(kbb)) / (n * (n - 1))
                   - 2 * kab.mean())
    return float(np.mean(out))


def score(a: argparse.Namespace) -> None:
    ref = np.load(a.ref)
    sets = {Path(p).stem: np.load(p) for p in a.sets}
    order = {k: {n: i for i, n in enumerate(z["names"])} for k, z in sets.items()}
    common = sorted(set.intersection(*(set(o) for o in order.values())))
    rng = np.random.default_rng(0)
    res: dict = {"ref": str(a.ref), "n_ref": len(ref["names"]), "n_paired": len(common), "metrics": {}}
    for key in [k for k in FEATS if k in ref and all(k in z for z in sets.values())]:
        r = flat_arr(ref[key])
        per_clip = ref[key].shape[1] if ref[key].ndim == 3 else 1
        xs = {}
        for k, z in sets.items():
            idx = np.array([order[k][n] for n in common])
            xs[k] = z[key][idx]
        rows = {k: {"fd": frechet(flat_arr(x), r), "mmd_x1e3": 1e3 * mmd_poly(flat_arr(x), r)} for k, x in xs.items()}
        if a.floor:
            f = flat_arr(np.load(a.floor)[key])
            rows["real_vs_real"] = {"fd": frechet(f, r), "mmd_x1e3": 1e3 * mmd_poly(f, r)}
        boot = {k: {"fd": [], "mmd_x1e3": []} for k in xs}
        for _ in range(a.boot):
            i = rng.integers(0, len(common), len(common))
            j = rng.integers(0, len(r) // per_clip, len(r) // per_clip)
            rj = r.reshape(-1, per_clip, r.shape[-1])[j].reshape(-1, r.shape[-1])
            for k, x in xs.items():
                boot[k]["fd"].append(frechet(flat_arr(x[i]), rj))
                boot[k]["mmd_x1e3"].append(1e3 * mmd_poly(flat_arr(x[i]), rj))
        base = a.base or next(iter(xs))
        for k in xs:
            for m in ("fd", "mmd_x1e3"):
                rows[k][f"{m}_ci95"] = [float(np.percentile(boot[k][m], q)) for q in (2.5, 97.5)]
                if k != base:
                    d = np.array(boot[k][m]) - np.array(boot[base][m])
                    rows[k][f"{m}_minus_{base}_ci95"] = [float(np.percentile(d, q)) for q in (2.5, 97.5)]
        res["metrics"][key] = rows
        print(key, json.dumps({k: {m: round(v, 3) if isinstance(v, float) else [round(u, 3) for u in v]
                                   for m, v in row.items()} for k, row in rows.items()}), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


def flat_arr(x: np.ndarray) -> np.ndarray:
    return x.reshape(-1, x.shape[-1]) if x.ndim == 3 else x


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--out", type=Path, required=True, help="features .npz")
    e.add_argument("--mp4", type=Path, default=None, help="a rendered suite dir")
    e.add_argument("--real", type=Path, default=None, help="clip jsonl (glossing_v1 layout, 'path' per line)")
    e.add_argument("--vae", type=Path, default=None, help="with --real: decode the clips' latents with this VAE")
    e.add_argument("--offset", type=int, default=0)
    e.add_argument("--n", type=int, default=3000)
    e.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--ref", type=Path, required=True)
    s.add_argument("--sets", nargs="+", required=True)
    s.add_argument("--floor", type=Path, default=None, help="a second real set, scored against --ref")
    s.add_argument("--base", default=None, help="set the paired differences are taken against (default: first)")
    s.add_argument("--boot", type=int, default=100)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else score(a)


if __name__ == "__main__":
    main()
