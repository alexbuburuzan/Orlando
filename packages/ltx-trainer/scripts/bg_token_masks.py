"""Precompute which DiT tokens of a cutout clip hold the signer, for the training-time background-token drop
(``bg_drop:`` in a training config, ``ltx_trainer.bg_tokens``): the only mask source training uses.

A stopgap for the cutout preprocessing: the matte is soft and is not stored, so faint matting glitches (thin streaks
composited at partial opacity, mostly BOBSL / BSL dictionary) survive in the cutouts. Once the preprocessing stores
the matte, or cleans these glitches, the mask should come from there and this script can go.

Per clip, from its cutout and the background colour it was painted with (both known exactly; nothing is estimated):
  signer pixel   max-channel |rgb - colour| > --diff in a frame
  glitch blob    a connected blob of the union of signer pixels over the window (8-connected) that lies more than
                 --gap px from the largest blob and is smaller than --area px; removed. Large separate blobs (other
                 people) stay
  token          a 32 px cell of the latent grid that holds a remaining signer pixel in any of its frames
Measured on 445 BSL207 clips (2026-10-05): removes 28 of 29 glitch tokens, touches no YouTube token and no token the
latent rule (ltx_trainer.bg_tokens) calls signer.

Output: ``<out>/<rel>`` (the latent's relative path) holding a dict
  frames   bool [F, H, W]   per latent frame (frame 0 = pixel frame 0, frame f = pixel frames 8f-7 .. 8f)
  cond     bool [K, H, W]   per stored keyframe candidate (``cond_frame_idxs``), its own pixel frame
  mask     bool [H, W]      union of both: the clip's footprint, applied by training as stored (no margin ring)
  colour, glitch_blobs, glitch_px, diff, gap, area
A clip without a cutout, or whose cutout is shorter than its frames, gets no file and is listed in the shard's stats;
training then keeps all of its tokens. With ``--subwindows`` (signfuse ``select_subwindows.py``) a sub-window clip reads
frames ``cutout_offset``.. of its parent window's cutout.

  .venv/bin/python packages/ltx-trainer/scripts/bg_token_masks.py \
      --latent-root data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25 --shard 0/20
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ltx_trainer.readout.sources import CUTOUT_ROOT, SIGNFUSE_SRC, find_cutout, load_cutout

EIGHT = np.ones((3, 3), dtype=bool)
TOKEN_PX = 32  # one latent token covers 32 x 32 px
FRAMES_PER_LATENT = 8


def cutout_colour(path: Path) -> tuple[int, int, int]:
    """The colour a cutout was painted with, from its cache name ``<clip>__<colour>.<ext>``."""
    if str(SIGNFUSE_SRC) not in sys.path:
        sys.path.insert(0, str(SIGNFUSE_SRC))
    from signfuse.preprocessing.colours import colour_rgb

    return colour_rgb(path.name.split("__")[-1].split(".")[0])


def signer_pixels(frames: np.ndarray, colour: tuple[int, int, int], diff: int) -> np.ndarray:
    """``[T, H, W, 3]`` uint8 -> ``[T, H, W]`` bool: pixels that differ from the painted colour."""
    return np.abs(frames.astype(np.int16) - np.array(colour, np.int16)).max(-1) > diff


def glitch_pixels(union: np.ndarray, gap: float, area: int) -> tuple[np.ndarray, int]:
    """``[H, W]`` union of signer pixels -> (glitch pixels, number of glitch blobs): small blobs far from the
    largest."""
    lab, n = ndimage.label(union, EIGHT)
    if n < 2:
        return np.zeros_like(union), 0
    sizes = ndimage.sum(union, lab, range(1, n + 1))
    dist = ndimage.distance_transform_edt(lab != int(np.argmax(sizes)) + 1)  # px to the largest blob
    near = ndimage.minimum(dist, lab, range(1, n + 1))
    bad = [i + 1 for i in range(n) if sizes[i] < area and near[i] > gap]
    return np.isin(lab, bad), len(bad)


def to_tokens(px: np.ndarray) -> np.ndarray:
    """``[..., H, W]`` bool pixels -> ``[..., H/32, W/32]``: a token holds any True pixel."""
    *lead, h, w = px.shape
    return px.reshape(*lead, h // TOKEN_PX, TOKEN_PX, w // TOKEN_PX, TOKEN_PX).any(axis=(-3, -1))


def clip_masks(
    frames: np.ndarray, colour: tuple[int, int, int], num_latent: int, cond_idxs: list[int], diff: int, gap: float,
    area: int,
) -> dict:
    """Token masks of one clip from its cutout frames (see the module docstring)."""
    needed = max((num_latent - 1) * FRAMES_PER_LATENT + 1, max(cond_idxs, default=0) + 1)
    if frames.shape[0] < needed:
        raise ValueError(f"cutout has {frames.shape[0]} frames, needs {needed}")
    px = signer_pixels(frames[:needed], colour, diff)
    glitch, n_glitch = glitch_pixels(px.any(0), gap, area)
    px &= ~glitch
    per_frame = to_tokens(px)  # [T, h, w]
    lat = np.stack(
        [per_frame[0]]
        + [per_frame[(f - 1) * FRAMES_PER_LATENT + 1 : f * FRAMES_PER_LATENT + 1].any(0) for f in range(1, num_latent)]
    )
    cond = np.stack([per_frame[i] for i in cond_idxs]) if cond_idxs else np.zeros((0, *lat.shape[1:]), bool)
    return {
        "frames": torch.from_numpy(lat),
        "cond": torch.from_numpy(cond),
        "mask": torch.from_numpy(lat.any(0) | cond.any(0)),
        "colour": tuple(int(c) for c in colour),
        "glitch_blobs": n_glitch,
        "glitch_px": int(glitch.sum()),
    }


def _subwindow_parents(path: Path) -> dict[str, tuple[str, int]]:
    """Sub-window clip id -> (parent cutout key, first frame in the parent cutout), from a select_subwindows.py CSV."""
    csv.field_size_limit(1 << 30)
    out = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            extra = json.loads(row["extra"])
            out[f"{row['unit']}_{int(row['win_start']):08d}_{int(row['win_end']):08d}"] = (
                extra["cutout_key"],
                int(extra["cutout_offset"]),
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--latent-root", type=Path, required=True, help="dataset root holding latents/")
    ap.add_argument("--out", type=Path, default=None, help="default: <latent-root>/bg_masks")
    ap.add_argument("--clip-list", type=Path, default=None, help="relative latent paths, one per line (default: all)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process handles every n-th clip from i")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many clips (0 = all)")
    ap.add_argument("--diff", type=int, default=24, help="max-channel difference from the colour that counts as signer")
    ap.add_argument(
        "--gap", type=float, default=16.0, help="px from the largest blob beyond which a small blob is a glitch"
    )
    ap.add_argument("--area", type=int, default=2000, help="blobs at least this large are never glitches")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--cutout-root", type=Path, default=CUTOUT_ROOT,
                    help="cutout cache holding <dataset>/<video>/<clip>__<colour>.mkv (e.g. civo data/cutouts_f161)")
    ap.add_argument(
        "--subwindows",
        type=Path,
        default=None,
        help="signfuse select_subwindows.py CSV: its clips read frames cutout_offset.. of their parent window's cutout",
    )
    args = ap.parse_args()
    parents = _subwindow_parents(args.subwindows) if args.subwindows else {}

    lat_dir = args.latent_root / "latents"
    out = args.out or args.latent_root / "bg_masks"
    if args.clip_list:
        rels = [line.split()[0] for line in args.clip_list.read_text().splitlines() if line.strip()]
    else:
        rels = sorted(str(p.relative_to(lat_dir)) for p in lat_dir.rglob("*.pt"))
    i, n = (int(x) for x in args.shard.split("/"))
    rels = rels[i::n][: args.limit or None]
    stats = {
        "clips": len(rels), "written": 0, "existing": 0, "no_cutout": [], "failed": {},
        "glitch_clips": 0, "glitch_blobs": 0, "glitch_px": 0, "kept_tokens": 0, "tokens": 0,
    }  # fmt: skip
    t0 = time.time()
    for k, rel in enumerate(rels):
        dst = out / rel
        if dst.exists() and not args.overwrite:
            stats["existing"] += 1
            continue
        video_id, name = rel.split("/")
        parent, offset = parents.get(name.removesuffix(".pt"), (name.removesuffix(".pt"), 0))
        cut = find_cutout(f"{video_id}/{parent}.pt", args.cutout_root)
        if cut is None:
            stats["no_cutout"].append(rel)
            continue
        try:
            d = torch.load(lat_dir / rel, map_location="cpu", weights_only=False)
            num_latent, h, w = int(d["num_frames"]), int(d["height"]), int(d["width"])
            cond_idxs = [int(c) for c in d.get("cond_frame_idxs", [])]
            needed = max((num_latent - 1) * FRAMES_PER_LATENT + 1, max(cond_idxs, default=0) + 1)
            frames = load_cutout(cut, offset + needed)[offset:]
            if frames.shape[1:3] != (h * TOKEN_PX, w * TOKEN_PX):
                raise ValueError(f"cutout {frames.shape[1:3]} vs latent grid {(h, w)}")
            m = clip_masks(frames, cutout_colour(cut), num_latent, cond_idxs, args.diff, args.gap, args.area)
        except Exception as e:  # recorded per clip, the shard carries on
            stats["failed"][rel] = repr(e)
            continue
        m.update(diff=args.diff, gap=args.gap, area=args.area)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        torch.save(m, tmp)
        tmp.replace(dst)
        stats["written"] += 1
        stats["glitch_clips"] += m["glitch_blobs"] > 0
        stats["glitch_blobs"] += m["glitch_blobs"]
        stats["glitch_px"] += m["glitch_px"]
        stats["kept_tokens"] += int(m["mask"].sum())
        stats["tokens"] += m["mask"].numel()
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(rels)} {time.time() - t0:.0f}s", flush=True)
    stats["seconds"] = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    (out / f"_stats_{i:03d}of{n:03d}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in stats.items()}))


if __name__ == "__main__":
    main()
