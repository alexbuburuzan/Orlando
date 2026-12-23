"""Embed every bsl1000 spot and dictionary entry for counterfactual reference selection.

Per spot: SignMatch continuous embeddings of the span under several 32-frame fits (``VARIANTS``), a DINOv3
embedding of the matted signer (background colour -> grey, cropped to the signer) and the measured background RGB.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ltx_trainer import logger
from ltx_trainer.datasets import SIGNBANK_IDS

WINDOW = 32
SM_SIZE = 224
APP_SIZE = 224
GREY = 128
MATTE_TOL = 24  # max-channel distance from the flat background colour that counts as signer
VARIANTS = ("edge", "black", "bg", "context", "stretch")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_SELECTION = Path("signfuse/outputs/selections/bsl1000_f161").expanduser()
DEFAULT_YOUTUBE_SELECTION = Path("signfuse/outputs/selections/bsl1000").expanduser()  # no f161 plan for YouTube
DEFAULT_CUTOUTS = Path("data/cutouts")
DEFAULT_REF_STORE = Path("data/latents/bsl1000_bit_1b-matte_promptv3_512x512_f81_icl_ltx25/ref_latents")
DEFAULT_SIGNMATCH = Path("third_party/signmatch_oxford").expanduser()
DEFAULT_DINOV3 = Path("checkpoints/dinov3/dinov3-vitl16-pretrain-lvd1689m")
SIGNFUSE_SRC = Path("signfuse/src").expanduser()


def load_zst(path: Path) -> np.ndarray:
    raw = subprocess.run(["zstd", "-dcq", str(path)], capture_output=True, check=True).stdout
    return np.load(io.BytesIO(raw), allow_pickle=False)


def load_cutout(path: Path) -> np.ndarray:
    if path.name.endswith(".mkv"):
        if str(SIGNFUSE_SRC) not in sys.path:
            sys.path.insert(0, str(SIGNFUSE_SRC))
        from signfuse.preprocessing.arrays import load_video  # noqa: PLC0415

        return load_video(path)[0]
    return load_zst(path)


class CutoutIndex:
    """``<clip stem>`` -> cutout path, one directory listing per video; a window is also served by the
    longer cutout it was extended into (same start, later end), whose head is the window."""

    def __init__(self, root: Path, dataset: str) -> None:
        self.exact: dict[str, Path] = {}
        self.by_start: dict[str, list[tuple[int, Path]]] = {}
        for d in (root / dataset).iterdir():
            for f in d.iterdir():
                if not f.name.endswith((".npy.zst", ".mkv")):
                    continue
                stem = f.name.split("__")[0]
                self.exact[stem] = f
                prefix, _, end = stem.rpartition("_")
                if end.isdigit():
                    self.by_start.setdefault(prefix, []).append((int(end), f))

    def get(self, stem: str) -> Path | None:
        if stem in self.exact:
            return self.exact[stem]
        prefix, _, end = stem.rpartition("_")
        hits = [(e, p) for e, p in self.by_start.get(prefix, []) if end.isdigit() and e >= int(end)]
        return min(hits)[1] if hits else None

    def __contains__(self, stem: str) -> bool:
        return self.get(stem) is not None

    def __getitem__(self, stem: str) -> Path:
        path = self.get(stem)
        if path is None:
            raise KeyError(stem)
        return path


def cutout_index(root: Path, dataset: str) -> CutoutIndex:
    return CutoutIndex(root, dataset)


def build_items(args: argparse.Namespace) -> list[dict]:
    """Windows (every spot of the window) and dictionary entries (one spot), in a fixed order."""
    csv.field_size_limit(1 << 30)
    items = []
    for dataset, selection in (("bobsl", args.selection), ("youtube_bsl", args.youtube_selection)):
        csv_path = selection / f"windows_{dataset}.csv"
        if not csv_path.is_file():
            continue
        index = cutout_index(args.cutouts, dataset)
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                ws, we = int(r["win_start"]), int(r["win_end"])
                stem = f"{r['unit']}_{ws:08d}_{we:08d}"
                if stem not in index:
                    continue
                video_id = r["unit"].split("_seg")[0]
                spots = [
                    {
                        "key": f"{dataset}__{r['unit']}__{s['start']:08d}",
                        "label": s["label"],
                        "group": int(s["group"]),
                        "target": bool(s["target"]),
                        "score": float(s.get("score") or 0.0),
                        "start": s["start"] - ws,
                        "end": s["end"] - ws,
                        "partial": s["start"] < ws or s["end"] > we,
                    }
                    for s in json.loads(r["spots"])
                ]
                items.append(
                    {
                        "dataset": dataset,
                        "video_id": video_id,
                        "stem": stem,
                        "path": str(index[stem]),
                        "speed": 2,
                        "frames": 2 * (we - ws) + 1,
                        "spots": spots,
                    }
                )
    groups = json.loads(args.groups_json.read_text())
    label_group = {m: int(g) for g, x in groups.items() for m in x["members"]}
    dict_index = cutout_index(args.cutouts, "bsldict")
    ref_index = json.loads((args.ref_store / "index.json").read_text())
    for rel, m in sorted(ref_index.items()):
        if m["source"] != "bsldict" or m["gloss"] not in label_group or m["video_id"] in SIGNBANK_IDS:
            continue
        ref = torch.load(args.ref_store / rel, map_location="cpu", weights_only=True, mmap=True)
        stem = ref["window_clip_id"]
        a, b = (int(x) for x in ref["span"])
        items.append(
            {
                "dataset": "bsldict",
                "video_id": m["video_id"],
                "stem": stem,
                "path": str(dict_index[stem]),
                "speed": 1,
                "spots": [
                    {
                        "key": f"bsldict__{m['gloss']}",
                        "label": m["gloss"],
                        "group": label_group[m["gloss"]],
                        "target": True,
                        "score": 0.0,
                        "start": a,
                        "end": b,
                    }
                ],
            }
        )
    return items


def sample_groups(items: list[dict], n_groups: int, per_group: int, seed: int) -> list[dict]:
    """Pilot subset: ``n_groups`` random groups, up to ``per_group`` window spots each, plus their dictionaries."""
    rng = random.Random(seed)
    rows = {}
    for i, item in enumerate(items):
        for j, s in enumerate(item["spots"]):
            rows.setdefault(s["group"], []).append((i, j))
    keep = set()
    for g in rng.sample(sorted(rows), n_groups):
        window = [r for r in rows[g] if items[r[0]]["dataset"] != "bsldict"]
        keep.update(rng.sample(window, min(per_group, len(window))))
        keep.update(r for r in rows[g] if items[r[0]]["dataset"] == "bsldict")
    out = []
    for i, item in enumerate(items):
        spots = [s for j, s in enumerate(item["spots"]) if (i, j) in keep]
        if spots:
            out.append({**item, "spots": spots})
    return out


def background_rgb(frame: np.ndarray) -> np.ndarray:
    """The flat cutout background: the most common colour on the frame border."""
    border = np.concatenate([frame[0], frame[-1], frame[:, 0], frame[:, -1]])
    colours, counts = np.unique(border, axis=0, return_counts=True)
    return colours[counts.argmax()]


def matted_crop(frame: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Signer on grey, square-cropped to the pixels that differ from the background colour."""
    mask = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).max(-1) > MATTE_TOL
    out = np.where(mask[..., None], frame, np.uint8(GREY))
    rows, cols = np.flatnonzero(mask.sum(1) > 2), np.flatnonzero(mask.sum(0) > 2)
    if len(rows) and len(cols):
        cy, cx = (rows[0] + rows[-1]) / 2, (cols[0] + cols[-1]) / 2
        half = max(rows[-1] - rows[0], cols[-1] - cols[0]) * 0.55 + 4
        pad = int(np.ceil(half)) + 1
        out = cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(GREY, GREY, GREY))
        y0, x0 = round(cy - half) + pad, round(cx - half) + pad
        side = round(2 * half)
        out = out[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(out, (APP_SIZE, APP_SIZE), interpolation=cv2.INTER_AREA)


class ItemDataset(Dataset):
    def __init__(self, items: list[dict]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        item = self.items[i]
        try:
            arr = load_cutout(Path(item["path"]))
            if "frames" in item:  # a cutout extended past the window still embeds as the window
                arr = arr[: item["frames"]]
        except Exception as e:
            return {"index": i, "error": repr(e)}
        native = arr[:: item["speed"]]
        bg = background_rgb(native[0])
        small = np.stack([cv2.resize(f, (SM_SIZE, SM_SIZE)) for f in native])  # signmatch preprocess_frames
        app = []
        for s in item["spots"]:
            a, b = max(0, s["start"]), min(len(native) - 1, s["end"])
            app.append(np.stack([matted_crop(native[t], bg) for t in (a, (a + b) // 2, b)]))
        return {
            "index": i,
            "native": torch.from_numpy(small),
            "bg": torch.from_numpy(bg.copy()),
            "app": torch.from_numpy(np.stack(app)),
        }


def fit_spans(native: torch.Tensor, bg: torch.Tensor, spots: list[dict]) -> dict[str, torch.Tensor]:
    """Normalised ``[n_spots, 3, 32, H, W]`` clips per variant from native frames ``[T, 3, H, W]``."""
    t = native.shape[0]
    black = (torch.zeros(3, device=native.device) - native.new_tensor(MEAN)) / native.new_tensor(STD)
    black = black.view(3, 1, 1).expand(3, *native.shape[-2:])
    plain = ((bg.float() / 255 - native.new_tensor(MEAN)) / native.new_tensor(STD)).view(3, 1, 1)
    plain = plain.expand(3, *native.shape[-2:])
    out = {v: [] for v in VARIANTS}
    for s in spots:
        a, b = max(0, s["start"]), min(t - 1, s["end"])
        n = b - a + 1
        centre = (a + b) / 2
        crop = torch.arange(round(centre - (WINDOW - 1) / 2), round(centre - (WINDOW - 1) / 2) + WINDOW)
        seg = native[crop.clamp(a, b)] if n >= WINDOW else native[a : b + 1]
        left = max(WINDOW - n, 0) // 2
        right = max(WINDOW - n, 0) - left
        out["edge"].append(torch.cat([seg[:1].repeat(left, 1, 1, 1), seg, seg[-1:].repeat(right, 1, 1, 1)]))
        for name, fill in (("black", black), ("bg", plain)):
            out[name].append(torch.cat([fill.expand(left, -1, -1, -1), seg, fill.expand(right, -1, -1, -1)]))
        out["context"].append(native[crop.clamp(0, t - 1)])
        out["stretch"].append(native[torch.linspace(a, b, WINDOW).round().long()])
    return {v: torch.stack(c).permute(0, 2, 1, 3, 4).to(torch.bfloat16).contiguous() for v, c in out.items()}


@torch.inference_mode()
def embed_part(items: list[dict], chunk: list[int], sm, dino, args: argparse.Namespace, part: int) -> dict:  # noqa: ANN001
    """SignMatch, DINOv3 and background of every spot in ``chunk`` (item indices), as one saved part."""
    device = torch.device("cuda")
    mean, std = torch.tensor(MEAN, device=device).view(3, 1, 1), torch.tensor(STD, device=device).view(3, 1, 1)
    loader = DataLoader(
        ItemDataset([items[i] for i in chunk]),
        batch_size=None,
        num_workers=args.workers,
        prefetch_factor=4 if args.workers else None,
    )
    meta, errors, bgs, apps = [], [], [], []
    sms: dict[str, list] = {v: [] for v in VARIANTS}
    pending: dict[str, list] = {v: [] for v in VARIANTS}

    def flush() -> None:
        for v in VARIANTS:
            if pending[v]:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    emb = sm.encode_continuous(torch.cat(pending[v]), chunk_size=args.batch_spots)
                sms[v].append(emb.half().cpu())
                pending[v] = []

    for k, x in enumerate(loader):
        item = items[chunk[x["index"]]]
        if "error" in x:
            errors.append({"stem": item["stem"], "error": x["error"]})
            continue
        native = (x["native"].to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std
        for v, c in fit_spans(native, x["bg"].to(device), item["spots"]).items():
            pending[v].append(c)
        app = (x["app"].to(device).flatten(0, 1).permute(0, 3, 1, 2).float() / 255 - mean) / std
        cls = dino(pixel_values=app.to(torch.bfloat16)).pooler_output.float()
        apps.append(F.normalize(cls.view(len(item["spots"]), 3, -1).mean(1), dim=-1).half().cpu())
        for s in item["spots"]:
            meta.append({**s, "dataset": item["dataset"], "video_id": item["video_id"], "stem": item["stem"]})
            bgs.append(x["bg"])
        if sum(len(c) for c in pending[VARIANTS[0]]) >= 2 * args.batch_spots:
            flush()
        if k % 500 == 0:
            logger.info(f"part {part} item {k}/{len(chunk)}")
    flush()
    return {
        "meta": meta,
        "errors": errors,
        "bg_rgb": torch.stack(bgs),
        "app": torch.cat(apps),
        "sm": {v: torch.cat(sms[v]) for v in VARIANTS},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    p.add_argument("--youtube-selection", type=Path, default=DEFAULT_YOUTUBE_SELECTION)
    p.add_argument("--groups-json", type=Path, default=Path("data/subsets/bsl1000/source/groups.json"))
    p.add_argument("--cutouts", type=Path, default=DEFAULT_CUTOUTS)
    p.add_argument("--ref-store", type=Path, default=DEFAULT_REF_STORE)
    p.add_argument("--signmatch-repo", type=Path, default=DEFAULT_SIGNMATCH)
    p.add_argument("--dinov3", type=Path, default=DEFAULT_DINOV3)
    p.add_argument("--shard", default="0/1", help="i/N")
    p.add_argument("--part-size", type=int, default=4000, help="items per saved part (resume granularity)")
    p.add_argument("--limit", type=int, default=None, help="first N items of the shard (smoke test)")
    p.add_argument("--items", type=Path, default=None, help="full items.json to read instead of rebuilding it")
    p.add_argument("--sample-groups", type=int, default=None, help="pilot: embed only this many random groups")
    p.add_argument("--per-group", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch-spots", type=int, default=16)
    args = p.parse_args()

    shard, n_shards = (int(x) for x in args.shard.split("/"))
    args.out.mkdir(parents=True, exist_ok=True)
    items_path = args.out / "items.json"
    if items_path.exists():
        items = json.loads(items_path.read_text())
    else:
        items = json.loads(args.items.read_text()) if args.items else build_items(args)
        if args.sample_groups:
            items = sample_groups(items, args.sample_groups, args.per_group, args.seed)
        if shard == 0:
            tmp = items_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(items))
            tmp.replace(items_path)
    mine = [i for i in range(len(items)) if i % n_shards == shard][: args.limit]
    logger.info(f"{len(items)} items, shard {shard}/{n_shards}: {len(mine)}")

    device = torch.device("cuda")
    sys.path.insert(0, str(args.signmatch_repo))
    from signmatch import SignMatch  # noqa: PLC0415
    from transformers import AutoModel  # noqa: PLC0415

    sm = SignMatch.from_checkpoint(args.signmatch_repo / "checkpoints" / "signmatch_rgb.pt", device=device)
    dino = AutoModel.from_pretrained(args.dinov3, dtype=torch.bfloat16).to(device).eval()

    for part, lo in enumerate(range(0, len(mine), args.part_size)):
        path = args.out / f"shard{shard:02d}of{n_shards:02d}_part{part:03d}.pt"
        if path.exists():
            continue
        out = embed_part(items, mine[lo : lo + args.part_size], sm, dino, args, part)
        tmp = path.with_suffix(".tmp")
        torch.save(out, tmp)
        tmp.replace(path)
        logger.info(f"saved {path} ({len(out['meta'])} spots, {len(out['errors'])} errors)")


if __name__ == "__main__":
    main()
