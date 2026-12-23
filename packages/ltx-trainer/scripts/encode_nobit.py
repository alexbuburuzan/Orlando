"""No-BiT ablation leaf: every other frame of each BiT cut-out (41 real 25 fps frames) with the source leaf's
captions, gloss spans and keyframe indices moved onto that timeline. Dictionary clips (native speed in the BiT leaf) get
the same rule, every other frame of their 81, so they keep their speed relative to the BOBSL clips.

  latents     encode_nobit.py latents --shard i --num-shards n   (VAE only; fits a 16 GB card)
  conditions  encode_nobit.py conditions --shard i --num-shards n (Gemma 12B bf16; needs ~30 GB)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode_signfuse as es  # noqa: E402

from ltx_trainer import logger  # noqa: E402
from ltx_trainer.model_loader import (  # noqa: E402
    embedding_weight_paths,
    load_video_vae_decoder,
    load_embeddings_processor,
    load_text_encoder,
    load_video_vae_encoder,
)

C = "checkpoints/LTX-2.5"
MODEL = f"{C}/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
GEMMA = f"{C}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VAE = f"{C}/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
SRC = "data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25"
OUT = "data/latents/bsl207_nobit_1b-matte_promptv3_512x512_f41_ltx25"
LISTS = [f"data/subsets/bsl207/{n}.txt" for n in ("train", "heldout", "eval_loss")]
CUTOUTS = "data/cutouts"
F_IN, F_OUT = 81, 41
SPAN = re.compile(r"Between frames (\d+) and (\d+)")
START = re.compile(r"Starting at frame (\d+)")


def lo(x: int) -> int:  # BiT frame 2k is source frame k; an odd start rounds down, an odd end up
    return x // 2


def hi(x: int) -> int:
    return (x + 1) // 2


def clips(lists: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for f in lists:
        for line in Path(f).read_text().splitlines():
            if line.strip():
                seen.setdefault(line.split("\t")[0].strip(), None)
    return sorted(seen)


def shard(items: list, i: int, n: int) -> list:
    return items[i::n]


def new_prompt(prompt: str, spans: list[list[int]]) -> str:
    def numbers(text: str) -> set[int]:
        return {int(x) for x in re.findall(r"\d+", re.sub(r'"[^"]*"', "", text))}

    old = {v for ab in spans for v in ab}
    want = {v for a, b in spans for v in (lo(a), hi(b))}
    if not numbers(prompt) <= old:
        # 3 of 39,867 source clips: short clips whose stored spans were clipped at num_real_frames while
        # the caption kept the unclipped frames. Halve the caption's own numbers (same lo / hi rule), as
        # long as every number sits in a span / start phrase.
        if numbers(START.sub("", SPAN.sub("", prompt))):
            raise ValueError(f"caption numbers {sorted(numbers(prompt))} not all span ends {sorted(old)}")
        logger.warning("caption spans differ from stored spans %s; halving the caption's numbers", sorted(old))
        want = {lo(int(x)) for x in START.findall(prompt)} | {
            v for a, b in SPAN.findall(prompt) for v in (lo(int(a)), hi(int(b)))
        }
    out = SPAN.sub(lambda m: f"Between frames {lo(int(m[1]))} and {hi(int(m[2]))}", prompt)
    out = START.sub(lambda m: f"Starting at frame {lo(int(m[1]))}", out)
    if not numbers(out) <= want or len(SPAN.findall(out)) != len(SPAN.findall(prompt)):
        raise ValueError(f"rewrite left numbers {sorted(numbers(out))} outside {sorted(want)}")
    return out


ORIG_PROBE = "data/abl_nobit/orig_probe"  # orig_frames.load_orig (verified framing, 7 Nov)


class Frames(torch.utils.data.Dataset):
    """``orig=False``: every other frame of the BiT cut-out. ``orig=True`` (w/o BiT + w/o cut-out arm): the 41 source
    frames from the raw video, framed exactly as the cut-out (orig_frames.load_orig: crop, long side -> 512, pad)."""

    def __init__(self, items: list[str], src: Path, orig: bool = False) -> None:
        self.items, self.src, self.orig = items, src, orig

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        from signfuse.preprocessing.arrays import VIDEO_SUFFIX, load_video, load_zst
        from signfuse.preprocessing.cache import find_cutout

        rel = self.items[i]
        try:
            meta = torch.load(self.src / "latents" / rel, map_location="cpu", weights_only=False, mmap=True)
            if self.orig:
                if ORIG_PROBE not in sys.path:
                    sys.path.insert(0, ORIG_PROBE)
                from orig_frames import load_orig

                arr = load_orig(rel, meta)
                if arr.shape != (F_OUT, 512, 512, 3):
                    return {"rel": rel, "error": f"orig shape {arr.shape}"}
                return {"rel": rel, "video": torch.from_numpy(np.ascontiguousarray(arr)), "fmt": "orig",
                        "meta": {k: v for k, v in meta.items() if k != "latents"}, "lat0": meta["latents"][:, 0].clone()}
            vid, stem = rel[:-3].split("/")
            path = find_cutout(CUTOUTS, meta["dataset"], vid, stem)
            if path is None:  # legacy 10-gloss clips: their pixels survive only as the stored BiT latents
                return {"rel": rel, "decode": meta["latents"].clone(), "fmt": "decoded",
                        "meta": {k: v for k, v in meta.items() if k != "latents"}, "lat0": meta["latents"][:, 0].clone()}
            arr = load_video(path)[0] if path.name.endswith(VIDEO_SUFFIX) else load_zst(path)
            if arr.shape[1:] != (512, 512, 3):
                return {"rel": rel, "error": f"cutout shape {arr.shape}"}
            if len(arr) < F_IN:  # the loader holds the last frame (signfuse held_tail_start)
                arr = np.concatenate([arr, np.repeat(arr[-1:], F_IN - len(arr), 0)])
            video = torch.from_numpy(np.ascontiguousarray(arr[:F_IN:2]))  # [41,H,W,3] uint8
            return {"rel": rel, "video": video, "fmt": path.suffix, "meta": {k: v for k, v in meta.items() if k != "latents"},
                    "lat0": meta["latents"][:, 0].clone()}
        except Exception as e:  # noqa: BLE001
            return {"rel": rel, "error": f"{type(e).__name__}: {e}"}


def run_latents(args: argparse.Namespace) -> None:
    src, out = Path(args.src), Path(args.out)
    items = shard([p for p in clips(args.lists) if (src / "latents" / p).is_file()], args.shard, args.num_shards)
    todo = [p for p in items if args.overwrite or not (out / "latents" / p).is_file()]
    logger.info("shard %d/%d: %d clips, %d to encode", args.shard, args.num_shards, len(items), len(todo))
    es._set_vae_factors(VAE)
    vae = load_video_vae_encoder(VAE, device="cuda", dtype=torch.bfloat16)
    dtype = next(vae.parameters()).dtype
    loader = torch.utils.data.DataLoader(Frames(todo[: args.limit or None], src, orig=args.frames == "orig"), batch_size=None, num_workers=args.workers,
                                         prefetch_factor=4 if args.workers else None)
    checks, errors, dec = [], [], None
    (out / "check").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, item in enumerate(loader):
        rel = item["rel"]
        if "error" in item:
            errors.append({"clip": rel, "error": item["error"]})
            continue
        meta = item["meta"]
        nrf = int(meta["num_real_frames"])
        old_idx = [int(i) for i in meta["cond_frame_idxs"]]
        idx = [hi(i) for i in old_idx]
        spans_old = json.loads(meta["gloss_frame_spans"])
        spans = [[lo(a), hi(b)] for a, b in spans_old]
        if "decode" in item:
            if dec is None:
                dec = load_video_vae_decoder(VAE, device="cuda", dtype=torch.float32).eval()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                full = dec(item["decode"].float()[None].cuda()).float().clamp(-1, 1)[0]  # [3,81,H,W]
            v = full[:, :F_IN:2].to(dtype)
        else:
            v = item["video"].cuda().permute(3, 0, 1, 2).to(dtype).div_(127.5).sub_(1.0)  # [3,41,H,W] in [-1,1]
        with torch.inference_mode():
            lat = vae(v.unsqueeze(0))[0].cpu()  # [C,6,16,16]
            cond = vae(v[:, idx].permute(1, 0, 2, 3).unsqueeze(2)).cpu()  # [K,C,1,16,16]
        f_lat = lat.shape[1]
        data = {
            "latents": lat.to(meta["cond_latents"].dtype).clone(),
            "num_frames": f_lat,
            "height": lat.shape[2],
            "width": lat.shape[3],
            "fps": meta["fps"],
            "num_real_frames": hi(nrf),
            "cond_frame_idxs": idx,
            "cond_latents": cond.to(meta["cond_latents"].dtype).clone(),
            "dataset": meta["dataset"],
        }
        g = es._gloss_keys(json.loads(meta["glosses"]), spans, None, None, f_lat)
        data.update({k: g[k] for k in ("glosses", "gloss_frame_spans", "gloss_latent_spans", "gloss_latent_mask")})
        if set(data) != set(meta) | {"latents"}:
            raise SystemExit(f"{rel}: key set {sorted(data)} differs from the source's {sorted(meta)}")
        es._atomic_save(data, out / "latents" / rel)
        # Same pixels as the source wherever an index stays on a real frame: latent 0 and the even keyframes.
        src_c = meta["cond_latents"].float()
        same = [k for k, i in enumerate(old_idx) if i % 2 == 0]
        cos = [torch.nn.functional.cosine_similarity(cond[k].float().flatten(), src_c[k].flatten(), dim=0).item() for k in same]
        cos0 = torch.nn.functional.cosine_similarity(lat[:, 0].float().flatten(), item["lat0"].float().flatten(), dim=0).item()
        checks.append({"clip": rel, "fmt": item["fmt"], "lat0_cos": round(cos0, 6),
                       "cond_cos_min": round(min(cos), 6) if cos else None, "nrf": nrf})
        if n % 200 == 0:
            el = time.time() - t0
            logger.info("%d/%d  %.2f s/clip  lat0 cos %.4f  cond cos %s", n + 1, len(todo), el / (n + 1), cos0,
                        checks[-1]["cond_cos_min"])
    tag = f"shard{args.shard:02d}of{args.num_shards:02d}"
    (out / "check" / f"latents_{tag}.json").write_text(json.dumps({"checks": checks, "errors": errors}, indent=0))
    logger.info("done: %d encoded, %d errors, %.2f s/clip", len(checks), len(errors), (time.time() - t0) / max(1, len(checks)))


def run_conditions(args: argparse.Namespace) -> None:
    src, out = Path(args.src), Path(args.out)
    items = shard(clips(args.lists), args.shard, args.num_shards)
    todo = [p for p in items if (out / "latents" / p).is_file() and (args.overwrite or not (out / "conditions" / p).is_file())]
    logger.info("shard %d/%d: %d clips, %d captions to encode", args.shard, args.num_shards, len(items), len(todo))
    te = load_text_encoder(GEMMA, device="cuda", dtype=torch.bfloat16, load_in_8bit=False)
    ep = load_embeddings_processor(embedding_weight_paths(MODEL, GEMMA), gemma_model_path=GEMMA, device="cuda",
                                   dtype=torch.bfloat16)

    def encode(rel: str, text: str) -> dict:
        with torch.inference_mode():
            enc = te.encode([text])
            h_a = ep.feature_extractor(*enc[0], "left")
        v, mk, seq_len = es._trim_padding(rel, h_a[0][0].cpu().contiguous(), enc[0][1][0].cpu().contiguous())
        return {"video_prompt_embeds": v, "prompt_attention_mask": mk, "prompt_seq_len": seq_len, "prompt": text}

    report = {"src_check": [], "errors": []}
    for rel in todo[: args.check_src]:  # the source caption re-encoded here must match the stored features
        c = torch.load(src / "conditions" / rel, map_location="cpu", weights_only=False)
        d = encode(rel, c["prompt"])
        a, b = d["video_prompt_embeds"].float(), c["video_prompt_embeds"].float()
        report["src_check"].append({"clip": rel, "same_shape": a.shape == b.shape,
                                    "cos": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
                                    if a.shape == b.shape else None,
                                    "max_abs": (a - b).abs().max().item() if a.shape == b.shape else None})
        logger.info("source re-encode check %s", report["src_check"][-1])
    t0 = time.time()
    for n, rel in enumerate(todo[: args.limit or None]):
        try:
            c = torch.load(src / "conditions" / rel, map_location="cpu", weights_only=False)
            spans = json.loads(torch.load(src / "latents" / rel, map_location="cpu", weights_only=False, mmap=True)["gloss_frame_spans"])
            es._atomic_save(encode(rel, new_prompt(c["prompt"], spans)), out / "conditions" / rel)
        except Exception as e:  # noqa: BLE001
            report["errors"].append({"clip": rel, "error": f"{type(e).__name__}: {e}"})
        if n % 500 == 0:
            logger.info("%d/%d  %.2f s/caption", n + 1, len(todo), (time.time() - t0) / (n + 1))
    tag = f"shard{args.shard:02d}of{args.num_shards:02d}"
    (out / "check").mkdir(parents=True, exist_ok=True)
    (out / "check" / f"conditions_{tag}.json").write_text(json.dumps(report, indent=0))
    logger.info("done: %d captions, %d errors", len(todo) - len(report["errors"]), len(report["errors"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["latents", "conditions"])
    p.add_argument("--src", default=SRC)
    p.add_argument("--out", default=OUT)
    p.add_argument("--lists", nargs="+", default=LISTS)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--check-src", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--frames", choices=["cutout", "orig"], default="cutout",
                   help="orig: raw source frames framed as the cut-out (w/o BiT + w/o cut-out arm)")
    args = p.parse_args()
    if args.stage == "latents":
        sys.path.insert(0, str(Path("signfuse/src")))
        run_latents(args)
    else:
        run_conditions(args)


if __name__ == "__main__":
    main()
