"""Leave-one-out block vitality for the 48-block mix readout: skip DiT blocks, score the frozen fast-mix gloss probe.

Same idea as block_vitality.py (block-32 reader) and Stable Flow's vital layers (bypass a layer, measure how much the
output changes), with the gloss200 `all_mix_norm_fast` probe of a block_sweep_probe.py run (`--probe-dir`: probes.pt
+ pca.pt, kept frozen) as the output. The DiT runs at full width; only the probe's input is grid4-pooled and projected
by the run's own PCA, as in training. Every block is wrapped in an identity switch, so any set can be skipped while
all 48 blocks stay hooked (a skipped block's tap reads its input). Per configuration (one skipped block, or a set):
  kl / top1 / flip        the probe as trained (a skipped block's slot reads the identity output)
  kl_mask / top1_mask     the same with the skipped blocks' mix logits set to -inf (the block is gone from the reader,
                          the remaining weights renormalise): what a pruned model's mix sees, before re-adaptation
  cos_w                   full-width grid4 token cosine to the full model, per block, averaged with the mix weights
Per-clip KLs are stored (split-half stability). The full pass also logs each block's residual-stream change
(ShortGPT block influence 1 - cos(input, output), full tokens), which costs nothing extra.
Results go to --out after every configuration; a restarted job resumes from it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_sweep_probe import BlockBackbone, grid_pool
from native_gloss_probe import window_frames
from signmatch_eval import near_duplicate_clusters
from train_gloss_probe import DEFAULT_PAIRS, rank_metrics, read_clip_list

from ltx_trainer import logger
from ltx_trainer.readout.features import _SkipBlock
from ltx_trainer.readout.gloss_targets import GlossStore, LabelIndex
from ltx_trainer.readout.probes import MultiBlockAttentiveProbe
from ltx_trainer.readout.sources import find_cutout, load_cutout


def parse_blocks(s: str) -> list[int]:
    out: list[int] = []
    for part in (p for p in s.split(",") if p):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe-dir", type=Path, required=True, help="block_sweep_probe.py run (probes.pt, pca.pt)")
    ap.add_argument("--probe-key", default="out/all_mix_norm_fast")
    ap.add_argument("--n-clips", type=int, default=128, help="val clips scored (random subset, same for every config)")
    ap.add_argument("--blocks", default="0-47", help="single blocks to skip, e.g. 0-47 or 1,5-9")
    ap.add_argument("--sets", default="", help="skip sets to score instead, 'name:1,2,5-9;name2:...'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    cli = ap.parse_args()
    run_args = json.loads((cli.probe_dir / "args.json").read_text())
    if run_args.get("grid") != 4 or run_args.get("taps") != ["out"] or run_args.get("caption_mode") != "generic":
        raise SystemExit("expects a grid4, tap `out`, generic-caption block_sweep_probe run")
    args = argparse.Namespace(**{**run_args, "candidates": False, "extra_lora": run_args.get("extra_lora")})
    for k in ("config", "lora", "extra_lora", "caption_cache", "vocab", "meta_cache", "latent_root", "train_list",
              "val_list", "pairs_csv"):  # fmt: skip
        if getattr(args, k, None):
            setattr(args, k, Path(getattr(args, k)))
    blocks = list(args.blocks)
    n_blocks = len(blocks)
    if blocks != list(range(48)):
        raise SystemExit("expects a probe over all 48 blocks")

    device = torch.device("cuda")
    labels = LabelIndex(args.vocab)
    clusters = near_duplicate_clusters(labels.labels, args.pairs_csv or DEFAULT_PAIRS)
    store = GlossStore(args.latent_root, args.meta_cache)
    train = set(store.usable(sorted(set(read_clip_list(args.train_list)))))
    val = [c for c in store.usable(sorted(set(read_clip_list(args.val_list)))) if c not in train]
    random.Random(cli.seed).shuffle(val)
    clips = sorted(val[: cli.n_clips])
    y = torch.tensor([labels[store[c].label] for c in clips])

    if cli.sets:
        section = "sets"
        configs = {n: parse_blocks(v) for n, v in (x.split(":") for x in cli.sets.split(";") if x)}
    else:
        section = "blocks"
        configs = {str(b): [b] for b in parse_blocks(cli.blocks)}
    configs = {"none": [], **configs}  # the full model again: the nondeterminism floor of every metric

    done = json.loads(cli.out.read_text()) if cli.out.exists() else {}
    if done and done.get("clips") != clips:
        raise ValueError(f"{cli.out} was scored on other clips; remove it or change --out")
    todo = [n for n in configs if n not in done.get(section, {})]
    logger.info(f"{len(clips)} val clips; {section} to score {todo} ({len(configs) - len(todo)} already done)")
    if not todo:
        return

    backbone = BlockBackbone(args, labels, device)
    dit = backbone.dit
    dit._ensure_loaded()
    tb = dit.model.transformer_blocks
    for i in range(len(tb)):  # every block switchable; hooks re-registered on the switches, so all 48 stay read
        if not isinstance(tb[i], _SkipBlock):
            dit._skips[i] = _SkipBlock(tb[i])
            tb[i] = dit._skips[i]
    dit.set_skips_active(False)
    dit.close()
    dit._register_hooks()
    resid: dict[int, list[float]] = {i: [] for i in range(1, n_blocks)}

    probe = MultiBlockAttentiveProbe(args.pca_out, len(labels), n_blocks, mode="mix_norm", frame_tokens=16)
    probe.load_state_dict(torch.load(cli.probe_dir / "probes.pt", map_location="cpu")[cli.probe_key])
    probe = probe.to(device).eval()
    weights = probe.block_weights().detach()
    pca = torch.load(cli.probe_dir / "pca.pt", map_location="cpu")
    if list(pca["blocks"]) != blocks:
        raise ValueError("pca.pt blocks differ from the probe's")
    mu, sd, v = (t.to(device) for t in pca["out"])

    frames = {}
    for c in clips:
        m = store[c]
        arr = load_cutout(find_cutout(c), num_frames=8 * (m.num_latent - 1) + 1)
        frames[c] = torch.from_numpy(arr[window_frames(m.centre, m.num_latent)])
    lats = {}
    t0 = time.time()
    for s in range(0, len(clips), 2):
        ids = clips[s : s + 2]
        lat = backbone.latents(backbone._prep(torch.stack([frames[c] for c in ids])))
        lats.update(zip(ids, lat.to(torch.bfloat16).cpu(), strict=True))
    frames.clear()
    logger.info(f"VAE latents for {len(clips)} clips in {time.time() - t0:.0f}s")

    ref_grid: dict[str, torch.Tensor] = {}  # full model, grid4 at full width, fp16 CPU: [L, 8, 4, 4, 4096]

    @torch.inference_mode()
    def run(skip: list[int], reference: bool) -> dict:
        logits, logits_mask, cos_w = [], [], []
        mask_logits = probe.block_logits.detach().clone()
        mask_logits[skip] = float("-inf")
        for c in clips:
            feats = dit.extract(backbone._batch(lats[c][None].float()), 0.0, names=[c],
                                cond_sigma=backbone.cond_sigma).window  # fmt: skip
            g = torch.stack([grid_pool(feats[i][:, 1:].float(), 4) for i in blocks], 1)  # [1, L, 8, 4, 4, D]
            if reference:
                for i in range(1, n_blocks):  # residual change of block i at full tokens
                    resid[i].append(F.cosine_similarity(feats[i][:, 1:].float(), feats[i - 1][:, 1:].float(), -1)
                                    .mean().item())  # fmt: skip
                ref_grid[c] = g[0].half().cpu()
            else:
                r = ref_grid[c].to(device).float()
                per_block = F.cosine_similarity(g[0], r, -1).flatten(1).mean(1)  # [L]
                cos_w.append((per_block * weights).sum().item())
            x = (g - mu.view(1, n_blocks, 1, 1, 1, -1)) / sd.view(1, n_blocks, 1, 1, 1, -1)
            x = torch.einsum("blfhwd,lde->blfhwe", x, v).half().float()  # as stored for training
            logits.append(probe(x).float().cpu())
            saved = probe.block_logits.data.clone()
            probe.block_logits.data.copy_(mask_logits)
            logits_mask.append(probe(x).float().cpu())
            probe.block_logits.data.copy_(saved)
        return {"logits": torch.cat(logits), "logits_mask": torch.cat(logits_mask),
                "cos_w": sum(cos_w) / len(cos_w) if cos_w else 1.0}  # fmt: skip

    t0 = time.time()
    ref = run([], reference=True)
    ref_metrics = rank_metrics(ref["logits"], y, clusters)
    ref_logp, ref_pred = ref["logits"].log_softmax(1), ref["logits"].argmax(1)
    logger.info(f"full model: top1 {ref_metrics['top1']:.4f} ({time.time() - t0:.0f}s per configuration)")
    if not done:
        done = {"clips": clips, "probe": str(cli.probe_dir / "probes.pt"), "probe_key": cli.probe_key,
                "full": ref_metrics, "mix_weights": weights.cpu().tolist(),
                "block_influence": {str(i): 1 - sum(v) / len(v) for i, v in resid.items()}}  # fmt: skip
    done.setdefault(section, {})

    def kl(logits: torch.Tensor) -> torch.Tensor:
        return (ref_logp.exp() * (ref_logp - logits.log_softmax(1))).sum(1)

    for key in todo:
        skip = configs[key]
        t0 = time.time()
        for i, m in dit._skips.items():
            m.active = i in skip
        res = run(skip, reference=False)
        dit.set_skips_active(False)
        met, met_mask = rank_metrics(res["logits"], y, clusters), rank_metrics(res["logits_mask"], y, clusters)
        kl_clip, kl_mask_clip = kl(res["logits"]), kl(res["logits_mask"])
        row = {
            "skip": skip,
            "top1": met["top1"],
            "top1_drop": ref_metrics["top1"] - met["top1"],
            "kl": kl_clip.mean().item(),
            "flip": (res["logits"].argmax(1) != ref_pred).float().mean().item(),
            "top1_mask": met_mask["top1"],
            "top1_mask_drop": ref_metrics["top1"] - met_mask["top1"],
            "kl_mask": kl_mask_clip.mean().item(),
            "cos_w": res["cos_w"],
            "seconds": time.time() - t0,
            "kl_clip": [round(x, 6) for x in kl_clip.tolist()],
            "kl_mask_clip": [round(x, 6) for x in kl_mask_clip.tolist()],
        }
        done[section][key] = row
        tmp = cli.out.with_suffix(".tmp")
        cli.out.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(done, indent=1))
        tmp.replace(cli.out)
        logger.info(f"{section} {key}: " + ", ".join(f"{k} {v:.4f}" for k, v in row.items()
                                                     if isinstance(v, float)))  # fmt: skip
    logger.info(f"BLOCK_VITALITY_MIX_DONE -> {cli.out}")


if __name__ == "__main__":
    main()
