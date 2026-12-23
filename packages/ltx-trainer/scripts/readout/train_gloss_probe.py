"""Train gloss-recognition probes over a frozen feature source, in SignMatch's setting.

Each clip is one N-way (`--vocab`) sample; `--frames span` restricts the probe to the 8 latent frames covering
SignMatch's 32-native-frame window centred on the sign. Metrics follow signmatch_eval (span top-k, cluster top-1).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signmatch_eval import near_duplicate_clusters

from ltx_trainer import logger
from ltx_trainer.readout.gloss_targets import GlossStore, LabelIndex, window_latents
from ltx_trainer.readout.probes import build_probe

DEFAULT_LATENT_ROOT = "data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25"
DEFAULT_PAIRS = Path("data/bsl_dictionaries/derived/signmatch/pairs_csvonly_ge0.8.csv")


def read_clip_list(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    return [line.split("\t")[0].strip() for line in lines if line.strip() and not line.startswith("#")]


def build_source(args: argparse.Namespace, device: torch.device) -> object:
    if args.source == "latent":
        from ltx_trainer.readout.sources import LatentSource  # noqa: PLC0415

        return LatentSource(args.latent_root, device)
    if args.source == "dinov3":
        from ltx_trainer.readout.sources import DinoV3Source  # noqa: PLC0415

        return DinoV3Source(device, model_name=args.dinov3_model, layers=tuple(int(x) for x in args.layers.split(",")))
    if args.source == "vjepa2":
        from ltx_trainer.readout.sources import VJepa2Source  # noqa: PLC0415

        return VJepa2Source(device, layers=tuple(int(x) for x in args.layers.split(",")))
    if args.source == "cached":
        from ltx_trainer.readout.sources import PooledCacheSource, cache_name  # noqa: PLC0415

        names = tuple(cache_name(b, x) for b in args.layers.split(",") for x in args.sigmas.split(","))
        return PooledCacheSource(args.cache_root, device, names)
    if args.source == "dit":
        from ltx_trainer.readout.dit_source import DiTSource  # noqa: PLC0415

        return DiTSource(
            config_path=args.config,
            lora_path=args.lora,
            layers=tuple(int(x) for x in args.layers.split(",")),
            sigmas=tuple(float(x) for x in args.sigmas.split(",")),
            latent_root=args.latent_root,
            caption=args.caption,
            device=device,
            quantization=args.quantization,
        )
    raise ValueError(args.source)


def warmup_cosine(opt: torch.optim.Optimizer, warmup: int, total: int) -> torch.optim.lr_scheduler.LRScheduler:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def select_frames(feats: Tensor, frames: list[list[int]]) -> Tensor:
    """[B, F, H, W, D] -> [B, len(frames[0]), H, W, D], a different frame run per clip."""
    idx = torch.tensor(frames, device=feats.device)
    return torch.stack([feats[b, idx[b]] for b in range(feats.shape[0])])


def rank_metrics(logits: Tensor, labels: Tensor, clusters: list[int]) -> dict:
    """signmatch_eval's rank-based metrics for one logit matrix [N, C]; rank counts strictly better classes."""
    tgt = logits.gather(1, labels[:, None])
    rank = (logits > tgt).sum(1) + 1
    pred = logits.argmax(1)
    cl = torch.tensor(clusters)
    per_class = [(rank[labels == c] == 1).float().mean().item() for c in labels.unique()]
    return {
        "n": int(labels.numel()),
        "top1": (rank == 1).float().mean().item(),
        "top3": (rank <= 3).float().mean().item(),
        "top5": (rank <= 5).float().mean().item(),
        "top10": (rank <= 10).float().mean().item(),
        "mrr": (1.0 / rank.float()).mean().item(),
        "cluster_top1": (cl[pred] == cl[labels]).float().mean().item(),
        "macro_top1": sum(per_class) / len(per_class),
    }


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", choices=["latent", "dinov3", "vjepa2", "dit", "cached"], required=True)
    ap.add_argument("--layers", default="24,28,32")
    ap.add_argument("--sigmas", default="0.5")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--caption", default=None)
    ap.add_argument("--cache-root", type=Path, default=None)
    ap.add_argument("--dinov3-model", default="dinov3-vitl16-pretrain-lvd1689m")
    ap.add_argument("--latent-root", type=Path, default=Path(DEFAULT_LATENT_ROOT))
    ap.add_argument("--vocab", type=Path, default=Path("data/subsets/bsl207/vocab.json"))
    ap.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--meta-cache", type=Path, default=Path("outputs/readout/gloss_meta_bsl207.json"))
    ap.add_argument("--train-list", type=Path, nargs="+", required=True)
    ap.add_argument("--val-list", type=Path, nargs="+", required=True)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--frames", choices=["span", "all"], default="span")
    ap.add_argument("--pca-dim", type=int, default=None, help="cached source: fixed train-fit PCA to this many channels")
    ap.add_argument("--probe", choices=["temporal", "linear_clip", "mlp_clip"], default="temporal")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = LabelIndex(args.vocab)
    clusters = near_duplicate_clusters(labels.labels, args.pairs_csv)
    store = GlossStore(args.latent_root, args.meta_cache)

    def label_of(rel: str) -> str:
        return store[rel].label

    def usable(lists: list[Path], limit: int | None, shuffle: bool) -> list[str]:
        clips = store.usable(sorted({c for p in lists for c in read_clip_list(p)}))
        if shuffle:
            random.Random(args.seed).shuffle(clips)
        return clips[:limit] if limit else clips

    train = usable(args.train_list, args.limit_train, shuffle=True)
    val = usable(args.val_list, args.limit_val, shuffle=False)
    val = [c for c in val if c not in set(train)]
    unknown = sorted({label_of(c) for c in train + val} - set(labels.labels))
    if unknown:
        raise SystemExit(f"{len(unknown)} labels outside the vocabulary, e.g. {unknown[:5]}")
    logger.info(f"train {len(train)} clips, val {len(val)} clips, {len(labels)} labels, {len(set(clusters))} clusters")

    source = build_source(args, device)
    if hasattr(source, "has"):
        train, val = [c for c in train if source.has(c)], [c for c in val if source.has(c)]
        logger.info(f"cached features for {len(train)} train / {len(val)} val clips")
    if args.pca_dim:
        kept = source.fit_pca(train, args.pca_dim)
        logger.info(f"PCA to {args.pca_dim} channels on train tokens, variance kept: {kept}")

    def batch_targets(ids: list[str]) -> tuple[Tensor, list[list[int]]]:
        y = torch.tensor([labels[label_of(c)] for c in ids], device=device)
        frames = [window_latents(store[c].centre, store[c].num_latent) for c in ids]
        return y, frames

    def probe_input(f: Tensor, frames: list[list[int]]) -> Tensor:
        return f if args.frames == "all" else select_frames(f, frames)

    probes: dict[str, nn.Module] = {}
    opts: dict[str, torch.optim.Optimizer] = {}
    scheds: dict[str, torch.optim.lr_scheduler.LRScheduler] = {}
    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.accum))
    total_steps = args.epochs * steps_per_epoch
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(
        json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2)
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    def get_probe(name: str, dim: int) -> nn.Module:
        if name not in probes:
            probes[name] = build_probe(args.probe, dim, len(labels)).to(device)
            opts[name] = torch.optim.AdamW(probes[name].parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scheds[name] = warmup_cosine(opts[name], args.warmup_steps, total_steps)
        return probes[name]

    history = []
    for epoch in range(args.epochs):
        order = train[:]
        random.Random(args.seed + epoch).shuffle(order)
        t0, seen, micro, run_loss = time.time(), 0, 0, {}
        for ids, feats in source.iter_clips(order, args.batch_size):
            y, frames = batch_targets(ids)
            micro += 1
            for name, f in feats.items():
                probe = get_probe(name, f.shape[-1])
                probe.train()
                loss = criterion(probe(probe_input(f, frames)), y)
                (loss / args.accum).backward()
                run_loss[name] = run_loss.get(name, 0.0) + loss.item() * len(ids)
                if micro % args.accum == 0:
                    nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                    opts[name].step()
                    scheds[name].step()
                    opts[name].zero_grad(set_to_none=True)
            seen += len(ids)
            if micro % 100 == 0:
                losses = " ".join(f"{k}={v / seen:.3f}" for k, v in run_loss.items())
                logger.info(f"epoch {epoch} {seen}/{len(train)} {(time.time() - t0) / seen:.2f}s/clip {losses}")
        for name in probes:  # flush a partial accumulation window
            if micro % args.accum:
                opts[name].step()
                opts[name].zero_grad(set_to_none=True)

        logits: dict[str, list[Tensor]] = {}
        ys: list[Tensor] = []
        with torch.no_grad():
            for ids, feats in source.iter_clips(val, args.batch_size):
                y, frames = batch_targets(ids)
                ys.append(y.cpu())
                for name, f in feats.items():
                    probe = probes[name]
                    probe.eval()
                    logits.setdefault(name, []).append(probe(probe_input(f, frames)).float().cpu())
        y_all = torch.cat(ys)
        row = {"epoch": epoch, "train_loss": {k: v / max(seen, 1) for k, v in run_loss.items()}, "val": {}}
        for name, chunks in logits.items():
            row["val"][name] = rank_metrics(torch.cat(chunks), y_all, clusters)
        history.append(row)
        logger.info(json.dumps(row))
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({k: p.state_dict() for k, p in probes.items()}, args.out_dir / "probes.pt")
        torch.save(
            {
                "clips": val,
                "labels": y_all,
                "vocab": labels.labels,
                "logits": {k: torch.cat(v).half() for k, v in logits.items()},
            },
            args.out_dir / "val_logits.pt",
        )


if __name__ == "__main__":
    main()
