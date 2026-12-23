"""Next-token glossing decoder and whole-body pose heads trained side by side on one unpooled feature store.

Each batch of a glossing_features.py store (DiT `[L, 11, 16, 16, D]` or V-JEPA 2.1 `[4, 41, 24, 24, 1024]`) is read
once and feeds every head, since reading the store is the cost. Heads: the P-glossing-v1 decoder (`mix_norm` block
mix with fast logits); `pose` = the same fast block mix into pose_heads.AceWholeBody (MANO hands + SMPL-X upper body,
P-pose-native losses, interpolated frames at --interp-weight); `pose_real` = the same on real frames only. Final
epoch only; decoder scored as train_glossing.py on the test windows, pose on val and test (real labelled frames).
A per-epoch checkpoint resumes a requeued job.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_glossing import FeatureStore, ThreadLoader, Windows, anchor, decode_all, free_scores, read_rows, signs_of
from train_glossing import collate as gloss_collate
from train_pose_readout import Metrics, load_labels, losses

from ltx_trainer import logger
from ltx_trainer.readout.glossing import GlossingDecoder, GlossTokenizer, sequence_loss
from ltx_trainer.readout.mano import ManoLayer
from ltx_trainer.readout.pose_heads import AceWholeBody
from ltx_trainer.readout.probes import FeatureNorm

FRAMES = 81
LABEL_KEYS = ("real", "body_rot", "body_betas", "body_joints", "body_j2d", "body_valid", "hand_rot", "hand_joints",
              "hand_j2d", "hand_valid", "hand_betas")  # fmt: skip


def warmup_cosine(opt: torch.optim.Optimizer, warmup: int, total: dict) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warm-up then cosine to 0 over `total["steps"]`, read at every step (the deadline may change it)."""

    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total["steps"] - warmup))))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


class BlockMix(nn.Module):
    """[B, L, T, H, W, D] -> [B, T, H, W, width]: per-block standardise, project, LayerNorm; softmax block weights."""

    def __init__(self, dim: int, num_blocks: int, width: int) -> None:
        super().__init__()
        self.norm = FeatureNorm(dim * num_blocks)
        self.proj = nn.Parameter(torch.randn(num_blocks, dim, width) * dim**-0.5)
        self.bias = nn.Parameter(torch.zeros(num_blocks, 1, width))
        self.block_logits = nn.Parameter(torch.zeros(num_blocks))

    def forward(self, x: Tensor) -> Tensor:
        b, n, t, h, w, d = x.shape
        x = self.norm(x.permute(0, 2, 3, 4, 1, 5).reshape(b, t, h, w, n * d)).reshape(b, t * h * w, n, d)
        y = torch.einsum("btnd,ndw->bntw", x, self.proj) + self.bias
        y = F.layer_norm(y, y.shape[-1:])
        y = (y * self.block_logits.softmax(0).view(1, n, 1, 1)).sum(1)
        return y.reshape(b, t, h, w, -1)


class PoseHead(nn.Module):
    def __init__(self, dim: int, num_blocks: int, k: int, width: int, rounds: int) -> None:
        super().__init__()
        self.mix = BlockMix(dim, num_blocks, width)
        self.ace = AceWholeBody(width, k, FRAMES, width=width, rounds=rounds, lead=True)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return self.ace(self.mix(x))


class Items(Dataset):
    """Features, decoder tokens and (when the window has one) its pose label on the 81-frame timeline."""

    def __init__(self, rows: list[dict], store: FeatureStore, tok: GlossTokenizer, labels: Path) -> None:
        self.rows, self.store, self.tok, self.labels = rows, store, tok, labels
        self.frames = list(range(FRAMES))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple:
        r = self.rows[i]
        x = torch.from_numpy(self.store[r["path"]].copy())
        lab = None
        if r.get("_label"):
            try:
                lab = load_labels(self.labels, r["path"], self.frames)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"label {r['path']}: {e}")
        return x, self.tok.encode(signs_of(r)), lab, i


def collate(batch: list) -> tuple:
    feats, tokens, idx = gloss_collate([(b[0], b[1], b[3]) for b in batch])
    has = [j for j, b in enumerate(batch) if b[2] is not None]
    labs = {k: torch.stack([batch[j][2][k] for j in has]) for k in LABEL_KEYS} if has else None
    return feats, tokens, labs, has, idx


def make_loader(ds: Dataset, args: argparse.Namespace, shuffle: bool, fn=collate) -> DataLoader:  # noqa: ANN001
    if args.loader == "threads":
        return ThreadLoader(ds, args.batch_size, shuffle, fn, threads=args.threads)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers, collate_fn=fn,
                      pin_memory=True, drop_last=shuffle, prefetch_factor=2,
                      persistent_workers=False)  # fmt: skip


@torch.no_grad()
def pose_eval(heads: dict[str, PoseHead], ds: Items, args: argparse.Namespace, device: torch.device) -> dict:
    mano = ManoLayer().to(device)
    met = {n: Metrics(mano) for n in heads}
    for h in heads.values():
        h.eval()
    for feats, _, labs, has, _ in make_loader(ds, args, False):
        if labs is None:
            continue
        x = feats[has].to(device, non_blocking=True).float()
        tg = {k: v.to(device) for k, v in labs.items()}
        for n, h in heads.items():
            met[n].add(h(x), tg)  # fp32, as train_pose_readout.py (MANO / SMPL-X in full precision)
    return {n: m.summary() for n, m in met.items()}


def main() -> None:  # noqa: PLR0915, PLR0912
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-dir", type=Path, default=Path("data/subsets/glossing_v1"))
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=Path("data/readout/pose_nlf_wilor"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6, help="upper bound when --deadline is set")
    ap.add_argument("--deadline", default="", help="ISO time: after 50 steps pick the epochs that end by then")
    ap.add_argument("--eval-reserve-h", type=float, default=0.75, help="hours kept for the final evaluation")
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=0,
                    help="final test decoding batch; 0: --batch-size (same predictions, less GPU memory)")
    ap.add_argument("--dec-accum", type=int, default=4, help="decoder steps every this many batches (eb 64)")
    ap.add_argument("--workers", type=int, default=12, help="each holds 2 batches in flight")
    ap.add_argument("--loader", choices=("procs", "threads"), default="procs",
                    help="threads: ThreadLoader, no worker processes (48-block stores stall the workers)")
    ap.add_argument("--threads", type=int, default=16, help="--loader threads: parallel window reads")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--heads", default="decoder,pose")
    ap.add_argument("--seed", type=int, default=0)
    # decoder (train_glossing.py defaults)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--mix-lr", type=float, default=5e-2, help="block-mix logits' lr, no weight decay (fast logits)")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-signs", type=int, default=8)
    # pose (train_pose_readout.py defaults)
    ap.add_argument("--pose-lr", type=float, default=5e-4)
    ap.add_argument("--pose-warmup", type=int, default=200)
    ap.add_argument("--pose-width", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--interp-weight", type=float, default=0.5)
    for k, v in (("w-joint", 1.0), ("w-rot", 1.0), ("w-beta", 0.05), ("w-direct", 1.0), ("w-2d", 1.0),
                 ("w-acc", 1.0), ("w-glob", 0.0), ("w-fk2d", 0.0), ("arm-weight", 1.0)):  # fmt: skip
        ap.add_argument(f"--{k}", type=float, default=v)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2))
    names = [h for h in args.heads.split(",") if h]

    tok = GlossTokenizer.from_file(args.set_dir / "vocab.json")
    store = FeatureStore(args.store / "generic", partial=args.partial)
    parts = {p: [r for r in read_rows(args.set_dir / f"{p}.jsonl") if r["path"] in store] for p in ("train", "val", "test")}
    if args.limit_train:
        parts["train"] = random.Random(args.seed).sample(parts["train"], min(args.limit_train, len(parts["train"])))
    if args.limit_test:
        parts["test"] = parts["test"][: args.limit_test]
    have: set[str] = set()  # one listing per video, not a stat per window (BeeGFS metadata is slow under load)
    for v in {r["path"].split("/")[0] for rows in parts.values() for r in rows}:
        d = args.labels / v
        if d.is_dir():
            have.update(f"{v}/{f}" for f in os.listdir(d))
    for rows in parts.values():
        for r in rows:
            r["_label"] = r["path"] in have
    logger.info(f"windows { {k: len(v) for k, v in parts.items()} }, with pose labels "
                f"{ {k: sum(r['_label'] for r in v) for k, v in parts.items()} }, feats {store.shape}")  # fmt: skip
    label_word = {s["label"]: s["token"] for p in parts.values() for r in p for s in r["signs"]}
    words_of_label = lambda lb: label_word.get(lb, "<unk>")  # noqa: E731

    num_blocks, t, g1, g2, dim = store.shape
    k = 8 if t == 11 else 2  # pixel frames per backbone frame after frame 0: DiT latents 8, V-JEPA tubelets 2
    train_dl = make_loader(Items(parts["train"], store, tok, args.labels), args, True)
    total = {"steps": args.epochs * len(train_dl)}
    dec_total = {"steps": math.ceil(total["steps"] / args.dec_accum)}
    models, opts, scheds = {}, {}, {}
    if "decoder" in names:
        m = GlossingDecoder(tok.size, dim, num_blocks, width=args.width, dec_layers=args.dec_layers, frames=t,
                            cells=g1 * g2, dropout=args.dropout).to(device)  # fmt: skip
        rest = [p for n, p in m.named_parameters() if n != "memory.block_logits"]
        opts["decoder"] = torch.optim.AdamW(
            [{"params": rest}, {"params": [m.memory.block_logits], "lr": args.mix_lr, "weight_decay": 0.0}],
            lr=args.lr, weight_decay=args.weight_decay,
        )  # fmt: skip
        scheds["decoder"] = warmup_cosine(opts["decoder"], args.warmup_steps, dec_total)
        models["decoder"] = m
    for n in ("pose", "pose_real"):
        if n not in names:
            continue
        m = PoseHead(dim, num_blocks, k, args.pose_width, args.rounds).to(device)
        rest = [p for q, p in m.named_parameters() if q != "mix.block_logits"]
        opts[n] = torch.optim.AdamW(
            [{"params": rest}, {"params": [m.mix.block_logits], "lr": args.mix_lr, "weight_decay": 0.0}],
            lr=args.pose_lr, weight_decay=args.weight_decay,
        )  # fmt: skip
        scheds[n] = warmup_cosine(opts[n], args.pose_warmup, total)
        models[n] = m
    for n, m in models.items():
        logger.info(f"head {n}: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M params")
    pose_args = {n: argparse.Namespace(**{**vars(args), "interp_weight": 0.0 if n == "pose_real" else args.interp_weight})
                 for n in models if n != "decoder"}  # fmt: skip

    ckpt, start, history = args.out_dir / "ckpt.pt", 0, []
    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        for n in models:
            models[n].load_state_dict(ck["models"][n])
            opts[n].load_state_dict(ck["opts"][n])
            scheds[n].load_state_dict(ck["scheds"][n])
        start, history = ck["epoch"] + 1, ck["history"]
        args.epochs = ck.get("epochs", args.epochs)
        args.deadline = ""  # the epoch count was fixed before the requeue
        logger.info(f"resumed at epoch {start} of {args.epochs}")
    total["steps"], dec_total["steps"] = args.epochs * len(train_dl), math.ceil(args.epochs * len(train_dl) / args.dec_accum)
    t_start = time.time()

    epoch = start
    while epoch < args.epochs:
        torch.manual_seed(args.seed + epoch)
        for m in models.values():
            m.train()
        t0, run, cnt, last, wait, tw = time.time(), {}, {}, time.time(), 0.0, time.time()
        for step, (feats_cpu, tokens_cpu, labs, has, _) in enumerate(train_dl):
            wait += time.time() - tw
            x = feats_cpu.to(device, non_blocking=True).float()
            if "decoder" in models:
                tokens = tokens_cpu.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = models["decoder"](x, tokens[:, :-1])
                loss, _ = sequence_loss(logits, tokens, tok.masks(tokens, args.max_signs))
                (loss / args.dec_accum).backward()
                run["decoder"] = run.get("decoder", 0.0) + loss.item()
                cnt["decoder"] = cnt.get("decoder", 0) + 1
                if (step + 1) % args.dec_accum == 0:
                    torch.nn.utils.clip_grad_norm_(models["decoder"].parameters(), 1.0)
                    opts["decoder"].step()
                    opts["decoder"].zero_grad(set_to_none=True)
                    scheds["decoder"].step()
            if labs is not None:
                tg = {q: v.to(device, non_blocking=True) for q, v in labs.items()}
                xp = x[has]
                for n, pa in pose_args.items():
                    term = losses(models[n](xp), tg, pa)
                    opts[n].zero_grad(set_to_none=True)
                    term["total"].backward()
                    nn.utils.clip_grad_norm_(models[n].parameters(), 1.0)
                    opts[n].step()
                    scheds[n].step()
                    run[n] = run.get(n, 0.0) + float(term["total"].detach())
                    cnt[n] = cnt.get(n, 0) + 1
            if args.deadline and epoch == 0 and step == 10:
                t_start = time.time()  # speed is measured over steps 10-50, past the loader warm-up
            if args.deadline and epoch == 0 and step == 50:
                per_step = (time.time() - t_start) / 40
                left = (datetime.fromisoformat(args.deadline) - datetime.now()).total_seconds() - args.eval_reserve_h * 3600
                fit = int((left + (step + 1) * per_step) // (per_step * len(train_dl)))
                args.epochs = max(args.min_epochs, min(args.epochs, fit))
                total["steps"] = args.epochs * len(train_dl)
                dec_total["steps"] = math.ceil(total["steps"] / args.dec_accum)
                logger.info(f"deadline {args.deadline}: {per_step * len(train_dl) / 3600:.2f} h per epoch -> {args.epochs} epochs")
            if time.time() - last > 300 or step in (0, 20):
                last = time.time()
                rate = (time.time() - t0) / (step + 1) / args.batch_size
                logger.info(f"epoch {epoch} step {step + 1}/{len(train_dl)} {rate:.3f}s/window "
                            f"(data wait {wait / (time.time() - t0):.0%}) "
                            f"{ {n: round(run[n] / cnt[n], 4) for n in run} }")  # fmt: skip
            tw = time.time()
        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1), "train": {n: run[n] / cnt[n] for n in run}}
        for n in ("decoder", "pose", "pose_real"):
            if n in models and hasattr(models[n], "memory" if n == "decoder" else "mix"):
                w = (models[n].memory if n == "decoder" else models[n].mix).block_logits.softmax(0).detach().cpu()
                row[f"{n}_top_blocks"] = [(int(i), round(float(w[i]), 4)) for i in w.argsort(descending=True)[:6]]
        history.append(row)
        logger.info(json.dumps(row))
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=1))
        torch.save({"epoch": epoch, "epochs": args.epochs, "history": history,
                    "models": {n: m.state_dict() for n, m in models.items()},
                    "opts": {n: o.state_dict() for n, o in opts.items()},
                    "scheds": {n: s.state_dict() for n, s in scheds.items()}}, ckpt)  # fmt: skip
        epoch += 1

    # ---- final evaluation (final epoch, no model selection)
    summary = {"windows": {q: len(v) for q, v in parts.items()}, "feats": list(store.shape)}
    pose_heads = {n: m for n, m in models.items() if n != "decoder"}
    if pose_heads:
        summary["pose"] = {s: pose_eval(pose_heads, Items(parts[s], store, tok, args.labels), args, device)
                           for s in ("val", "test")}  # fmt: skip
        logger.info(f"POSE {json.dumps({s: {n: {q: round(v[q], 2) for q in ('hands_mpjpe', 'hands_pa_mpjpe', 'body_mpjpe') if q in v} for n, v in d.items()} for s, d in summary['pose'].items()})}")
    if "decoder" in models:
        model, test = models["decoder"], parts["test"]
        ebs = args.eval_batch_size or args.batch_size
        eargs = argparse.Namespace(**{**vars(args), "batch_size": ebs})
        gargs = argparse.Namespace(batch_size=ebs, workers=args.workers, max_signs=args.max_signs)
        gl = lambda ds: make_loader(ds, eargs, False, gloss_collate)  # noqa: E731
        pred = decode_all(model, gl(Windows(test, store, tok)), tok, gargs, device)
        summary["test"] = free_scores(test, pred)
        summary["anchor"] = anchor(model, test, store, tok, words_of_label, gargs, device)
        rng = random.Random(args.seed)
        swap = []
        for i, r in enumerate(test):
            draws = [rng.randrange(len(test)) for _ in range(200)]
            j = next((d for d in draws if test[d]["video"] != r["video"]), next((d for d in draws if d != i), i))
            swap.append(test[j]["path"])
        ctrl = decode_all(model, gl(Windows(test, store, tok, swap)), tok, gargs, device)
        summary["control_other_video"] = {
            "test": free_scores(test, ctrl),
            "anchor": anchor(model, test, store, tok, words_of_label, gargs, device, feats_from=swap),
        }
        summary["decoder_block_weights"] = model.memory.block_weights().detach().cpu().tolist()
        with (args.out_dir / "predictions.jsonl").open("w") as f:
            for i, r in enumerate(test):
                f.write(json.dumps({"path": r["path"], "gold": tok.render(signs_of(r)), "pred": tok.render(pred[i]),
                                    "other_video": tok.render(ctrl[i])}) + "\n")  # fmt: skip
        tt = summary["test"]["all"]
        logger.info(f"GLOSSING test word R/P {tt['word_recall']:.3f}/{tt['word_precision']:.3f} iou0.5 F1 "
                    f"{tt['iou0.5_f1']:.3f}; anchor {json.dumps(summary['anchor'])}")  # fmt: skip
    for n in pose_heads:
        summary[f"{n}_block_weights"] = pose_heads[n].mix.block_logits.softmax(0).detach().cpu().tolist()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    torch.save({n: m.state_dict() for n, m in models.items()}, args.out_dir / "models.pt")
    logger.info(f"READOUTS_DONE {args.out_dir}")


if __name__ == "__main__":
    main()
