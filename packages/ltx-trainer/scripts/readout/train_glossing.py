"""Train and score the next-token glossing readout on cached frozen-DiT window features (glossing_features.py).

The decoder (`ltx_trainer.readout.glossing`) reads the block mix of all 48 blocks and writes ``[VISUAL] s e w ...
<eos>``: per spotted sign its start and end frame in the caption's 0..80 numbering and its gloss word. Only those
tokens are trained; the caption's fixed words are filled back in by ``render``.

Scoring, on the test windows (videos the generator never trained on; the final-epoch model, like the gloss probes):
- **Free decoding** (grammar-constrained greedy): micro precision / recall / F1 of the decoded signs against the
  spotted ones, by word only and at temporal IoU >= 0.3 / 0.5, boundary errors of the matched signs, the share of
  windows with the right sign count. Spottings miss most signs, so recall is the exact number and precision a lower
  bound. Also on the bsl1000 words alone and on the isolated-gloss clips.
- **Isolated-gloss anchor** (the gloss200 val clips, all inside test): the decoder is fed the true preceding clauses
  and the target sign's true frames, and its next-token distribution is ranked over the 200 glosses of that set
  (group-collapsed: labels sharing a word count once), top-1/3/10, next to the 200-way block-mix probe.
- **Controls**: the same scoring with every window's features swapped for another test video's window (what the
  decoder writes from the label prior alone); and, when the store holds `true` / `wrong` caption features for the
  gloss200 clips, decoding from them (the DiT shown the right / a wrong word in its caption): the readout trains
  under the generic caption, so a gain under `true` or a loss under `wrong` measures how much the features move with
  the caption.

Outputs `<out>/{summary.json, history.json, predictions.jsonl, model.pt}`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ltx_trainer import logger
from ltx_trainer.readout.glossing import (
    PAD,
    GlossingDecoder,
    GlossTokenizer,
    Sign,
    greedy_decode,
    score_windows,
    sequence_loss,
    word_scores,
)


class FeatureStore:
    """Every shard memmap of one caption mode: path -> (memmap, row)."""

    def __init__(self, root: Path, pattern: str = "*shard_*.npy", partial: bool = False) -> None:
        """``partial``: index the rows already written by shards still being encoded (early results)."""
        self.index: dict[str, tuple[np.memmap, int]] = {}
        self.shape = None
        self.incomplete: dict[str, str] = {}
        for npy in sorted(root.glob(pattern)):
            if ".done" in npy.name:  # done masks and their atomic-write temporaries
                continue
            meta = json.loads(npy.with_suffix(".json").read_text())
            dpath = npy.with_suffix(".done.npy")  # absent until a just-started shard flushes once
            done = np.load(dpath) if dpath.is_file() else np.zeros(len(meta["paths"]), dtype=bool)
            if not done.all():
                if not partial:
                    raise SystemExit(f"{npy} is incomplete ({int(done.sum())}/{len(done)}); --partial uses it")
                self.incomplete[npy.name] = f"{int(done.sum())}/{len(done)}"
            mm = np.load(npy, mmap_mode="r")
            self.shape, self.dtype = mm.shape[1:], mm.dtype
            src = (str(npy), int(mm.offset), int(np.prod(mm.shape[1:])) * mm.dtype.itemsize)
            del mm
            for i, p in enumerate(meta["paths"]):
                if done[i]:
                    self.index[p] = (src, i)
        self._fds: dict[tuple[int, str], int] = {}

    def __contains__(self, path: str) -> bool:
        return path in self.index

    def __getitem__(self, path: str) -> np.ndarray:
        """One positional read per window (memmap page faults crawl on BeeGFS); fds opened per process."""
        (npy, offset, row), i = self.index[path]
        key = (os.getpid(), npy)
        if key not in self._fds:
            self._fds[key] = os.open(npy, os.O_RDONLY)
        buf, pos = bytearray(row), offset + i * row
        view, got = memoryview(buf), 0
        while got < row:
            n = os.preadv(self._fds[key], [view[got:]], pos + got)
            if n <= 0:
                raise OSError(f"short read {npy} row {i}")
            got += n
        return np.frombuffer(buf, dtype=self.dtype).reshape(self.shape)


def signs_of(row: dict) -> list[Sign]:
    return [Sign(s["start"], s["end"], s["token"]) for s in row["signs"]]


class Windows(Dataset):
    def __init__(self, rows: list[dict], store: FeatureStore, tok: GlossTokenizer, feats_from: list[str] | None = None):
        self.rows, self.store, self.tok = rows, store, tok
        self.feats_from = feats_from or [r["path"] for r in rows]  # the control swaps whose features are read

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, list[int], int]:
        x = torch.from_numpy(self.store[self.feats_from[i]].copy())
        return x, self.tok.encode(signs_of(self.rows[i])), i


def collate(batch: list) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    feats = torch.stack([b[0] for b in batch])
    t = max(len(b[1]) for b in batch)
    tokens = torch.tensor([b[1] + [PAD] * (t - len(b[1])) for b in batch])
    return feats, tokens, [b[2] for b in batch]


def _pin(x):  # noqa: ANN001, ANN202
    if isinstance(x, torch.Tensor):
        return x.pin_memory()
    if isinstance(x, (list, tuple)):
        return type(x)(_pin(v) for v in x)
    if isinstance(x, dict):
        return {k: _pin(v) for k, v in x.items()}
    return x


class ThreadLoader:
    """DataLoader stand-in without worker processes, for stores whose batches are GBs (48-block DiT: 4.4 GB).
    A thread pool reads the next `ahead` batches while one thread collates and pins; the shuffle uses the global
    torch RNG as RandomSampler does, but DataLoader draws a worker seed first, so the two orders differ."""

    _END = object()

    def __init__(self, ds: Dataset, batch_size: int, shuffle: bool, collate_fn, threads: int = 16,  # noqa: ANN001
                 ahead: int = 2, prefetch: int = 2, drop_last: bool | None = None,
                 pin: bool = True) -> None:  # fmt: skip
        self.ds, self.bs, self.shuffle, self.collate_fn = ds, batch_size, shuffle, collate_fn
        self.threads, self.ahead, self.prefetch, self.pin = threads, ahead, prefetch, pin
        self.drop_last = shuffle if drop_last is None else drop_last

    def __len__(self) -> int:
        n = len(self.ds)
        return n // self.bs if self.drop_last else math.ceil(n / self.bs)

    def _batches(self) -> list[list[int]]:
        n = len(self.ds)
        if self.shuffle:  # torch.utils.data.RandomSampler with generator=None
            g = torch.Generator()
            g.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
            order = torch.randperm(n, generator=g).tolist()
        else:
            order = list(range(n))
        out = [order[i : i + self.bs] for i in range(0, n, self.bs)]
        if self.drop_last and out and len(out[-1]) < self.bs:
            out.pop()
        return out

    def __iter__(self):
        batches = self._batches()
        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def put(x) -> bool:  # noqa: ANN001
            while not stop.is_set():
                try:
                    q.put(x, timeout=1.0)
                    return True
                except queue.Full:
                    continue
            return False

        def produce() -> None:
            try:
                with ThreadPoolExecutor(self.threads) as pool:
                    pending: deque = deque()
                    nxt = 0
                    for _ in range(len(batches)):
                        while nxt < len(batches) and len(pending) <= self.ahead:
                            pending.append([pool.submit(self.ds.__getitem__, i) for i in batches[nxt]])
                            nxt += 1
                        out = self.collate_fn([f.result() for f in pending.popleft()])
                        if self.pin:
                            out = _pin(out)
                        if not put(out):
                            for fs in pending:
                                for f in fs:
                                    f.cancel()
                            return
                put(self._END)
            except BaseException as e:  # re-raised in the consumer
                put(e)

        t = threading.Thread(target=produce, daemon=True)
        t.start()
        try:
            while True:
                x = q.get()
                if x is self._END:
                    return
                if isinstance(x, BaseException):
                    raise x
                yield x
        finally:
            stop.set()
            t.join(timeout=60)


def read_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def warmup_cosine(opt: torch.optim.Optimizer, warmup: int, total: int) -> torch.optim.lr_scheduler.LambdaLR:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def loader(ds: Dataset, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    return DataLoader(
        ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers, collate_fn=collate,
        pin_memory=True, persistent_workers=False, drop_last=shuffle,
    )  # fmt: skip


@torch.no_grad()
def teacher_forced(model: GlossingDecoder, dl: DataLoader, tok: GlossTokenizer, args, device) -> dict:  # noqa: ANN001
    model.eval()
    tot, n, correct, count = 0.0, 0, 0, 0
    for feats_cpu, tokens_cpu, _ in dl:
        feats, tokens = feats_cpu.to(device, non_blocking=True).float(), tokens_cpu.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(feats, tokens[:, :-1])
        loss, acc = sequence_loss(logits, tokens, tok.masks(tokens, args.max_signs))
        tot += loss.item() * len(tokens)
        n += len(tokens)
        correct += int(acc["correct"])
        count += int(acc["count"])
    return {"loss": tot / max(n, 1), "token_acc": correct / max(count, 1)}


@torch.no_grad()
def decode_all(model: GlossingDecoder, dl: DataLoader, tok: GlossTokenizer, args, device) -> dict[int, list[Sign]]:  # noqa: ANN001
    model.eval()
    out = {}
    for feats, _, idx in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seqs = greedy_decode(model, feats.to(device, non_blocking=True).float(), tok, args.max_signs)
        for i, ids in zip(idx, seqs, strict=True):
            out[i] = tok.decode(ids)
    return out


def free_scores(rows: list[dict], pred: dict[int, list[Sign]]) -> dict[str, dict]:
    golds = [signs_of(r) for r in rows]
    preds = [pred[i] for i in range(len(rows))]
    bsl1000 = {s["token"] for r in rows for s in r["signs"] if s["bsl1000"]}
    g200 = [i for i, r in enumerate(rows) if "gloss200" in r]
    return {
        "all": score_windows(preds, golds),
        "bsl1000_words": score_windows(preds, golds, gold_filter=lambda s: s.word in bsl1000),
        "known_words": score_windows(preds, golds, gold_filter=lambda s: s.word != "<unk>"),
        "gloss200_clips": score_windows([preds[i] for i in g200], [golds[i] for i in g200]),
    }


@torch.no_grad()
def anchor(model, rows, store, tok, words_of_label, args, device, feats_from=None) -> dict:  # noqa: ANN001
    """Forced choice on the gloss200 val clips, per set: the target's word among the set's 200 glosses."""
    model.eval()
    out = {}
    for name in ("seen", "unseen"):
        items = [(i, r) for i, r in enumerate(rows) if r.get("gloss200", {}).get("set") == name]
        if not items:
            continue
        labels = sorted({r["gloss200"]["label"] for _, r in items})
        cand = sorted({tok.word(words_of_label(lb)) for lb in labels})
        cand_t = torch.tensor(cand, device=device)
        ranks, covered = [], 0
        for s in range(0, len(items), args.batch_size):
            chunk = items[s : s + args.batch_size]
            prefixes, targets = [], []
            for _, r in chunk:
                signs = sorted(r["signs"], key=lambda x: (x["start"], x["end"]))
                hit = [k for k, x in enumerate(signs) if x["label"] == r["gloss200"]["label"]]
                k = max(hit, key=lambda j: signs[j]["score"]) if hit else 0
                ids = tok.encode([Sign(x["start"], x["end"], x["token"]) for x in signs])
                prefixes.append(ids[: 1 + 3 * k + 2])  # [VISUAL], k clauses, the target's two frames
                targets.append(tok.word(words_of_label(r["gloss200"]["label"])))
            t = max(map(len, prefixes))
            pre = torch.tensor([p + [PAD] * (t - len(p)) for p in prefixes], device=device)
            src = [feats_from[i] if feats_from else r["path"] for i, r in chunk]
            with ThreadPoolExecutor(min(16, len(src))) as pool:  # one positional read per window, in parallel
                rows_np = list(pool.map(lambda p: store[p], src))
            feats = torch.stack([torch.from_numpy(x.copy()) for x in rows_np]).to(device).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = word_scores(model, feats, pre)[:, cand_t]
            for row_logits, target in zip(logits, targets, strict=True):
                if target not in cand:
                    ranks.append(10**6)
                    continue
                covered += 1
                tgt = row_logits[cand.index(target)]
                ranks.append(int((row_logits > tgt).sum()) + 1)
        r = np.array(ranks)
        out[name] = {
            "clips": len(items), "labels": len(labels), "candidate_words": len(cand),
            "target_is_unk": int(sum(tok.word(words_of_label(r_["gloss200"]["label"])) == tok.word("<unk>")
                                     for _, r_ in items)),
            "top1": float((r <= 1).mean()), "top3": float((r <= 3).mean()), "top10": float((r <= 10).mean()),
        }  # fmt: skip
    return out


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set-dir", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True, help="glossing_features.py store (holds generic/, pca.pt)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument(
        "--mix-lr", type=float, default=5e-2,
        help="block-mix logits' lr, no weight decay: the gloss probes' fast-logit recipe (1e-3 x 50)",
    )  # fmt: skip
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument(
        "--enc-layers", type=int, default=0,
        help="self-attention layers over the mixed tokens; 0 = the decoder's queries attend the block mix directly",
    )  # fmt: skip
    ap.add_argument("--partial", action="store_true", help="use the windows already encoded by unfinished shards")
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-signs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(
        json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2)
    )

    tok = GlossTokenizer.from_file(args.set_dir / "vocab.json")
    store = FeatureStore(args.store / "generic", partial=args.partial)
    if store.incomplete:
        logger.info(f"partial store, unfinished shards: {store.incomplete}")
    parts = {
        p: [r for r in read_rows(args.set_dir / f"{p}.jsonl") if r["path"] in store] for p in ("train", "val", "test")
    }
    if args.limit_train:
        parts["train"] = parts["train"][: args.limit_train]
    if args.limit_test:
        g = [r for r in parts["test"] if "gloss200" in r]
        parts["test"] = (g + [r for r in parts["test"] if "gloss200" not in r])[: args.limit_test]
    logger.info(
        f"windows with features: { {k: len(v) for k, v in parts.items()} }, vocab {tok.size}, feats {store.shape}"
    )
    label_word = {s["label"]: s["token"] for p in parts.values() for r in p for s in r["signs"]}
    words_of_label = lambda lb: label_word.get(lb, "<unk>")  # noqa: E731

    num_blocks, frames, g1, g2, dim = store.shape
    model = GlossingDecoder(
        tok.size, dim, num_blocks, width=args.width, enc_layers=args.enc_layers, dec_layers=args.dec_layers,
        frames=frames, cells=g1 * g2, dropout=args.dropout,
    ).to(device)  # fmt: skip
    logits_p = [model.memory.block_logits]
    rest = [p for n, p in model.named_parameters() if n != "memory.block_logits"]
    opt = torch.optim.AdamW(
        [{"params": rest}, {"params": logits_p, "lr": args.mix_lr, "weight_decay": 0.0}],
        lr=args.lr, weight_decay=args.weight_decay,
    )  # fmt: skip
    train_dl = loader(Windows(parts["train"], store, tok), args, shuffle=True)
    val_ds = Windows(parts["val"], store, tok)
    total = args.epochs * len(train_dl)
    sched = warmup_cosine(opt, args.warmup_steps, total)
    logger.info(f"{sum(p.numel() for p in model.parameters()):,} parameters, {total} steps")

    history = []
    for epoch in range(args.epochs):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for feats_cpu, tokens_cpu, _ in train_dl:
            feats, tokens = feats_cpu.to(device, non_blocking=True).float(), tokens_cpu.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(feats, tokens[:, :-1])
            loss, _ = sequence_loss(logits, tokens, tok.masks(tokens, args.max_signs))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item() * len(tokens)
            n += len(tokens)
        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1), "train_loss": run / max(n, 1)}
        row["val"] = teacher_forced(model, loader(val_ds, args, False), tok, args, device)
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            pred = decode_all(model, loader(val_ds, args, False), tok, args, device)
            row["val_decode"] = free_scores(parts["val"], pred)["all"]
        w = model.memory.block_weights().detach().cpu()
        row["top_blocks"] = [(int(i), round(float(w[i]), 4)) for i in w.argsort(descending=True)[:5]]
        history.append(row)
        brief = {k: row[k] for k in row if k != "val_decode"}
        if "val_decode" in row:
            brief |= {k: row["val_decode"][k] for k in ("word_recall", "word_precision", "iou0.5_f1")}
        logger.info(json.dumps(brief))
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=1))
    torch.save({"model": model.state_dict(), "words": tok.words, "args": vars(args)}, args.out_dir / "model.pt")

    # ---- test: free decoding, anchor, controls
    test = parts["test"]
    test_ds = Windows(test, store, tok)
    pred = decode_all(model, loader(test_ds, args, False), tok, args, device)
    summary = {"test": free_scores(test, pred), "anchor": anchor(model, test, store, tok, words_of_label, args, device)}
    rng = random.Random(args.seed)
    # control: every window read through another video's window (another window of the same video only when the
    # test slice holds a single video, as in a smoke run)
    swap = []
    for i, r in enumerate(test):
        draws = [rng.randrange(len(test)) for _ in range(200)]
        j = next((d for d in draws if test[d]["video"] != r["video"]), None)
        if j is None:
            j = next((d for d in draws if d != i), i)
        swap.append(test[j]["path"])
    ctrl = decode_all(model, loader(Windows(test, store, tok, swap), args, False), tok, args, device)
    summary["control_other_video"] = {
        "test": free_scores(test, ctrl),
        "anchor": anchor(model, test, store, tok, words_of_label, args, device, feats_from=swap),
    }
    for mode in ("true", "wrong"):
        root = args.store / mode
        if not root.is_dir():
            continue
        cstore = FeatureStore(root, "*shard_*_g200.npy")
        rows = [r for r in test if r["path"] in cstore]
        if not rows:
            continue
        cp = decode_all(model, loader(Windows(rows, cstore, tok), args, False), tok, args, device)
        same = {r["path"]: i for i, r in enumerate(test)}
        base = [pred[same[r["path"]]] for r in rows]
        summary[f"caption_{mode}"] = {
            "windows": len(rows),
            "test": free_scores(rows, cp)["all"],
            "generic_on_same_windows": score_windows(base, [signs_of(r) for r in rows]),
            "identical_decoding": sum(cp[i] == base[i] for i in range(len(rows))) / len(rows),
            "anchor": anchor(model, rows, cstore, tok, words_of_label, args, device),
        }
    summary["block_weights"] = model.memory.block_weights().detach().cpu().tolist()
    summary["windows"] = {k: len(v) for k, v in parts.items()}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    with (args.out_dir / "predictions.jsonl").open("w") as f:
        for i, r in enumerate(test):
            f.write(json.dumps({"path": r["path"], "gold": tok.render(signs_of(r)), "pred": tok.render(pred[i]),
                                "other_video": tok.render(ctrl[i])}) + "\n")  # fmt: skip
    t = summary["test"]["all"]
    logger.info(
        f"GLOSSING_DONE test word R/P {t['word_recall']:.3f}/{t['word_precision']:.3f} "
        f"iou0.5 F1 {t['iou0.5_f1']:.3f}; anchor {json.dumps(summary['anchor'])}"
    )


if __name__ == "__main__":
    main()
