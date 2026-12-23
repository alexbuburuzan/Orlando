"""Gemma next-token readout: frozen Gemma reads the caption, a cross-attention to frozen DiT features steers its next
token, and Gemma's own tied LM head scores it over the full vocabulary.

Query = Gemma's final normalised state at the position before a caption target (cached by gemma_readout_cache.py),
projected to ``--width``; ``--layers`` blocks of cross-attention to the DiT block mix (glossing.BlockMixMemory over the
glossing store's 48 blocks x 11 x 4 x 4 x 512) plus a feed-forward; a zero-initialised projection back to Gemma's width
is added to the state, so training starts from Gemma's text-only prediction. Targets: each `[VISUAL]` clause's gloss
word (its tokens and the closing quote) and its start / end frame (digits and the following token), teacher-forced.
``--items clause`` trains one item per (window, sign) on that sign's word only; ``--feat-key prefix`` reads it from a
``glossing_features.py --caption prefix`` store (the DiT saw the caption so far). ``--span-query`` adds a learned frame
embedding of the span the caption already gives to the query.

Scoring (test windows, final epoch and best validation epoch): teacher-forced exact match per unit (every token of
the word / number right), first-token top-1, by words seen / never seen as training targets (and ``--holdout-words``);
controls: Gemma alone (no video) and another video's features. Gloss200 forced choice: a one-clause caption with the
clip's own frames, every word of its set scored by summed log-probability. Word-slot retrieval (the video read at the
word's first query) on gloss200 (own signer out) and zero-shot on ASL-Citizen (span `given` 0-80, or `free`: the
readout's own start, then end). Outputs `<out>/{summary.json, history.json, model.pt}`.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_glossing import FeatureStore, read_rows, warmup_cosine

from ltx_trainer import logger
from ltx_trainer.readout.glossing import BlockMixMemory

WORD, START, END = 0, 1, 2
SIGNERS = Path("data/BOBSL/identities/episode2signer_verified.txt")


def span_embed(span: Tensor, table: Tensor) -> Tensor:
    """Mean of ``table`` [F, W] over the latents covering frames s..e (``span`` [..., 2]; s < 0: zeros)."""
    lat = torch.where(span > 0, torch.div(span - 1, 8, rounding_mode="floor") + 1, torch.zeros_like(span))
    pos = torch.arange(table.shape[0], device=span.device)
    m = ((pos >= lat[..., :1]) & (pos <= lat[..., 1:]) & (span[..., :1] >= 0)).to(table.dtype)
    return (m @ table) / m.sum(-1, keepdim=True).clamp_min(1)


class ReadLayer(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * width, width)
        )

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x), mem, mem, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


class GemmaReadout(nn.Module):
    def __init__(self, dim: int, num_blocks: int, frames: int, cells: int, gemma_dim: int, width: int = 512,
                 heads: int = 8, layers: int = 1, dropout: float = 0.1, span_query: bool = False) -> None:  # fmt: skip
        super().__init__()
        self.memory = BlockMixMemory(dim, num_blocks, width, frames, cells)
        self.q_norm = nn.LayerNorm(gemma_dim)
        self.q_in = nn.Linear(gemma_dim, width)
        self.span_pos = nn.Parameter(torch.randn(frames, width) * 0.02) if span_query else None
        self.layers = nn.ModuleList([ReadLayer(width, heads, dropout) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, gemma_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def read(self, mem: Tensor, h: Tensor, span: Tensor | None = None) -> Tensor:
        """``mem`` [B, M, W], ``h`` [B, Q, D], ``span`` [B, Q, 2] -> the video read added to each query state."""
        x = self.q_in(self.q_norm(h))
        if self.span_pos is not None and span is not None:
            x = x + span_embed(span, self.span_pos)
        for layer in self.layers:
            x = layer(x, mem)
        return self.out(self.out_norm(x))

    def forward(self, feats: Tensor, h: Tensor, span: Tensor | None = None) -> Tensor:
        return self.read(self.memory(feats), h, span)


class Head:
    """Gemma's frozen tied LM head with its final soft-cap."""

    def __init__(self, path: Path, device: torch.device) -> None:
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.w = d["weight"].to(device, torch.bfloat16)
        self.cap = float(d["softcap"])

    def logits(self, x: Tensor) -> Tensor:
        z = (x.to(torch.bfloat16) @ self.w.T).float()
        return self.cap * torch.tanh(z / self.cap) if self.cap else z

    def logprob(self, x: Tensor, target: Tensor, chunk: int = 2048) -> tuple[Tensor, Tensor]:
        """log p(target) and whether target is the argmax, per row of ``x`` [N, D]."""
        lp, top = [], []
        for s in range(0, len(x), chunk):
            z = self.logits(x[s : s + chunk])
            t = target[s : s + chunk]
            lp.append(z.gather(1, t[:, None])[:, 0] - z.logsumexp(1))
            top.append(z.argmax(1) == t)
        return torch.cat(lp), torch.cat(top)


# ---------------------------------------------------------------------------------------------------------- data
class Cache:
    """The windows stage: flat query rows plus, per window path, its row indices."""

    def __init__(self, root: Path) -> None:
        parts = [torch.load(p, weights_only=False) for p in sorted(root.glob("windows_shard*.pt"))]
        if not parts:
            raise SystemExit(f"no windows_shard*.pt in {root}")
        keys = ("h", "target", "kind", "unit", "first", "clause")
        self.rows = {k: torch.cat([p[k] for p in parts]) for k in keys}
        self.index: dict[str, Tensor] = {}
        base = 0
        for p in parts:
            item = p["item"].long()
            order = torch.argsort(item, stable=True)
            counts = torch.bincount(item, minlength=len(p["paths"]))
            for path, idx in zip(p["paths"], torch.split(order + base, counts.tolist()), strict=True):
                self.index[path] = idx
            base += len(item)

    def annotate(self, rows: list[dict], holdout: set[str]) -> None:
        """Per query row: the span its caption already gives (word s..e, end frame s..s, start frame none) and
        whether its word is held out of the loss."""
        n = len(self.rows["h"])
        span, held = np.full((n, 2), -1, dtype=np.int64), np.zeros(n, dtype=bool)
        kind, clause = self.rows["kind"].numpy(), self.rows["clause"].numpy()
        for r in rows:
            signs = sorted(r["signs"], key=lambda s: (s["start"], s["end"]))
            for i in self.index[r["path"]].tolist():
                s = signs[clause[i]]
                if kind[i] == WORD:
                    span[i] = (s["start"], s["end"])
                    held[i] = s["word"] in holdout
                elif kind[i] == END:
                    span[i] = (s["start"], s["start"])
        self.rows["span"], self.rows["held"] = torch.from_numpy(span), torch.from_numpy(held)


def make_items(rows: list[dict], cache: Cache, mode: str, feat_key: str) -> list[tuple[Tensor, str, int]]:
    """(query rows, feature key, window index): one per window, or one per (window, sign) holding its word rows."""
    out = []
    for i, r in enumerate(rows):
        idx = cache.index[r["path"]]
        if mode == "window":
            out.append((idx, r["path"], i))
            continue
        cl, kd = cache.rows["clause"][idx].long(), cache.rows["kind"][idx].long()
        for k in range(len(r["signs"])):
            sel = idx[(cl == k) & (kd == WORD)]
            if len(sel):
                out.append((sel, f"{r['path']}#{k}" if feat_key == "prefix" else r["path"], i))
    return out


def swap_items(items: list, rows: list[dict], seed: int) -> list:
    """The control: each item reads another video's features (same kind of key)."""
    rng = random.Random(seed)
    out = []
    for idx, _, i in items:
        for _ in range(200):
            j = rng.randrange(len(items))
            if rows[items[j][2]]["video"] != rows[i]["video"]:
                break
        out.append((idx, items[j][1], i))
    return out


class Items(Dataset):
    def __init__(self, items: list[tuple[Tensor, str, int]], store: FeatureStore):
        self.items, self.store = items, store

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor, int]:
        idx, key, win = self.items[i]
        return torch.from_numpy(self.store[key].copy()), idx, win


def collate(batch: list) -> tuple[Tensor, Tensor, list[int]]:
    feats = torch.stack([b[0] for b in batch])
    q = max(len(b[1]) for b in batch)
    idx = torch.full((len(batch), q), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        idx[i, : len(b[1])] = b[1]
    return feats, idx, [b[2] for b in batch]


def gather(cache: Cache, idx: Tensor, device: torch.device) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    keep = idx >= 0
    flat = idx.clamp_min(0)
    h = cache.rows["h"][flat].to(device, non_blocking=True).float()
    meta = {k: cache.rows[k][flat].to(device) for k in ("target", "kind", "unit", "first", "clause", "span", "held")}
    return h, meta, keep.to(device)


def loader(ds: Dataset, args: argparse.Namespace, shuffle: bool) -> DataLoader:
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers, collate_fn=collate,
                      pin_memory=True, drop_last=shuffle)  # fmt: skip


def step_loss(model, head, cache, feats, idx, args, device) -> tuple[Tensor, dict]:  # noqa: ANN001
    h, meta, keep = gather(cache, idx, device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(feats.to(device, non_blocking=True).float(), h, meta["span"])
    keep = keep & ~meta["held"]
    x = (h + o.float())[keep]
    t, kind = meta["target"][keep], meta["kind"][keep]
    z = head.logits(x)
    nll = F.cross_entropy(z, t, reduction="none")
    word = kind == WORD
    loss_w = nll[word].mean() if word.any() else nll.sum() * 0
    loss_f = nll[~word].mean() if (~word).any() else nll.sum() * 0
    return loss_w + args.frame_weight * loss_f, {"word": loss_w.item(), "frame": loss_f.item()}


# ---------------------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def teacher_forced(model, head, cache, ds, args, device, video: bool = True) -> list:  # noqa: ANN001
    """Per unit: (window index, unit id, kind, all tokens right, first token right, summed log-prob, clause)."""
    model.eval()
    out = []
    for feats, idx, wins in loader(ds, args, False):
        h, meta, keep = gather(cache, idx, device)
        if video:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = h + model(feats.to(device, non_blocking=True).float(), h, meta["span"]).float()
        lp, top = head.logprob(h[keep], meta["target"][keep])
        win = torch.tensor(wins, device=device)[:, None].expand_as(idx)[keep]
        unit, kind, first, clause = meta["unit"][keep], meta["kind"][keep], meta["first"][keep], meta["clause"][keep]
        key = win.long() * 1000 + unit.long()
        uniq, inv = torch.unique(key, return_inverse=True)
        n = len(uniq)
        all_ok = torch.ones(n, dtype=torch.long, device=device).scatter_reduce(0, inv, top.long(), "amin").bool()
        first_ok = torch.zeros(n, dtype=torch.long, device=device).scatter_reduce(0, inv, (top & first).long(), "amax")
        first_ok = first_ok.bool()
        lp_sum = torch.zeros(n, device=device).index_add(0, inv, lp)
        k_u = torch.zeros(n, dtype=torch.long, device=device).scatter_reduce(0, inv, kind.long(), "amax")
        c_u = torch.zeros(n, dtype=torch.long, device=device).scatter_reduce(0, inv, clause.long(), "amax")
        out += list(zip((uniq // 1000).tolist(), (uniq % 1000).tolist(), k_u.tolist(), all_ok.tolist(),
                        first_ok.tolist(), lp_sum.tolist(), c_u.tolist(), strict=True))  # fmt: skip
    return out


def summarise(units: list) -> dict:
    res = {}
    for name, kinds in (("word", {WORD}), ("frames", {START, END})):
        u = [x for x in units if x[2] in kinds]
        if u:
            res[name] = {"units": len(u), "exact": float(np.mean([x[3] for x in u])),
                         "first_token": float(np.mean([x[4] for x in u])), "nll": float(-np.mean([x[5] for x in u]))}  # fmt: skip
    return res


def word_units_by(units: list, rows: list[dict], groups: dict[str, set[str]]) -> dict:
    """Word exact match for the units whose word is in each group."""
    hits: dict[str, list] = {g: [] for g in groups}
    for x in units:
        if x[2] != WORD:
            continue
        word = sorted(rows[x[0]]["signs"], key=lambda s: (s["start"], s["end"]))[x[6]]["word"]
        for g, ws in groups.items():
            if word in ws:
                hits[g].append(x[3])
    return {g: {"units": len(v), "exact": float(np.mean(v)) if v else None} for g, v in hits.items()}


def load_anchor(root: Path) -> dict:
    files = sorted(root.glob("anchor_shard*.pt"))
    want = int(files[0].stem.rsplit("of", 1)[1])
    if len(files) != want:
        raise SystemExit(f"{len(files)} of {want} anchor shards in {root}")
    parts = [torch.load(p, weights_only=False) for p in files]
    base = parts[0]
    rows = {k: [] for k in ("h", "target", "kind", "unit", "first", "item")}
    for p in parts:
        key = p["key_index"].long()[p["item"].long()]
        for k in rows:
            rows[k].append(key if k == "item" else p[k])
    flat = {k: torch.cat(v) for k, v in rows.items()}
    order = torch.argsort(flat["item"], stable=True)
    flat = {k: v[order] for k, v in flat.items()}
    counts = torch.bincount(flat["item"], minlength=len(base["keys"]))
    starts = torch.cumsum(counts, 0) - counts
    return {"flat": flat, "starts": starts, "counts": counts, "keys": base["keys"], "clips": base["clips"],
            "spans": base["spans"], "candidates": base["candidates"]}  # fmt: skip


@torch.no_grad()
def anchor_eval(model, head, anchor, store, args, device, video=True, holdout=frozenset()) -> tuple:  # noqa: ANN001
    """Forced choice over the set's words + the word-slot embedding (video read at the first word query of a fixed
    candidate: the prefix is the same for every candidate)."""
    model.eval()
    flat, starts, counts, keys = anchor["flat"], anchor["starts"], anchor["counts"], anchor["keys"]
    key_of = {(tuple(sp), w): i for i, (sp, w) in enumerate(keys)}
    res, emb, dump = {}, [], {}
    ranks: dict[str, list] = {"seen": [], "unseen": [], "seen_heldout": [], "seen_trained": []}
    for c in anchor["clips"]:
        sp = (c["set"], c["start"], c["end"])
        cands = anchor["candidates"][c["set"]]
        ks = [key_of[(sp, w)] for w in cands]
        rows = torch.cat([torch.arange(int(starts[k]), int(starts[k] + counts[k])) for k in ks])
        cand_of = torch.cat([torch.full((int(counts[k]),), j) for j, k in enumerate(ks)])
        h = flat["h"][rows].to(device).float()
        span = torch.tensor([c["start"], c["end"]], device=device).expand(1, len(rows), 2)
        fkey = f"{c['path']}#a" if args.feat_key == "prefix" else c["path"]
        feats = torch.from_numpy(store[fkey].copy()).to(device).float()[None]
        o = torch.zeros_like(h)
        if video:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(feats, h[None], span)[0].float()
        lp, _ = head.logprob(h + o, flat["target"][rows].to(device))
        score = torch.zeros(len(cands), device=device).index_add(0, cand_of.to(device), lp)
        tgt = score[cands.index(c["word"])]
        r = int((score > tgt).sum()) + 1
        if video and getattr(args, "dump_anchor", None):  # the top 20 candidates and their summed log-probs
            top = score.topk(min(20, len(cands)))
            dump[c["path"]] = {"set": c["set"], "word": c["word"], "start": c["start"], "end": c["end"],
                               "top": [(cands[int(j)], float(v)) for v, j in zip(top.values, top.indices, strict=True)]}  # fmt: skip
        ranks[c["set"]].append(r)
        if holdout and c["set"] == "seen":
            ranks["seen_heldout" if c["word"] in holdout else "seen_trained"].append(r)
        emb.append((o if video else h)[0].cpu())  # first word query of candidate 0: the shared prefix
    for st, r in ranks.items():
        if r:
            r = np.array(r)
            n_c = len(anchor["candidates"][st.split("_")[0]])
            res[st] = {"clips": len(r), "candidates": n_c, "top1": float((r <= 1).mean()),
                       "top3": float((r <= 3).mean()), "top10": float((r <= 10).mean())}  # fmt: skip
    if dump:
        Path(args.dump_anchor).write_text(json.dumps(dump))
    return res, torch.stack(emb)


def loo(emb: Tensor, y: Tensor, group: Tensor, norm: str) -> dict:
    from glossing_retrieval import loo as _loo  # noqa: PLC0415

    return _loo(emb, y, group, norm)


def retrieval(emb: Tensor, clips: list[dict]) -> dict:
    signer = dict(ln.strip().split(":") for ln in SIGNERS.read_text().splitlines() if ":" in ln)
    out = {}
    for st in ("seen", "unseen"):
        idx = [i for i, c in enumerate(clips) if c["set"] == st]
        labels = sorted({clips[i]["label"] for i in idx})
        groups = sorted({signer[clips[i]["video"]] for i in idx})
        y = torch.tensor([labels.index(clips[i]["label"]) for i in idx])
        g = torch.tensor([groups.index(signer[clips[i]["video"]]) for i in idx])
        for norm in ("none", "set"):
            out[f"{st}/{norm}"] = loo(emb[idx], y, g, norm)
    return out


@torch.no_grad()
def asl_eval(model, head, cache_root: Path, asl_feats: Path, args, device) -> dict:  # noqa: ANN001
    from aslcitizen_mix import rank  # noqa: PLC0415

    a = torch.load(cache_root / "asl.pt", weights_only=False)
    pairs = a["pairs"]
    item, kind = a["item"].long(), a["kind"].long()
    pid = {p: i for i, p in enumerate(pairs)}
    pr = torch.tensor(pairs)[item]
    span = torch.full((len(item), 2), -1, dtype=torch.long)
    span[kind == WORD] = pr[kind == WORD]
    span[kind == END] = pr[kind == END][:, :1].expand(-1, 2)
    span = span.to(device)

    def rows_of(p: tuple[int, int], k: int) -> Tensor:
        return ((item == pid[p]) & (kind == k)).nonzero()[:, 0]

    start_rows = [rows_of((s, 80), START) for s in range(80)]
    end_rows = {(s, e): rows_of((s, e), END) for s in range(80) for e in range(s + 1, 81)}
    word_first = {p: rows_of(p, WORD)[0] for p in pairs}
    H, T = a["h"].to(device).float(), a["target"].to(device)

    def unit_scores(o_fn, groups: list[Tensor]) -> Tensor:
        rows = torch.cat(groups).to(device)
        gid = torch.cat([torch.full((len(g),), j) for j, g in enumerate(groups)]).to(device)
        lp, _ = head.logprob(H[rows] + o_fn(rows), T[rows])
        return torch.zeros(len(groups), device=device).index_add(0, gid, lp)

    vids, acc = [], {"given": [], "free": []}
    spans = []
    for path in sorted(asl_feats.glob("chunk*.pt"))[: args.limit_asl_chunks]:
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        vids += chunk["rows"]
        for i in range(len(chunk["rows"])):
            mem = model.memory(chunk["feats"][i : i + 1].to(device).float())
            o_fn = lambda r: model.read(mem, H[r][None], span[r][None])[0].float()  # noqa: E731, B023
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s = int(unit_scores(o_fn, start_rows).argmax())
                es = list(range(s + 1, 81))
                e = es[int(unit_scores(o_fn, [end_rows[(s, x)] for x in es]).argmax())]
                for name, p in (("given", (0, 80)), ("free", (s, e))):
                    r = word_first[p].reshape(1).to(device)
                    acc[name].append(o_fn(r)[0].cpu())
            spans.append(e - s)
        logger.info(f"asl {path.name}: {len(vids)} videos")
    gal = torch.tensor([r["split"] == "train" for r in vids])
    classes = sorted({r["gloss"] for r, g in zip(vids, gal.tolist(), strict=True) if g})
    cid = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cid.get(r["gloss"], -1) for r in vids])
    test = torch.tensor([r["split"] == "test" for r in vids]) & (y >= 0)
    people = sorted({r["participant"] for r in vids})
    part = torch.tensor([people.index(r["participant"]) for r in vids])
    out = {"videos": len(vids), "gallery": int(gal.sum()), "queries": int(test.sum()), "classes": len(classes),
           "free_span_frames_median": float(np.median(spans))}  # fmt: skip
    for name, v in acc.items():
        emb = torch.stack(v)
        for norm in ("none", "gallery") if test.any() and gal.any() else ():
            out[f"{name}/{norm}"] = rank(emb, y, gal, test, part, len(classes), norm)
    return out


def evaluate(model, head, cache, store, parts, args, device, groups, holdout, skip, full=True) -> dict:  # noqa: ANN001, PLR0913
    test = parts["test"]
    items = make_items(test, cache, args.items, args.feat_key)
    units = teacher_forced(model, head, cache, Items(items, store), args, device)
    out = {"test": summarise(units) | word_units_by(units, test, groups)}
    g200 = {i for i, r in enumerate(test) if "gloss200" in r}
    out["test_gloss200_windows"] = summarise([u for u in units if u[0] in g200])
    if full and "control" not in skip:
        out["control_gemma_only"] = summarise(
            teacher_forced(model, head, cache, Items(items, store), args, device, False)
        )
        sw = swap_items(items, test, args.seed)
        out["control_other_video"] = summarise(teacher_forced(model, head, cache, Items(sw, store), args, device))
    if "anchor" not in skip and list(args.cache.glob("anchor_shard*.pt")):
        anchor = load_anchor(args.cache)
        res, emb = anchor_eval(model, head, anchor, store, args, device, holdout=holdout)
        out["anchor"] = res
        out["retrieval_gloss200_signer_out"] = retrieval(emb, anchor["clips"])
        if full:
            out["anchor_gemma_only"] = anchor_eval(model, head, anchor, store, args, device, video=False)[0]
    return out


# ---------------------------------------------------------------------------------------------------------- main
def main() -> None:  # noqa: PLR0915, PLR0912
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", type=Path, default=Path("data/subsets/glossing_v1"))
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--store", type=Path, required=True, help="glossing_features.py store (its caption folder)")
    ap.add_argument("--asl-feats", type=Path, default=None, help="aslcitizen_glossing.py chunks for this store")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--items", choices=("window", "clause"), default="window")
    ap.add_argument("--feat-key", choices=("window", "prefix"), default="window")
    ap.add_argument("--span-query", action="store_true")
    ap.add_argument("--train-stride", type=int, default=1, help="every k-th train window (glossing_features order)")
    ap.add_argument("--test-subset", choices=("all", "gloss200"), default="all")
    ap.add_argument("--holdout-words", type=int, default=0, help="gloss200 seen words given no word loss")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--mix-lr", type=float, default=5e-2, help="block-mix logits' lr, no weight decay")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--frame-weight", type=float, default=1.0, help="loss weight of the frame-number targets")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-test", type=int, default=None)
    ap.add_argument("--limit-asl-chunks", type=int, default=None, help="smoke runs: only the first N ASL chunks")
    ap.add_argument("--skip", default="", help="comma list of evals to skip: anchor, asl, control, best")
    ap.add_argument("--dump-anchor", type=Path, default=None, help="write each gloss200 clip's top-20 candidates here")
    ap.add_argument("--load", type=Path, default=None, help="model.pt to start from (with --epochs 0: evaluate only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.feat_key == "prefix" and args.items != "clause":
        raise SystemExit("--feat-key prefix needs --items clause")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(
        json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2)
    )
    skip = set(filter(None, args.skip.split(",")))
    if args.feat_key == "prefix":
        skip.add("asl")

    store = FeatureStore(args.store)
    cache = Cache(args.cache)
    head = Head(args.cache / "lm_head.pt", device)
    probe = (lambda r: f"{r['path']}#0") if args.feat_key == "prefix" else (lambda r: r["path"])
    parts = {p: sorted((r for r in read_rows(args.set_dir / f"{p}.jsonl") if r["path"] in cache.index),
                       key=lambda r: r["path"]) for p in ("train", "val", "test")}  # fmt: skip
    if args.train_stride > 1:
        tr = list(parts["train"])
        random.Random(args.seed).shuffle(tr)
        keep = {r["path"] for r in tr[:: args.train_stride]}
        parts["train"] = [r for r in parts["train"] if r["path"] in keep]
    if args.test_subset == "gloss200":
        parts["test"] = [r for r in parts["test"] if "gloss200" in r]
    parts = {p: [r for r in v if probe(r) in store] for p, v in parts.items()}
    if args.limit_train:
        parts["train"] = parts["train"][: args.limit_train]
    if args.limit_test:
        parts["test"] = parts["test"][: args.limit_test]
        parts["val"] = parts["val"][: args.limit_test]
    train_words = {s["word"] for r in parts["train"] for s in r["signs"]}
    novel = {s["word"] for r in parts["test"] for s in r["signs"]} - train_words
    holdout: set[str] = set()
    if args.holdout_words:
        g200 = sorted({s["word"] for r in parts["test"] if r.get("gloss200", {}).get("set") == "seen"
                       for s in r["signs"] if s["label"] == r["gloss200"]["label"]} & train_words)  # fmt: skip
        holdout = set(random.Random(f"holdout/{args.seed}").sample(g200, min(args.holdout_words, len(g200))))
        (args.out_dir / "holdout_words.json").write_text(json.dumps(sorted(holdout)))
    cache.annotate([r for v in parts.values() for r in v], holdout)
    groups = {"seen_words": train_words - holdout, "novel_words": novel, "heldout_words": holdout}
    logger.info(f"windows { {k: len(v) for k, v in parts.items()} }, query rows {len(cache.rows['h'])}, "
                f"feats {store.shape}, test words never trained {len(novel)}, held out {len(holdout)}")  # fmt: skip

    num_blocks, frames, g1, g2, dim = store.shape
    model = GemmaReadout(dim, num_blocks, frames, g1 * g2, cache.rows["h"].shape[1], args.width, args.heads,
                         args.layers, args.dropout, args.span_query).to(device)  # fmt: skip
    if args.load is not None:
        model.load_state_dict(torch.load(args.load, map_location=device, weights_only=False)["model"])
    logits_p = [model.memory.block_logits]
    rest = [p for n, p in model.named_parameters() if n != "memory.block_logits"]
    opt = torch.optim.AdamW([{"params": rest}, {"params": logits_p, "lr": args.mix_lr, "weight_decay": 0.0}],
                            lr=args.lr, weight_decay=args.weight_decay)  # fmt: skip
    train_items = make_items(parts["train"], cache, args.items, args.feat_key)
    train_dl = loader(Items(train_items, store), args, shuffle=True)
    total = args.epochs * len(train_dl)
    sched = warmup_cosine(opt, args.warmup_steps, total)
    logger.info(f"{sum(p.numel() for p in model.parameters()):,} trainable parameters, {len(train_items)} items, "
                f"{total} steps")  # fmt: skip

    history, best = [], (-1.0, -1, None)
    val_ds = Items(make_items(parts["val"], cache, args.items, args.feat_key), store)
    for epoch in range(args.epochs):
        model.train()
        t0, sums, n = time.time(), {"word": 0.0, "frame": 0.0}, 0
        for feats, idx, _ in train_dl:
            loss, parts_l = step_loss(model, head, cache, feats, idx, args, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k in sums:
                sums[k] += parts_l[k]
            n += 1
        row = {"epoch": epoch, "seconds": round(time.time() - t0, 1), **{f"train_{k}": v / n for k, v in sums.items()}}
        row["val"] = summarise(teacher_forced(model, head, cache, val_ds, args, device))
        w = model.memory.block_weights().detach().cpu()
        row["top_blocks"] = [(int(i), round(float(w[i]), 4)) for i in w.argsort(descending=True)[:5]]
        history.append(row)
        logger.info(json.dumps(row))
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=1))
        if row["val"]["word"]["exact"] > best[0]:
            best = (row["val"]["word"]["exact"], epoch, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}))
    torch.save({"model": model.state_dict(), "args": vars(args)}, args.out_dir / "model.pt")

    summary = {"windows": {k: len(v) for k, v in parts.items()}, "novel_test_words": len(novel),
               "heldout_words": len(holdout), "final_epoch": args.epochs - 1}  # fmt: skip
    summary |= evaluate(model, head, cache, store, parts, args, device, groups, holdout, skip)
    logger.info(json.dumps({k: summary[k] for k in summary if k.startswith(("test", "control", "anchor"))}))
    if "asl" not in skip and args.asl_feats is not None and (args.cache / "asl.pt").is_file():
        summary["aslcitizen"] = asl_eval(model, head, args.cache, args.asl_feats, args, device)
        logger.info(json.dumps({k: (v["R@1"] if isinstance(v, dict) else v) for k, v in summary["aslcitizen"].items()}))
    summary["block_weights"] = model.memory.block_weights().detach().cpu().tolist()
    if "best" not in skip and best[1] != args.epochs - 1:
        model.load_state_dict(best[2])
        summary["best_val"] = {"epoch": best[1], "val_word_exact": best[0]}
        summary["best_val"] |= evaluate(model, head, cache, store, parts, args, device, groups, holdout, skip, False)
        torch.save({"model": best[2], "args": vars(args), "epoch": best[1]}, args.out_dir / "model_best.pt")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    logger.info(f"GEMMA_READOUT_DONE -> {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
