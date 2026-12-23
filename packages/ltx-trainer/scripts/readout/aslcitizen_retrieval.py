"""ASL-Citizen dictionary retrieval, scored like its reference test_features.py.

Gallery = train videos, queries = test videos; a gloss scores its best gallery video by cosine, and DCG / MRR / R@K
come from the rank of the query's gloss (all x100). `--standardize` z-scores channels with gallery statistics first.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def load(paths: list[Path]) -> tuple[list[dict], torch.Tensor]:
    rows, emb = [], []
    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=False)
        rows += d["rows"]
        emb.append(d["emb"].float())
    return rows, torch.cat(emb)


def retrieve(
    q: torch.Tensor, qy: torch.Tensor, g: torch.Tensor, gy: torch.Tensor, n_cls: int, chunk: int = 1024
) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.float16 if dev == "cuda" else torch.float32
    g, gy, qy = g.to(dev, dt), gy.to(dev), qy.to(dev)
    ranks = []
    for s in range(0, len(q), chunk):
        sim = (q[s : s + chunk].to(dev, dt) @ g.T).float()
        per = torch.full((len(sim), n_cls), float("-inf"), device=dev).scatter_reduce(
            1, gy.expand(len(sim), -1), sim, reduce="amax"
        )
        true = per.gather(1, qy[s : s + chunk, None])
        ranks.append(1 + (per > true).sum(1))
    r = torch.cat(ranks).double()
    out = {"queries": len(r), "classes": n_cls, "DCG": (1 / torch.log2(r + 1)).mean().item() * 100}
    out["MRR"] = (1 / r).mean().item() * 100
    out |= {f"R@{k}": (r <= k).double().mean().item() * 100 for k in (1, 5, 10)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+", type=Path, help="shard .pt files or directories of them")
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    files = [f for p in args.inputs for f in (sorted(p.glob("shard*.pt")) if p.is_dir() else [p])]
    rows, emb = load(files)
    gal = torch.tensor([r["split"] == "train" for r in rows])
    qry = torch.tensor([r["split"] == "test" for r in rows])
    classes = sorted({r["gloss"] for r, g in zip(rows, gal.tolist(), strict=True) if g})
    cid = {c: i for i, c in enumerate(classes)}
    keep_q = qry & torch.tensor([r["gloss"] in cid for r in rows])
    y = torch.tensor([cid.get(r["gloss"], -1) for r in rows])
    if not keep_q.any():
        raise SystemExit("no test query has its gloss in the gallery")
    if args.standardize:
        mu, sd = emb[gal].mean(0), emb[gal].std(0).clamp_min(1e-6)
        emb = (emb - mu) / sd
    emb = F.normalize(emb, dim=-1)
    res = retrieve(emb[keep_q], y[keep_q], emb[gal], y[gal], len(classes))
    res = {"files": len(files), "gallery": int(gal.sum()), "dropped_queries": int((qry & ~keep_q).sum())} | res
    print(json.dumps(res, indent=1))  # noqa: T201
    if args.out:
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
