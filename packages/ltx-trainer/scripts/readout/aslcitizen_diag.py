"""Training-free diagnostics of ASL-Citizen features: what does cosine similarity actually encode?

For a cells directory ([N, 8, 4, 4, D], aslcitizen_native.py) or a SignMatch shard ([N, 512]) it scores, on the
gallery-vs-test retrieval protocol: gloss retrieval, participant retrieval (does the nearest neighbour share the
signer?), gloss retrieval after each participant's mean is subtracted (the appearance confound removed
transductively), and gloss retrieval from each latent frame alone (where in the clip the sign lives).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_retrieval import retrieve

from ltx_trainer import logger


def load_cells(src: Path) -> tuple[list[dict], torch.Tensor]:
    rows, cells = [], []
    for f in sorted(src.glob("shard*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        rows += d["rows"]
        cells.append(d["cells"] if "cells" in d else d["emb"].reshape(len(d["rows"]), 1, 1, 1, -1))
    return rows, torch.cat(cells)


def knn_participant(x: torch.Tensor, part: torch.Tensor, chunk: int = 1024) -> float:
    """Share of videos whose nearest other video (cosine) is by the same participant."""
    x = F.normalize(x.cuda().half(), dim=-1)
    hits = 0
    for s in range(0, len(x), chunk):
        sim = x[s : s + chunk] @ x.T
        sim[torch.arange(len(sim)), torch.arange(s, s + len(sim))] = -2
        hits += (part[sim.argmax(1).cpu()] == part[s : s + len(sim)]).sum().item()
    return 100 * hits / len(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path, help="cells directory or SignMatch shard directory")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows, cells = load_cells(args.src)
    gal = torch.tensor([r["split"] == "train" for r in rows])
    classes = sorted({r["gloss"] for r, g in zip(rows, gal.tolist(), strict=True) if g})
    cid = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cid.get(r["gloss"], -1) for r in rows])
    qry = torch.tensor([r["split"] == "test" for r in rows]) & (y >= 0)
    parts = sorted({r["participant"] for r in rows})
    part = torch.tensor([parts.index(r["participant"]) for r in rows])
    logger.info(f"{args.src.name}: cells {tuple(cells.shape)}, {len(classes)} classes, {len(parts)} participants")
    res = {"source": str(args.src), "classes": len(classes), "gallery": int(gal.sum()), "queries": int(qry.sum())}

    def score(name: str, e: torch.Tensor, std: bool = True) -> None:
        if std:
            e = (e - e[gal].mean(0)) / e[gal].std(0).clamp_min(1e-6)
        v = F.normalize(e, dim=-1)
        res[name] = retrieve(v[qry], y[qry], v[gal], y[gal], len(classes))
        res[name]["participant_nn"] = knn_participant(v, part)
        logger.info(
            f"  {name:28s} R@1 {res[name]['R@1']:5.1f} R@5 {res[name]['R@5']:5.1f} DCG {res[name]['DCG']:5.1f}"
            f"  participant-NN {res[name]['participant_nn']:5.1f}%"
        )

    grid = cells.float().mean(1).flatten(1)  # time averaged, cells concatenated
    time = cells.float().mean((2, 3)).flatten(1)  # cells averaged, frames concatenated
    mean = cells.float().mean((1, 2, 3))
    score("grid/std", grid)
    score("time/std", time)
    score("mean/std", mean)
    score("grid/raw", grid, std=False)
    # participant-centred: subtract each participant's own mean (transductive on the test side)
    for name, e in (("grid", grid), ("time", time), ("mean", mean)):
        c = e.clone()
        for p in range(len(parts)):
            m = part == p
            c[m] -= e[m].mean(0)
        score(f"{name}/partcentred", c)
    # per latent frame alone (time pooling: cells averaged within the frame)
    if cells.shape[1] > 1:
        for t in range(cells.shape[1]):
            score(f"frame{t}/mean/std", cells[:, t].float().mean((1, 2)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    logger.info("DIAG_DONE")


if __name__ == "__main__":
    main()
