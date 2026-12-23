"""Cross-video gloss retrieval on the BOBSL gloss200 val clips, read through the next-token glossing decoder.

Uses only what the glossing run already has: the 3,200 gloss200 val clips (200 seen + 200 unseen glosses x 8) are test
windows of the glossing set, so their DiT features are in the glossing store. Each clip is embedded at the decoder
position that predicts the gloss word (aslcitizen_glossing.word_slot: last-layer cross-attention output `xattn`,
final hidden state `hidden`), with the prefix `[VISUAL] s e` of the clip's gloss200 sign (`true`, its spotted frames)
or `[VISUAL] 0 80` (`window`); the sign and its frames are the gloss200 clip's own (`gloss_meta.json`).
References without the decoder's attention: the decoder's own block-mix memory and the
raw block-30 tokens, each averaged over the sign's latents and cells (`mem`, `b30`).

Retrieval is leave-one-out within each set: every clip queries the other clips of its set; clips by its signer
(`--exclude signer`, the default, BOBSL verified signer ids) or only its own video (`--exclude video`) leave the
gallery; positives are the remaining clips of the same gloss (queries without one are skipped). R@1 / R@5 and mAP, with
no normalisation or a channel z-score over the set (label-free).

    python glossing_retrieval.py --model outputs/readout/glossing/v1_mix_e8/model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_glossing import load_decoder, word_slot
from train_glossing import FeatureStore

from ltx_trainer import logger
from ltx_trainer.readout.glossing import MAX_FRAME, VISUAL

B30 = 30
SIGNERS = Path("data/BOBSL/identities/episode2signer_verified.txt")


GLOSS200_META = [Path(f"data/subsets/gloss200_{k}/gloss_meta.json") for k in ("seen", "unseen")]


def gloss200_signs() -> dict[str, dict]:
    """Clip path -> its gloss200 target {label, start, end} (caption frames 0..80), as the gloss probes label it."""
    out = {}
    for p in GLOSS200_META:
        for path, (label, start, end, *_) in json.loads(p.read_text()).items():
            out[path] = {"label": label, "start": int(start), "end": int(end)}
    return out


def latent_span(s: dict) -> slice:
    """Latents covering frames s..e: latent 0 is frame 0, latent k covers frames 8(k-1)+1..8k."""
    return slice((s["start"] + 7) // 8, (s["end"] + 7) // 8 + 1)


@torch.no_grad()
def embed(model, tok, feats: Tensor, signs: list[dict]) -> dict[str, Tensor]:  # noqa: ANN001
    mem = model.encode(feats)  # [B, F*G*G, W]
    b, dev = len(signs), feats.device
    out = {}
    for name, frames in [("true", [(s["start"], s["end"]) for s in signs]), ("window", [(0, MAX_FRAME)] * b)]:
        pre = torch.tensor([[VISUAL, tok.frame(s), tok.frame(e)] for s, e in frames], device=dev)
        out |= {f"{name}/{k}": v for k, v in word_slot(model, mem, pre).items()}
    f = feats.shape[2]
    mem = mem.view(b, f, -1, mem.shape[-1])
    out["mem"] = torch.stack([mem[i, latent_span(s)].mean((0, 1)) for i, s in enumerate(signs)])
    out["b30"] = torch.stack([feats[i, B30, latent_span(s)].mean((0, 1, 2)) for i, s in enumerate(signs)])
    return {k: v.float().cpu() for k, v in out.items()}


def loo(emb: Tensor, y: Tensor, video: Tensor, norm: str) -> dict:
    e = emb.float()
    if norm == "set":
        e = (e - e.mean(0)) / e.std(0).clamp_min(1e-6)
    e = F.normalize(e, dim=-1)
    sim = e @ e.T
    sim[video[:, None] == video[None, :]] = float("-inf")  # own video, self included
    pos = (y[:, None] == y[None, :]) & (video[:, None] != video[None, :])
    keep = pos.any(1)
    sim, pos = sim[keep], pos[keep]
    order = sim.argsort(1, descending=True)
    hit = pos.gather(1, order).float()
    valid = torch.isfinite(sim.gather(1, order))
    hit = hit * valid
    prec = hit.cumsum(1) / torch.arange(1, hit.shape[1] + 1)
    ap = (prec * hit).sum(1) / hit.sum(1)
    return {"queries": int(keep.sum()), "R@1": 100 * hit[:, 0].mean().item(),
            "R@5": 100 * (hit[:, :5].sum(1) > 0).float().mean().item(), "mAP": 100 * ap.mean().item(),
            "chance_R@1": 100 * (pos.sum(1).float() / valid.sum(1)).mean().item()}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, default=Path("outputs/readout/glossing/v1_mix_e8/model.pt"))
    ap.add_argument("--set-dir", type=Path, default=Path("data/subsets/glossing_v1"))
    ap.add_argument("--store", type=Path, default=Path("outputs/readout/glossing/feats_v1"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--exclude", choices=("video", "signer"), default="signer", help="gallery items removed per query")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_decoder(args.model, device)
    store = FeatureStore(args.store / "generic")
    with (args.set_dir / "test.jsonl").open() as f:
        rows = [r for r in map(json.loads, f) if "gloss200" in r]
    meta = gloss200_signs()
    signs = [meta[r["path"]] for r in rows]
    assert all(s["label"] == r["gloss200"]["label"] for s, r in zip(signs, rows, strict=True))
    acc: dict[str, list[Tensor]] = {}
    for s in range(0, len(rows), args.batch):
        x = (
            torch.stack([torch.from_numpy(store[r["path"]].copy()) for r in rows[s : s + args.batch]])
            .to(device)
            .float()
        )
        for k, v in embed(model, tok, x, signs[s : s + args.batch]).items():
            acc.setdefault(k, []).append(v)
    emb = {k: torch.cat(v) for k, v in acc.items()}

    results = {"model": str(args.model), "exclude": args.exclude}
    signer = dict(ln.strip().split(":") for ln in SIGNERS.read_text().splitlines() if ":" in ln)
    group = [r["video"] if args.exclude == "video" else signer[r["video"]] for r in rows]
    for split in ("seen", "unseen"):
        idx = torch.tensor([i for i, r in enumerate(rows) if r["gloss200"]["set"] == split])
        labels = sorted({rows[i]["gloss200"]["label"] for i in idx.tolist()})
        groups = sorted({group[i] for i in idx.tolist()})
        y = torch.tensor([labels.index(rows[i]["gloss200"]["label"]) for i in idx.tolist()])
        vid = torch.tensor([groups.index(group[i]) for i in idx.tolist()])
        for name in sorted(emb):
            for norm in ("none", "set"):
                res = loo(emb[name][idx], y, vid, norm)
                results[f"{split}/{name}/{norm}"] = res
                logger.info(f"{split} {name:14s} {norm:4s}: R@1 {res['R@1']:5.1f} R@5 {res['R@5']:5.1f} "
                            f"mAP {res['mAP']:5.1f} ({res['queries']} q, chance {res['chance_R@1']:.2f})")  # fmt: skip
    out = args.model.parent / f"retrieval_gloss200_{args.exclude}.json"
    out.write_text(json.dumps(results, indent=1))
    logger.info(f"-> {out}")


if __name__ == "__main__":
    main()
