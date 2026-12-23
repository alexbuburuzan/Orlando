"""Zero-shot ASL-Citizen retrieval through the next-token glossing decoder of train_glossing.py.

Nothing is fit or selected on ASL-Citizen. Each video is read as the glossing features read a BOBSL window: 81 frames
of the matted 2x-BiT cutout spread evenly over the video (aslcitizen_native.CutoutVideos), VAE-encoded alone into 11
latents, the frozen DiT of the glossing store (its LoRA, clean input, AdaLN sigma, all 48 blocks, grid 4) and the
store's PCA (fit on BOBSL glossing windows).

`encode` stores the video's features, fp16 [L, 11, 4, 4, 512] per video, in chunks <out>/chunk<shard>of<n>_<k>.pt
(resumable).

`score` reads the decoder at the position that predicts the clause's gloss word, as the gloss probes are read at
their query: the last decoder layer's cross-attention output there (`xattn`, the analogue of the probe's attention
output) and the final normalised hidden state (`hidden`, what the word head reads). The prefix is either
`[VISUAL] 0 80` (`given`: the sign spans the clip) or `[VISUAL] s e` with s, e the decoder's own greedy frames
(`free`). Ranking is aslcitizen_mix.rank: the test participants' videos against the gallery (train split), with and
without a channel z-score from gallery statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_common import read_splits
from aslcitizen_mix import rank
from aslcitizen_native import CutoutVideos

from ltx_trainer import logger
from ltx_trainer.readout.glossing import MAX_FRAME, VISUAL, GlossingDecoder, GlossTokenizer, GrammarState, masked_logits

NUM_FRAMES = 81


def store_args(store: Path) -> tuple[argparse.Namespace, dict]:
    """The glossing store's extraction settings (from its pca.pt) and the PCA itself."""
    pca = torch.load(store / "pca.pt", map_location="cpu", weights_only=False)
    a = pca["args"]
    path = lambda k: Path(a[k]) if a.get(k, "None") != "None" else None  # noqa: E731
    args = argparse.Namespace(
        config=Path(a["config"]), lora=path("lora"), extra_lora=path("extra_lora"), quantization=a["quantization"],
        sigma=float(a["sigma"]), cond_sigma=None if a["cond_sigma"] == "None" else float(a["cond_sigma"]),
        blocks=pca["blocks"], grid=int(a["grid"]), caption_cache=Path(a["caption_cache"]),
    )  # fmt: skip
    return args, pca


def encode(args: argparse.Namespace) -> None:
    from glossing_features import WindowEncoder  # noqa: PLC0415

    rows = read_splits(args.root, args.splits.split(","), args.glosses)[args.shard :: args.nshards]
    chunks = [rows[i : i + args.chunk] for i in range(0, len(rows), args.chunk)]
    path = lambda k: args.out / f"chunk{args.shard}of{args.nshards}_{k:03d}.pt"  # noqa: E731
    todo = [k for k in range(len(chunks)) if not path(k).is_file()]
    logger.info(f"shard {args.shard}/{args.nshards}: {len(rows)} videos, {len(todo)}/{len(chunks)} chunks to encode")
    if not todo:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    enc_args, pca = store_args(args.store)
    encoder = WindowEncoder(enc_args, device)
    mu, sd, v = (pca[k].to(device).float() for k in ("mu", "sd", "v"))
    for k in todo:
        videos = CutoutVideos(args.cutouts, chunks[k], NUM_FRAMES, 512, "even")
        loader = DataLoader(videos, batch_size=None, num_workers=args.workers, prefetch_factor=4)
        kept, out, failed = [], [], 0
        for i, video, _ in loader:
            if video is None:
                failed += 1
                continue
            x = encoder(["v"], video.permute(1, 2, 3, 0)[None]).to(device).float()[0]  # [L, 11, G, G, D]
            x = (x - mu.view(-1, 1, 1, 1, mu.shape[-1])) / sd.view(-1, 1, 1, 1, sd.shape[-1])
            out.append(torch.einsum("lfhwd,lde->lfhwe", x, v).half().cpu())
            kept.append(chunks[k][i])
        logger.info(f"chunk {k + 1}/{len(chunks)}: {len(kept)} videos, {failed} failed to decode")
        if not kept:
            continue
        tmp = path(k).with_suffix(".tmp")
        torch.save({"rows": kept, "feats": torch.stack(out)}, tmp)
        tmp.replace(path(k))
    logger.info(f"GLOSSING_ENCODE_DONE dit {encoder.dit_seconds / max(encoder.n, 1):.2f} s/clip")


def load_decoder(path: Path, device: torch.device) -> tuple[GlossingDecoder, GlossTokenizer]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tok, a, state = GlossTokenizer(ck["words"]), ck["args"], ck["model"]
    num_blocks, dim, width = state["memory.proj"].shape
    model = GlossingDecoder(
        tok.size, dim, num_blocks, width=width, enc_layers=a["enc_layers"], dec_layers=a["dec_layers"],
        frames=state["memory.frame_pos"].shape[1], cells=state["memory.cell_pos"].shape[2], dropout=a["dropout"],
    )  # fmt: skip
    model.load_state_dict(state)
    return model.to(device).eval(), tok


@torch.no_grad()
def word_slot(model: GlossingDecoder, mem: Tensor, prefix: Tensor) -> dict[str, Tensor]:
    """The decoder at the last prefix position (the one that predicts the word): cross-attention output of the last
    layer and the final normalised hidden state, [B, W] each."""
    got = {}
    hooks = [
        model.decoder.layers[-1].multihead_attn.register_forward_hook(lambda m, i, o: got.__setitem__("xattn", o[0])),  # noqa: ARG005
        model.out_norm.register_forward_hook(lambda m, i, o: got.__setitem__("hidden", o)),  # noqa: ARG005
    ]
    try:
        model.decode(mem, prefix)
    finally:
        for h in hooks:
            h.remove()
    return {k: t[:, -1].float() for k, t in got.items()}


@torch.no_grad()
def embeddings(model: GlossingDecoder, tok: GlossTokenizer, feats: Tensor) -> dict[str, Tensor]:
    mem = model.encode(feats)
    b, dev = feats.shape[0], feats.device
    given = torch.tensor([VISUAL, tok.frame(0), tok.frame(MAX_FRAME)], device=dev).expand(b, 3)
    seq = torch.full((b, 1), VISUAL, dtype=torch.long, device=dev)
    state = GrammarState(tok, b, dev, max_signs=1)
    state.step(seq[:, 0])
    for _ in range(2):  # the decoder's own start and end frame
        nxt = masked_logits(model.decode(mem, seq)[:, -1], state.allowed()).argmax(-1)
        seq = torch.cat([seq, nxt[:, None]], 1)
        state.step(nxt)
    out = {f"given/{k}": v for k, v in word_slot(model, mem, given).items()}
    out |= {f"free/{k}": v for k, v in word_slot(model, mem, seq).items()}
    out["free/span"] = (seq[:, 2] - seq[:, 1]).float()[:, None]
    return out


def score(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_decoder(args.model, device)
    rows: list[dict] = []
    acc: dict[str, list[Tensor]] = {}
    files = sorted(args.out.glob("chunk*.pt"))
    for fi, path in enumerate(files):
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        rows += chunk["rows"]
        for s in range(0, len(chunk["rows"]), args.batch):
            for k, v in embeddings(model, tok, chunk["feats"][s : s + args.batch].to(device).float()).items():
                acc.setdefault(k, []).append(v.cpu())
        logger.info(f"read chunk {fi + 1}/{len(files)} ({len(rows)} videos)")

    gal = torch.tensor([r["split"] == "train" for r in rows])
    classes = sorted({r["gloss"] for r, g in zip(rows, gal.tolist(), strict=True) if g})
    cid = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cid.get(r["gloss"], -1) for r in rows])
    test = torch.tensor([r["split"] == "test" for r in rows]) & (y >= 0)
    people = sorted({r["participant"] for r in rows})
    part = torch.tensor([people.index(r["participant"]) for r in rows])
    logger.info(f"{len(rows)} videos: gallery {int(gal.sum())}, queries {int(test.sum())}, {len(classes)} glosses")

    span = torch.cat(acc.pop("free/span"))[:, 0]
    results = {"model": str(args.model), "videos": len(rows), "gallery": int(gal.sum()), "queries": int(test.sum()),
               "classes": len(classes), "free_span_frames_median": float(span.median())}  # fmt: skip
    for name in sorted(acc):
        emb = torch.cat(acc[name])
        for norm in ["none", "gallery"]:
            res = rank(emb, y, gal, test, part, len(classes), norm)
            results[f"{name}/{norm}"] = res
            logger.info(f"{name}/{norm}: R@1 {res['R@1']:.1f} R@5 {res['R@5']:.1f} DCG {res['DCG']:.1f} "
                        f"participant-NN {res['participant_nn']:.1f}")  # fmt: skip
    out = args.out / f"scores_{args.model.parent.name}.json"
    out.write_text(json.dumps(results, indent=1))
    logger.info(f"GLOSSING_SCORE_DONE -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("encode", "score"))
    ap.add_argument("--root", type=Path, required=True, help="the unzipped ASL_Citizen directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--store", type=Path, default=Path("outputs/readout/glossing/feats_v1"), help="holds pca.pt")
    ap.add_argument("--model", type=Path, default=Path("outputs/readout/glossing/v1_mix_e8/model.pt"))
    ap.add_argument("--cutouts", type=Path, required=True, help="aslcitizen_cutout.py directory (matted, 2x BiT)")
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--glosses", type=Path, help="restrict to the glosses listed one per line")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    encode(args) if args.stage == "encode" else score(args)


if __name__ == "__main__":
    main()
