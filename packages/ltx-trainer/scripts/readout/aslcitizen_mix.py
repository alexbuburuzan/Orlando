"""Zero-shot ASL-Citizen retrieval through the BOBSL gloss200 block-mix probes of block_sweep_probe.py.

Nothing is fit or selected on ASL-Citizen. Each video is read as aslcitizen_native.py reads it (64 frames: the matted
2x-BiT cutout with `--cutouts`, else the raw video) and goes through the exact backbone of a block_sweep_probe run
(its args.json: LoRA, input sigma, AdaLN sigma, every block, grid 4) and that run's PCA (pca.pt, fit on BOBSL).

`encode` stores the video's features through the run's PCA, fp16 [L, 8, 4, 4, 512] per video, in chunks
<out>/chunk<shard>of<n>_<k>.pt (resumable).

`score` reads each BOBSL probe as an embedding (the query's attention output, before the BSL classifier) and ranks
the test participants' videos against the gallery (train split) with the ASL-Citizen protocol
(aslcitizen_retrieval.retrieve), with and without a channel z-score from gallery statistics (`rank`), plus the share
of videos whose nearest other video is by the same participant (`participant_nn`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_common import read_splits
from aslcitizen_diag import knn_participant
from aslcitizen_native import CutoutVideos, Videos
from aslcitizen_retrieval import retrieve

from ltx_trainer import logger
from ltx_trainer.readout.probes import MultiBlockAttentiveProbe, TemporalAttentiveProbe


def run_args(run: Path) -> argparse.Namespace:
    a = json.loads((run / "args.json").read_text())
    return argparse.Namespace(**{**a, "config": Path(a["config"]), "lora": a["lora"] and Path(a["lora"]),
                                 "extra_lora": a.get("extra_lora") and Path(a["extra_lora"]),
                                 "caption_cache": Path(a["caption_cache"]), "candidates": False})  # fmt: skip


def load_pca(run: Path, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    p = torch.load(run / "pca.pt", map_location=device)
    return tuple(t.float() for t in p["out"])  # mu, sd [L, D]; V [L, D, d]


def project(x: Tensor, pca: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    """[L, F, G, G, D] -> [L, F, G, G, d], as block_sweep_probe's project."""
    mu, sd, v = pca
    x = (x.float() - mu.view(-1, 1, 1, 1, mu.shape[-1])) / sd.view(-1, 1, 1, 1, sd.shape[-1])
    return torch.einsum("lfhwd,lde->lfhwe", x, v).half()


def encode(args: argparse.Namespace) -> None:
    from block_sweep_probe import BlockBackbone  # noqa: PLC0415

    rows = read_splits(args.root, args.splits.split(","), args.glosses)[args.shard :: args.nshards]
    chunks = [rows[i : i + args.chunk] for i in range(0, len(rows), args.chunk)]
    path = lambda k: args.out / f"chunk{args.shard}of{args.nshards}_{k:03d}.pt"  # noqa: E731
    todo = [k for k in range(len(chunks)) if not path(k).is_file()]
    logger.info(f"shard {args.shard}/{args.nshards}: {len(rows)} videos, {len(todo)}/{len(chunks)} chunks to encode")
    if not todo:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    backbone = BlockBackbone(run_args(args.full_run), None, device)
    pca_full = load_pca(args.full_run, device)
    for k in todo:
        videos = (
            CutoutVideos(args.cutouts, chunks[k], 64, 512, args.clock)
            if args.cutouts is not None
            else Videos(args.root, chunks[k], 64, 512, "centre", args.trim)
        )
        loader = DataLoader(videos, batch_size=None, num_workers=args.workers, prefetch_factor=4)
        kept, out, failed = [], [], 0
        for i, video, _ in loader:
            if video is None:
                failed += 1
                continue
            frames = video.permute(1, 2, 3, 0)[None]  # [1, 64, H, W, 3] uint8
            full = backbone(["v"], frames)["out"][0].to(device)  # [L, 8, 4, 4, 4096]
            out.append(project(full, pca_full).cpu())
            kept.append(chunks[k][i])
        logger.info(f"chunk {k + 1}/{len(chunks)}: {len(kept)} videos, {failed} failed to decode")
        if not kept:
            continue
        tmp = path(k).with_suffix(".tmp")
        torch.save({"rows": kept, "full": torch.stack(out)}, tmp)
        tmp.replace(path(k))
    logger.info(f"MIX_ENCODE_DONE {backbone.timing()}")


def load_probe(run: Path, name: str, device: torch.device) -> tuple[nn.Module, int | None]:
    """`out/all_mix_norm_fast` or a single block's `out/b30` from the run's probes.pt, in eval mode (BOBSL channel
    statistics frozen), with that block's index into the stored features (None for a mix)."""
    a = json.loads((run / "args.json").read_text())
    state = torch.load(run / "probes.pt", map_location=device)[name]
    n_out = state["mlp.3.bias"].numel()
    if "/all_" in name:
        mode = name.split("/all_")[1].removesuffix("_fast").removesuffix("_init")
        probe, block = MultiBlockAttentiveProbe(a["pca_out"], n_out, len(a["blocks"]), mode=mode,
                                                frame_tokens=a["grid"] ** 2), None  # fmt: skip
    else:
        probe = TemporalAttentiveProbe(a["pca_out"], n_out, max_frames=8, frame_tokens=a["grid"] ** 2, token_norm=False)
        block = a["blocks"].index(int(name.rsplit("/b", 1)[1]))
    probe.load_state_dict(state)
    return probe.to(device).eval(), block


@torch.no_grad()
def probe_embedding(probe: nn.Module, x: Tensor) -> Tensor:
    """[B, (L,) F, G, G, d] -> [B, d]: the probe query's attention output, before the BSL classifier."""
    got = {}
    hook = probe.attn.register_forward_hook(lambda m, i, o: got.__setitem__("attn", o[0][:, 0].float()))  # noqa: ARG005
    try:
        probe(x.float())
    finally:
        hook.remove()
    return got["attn"]


def rank(emb: Tensor, y: Tensor, gal: Tensor, test: Tensor, part: Tensor, n_cls: int, norm: str) -> dict:
    """Cosine retrieval after `norm`: none | gallery (channel z-score with gallery statistics, label-free)."""
    e = emb.float()
    if norm == "gallery":
        e = (e - e[gal].mean(0)) / e[gal].std(0).clamp_min(1e-6)
    e = F.normalize(e, dim=-1)
    out = retrieve(e[test], y[test], e[gal], y[gal], n_cls)
    out["participant_nn"] = knn_participant(e, part)
    return out


def score(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(args.out.glob("chunk*.pt"))
    saved = torch.load(args.full_run / "probes.pt", map_location="cpu").keys()
    names = [n for n in args.probes.split(",") if n in saved]  # mix-only runs lack the *_init probe
    probes = {n: load_probe(args.full_run, n, device) for n in names}
    out_name = args.scores_name
    rows: list[dict] = []
    acc: dict[str, list[Tensor]] = {}

    def add(key: str, v: Tensor) -> None:
        acc.setdefault(key, []).append(v.cpu())

    for fi, path in enumerate(files):
        chunk = torch.load(path, map_location="cpu", weights_only=False)
        rows += chunk["rows"]
        for s in range(0, len(chunk["rows"]), args.batch):
            x = chunk["full"][s : s + args.batch].to(device)
            for name in names:
                probe, block = probes[name]
                add(f"probe/full/{name}/attn", probe_embedding(probe, x if block is None else x[:, block]))
        logger.info(f"read chunk {fi + 1}/{len(files)} ({len(rows)} videos)")

    gal = torch.tensor([r["split"] == "train" for r in rows])
    classes = sorted({r["gloss"] for r, g in zip(rows, gal.tolist(), strict=True) if g})
    cid = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([cid.get(r["gloss"], -1) for r in rows])
    test = torch.tensor([r["split"] == "test" for r in rows]) & (y >= 0)
    people = sorted({r["participant"] for r in rows})
    part = torch.tensor([people.index(r["participant"]) for r in rows])
    logger.info(f"{len(rows)} videos: gallery {int(gal.sum())}, queries {int(test.sum())}, {len(classes)} glosses")

    results = {"videos": len(rows), "gallery": int(gal.sum()), "queries": int(test.sum()), "classes": len(classes)}
    for name in sorted(acc):
        emb = torch.cat(acc[name])
        for norm in ["none", "gallery"]:
            res = rank(emb, y, gal, test, part, len(classes), norm)
            results[f"{name}/{norm}"] = res
            logger.info(f"{name}/{norm}: R@1 {res['R@1']:.1f} R@5 {res['R@5']:.1f} DCG {res['DCG']:.1f} "
                        f"participant-NN {res['participant_nn']:.1f}")  # fmt: skip
        (args.out / out_name).write_text(json.dumps(results, indent=1))
    logger.info(f"MIX_SCORE_DONE -> {args.out / out_name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("encode", "score"))
    ap.add_argument("--root", type=Path, required=True, help="the unzipped ASL_Citizen directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full-run", type=Path, required=True, help="block_sweep_probe run dir (args.json, pca.pt)")
    ap.add_argument("--probes", default="out/all_mix_norm_fast,out/all_mix_norm_init", help="mixes or single blocks")
    ap.add_argument("--scores-name", default="scores.json")
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--glosses", type=Path, help="restrict to the glosses listed one per line")
    ap.add_argument("--cutouts", type=Path, default=None, help="aslcitizen_cutout.py directory (matted, 2x BiT)")
    ap.add_argument("--clock", default="even", help="cutouts: even | centre | native")
    ap.add_argument("--trim", action="store_true", help="raw video: frames over the motion span only")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    encode(args) if args.stage == "encode" else score(args)


if __name__ == "__main__":
    main()
