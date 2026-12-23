"""Gloss readout from the text cross-attention maps: where the video tokens attend on the caption context.

Same native-window protocol as block_sweep_probe.py. Per clip and block the exact cross-attention probabilities
(queries `xq` against keys `xk`, no mask: the connector replaces padding by registers) are reduced to a token map
(head-mean, grid4-pooled video tokens x 1024 context positions) and head maps (mean / max over video tokens per
head). Probes: per block on the token map, on its caption positions only, on its register positions only, an MLP
on the head map, and the multi-block mix / attend. `--candidates` scores every vocabulary caption on the val clips
by the attention mass its word tokens receive and by the log-partition change against the generic caption.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch import Tensor, nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_sweep_probe import CANDIDATE_TEMPLATE, caption_word, grid_pool, zero_shot_tables
from native_gloss_probe import LTXBackbone, window_frames
from signmatch_eval import near_duplicate_clusters
from train_gloss_probe import DEFAULT_PAIRS, rank_metrics, read_clip_list, warmup_cosine

from ltx_trainer import logger
from ltx_trainer.readout.features import DEFAULT_CAPTION, DiTFeatureExtractor, load_run_config, resolve_path
from ltx_trainer.readout.gloss_targets import GlossStore, LabelIndex
from ltx_trainer.readout.probes import FeatureNorm, MultiBlockAttentiveProbe, TemporalAttentiveProbe
from ltx_trainer.readout.sources import find_cutout, load_cutout

ZS_KINDS = ("mass_mean", "mass_max", "lse_mean", "lse_max")


class XAttnBackbone:
    """VAE + DiT hooked at the cross-attention queries and keys; attention maps and candidate scores per block."""

    def __init__(self, args: argparse.Namespace, labels: LabelIndex, device: torch.device) -> None:
        from ltx_trainer.model_loader import load_video_vae_encoder  # noqa: PLC0415

        cfg = load_run_config(args.config)
        self.vae = load_video_vae_encoder(resolve_path(cfg["model"]["video_vae_path"]), device=device)
        self.device, self.blocks, self.zs_blocks = device, args.blocks, args.zs_blocks
        self.dit = DiTFeatureExtractor(
            args.config, lora_path=args.lora, layers=self.blocks, quantization=args.quantization, device=device,
            keyframe=False, taps=("xq", "xk"),
        )  # fmt: skip
        self.sigma, self.cond_sigma, self.zs_chunk = args.sigma, args.cond_sigma, args.zs_chunk
        self.words = [caption_word(label) for label in labels.labels] if args.candidates else []
        texts = [DEFAULT_CAPTION] + [args.candidate_template.format(word=w) for w in self.words]
        t0 = time.time()
        embs = self.dit.encode_captions(texts)
        logger.info(f"encoded {len(texts)} captions in {time.time() - t0:.0f}s")
        self.generic, self._cand = embs[0], embs[1:]
        self.dit.caption = self.generic
        self.n_cap = int(self.generic.mask.sum())
        self.cap_tokens = [DEFAULT_CAPTION[s:e] for s, e in self.generic.offsets[: self.n_cap]]
        self.keys: Tensor | None = None  # [Lz, C, S, H, dh] every candidate caption's keys at the zs blocks
        self.pos_idx: Tensor | None = None  # [C, n] word token positions, padded
        self.pos_mask: Tensor | None = None
        self.labels = labels
        self.dit_seconds, self.n_clips = 0.0, 0
        logger.info(
            f"blocks {self.blocks}, zs blocks {self.zs_blocks}, sigma {self.sigma}, cond sigma {self.cond_sigma}, "
            f"lora {args.lora}, caption tokens {self.n_cap} of {len(self.generic.mask)}"
        )

    latents = LTXBackbone.latents

    @property
    def heads(self) -> int:
        return self.dit.model.transformer_blocks[0].attn2.heads  # the DiT loads on the first forward

    @staticmethod
    def _prep(frames: Tensor) -> Tensor:
        return torch.cat([frames[:, :1], frames], dim=1)

    def _batch(self, lat: Tensor) -> dict:
        b, _, f, h, w = lat.shape
        full = lambda v: torch.full((b,), v)  # noqa: E731
        meta = {"num_frames": full(f), "height": full(h), "width": full(w), "fps": full(25.0)}
        return {"latents": {"latents": lat, **meta}}

    @torch.inference_mode()
    def build_candidates(self, frames: Tensor, template: str) -> dict:
        words, embs = self.words, self._cand
        positions = []
        for word, emb in zip(words, embs, strict=True):
            start = emb.text.index(f'"{word}"') + 1
            pos = emb.word_positions(start, start + len(word))
            if not pos:
                raise RuntimeError(f"no tokens found for {word!r}")
            positions.append(pos)
        n = max(len(p) for p in positions)
        batch = self._batch(self.latents(self._prep(frames[:1])))
        self.dit.active_taps = {"xk"}
        keys, t0 = [], time.time()
        for emb in embs:
            self.dit.caption = emb
            feats = self.dit.extract(batch, self.sigma, names=["cand"], cond_sigma=self.cond_sigma)
            keys.append(torch.stack([feats.context[f"{i}xk"][0] for i in self.zs_blocks]).to(torch.bfloat16).cpu())
        self.dit.caption, self.dit.active_taps = self.generic, set(self.dit.taps)
        k = torch.stack(keys, dim=1)  # [Lz, C, S, D]
        self.keys = k.reshape(*k.shape[:3], self.heads, -1).contiguous()
        self.pos_idx = torch.tensor([p + [p[0]] * (n - len(p)) for p in positions], device=self.device)
        self.pos_mask = torch.tensor([[j < len(p) for j in range(n)] for p in positions], device=self.device)
        logger.info(f"candidate keys {tuple(self.keys.shape)} in {time.time() - t0:.0f}s; word tokens up to {n}")
        return {"words": words, "positions": positions, "template": template, "caption_tokens": self.cap_tokens}

    @torch.inference_mode()
    def zero_shot(self, lz: int, q: Tensor, lse_g: Tensor) -> Tensor:
        """[B, T, H, dh] queries vs every candidate's keys at one block -> [B, 4, H, C] scores."""
        b, t, h, dh = q.shape
        kz = self.keys[lz].to(self.device, non_blocking=True)
        n = self.pos_idx.shape[1]
        out = []
        for c0 in range(0, kz.shape[0], self.zs_chunk):
            kc = kz[c0 : c0 + self.zs_chunk]
            c = kc.shape[0]
            lg = (torch.einsum("bthd,cshd->bchts", q, kc) * dh**-0.5).float()  # [B, c, H, T, S]
            lse_all = lg.logsumexp(-1)  # [B, c, H, T]
            idx = self.pos_idx[c0 : c0 + c].view(1, c, 1, 1, n).expand(b, c, h, t, n)
            g = lg.gather(-1, idx).masked_fill(~self.pos_mask[c0 : c0 + c].view(1, c, 1, 1, n), float("-inf"))
            mass = (g.logsumexp(-1) - lse_all).exp()  # [B, c, H, T] attention mass on the word's tokens
            delta = lse_all - lse_g.unsqueeze(1)
            out.append(torch.stack([mass.mean(-1), mass.amax(-1), delta.mean(-1), delta.amax(-1)], 1))  # [B,4,c,H]
        return torch.cat(out, 2).transpose(2, 3).contiguous()  # [B, 4, H, C]

    @torch.inference_mode()
    def __call__(self, names: list[str], frames: Tensor, want_zs: bool) -> dict[str, Tensor]:
        """[B, 64, H, W, 3] -> tok [B, L, 8, 4, 4, S], head / hmax [B, L, H, S] (x S, fp16), zs [B, 4, Lz, H, C]."""
        lat = self.latents(self._prep(frames))
        b = lat.shape[0]
        feats = self.dit.extract(self._batch(lat), self.sigma, names=names, cond_sigma=self.cond_sigma)
        self.dit_seconds += feats.seconds
        self.n_clips += b
        tok, head, hmax, zs = [], [], [], []
        for i in self.blocks:
            xq = feats.window[f"{i}xq"][:, 1:]
            _, f, hh, ww, _ = xq.shape
            q = xq.reshape(b, -1, self.heads, xq.shape[-1] // self.heads).to(torch.bfloat16)  # [B, T, H, dh]
            k = feats.context[f"{i}xk"]
            s = k.shape[1]
            k = k.reshape(b, s, self.heads, -1).to(torch.bfloat16)
            lg = (torch.einsum("bthd,bshd->bhts", q, k) * q.shape[-1] ** -0.5).float()  # [B, H, T, S]
            lse_g = lg.logsumexp(-1)
            p = (lg - lse_g.unsqueeze(-1)).exp() * s
            head.append(p.mean(2).half().cpu())
            hmax.append(p.amax(2).half().cpu())
            tok.append(grid_pool(p.mean(1).reshape(b, f, hh, ww, s)).half().cpu())
            if want_zs and self.keys is not None and i in self.zs_blocks:
                zs.append(self.zero_shot(self.zs_blocks.index(i), q, lse_g).half().cpu())
            del lg, p
        out = {"tok": torch.stack(tok, 1), "head": torch.stack(head, 1), "hmax": torch.stack(hmax, 1)}
        if zs:
            out["zs"] = torch.stack(zs, 2)
        return out

    def timing(self) -> dict[str, float | str | int]:
        return {
            "gpu": torch.cuda.get_device_name(self.device),
            "clips": self.n_clips,
            "dit_s_per_clip": self.dit_seconds / max(self.n_clips, 1),
        }


class HeadMapProbe(nn.Module):
    """MLP on the flattened per-head attention map [H, S]."""

    def __init__(self, heads: int, positions: int, out_dim: int, width: int = 512) -> None:
        super().__init__()
        self.norm = FeatureNorm(heads * positions)
        self.mlp = nn.Sequential(nn.Linear(heads * positions, width), nn.GELU(), nn.Linear(width, out_dim))

    def forward(self, x: Tensor) -> Tensor:  # [B, H, S] -> [B, out]
        return self.mlp(self.norm(x.flatten(1)))


def position_stats(head: Tensor, y: Tensor, blocks: list[int], n_cap: int, cap_tokens: list[str]) -> dict:
    """Per block: attention mass on caption vs register positions, and which positions separate the classes."""
    x = torch.cat([head[i : i + 256].float().mean(2) for i in range(0, len(head), 256)]) / head.shape[-1]  # [N, L, S]
    out = {}
    classes = y.unique()
    for li, i in enumerate(blocks):
        xi = x[:, li]
        mu = xi.mean(0)
        means = torch.stack([xi[y == c].mean(0) for c in classes])
        between = means.var(0, unbiased=False)
        within = torch.stack([xi[y == c].var(0, unbiased=False) for c in classes]).mean(0)
        f = between / within.clamp_min(1e-12)
        top = f.topk(20).indices.tolist()
        out[str(i)] = {
            "mass_caption": mu[:n_cap].sum().item(),
            "mass_registers": mu[n_cap:].sum().item(),
            "f_share_caption": (f[:n_cap].sum() / f.sum()).item(),
            "top_positions": [
                {"pos": p, "token": cap_tokens[p] if p < n_cap else "<reg>", "f": f[p].item(), "mass": mu[p].item()}
                for p in top
            ],
        }
    return out


def main() -> None:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--lora", type=Path, default=None)
    ap.add_argument("--quantization", default="int8-quanto")
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--cond-sigma", type=float, default=None)
    ap.add_argument("--blocks", default="20,22,24,26,28,30,32,34,36,38,40")
    ap.add_argument("--zs-blocks", default="24,26,28,30,32,34", help="blocks scored against the candidate captions")
    ap.add_argument("--zs-chunk", type=int, default=4, help="candidate captions scored at once")
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--candidate-template", default=CANDIDATE_TEMPLATE)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--meta-cache", type=Path, required=True)
    ap.add_argument("--latent-root", type=Path, required=True)
    ap.add_argument("--train-list", type=Path, required=True)
    ap.add_argument("--val-list", type=Path, required=True)
    ap.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--encode-batch", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.cond_sigma is None:
        args.cond_sigma = args.sigma
    args.blocks = [int(v) for v in args.blocks.split(",")]
    args.zs_blocks = [int(v) for v in args.zs_blocks.split(",")] if args.candidates else []
    if any(b not in args.blocks for b in args.zs_blocks):
        raise SystemExit("--zs-blocks must be a subset of --blocks")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    labels = LabelIndex(args.vocab)
    clusters = near_duplicate_clusters(labels.labels, args.pairs_csv)
    store = GlossStore(args.latent_root, args.meta_cache)
    train = store.usable(sorted(set(read_clip_list(args.train_list))))
    random.Random(args.seed).shuffle(train)
    train = train[: args.limit_train] if args.limit_train else train
    val = [c for c in store.usable(sorted(set(read_clip_list(args.val_list)))) if c not in set(train)]
    val = val[: args.limit_val] if args.limit_val else val
    logger.info(f"train {len(train)} / val {len(val)} clips, {len(labels)} labels")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    (args.out_dir / "args.json").write_text(
        json.dumps({**vars(args), "git": git.stdout.strip()}, default=str, indent=2)
    )

    backbone = XAttnBackbone(args, labels, device)
    all_clips = train + val
    val_set = set(val)
    y_of = {c: labels[store[c].label] for c in all_clips}

    def frames_of(c: str) -> Tensor:
        m = store[c]
        arr = load_cutout(find_cutout(c), num_frames=8 * (m.num_latent - 1) + 1)
        return torch.from_numpy(arr[window_frames(m.centre, m.num_latent)])

    if args.candidates:
        info = backbone.build_candidates(frames_of(train[0]).unsqueeze(0), args.candidate_template)
        (args.out_dir / "candidates.json").write_text(json.dumps(info, indent=1))

    mem: dict[str, dict[str, Tensor]] = {k: {} for k in ("tok", "head", "hmax", "zs")}
    chunk = lambda ids: [ids[i : i + args.encode_batch] for i in range(0, len(ids), args.encode_batch)]  # noqa: E731
    batches = chunk(train) + chunk(val)
    load = lambda ids: torch.stack([frames_of(c) for c in ids])  # noqa: E731
    t0, done = time.time(), 0
    with ThreadPoolExecutor(8) as pool:
        ahead = [pool.submit(load, ids) for ids in batches[:16]]
        for n, ids in enumerate(batches):
            frames = ahead.pop(0).result()
            if n + 16 < len(batches):
                ahead.append(pool.submit(load, batches[n + 16]))
            feats = backbone(ids, frames, want_zs=ids[0] in val_set)
            for k, v in feats.items():
                mem[k].update(zip(ids, v, strict=True))
            done += len(ids)
            if n == 0:
                shapes = {k: tuple(v.shape[1:]) for k, v in feats.items()}
                logger.info(f"window frames {tuple(frames.shape)} -> {shapes}")
            if n % 200 == 0:
                logger.info(f"encoded {done}/{len(all_clips)} {(time.time() - t0) / done:.2f}s/clip")
    wall = time.time() - t0
    timing = {"wall_s_per_clip": wall / max(done, 1), "encode_hours": wall / 3600, **backbone.timing()}
    (args.out_dir / "timing.json").write_text(json.dumps(timing, indent=2))
    logger.info(f"TIMING {json.dumps(timing)}")
    heads, n_cap, cap_tokens = backbone.heads, backbone.n_cap, backbone.cap_tokens
    s_ctx = mem["tok"][all_clips[0]].shape[-1]
    del backbone
    torch.cuda.empty_cache()

    y_val = torch.tensor([y_of[c] for c in val])
    y_train = torch.tensor([y_of[c] for c in train])
    stats = position_stats(torch.stack([mem["head"][c] for c in train]), y_train, args.blocks, n_cap, cap_tokens)
    (args.out_dir / "positions.json").write_text(json.dumps({"caption_tokens": cap_tokens, **stats}, indent=1))
    logger.info(
        "caption mass per block: "
        + " ".join(
            f"b{i}:{stats[str(i)]['mass_caption']:.2f}/F{stats[str(i)]['f_share_caption']:.2f}" for i in args.blocks
        )
    )
    if args.candidates and mem["zs"]:
        z = torch.stack([mem["zs"][c] for c in val]).float()  # [N, 4, Lz, H, C]
        zs = {k: zero_shot_tables(z[:, j], y_val, clusters) for j, k in enumerate(ZS_KINDS)}
        (args.out_dir / "zero_shot.json").write_text(json.dumps({"blocks": args.zs_blocks, **zs}, indent=1))
        logger.info(
            "zero-shot top-1: "
            + " ".join(
                f"{k} all {v['all']['top1']:.4f} best-block {max(v['per_block_top1']):.4f}" for k, v in zs.items()
            )
        )
    mem["zs"].clear()

    n_cls, num_blocks = len(labels), len(args.blocks)
    probes: dict[str, nn.Module] = {}
    for i in args.blocks:
        probes[f"tok/b{i}"] = TemporalAttentiveProbe(s_ctx, n_cls, max_frames=8, frame_tokens=16, token_norm=False)
        probes[f"cap/b{i}"] = TemporalAttentiveProbe(n_cap, n_cls, max_frames=8, frame_tokens=16, token_norm=False)
        probes[f"reg/b{i}"] = TemporalAttentiveProbe(
            s_ctx - n_cap, n_cls, max_frames=8, frame_tokens=16, token_norm=False
        )
        probes[f"head/b{i}"] = HeadMapProbe(heads, s_ctx, n_cls)
    for mode in ("attend", "mix"):
        probes[f"tok/all_{mode}"] = MultiBlockAttentiveProbe(s_ctx, n_cls, num_blocks, mode=mode)
    total_steps = args.epochs * math.ceil(len(train) / args.batch_size)
    opts, scheds = {}, {}
    for name, probe in probes.items():
        probes[name] = probe.to(device)
        opts[name] = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheds[name] = warmup_cosine(opts[name], args.warmup_steps, total_steps)
    logger.info(f"{len(probes)} probes, {sum(p.numel() for m in probes.values() for p in m.parameters()):,} parameters")
    criterion = nn.CrossEntropyLoss()

    def view(name: str, xs: dict[str, Tensor]) -> Tensor:
        src, kind = name.split("/")
        if kind.startswith("all_"):
            return xs["tok"]
        li = args.blocks.index(int(kind[1:]))
        if src == "head":
            return xs["head"][:, li]
        x = xs["tok"][:, li]
        return x if src == "tok" else (x[..., :n_cap] if src == "cap" else x[..., n_cap:])

    def micro_batches(ids: list[str]) -> Iterator[tuple[dict[str, Tensor], Tensor]]:
        for i in range(0, len(ids), args.micro_batch):
            sub = ids[i : i + args.micro_batch]
            xs = {
                k: torch.stack([mem[k][c] for c in sub]).to(device, non_blocking=True).float() for k in ("tok", "head")
            }
            yield xs, torch.tensor([y_of[c] for c in sub], device=device)

    history = []
    for epoch in range(args.epochs):
        order = train[:]
        random.Random(args.seed + epoch).shuffle(order)
        t0, run_loss = time.time(), dict.fromkeys(probes, 0.0)
        for p in probes.values():
            p.train()
        for s in range(0, len(order), args.batch_size):
            ids = order[s : s + args.batch_size]
            for xs, y in micro_batches(ids):
                for name, probe in probes.items():
                    loss = criterion(probe(view(name, xs)), y)
                    (loss * len(y) / len(ids)).backward()
                    run_loss[name] += loss.item() * len(y)
            for name, probe in probes.items():
                nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
                opts[name].step()
                scheds[name].step()
                opts[name].zero_grad(set_to_none=True)
        logits: dict[str, list[Tensor]] = {n: [] for n in probes}
        with torch.no_grad():
            for p in probes.values():
                p.eval()
            for xs, _y in micro_batches(val):
                for name, probe in probes.items():
                    logits[name].append(probe(view(name, xs)).float().cpu())
        row = {
            "epoch": epoch,
            "seconds": time.time() - t0,
            "train_loss": {k: v / len(order) for k, v in run_loss.items()},
            "val": {k: rank_metrics(torch.cat(v), y_val, clusters) for k, v in logits.items()},
        }
        history.append(row)
        best = sorted(((v["top1"], k) for k, v in row["val"].items()), reverse=True)[:5]
        logger.info(
            json.dumps({"epoch": epoch, "s": round(row["seconds"]), "best": [(k, round(t, 4)) for t, k in best]})
        )
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=1))
    final = history[-1]["val"]
    summary = {
        "final_top1": {k: v["top1"] for k, v in final.items()},
        "final": final,
        "per_block": {
            src: {str(i): final[f"{src}/b{i}"]["top1"] for i in args.blocks} for src in ("tok", "cap", "reg", "head")
        },
        "mix_weights": dict(zip(map(str, args.blocks), probes["tok/all_mix"].block_weights().tolist(), strict=True)),
        "caption_tokens": n_cap,
        "context_positions": s_ctx,
        "timing": timing,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    torch.save({k: p.state_dict() for k, p in probes.items()}, args.out_dir / "probes.pt")
    logger.info(f"XATTN_DONE -> {args.out_dir}")


if __name__ == "__main__":
    main()
