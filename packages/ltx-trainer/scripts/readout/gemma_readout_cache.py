"""Cache frozen-Gemma query states for the Gemma next-token readout (train_gemma_readout.py).

The readout adds a video read to Gemma's last-layer state and scores the next caption token with Gemma's own (tied,
soft-capped) LM head, so every Gemma state it needs depends on the caption text alone: this script runs the LTX-2.5
text encoder's Gemma once and keeps, per target token, the final normalised state at the position before it.

Targets are the `[VISUAL]` clause slots of the generator's caption: the gloss word (its tokens plus the token holding
the closing quote, so the word's end is scored) and the start / end frame numbers (digits plus the token after them).

Stages (outputs under ``--out``):
- ``windows``: every glossing_v1 window's true caption -> ``windows_shardXXofNN.pt``.
- ``anchor``: the gloss200 test clips, a one-clause caption with the clip's own frames and every candidate word of
  its set -> ``anchor.pt`` (forced choice and word-slot retrieval).
- ``asl``: a one-clause caption for every frame pair s <= e -> ``asl.pt`` (ASL-Citizen: span decoding and word slot).
- ``head``: Gemma's tied embedding matrix and final soft-cap -> ``lm_head.pt``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from ltx_trainer import logger
from ltx_trainer.readout.features import DEFAULT_CAPTION, load_run_config, resolve_path
from ltx_trainer.readout.glossing import CLAUSE, CLAUSE_POINT

HEAD = DEFAULT_CAPTION.split("\n")[0]
REST = "\n" + "\n".join(DEFAULT_CAPTION.split("\n")[1:])
WORD, START, END = 0, 1, 2
GLOSS200_META = [Path(f"data/subsets/gloss200_{k}/gloss_meta.json") for k in ("seen", "unseen")]


COMPACT = ("Glosses signed, with their frames:", '{s}-{e} "{w}",', '{s} "{w}",')
FORMATS = {  # head, span clause, point clause, list terminator; units are found at their {s} / {e} / {w} slots
    "natural": (HEAD, CLAUSE, CLAUSE_POINT, ""),
    "compact": (*COMPACT, ""),
    "compact_end": (*COMPACT, "."),  # the last clause closes with `".`, so the end of the list is a trained token
}


def caption(signs: list[dict], fmt: str = "natural") -> tuple[str, list[tuple[int, int, int, int]]]:
    """The caption for these signs (`natural` = the generator's own) and its target units: (kind, clause, char
    start, char end) with the end the first char after the unit (closing quote / the separator after a number)."""
    head, span_t, point_t, term = FORMATS[fmt]
    slot = {"{s}": (START, "start"), "{e}": (END, "end"), "{w}": (WORD, "word")}
    text, units = head, []
    for k, s in enumerate(sorted(signs, key=lambda x: (x["start"], x["end"]))):
        text += " "
        for part in re.split(r"(\{[sew]\})", point_t if s["start"] == s["end"] else span_t):
            piece = part
            if part in slot:
                kind, key = slot[part]
                units.append((kind, k, len(text), len(text) + len(str(s[key]))))
                piece = str(s[key])
            text += piece
    return (text[:-1] + term if term and units else text), units


class Gemma:
    """Stock Gemma 4 (a Hugging Face directory), or ``ltx``: the LTX-2.5 text encoder's fine-tuned copy, whose
    language-model head is degenerate (every next token saturates the soft-cap on the same few letters)."""

    def __init__(self, gemma: str, config: Path, device: torch.device) -> None:
        self.device = device
        if gemma == "ltx":
            from ltx_trainer.model_loader import load_text_encoder  # noqa: PLC0415

            self.path = resolve_path(load_run_config(config)["model"]["text_encoder_path"])
            te = load_text_encoder(self.path, device=device, dtype=torch.bfloat16)
            self.lm, self.tok = te.model, te.tokenizer.tokenizer
        else:
            from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

            self.path = Path(gemma)
            self.lm = AutoModelForImageTextToText.from_pretrained(gemma, dtype=torch.bfloat16, device_map=device)
            self.tok = AutoTokenizer.from_pretrained(gemma)
        self.lm.eval()
        self.softcap = float(getattr(self.lm.config.get_text_config(), "final_logit_softcapping", 0.0) or 0.0)

    def tokenize(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [self.tok.bos_token_id, *enc["input_ids"]], [(0, 0), *[tuple(o) for o in enc["offset_mapping"]]]

    @torch.inference_mode()
    def last_states(self, seqs: list[list[int]]) -> list[torch.Tensor]:
        """Final normalised hidden state of every position, per sequence (right-padded batch, causal)."""
        t = max(map(len, seqs))
        ids = torch.zeros(len(seqs), t, dtype=torch.long)
        mask = torch.zeros(len(seqs), t, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)], mask[i, : len(s)] = torch.tensor(s), 1
        out = self.lm.model(
            input_ids=ids.to(self.device), attention_mask=mask.to(self.device), output_hidden_states=True
        )
        h = out.hidden_states[-1]
        return [h[i, : len(s)] for i, s in enumerate(seqs)]


def targets(offsets: list[tuple[int, int]], units: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """(token index, kind, clause, unit) for every token of a unit or holding the char right after it."""
    out = []
    for u, (kind, clause, a, b) in enumerate(units):
        for t, (s, e) in enumerate(offsets):
            if t and s < b + 1 and e > a:
                out.append((t, kind, clause, u))
    return out


def run(gemma: Gemma, items: list[tuple[str, list]], batch: int) -> dict[str, torch.Tensor]:
    """items: (caption, units) -> flat query states / targets with a per-item offset table."""
    h_all, tgt, kind, clause, unit, item, first = [], [], [], [], [], [], []
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    toks = {}
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = [gemma.tokenize(items[i][0]) for i in idx]
        states = gemma.last_states([e[0] for e in enc])
        for i, (ids, offs), h in zip(idx, enc, states, strict=True):
            toks[i] = (ids, offs, h, targets(offs, items[i][1]))
        if s // batch % 50 == 0:
            logger.info(f"{s + len(idx)}/{len(items)} captions")
    for i in range(len(items)):
        ids, _, h, tg = toks.pop(i)
        seen = set()
        for t, k, c, u in tg:
            h_all.append(h[t - 1].float().cpu().half())
            tgt.append(ids[t])
            kind.append(k)
            clause.append(c)
            unit.append(u)
            item.append(i)
            first.append(u not in seen)
            seen.add(u)
    return {
        "h": torch.stack(h_all), "target": torch.tensor(tgt), "kind": torch.tensor(kind, dtype=torch.int8),
        "clause": torch.tensor(clause, dtype=torch.int16), "unit": torch.tensor(unit, dtype=torch.int16),
        "item": torch.tensor(item, dtype=torch.int32), "first": torch.tensor(first),
    }  # fmt: skip


def read_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def stage_windows(args: argparse.Namespace, gemma: Gemma) -> None:
    rows = [r for p in ("train", "val", "test") for r in read_rows(args.set_dir / f"{p}.jsonl")]
    rows = rows[args.shard :: args.nshards]
    items = [caption(r["signs"], args.format) for r in rows]
    out = run(gemma, items, args.batch)
    out["paths"] = [r["path"] for r in rows]
    out["captions"] = [c for c, _ in items]
    torch.save(out, args.out / f"windows_shard{args.shard:02d}of{args.nshards:02d}.pt")


def gloss200_targets() -> dict[str, dict]:
    out = {}
    for p in GLOSS200_META:
        for path, (label, start, end, *_) in json.loads(p.read_text()).items():
            out[path] = {"label": label, "start": int(start), "end": int(end)}
    return out


def stage_anchor(args: argparse.Namespace, gemma: Gemma) -> None:
    rows = [r for r in read_rows(args.set_dir / "test.jsonl") if "gloss200" in r]
    meta = gloss200_targets()
    word_of = {s["label"]: s["word"] for r in rows for s in r["signs"]}
    clips, spans, cands = [], {}, {}
    for r in rows:
        g = meta[r["path"]]
        assert g["label"] == r["gloss200"]["label"]
        st = r["gloss200"]["set"]
        clips.append({"path": r["path"], "video": r["video"], "set": st, "label": g["label"],
                      "word": word_of.get(g["label"], g["label"]), "start": g["start"], "end": g["end"]})  # fmt: skip
        spans.setdefault((st, g["start"], g["end"]), len(spans))
    for st in ("seen", "unseen"):
        cands[st] = sorted({c["word"] for c in clips if c["set"] == st})
    keys = [(sp, w) for sp in spans for w in cands[sp[0]]]
    mine = list(range(args.shard, len(keys), args.nshards))
    items = [caption([{"start": keys[i][0][1], "end": keys[i][0][2], "word": keys[i][1]}], args.format) for i in mine]
    items = [(text, [u for u in units if u[0] == WORD]) for text, units in items]
    logger.info(f"anchor: {len(clips)} clips, {len(spans)} spans, {len(keys)} captions, {len(mine)} in this shard")
    out = run(gemma, items, args.batch)
    out |= {"clips": clips, "spans": list(spans), "candidates": cands, "keys": keys, "key_index": torch.tensor(mine)}
    torch.save(out, args.out / f"anchor_shard{args.shard:02d}of{args.nshards:02d}.pt")


def stage_asl(args: argparse.Namespace, gemma: Gemma) -> None:
    pairs = [(s, e) for s in range(81) for e in range(s, 81)]
    word = args.asl_word
    items = [caption([{"start": s, "end": e, "word": word}], args.format) for s, e in pairs]
    out = run(gemma, items, args.batch)
    out |= {"pairs": pairs, "word": word}
    torch.save(out, args.out / "asl.pt")


def stage_head(args: argparse.Namespace, gemma: Gemma) -> None:
    emb = gemma.lm.get_output_embeddings().weight.detach()
    # check: the tied head on the cached final state reproduces the model's own logits
    ids, _ = gemma.tokenize(caption([{"start": 8, "end": 56, "word": "house"}])[0])
    x = torch.tensor([ids], device=gemma.device)
    with torch.inference_mode():
        ref = gemma.lm(input_ids=x, attention_mask=torch.ones_like(x)).logits[0].float()
    h = gemma.last_states([ids])[0].float()
    z = h @ emb.float().T
    if gemma.softcap:
        z = gemma.softcap * torch.tanh(z / gemma.softcap)
    err = (z - ref).abs().max().item()
    top = [gemma.tok.decode([int(i)]) for i in ref[-6].topk(10).indices]
    logger.info(
        f"head check: max |logit diff| {err:.4f}, softcap {gemma.softcap}; top-10 after the opening quote {top}"
    )
    torch.save({"weight": emb.cpu(), "softcap": gemma.softcap, "check_max_abs": err, "gemma": str(gemma.path)},
               args.out / "lm_head.pt")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=("windows", "anchor", "asl", "head"))
    ap.add_argument("--set-dir", type=Path, default=Path("data/subsets/glossing_v1"))
    run = "outputs/ltx25_bsl1000_icl_r256_ffn_muon_eb64_lr2e-4_4xb200/run_20260920-125428"
    ap.add_argument("--config", type=Path, default=Path(run) / "training_config.yaml")
    ap.add_argument("--out", type=Path, default=Path("outputs/readout/gemma_readout/cache_v2"))
    ap.add_argument(
        "--gemma", default="checkpoints/gemma4/gemma-4-12b-it", help="HF dir, or ltx"
    )
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--format", choices=tuple(FORMATS), default="natural", help="caption the query reads")
    ap.add_argument("--asl-word", default="sign", help="placeholder word of the ASL captions (only its slot is read)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gemma = Gemma(args.gemma, args.config, torch.device("cuda"))
    {"windows": stage_windows, "anchor": stage_anchor, "asl": stage_asl, "head": stage_head}[args.stage](args, gemma)
    logger.info(f"GEMMA_CACHE_DONE {args.stage}")


if __name__ == "__main__":
    main()
