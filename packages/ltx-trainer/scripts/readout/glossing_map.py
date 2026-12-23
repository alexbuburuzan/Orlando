"""Free-decoding mAP of a train_native_readouts.py decoder: detection mAP (each decoded sign, conf = word prob) and
spotting mAP (window score = max word prob over its decoded word slots), per gloss class, <unk> excluded.
Usage: glossing_map.py <run dir> ...; writes <run>/map.json (unrounded).
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_glossing import FeatureStore, ThreadLoader, Windows, collate, read_rows, signs_of

from ltx_trainer.readout.glossing import EOS, PAD, VISUAL, GlossingDecoder, GlossTokenizer, GrammarState, iou, masked_logits


def average_precision(hits: np.ndarray, n_pos: int) -> float:
    """All-point interpolated AP of a ranked list of hits (1 / 0) against n_pos positives."""
    if n_pos == 0:
        return float("nan")
    if len(hits) == 0:
        return 0.0
    tp = np.cumsum(hits)
    prec = tp / np.arange(1, len(hits) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float((prec * hits).sum() / n_pos)


@torch.no_grad()
def decode_with_probs(model, feats, tok, max_signs):  # noqa: ANN001, ANN201
    """greedy_decode, plus each sequence's word distribution at every word slot it filled."""
    mem = model.encode(feats)
    b, dev = feats.shape[0], feats.device
    seq = torch.full((b, 1), VISUAL, dtype=torch.long, device=dev)
    state = GrammarState(tok, b, dev, max_signs)
    state.step(seq[:, 0])
    slots = [[] for _ in range(b)]
    for _ in range(3 * max_signs + 1):
        allowed = state.allowed()
        p = masked_logits(model.decode(mem, seq)[:, -1], allowed).softmax(-1)
        nxt = p.argmax(-1)
        word_slot = allowed[:, tok.word0 :].any(1)
        for i in torch.nonzero(word_slot).flatten().tolist():
            slots[i].append(p[i, tok.word0 :].float().cpu().numpy())
        seq = torch.cat([seq, nxt.unsqueeze(1)], 1)
        state.step(nxt)
        if bool(((nxt == EOS) | (nxt == PAD)).all()):
            break
    return [row[1:].tolist() for row in seq], slots


def load(run_dir: Path, device: torch.device):  # noqa: ANN201
    """The run's args, glossing set dir, tokenizer, feature store, test rows (in the store) and trained decoder."""
    a = json.loads((run_dir / "args.json").read_text())
    root = Path(__file__).resolve().parents[4]
    rel = lambda p: Path(p) if Path(p).is_absolute() else root / p  # noqa: E731
    set_dir, store_dir = rel(a["set_dir"]), rel(a["store"])
    tok = GlossTokenizer.from_file(set_dir / "vocab.json")
    store = FeatureStore(store_dir / "generic")
    test = [r for r in read_rows(set_dir / "test.jsonl") if r["path"] in store]
    num_blocks, t, g1, g2, dim = store.shape
    model = GlossingDecoder(tok.size, dim, num_blocks, width=a["width"], dec_layers=a["dec_layers"], frames=t,
                            cells=g1 * g2, dropout=a["dropout"]).to(device)  # fmt: skip
    model.load_state_dict(torch.load(run_dir / "models.pt", map_location=device, weights_only=True)["decoder"])
    return a, set_dir, tok, store, test, model.eval()


def run(run_dir: Path, device: torch.device, batch_size: int = 0) -> dict:
    a, set_dir, tok, store, test, model = load(run_dir, device)
    bs = batch_size or a["batch_size"]
    if bs * int(np.prod(store.shape)) * store.dtype.itemsize > 1e9:  # GB batches stall DataLoader workers' hand-over
        dl = ThreadLoader(Windows(test, store, tok), bs, False, collate)
    else:
        dl = DataLoader(Windows(test, store, tok), batch_size=bs, num_workers=8, collate_fn=collate, pin_memory=True)
    preds, best = {}, np.zeros((len(test), len(tok.words)), np.float32)
    for feats, _, idx in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seqs, slots = decode_with_probs(model, feats.to(device, non_blocking=True).float(), tok, a["max_signs"])
        for i, ids, sl in zip(idx, seqs, slots, strict=True):
            signs = tok.decode(ids)
            conf = [float(s[tok.words.index(x.word)]) for s, x in zip(sl, signs, strict=False)]
            preds[i] = list(zip(signs, conf, strict=False))
            if sl:
                best[i] = np.max(np.stack(sl), 0)
    golds = [signs_of(r) for r in test]
    old = [json.loads(ln) for ln in open(run_dir / "predictions.jsonl")]
    same = sum(tok.render([s for s, _ in preds[i]]) == o["pred"] for i, o in enumerate(old) if o["path"] == test[i]["path"])
    out = {"windows": len(test), "redecode_matches_predictions": same}
    classes = sorted({g.word for gs in golds for g in gs if g.word != "<unk>"})
    for name, thr in (("word", None), ("iou0.3", 0.3), ("iou0.5", 0.5)):
        det = defaultdict(list)  # word -> [(conf, window, sign)]
        for i, ps in preds.items():
            for s, c in ps:
                det[s.word].append((c, i, s))
        aps = []
        for w in classes:
            n_pos = sum(g.word == w for gs in golds for g in gs)
            used, hits = set(), []
            for c, i, s in sorted(det.get(w, []), key=lambda x: -x[0]):
                cand = [(iou(s, g), j) for j, g in enumerate(golds[i]) if g.word == w and (i, j) not in used]
                cand = [(o, j) for o, j in cand if thr is None or o >= thr]
                if cand:
                    used.add((i, max(cand)[1]))
                hits.append(1 if cand else 0)
            aps.append(average_precision(np.array(hits), n_pos))
        out[f"detection_map_{name}"] = float(np.mean(aps))
    widx = {w: k for k, w in enumerate(tok.words)}

    def spot(rows_idx: list[int], cls: list[str], positive) -> float:  # noqa: ANN001
        aps = []
        for w in cls:
            sc = best[rows_idx, widx[w]]
            pos = np.array([positive(i, w) for i in rows_idx])
            if not pos.any():
                continue
            order = np.argsort(-sc, kind="stable")
            aps.append(average_precision(pos[order].astype(float), int(pos.sum())))
        return float(np.mean(aps)), len(aps)

    out["spotting_map"], out["spotting_classes"] = spot(list(range(len(test))), classes,
                                                        lambda i, w: any(g.word == w for g in golds[i]))  # fmt: skip
    label_word = {s["label"]: s["token"] for part in ("train", "val", "test")  # as the anchor
                  for r in read_rows(set_dir / f"{part}.jsonl") for s in r["signs"]}  # fmt: skip
    for st in ("seen", "unseen"):
        idx = [i for i, r in enumerate(test) if r.get("gloss200", {}).get("set") == st]
        tw = {i: label_word.get(test[i]["gloss200"]["label"], "<unk>") for i in idx}
        cls = sorted({w for w in tw.values() if w != "<unk>"})
        out[f"spotting_map_{st}"], out[f"spotting_classes_{st}"] = spot(idx, cls, lambda i, w: tw[i] == w)
        out[f"spotting_unk_targets_{st}"] = sum(w == "<unk>" for w in tw.values())
    dets = {i: [(s.start, s.end, s.word, c) for s, c in ps] for i, ps in preds.items()}
    np.savez_compressed(run_dir / "map_scores.npz", best=best, paths=np.array([r["path"] for r in test]),
                        words=np.array(tok.words), preds=np.array(json.dumps(dets)))  # fmt: skip
    (run_dir / "map.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--batch-size", type=int, default=0, help="0: the run's own")
    args = ap.parse_args()
    for r in args.runs:
        print(r, json.dumps(run(r, torch.device("cuda"), args.batch_size)), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
