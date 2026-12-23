"""Group-aware scores of a train_native_readouts.py decoder: its own vocabulary, the final BSL gloss groups applied
at scoring time (as SignMatch's gtop1). A predicted word counts for a gold label when it is the label's own token or
any token of a label in the same final group. Anchor (forced choice over the set's 200 labels, a label scored by its
word, a group by its best member), free glossing (word / IoU F1, target named per set) and mAP (detection and
spotting, one class per final group). Needs the run's map_scores.npz (glossing_map.py); the anchor logits are
computed once on the GPU and cached in anchor_logits.npz. Writes <run>/groups.json (unrounded).
Usage: glossing_groups.py <run dir> ... [--groups <merged_groups json>] [--batch-size N]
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
from glossing_map import average_precision, load
from train_glossing import Windows, collate, read_rows

from ltx_trainer.readout.glossing import PAD, Sign, iou, word_scores

GROUPS = "data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json"
UNK = "<unk>"


def target_index(r: dict) -> int:
    """The anchor's target clause: the best-scored sign carrying the gloss200 label (train_glossing.anchor)."""
    signs = sorted(r["signs"], key=lambda x: (x["start"], x["end"]))
    hit = [k for k, x in enumerate(signs) if x["label"] == r["gloss200"]["label"]]
    return max(hit, key=lambda j: signs[j]["score"]) if hit else 0


@torch.no_grad()
def anchor_logits(run_dir: Path, device: torch.device, batch_size: int) -> np.ndarray:
    """Word logits [N, words] after each gloss200 window's anchor prefix (NaN rows for windows outside gloss200)."""
    cache = run_dir / "anchor_logits.npz"
    if cache.exists():
        return np.load(cache)["logits"]
    a, _, tok, store, test, model = load(run_dir, device)
    out = np.full((len(test), len(tok.words)), np.nan, np.float32)
    items = [i for i, r in enumerate(test) if "gloss200" in r]
    dl = DataLoader(Windows([test[i] for i in items], store, tok), batch_size=batch_size or a["batch_size"], num_workers=8,
                    collate_fn=collate, pin_memory=True)  # fmt: skip
    done = 0
    for feats, _, sub in dl:
        chunk = [items[j] for j in sub]
        pre = []
        for i in chunk:
            signs = sorted(test[i]["signs"], key=lambda x: (x["start"], x["end"]))
            ids = tok.encode([Sign(x["start"], x["end"], x["token"]) for x in signs])
            pre.append(ids[: 1 + 3 * target_index(test[i]) + 2])
        t = max(map(len, pre))
        pre_t = torch.tensor([p + [PAD] * (t - len(p)) for p in pre], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = word_scores(model, feats.to(device, non_blocking=True).float(), pre_t)[:, tok.word0 : tok.word0 + len(tok.words)]
        out[chunk] = lg.cpu().numpy()
        done += len(chunk)
        print(f"anchor {done}/{len(items)}", flush=True)  # noqa: T201
    np.savez_compressed(cache, logits=out, paths=np.array([r["path"] for r in test]))
    return out


def scores(run_dir: Path, logits: np.ndarray, groups_file: Path) -> dict:
    a = json.loads((run_dir / "args.json").read_text())
    root = Path(__file__).resolve().parents[4]
    set_dir = Path(a["set_dir"]) if Path(a["set_dir"]).is_absolute() else root / a["set_dir"]
    gid = {}
    for k, grp in enumerate(json.loads(groups_file.read_text())["gloss_groups"]):
        for m in grp:
            gid.setdefault(m, k)
    group = lambda lb: gid.get(lb, gid.get("g:" + lb, lb))  # noqa: E731  ungrouped label = its own group
    label_tok = {s["label"]: s["token"] for part in ("train", "val", "test")
                 for r in read_rows(set_dir / f"{part}.jsonl") for s in r["signs"]}  # fmt: skip
    tok_groups = defaultdict(set)  # word -> final groups of the labels it names
    for lb, w in label_tok.items():
        if w != UNK:
            tok_groups[w].add(group(lb))
    z = np.load(run_dir / "map_scores.npz")
    words, best = [str(w) for w in z["words"]], z["best"]
    test = [r for r in read_rows(set_dir / "test.jsonl") if r["path"] in set(z["paths"].tolist())]
    assert [r["path"] for r in test] == z["paths"].tolist()
    preds = {int(i): [Sign(s, e, w) for s, e, w, _ in v] for i, v in json.loads(str(z["preds"])).items()}
    conf = {int(i): [c for *_, c in v] for i, v in json.loads(str(z["preds"])).items()}
    golds = [[(Sign(s["start"], s["end"], s["token"]), group(s["label"])) for s in r["signs"]] for r in test]
    hit = lambda p, g: p.word == g[0].word or g[1] in tok_groups.get(p.word, ())  # noqa: E731
    out = {"groups_file": str(groups_file), "windows": len(test)}

    def gmatch(p: list, g: list, thr: float | None) -> list:
        pairs = sorted(((iou(x, y[0]), i, j) for i, x in enumerate(p) for j, y in enumerate(g)
                        if hit(x, y) and (thr is None or iou(x, y[0]) >= thr)), reverse=True)  # fmt: skip
        used_p, used_g, m = set(), set(), []
        for _, i, j in pairs:
            if i not in used_p and j not in used_g:
                used_p.add(i), used_g.add(j)
                m.append((i, j))
        return m

    def f1(idx: list[int], thr: float | None) -> float:
        tp = sum(len(gmatch(preds[i], golds[i], thr)) for i in idx)
        prec, rec = tp / max(sum(len(preds[i]) for i in idx), 1), tp / max(sum(len(golds[i]) for i in idx), 1)
        return 2 * prec * rec / max(prec + rec, 1e-9)

    every = list(range(len(test)))
    for name, thr in (("word", None), ("iou0.3", 0.3), ("iou0.5", 0.5)):
        out[f"free_f1_{name}"] = f1(every, thr)
    widx = {w: k for k, w in enumerate(words)}
    members = defaultdict(list)  # final group -> word columns that name it
    for w, gs in tok_groups.items():
        for g in gs:
            members[g].append(widx[w])
    for st in ("seen", "unseen"):
        idx = [i for i, r in enumerate(test) if r.get("gloss200", {}).get("set") == st]
        dropped = sorted({test[i]["gloss200"]["label"] for i in idx if not members.get(group(test[i]["gloss200"]["label"]))})
        idx = [i for i in idx if test[i]["gloss200"]["label"] not in dropped]  # groups no decoder word names are left out
        if not idx:  # a test set without gloss200 targets (glossing_v1_extra3200): free glossing and detection only
            continue
        labels = sorted({test[i]["gloss200"]["label"] for i in idx})
        tg = {i: group(test[i]["gloss200"]["label"]) for i in idx}
        cls = sorted(set(tg.values()), key=str)
        o = {"windows": len(idx), "labels": len(labels), "groups": len(cls), "dropped_labels_without_word": dropped}
        o["free_f1_word"], o["free_f1_iou0.5"] = f1(idx, None), f1(idx, 0.5)
        tw = {i: label_tok.get(test[i]["gloss200"]["label"], UNK) for i in idx}
        o["target_named_exact"] = float(np.mean([tw[i] != UNK and any(p.word == tw[i] for p in preds[i]) for i in idx]))
        o["target_named"] = float(np.mean([any(tg[i] in tok_groups.get(p.word, ()) for p in preds[i]) for i in idx]))
        # anchor: candidates = the set's 200 labels, each scored by its own word's logit (<unk> included, as the anchor)
        cand = defaultdict(set)  # group -> candidate word columns
        lab_col = {}
        for lb in labels:
            w = label_tok.get(lb, UNK)
            lab_col[lb] = widx.get(w, widx.get(UNK))
            cand[group(lb)].add(lab_col[lb])
        cand_cols = sorted({c for cs in cand.values() for c in cs})
        top_lab = top_grp = 0
        for i in idx:
            row = logits[i]
            top = cand_cols[int(np.argmax(row[cand_cols]))]
            top_lab += top == lab_col[test[i]["gloss200"]["label"]]
            top_grp += top in cand[tg[i]]
        o["anchor_top1_labels"], o["anchor_top1_groups"] = top_lab / len(idx), top_grp / len(idx)
        o["anchor_chance_groups"] = 1 / len(cls)
        aps = []
        for c in cls:
            pos = np.array([tg[i] == c for i in idx])
            sc = best[np.ix_(idx, members[c])].max(1)
            order = np.argsort(-sc, kind="stable")
            aps.append(average_precision(pos[order].astype(float), int(pos.sum())))
        o["spotting_map"], o["spotting_base_rate"] = float(np.mean(aps)), 1 / len(cls)
        out[st] = o
    gold_cls = sorted({g for gs in golds for _, g in gs}, key=str)
    for name, thr in (("word", None), ("iou0.5", 0.5)):
        det = defaultdict(list)
        for i, ps in preds.items():
            for s, c in zip(ps, conf[i], strict=True):
                for g in tok_groups.get(s.word, ()):
                    det[g].append((c, i, s))
        aps = []
        for g in gold_cls:
            n_pos = sum(y == g for gs in golds for _, y in gs)
            used, hits = set(), []
            for c, i, s in sorted(det.get(g, []), key=lambda x: -x[0]):
                cand_j = [(iou(s, y[0]), j) for j, y in enumerate(golds[i]) if y[1] == g and (i, j) not in used
                          and (thr is None or iou(s, y[0]) >= thr)]  # fmt: skip
                if cand_j:
                    used.add((i, max(cand_j)[1]))
                hits.append(1 if cand_j else 0)
            aps.append(average_precision(np.array(hits), n_pos))
        out[f"detection_map_{name}"], out["detection_classes"] = float(np.mean(aps)), len(gold_cls)
    (run_dir / "groups.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--groups", type=Path, default=Path(__file__).resolve().parents[4] / GROUPS)
    ap.add_argument("--batch-size", type=int, default=0, help="anchor pass batch; 0: the run's own")
    args = ap.parse_args()
    for r in args.runs:
        lg = anchor_logits(r, torch.device("cuda"), args.batch_size)
        print(r, json.dumps(scores(r, lg, args.groups)), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
