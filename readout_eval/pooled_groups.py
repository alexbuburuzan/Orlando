"""Pooled gloss200 (seen + unseen as one set), final groups: anchor top-1 and spotting mAP; groups no decoder word names are dropped."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
GROUPS = root / "data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json"
def ap(hits, n):
    tp = np.cumsum(hits); prec = tp / np.arange(1, len(hits) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float((prec * hits).sum() / n)
gid = {}
for k, grp in enumerate(json.loads(GROUPS.read_text())["gloss_groups"]):
    for m in grp:
        gid.setdefault(m, k)
group = lambda lb: gid.get(lb, gid.get("g:" + lb, lb))
for run in sys.argv[1:]:
    rd = Path(run) if Path(run).is_dir() else root / "outputs/readout/native" / run
    sd = root / json.loads((rd / "args.json").read_text())["set_dir"]
    rows = lambda p: [json.loads(l) for l in open(sd / f"{p}.jsonl")]
    label_tok = {s["label"]: s["token"] for p in ("train", "val", "test") for r in rows(p) for s in r["signs"]}
    tok_groups = defaultdict(set)
    for lb, w in label_tok.items():
        if w != "<unk>":
            tok_groups[w].add(group(lb))
    z = np.load(rd / "map_scores.npz"); words = [str(w) for w in z["words"]]; best = z["best"]
    logits = np.load(rd / "anchor_logits.npz")["logits"]
    widx = {w: k for k, w in enumerate(words)}
    members = defaultdict(list)
    for w, gs in tok_groups.items():
        for g in gs:
            members[g].append(widx[w])
    test = {r["path"]: r for r in rows("test")}
    paths = z["paths"].tolist()
    idx = [i for i, p in enumerate(paths) if "gloss200" in test[p]]
    lab = {i: test[paths[i]]["gloss200"]["label"] for i in idx}
    idx = [i for i in idx if members.get(group(lab[i]))]
    tg = {i: group(lab[i]) for i in idx}
    cand = defaultdict(set)
    for lb in {lab[i] for i in idx}:
        cand[group(lb)].add(widx.get(label_tok.get(lb, "<unk>"), widx["<unk>"]))
    cols = sorted({c for cs in cand.values() for c in cs})
    top1 = np.mean([cols[int(np.argmax(logits[i][cols]))] in cand[tg[i]] for i in idx])
    cls = sorted(set(tg.values()), key=str)
    aps = []
    for c in cls:
        pos = np.array([tg[i] == c for i in idx]); sc = best[np.ix_(idx, members[c])].max(1)
        o = np.argsort(-sc, kind="stable"); aps.append(ap(pos[o].astype(float), int(pos.sum())))
    out = {"clips": len(idx), "groups": len(cls), "anchor_top1": float(top1), "spotting_map": float(np.mean(aps)), "chance": 1 / len(cls)}
    (rd / "pooled_groups.json").write_text(json.dumps(out, indent=1)); print(run, json.dumps(out), flush=True)
