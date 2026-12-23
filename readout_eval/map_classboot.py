"""Table 3 spotting mAP: paired bootstrap over gloss groups (classes). Resampling clips with replacement inflates AP
(duplicated positives rank next to themselves), so the mAP interval resamples the per-group APs instead."""
import json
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
    for m in grp: gid.setdefault(m, k)
group = lambda lb: gid.get(lb, gid.get("g:" + lb, lb))
APS = {}
for run in ("cdprune", "shubert", "vjepa21"):
    rd = Path(run) if Path(run).is_dir() else root / "outputs/readout/native" / run
    sd = root / json.loads((rd / "args.json").read_text())["set_dir"]
    rows = lambda p: [json.loads(l) for l in open(sd / f"{p}.jsonl")]
    label_tok = {s["label"]: s["token"] for p in ("train", "val", "test") for r in rows(p) for s in r["signs"]}
    tok_groups = defaultdict(set)
    for lb, w in label_tok.items():
        if w != "<unk>": tok_groups[w].add(group(lb))
    z = np.load(rd / "map_scores.npz"); words = [str(w) for w in z["words"]]; best = z["best"]
    widx = {w: k for k, w in enumerate(words)}; members = defaultdict(list)
    for w, gs in tok_groups.items():
        for g in gs: members[g].append(widx[w])
    test = {r["path"]: r for r in rows("test")}; paths = z["paths"].tolist()
    idx = [i for i, p in enumerate(paths) if "gloss200" in test[p]]
    lab = {i: test[paths[i]]["gloss200"]["label"] for i in idx}
    idx = [i for i in idx if members.get(group(lab[i]))]
    tg = {i: group(lab[i]) for i in idx}
    cls = sorted(set(tg.values()), key=str); aps = {}
    for c in cls:
        pos = np.array([tg[i] == c for i in idx]); sc = best[np.ix_(idx, members[c])].max(1)
        o = np.argsort(-sc, kind="stable"); aps[str(c)] = ap(pos[o].astype(float), int(pos.sum()))
    APS[run] = aps; print(run, len(aps), np.mean(list(aps.values())))
cls = sorted(APS["cdprune"]); assert all(sorted(APS[m]) == cls for m in APS)
A = {m: np.array([APS[m][c] for c in cls]) for m in APS}
rng = np.random.default_rng(0); B = 10000; ix = rng.integers(0, len(cls), (B, len(cls)))
out = {"B": B, "classes": len(cls)}
for m in A: s = A[m][ix].mean(1); out[m] = [float(A[m].mean()), *np.percentile(s, [2.5, 97.5]).tolist()]
for m in ("shubert", "vjepa21"):
    d = (A["cdprune"] - A[m])[ix].mean(1); out[f"cdprune-{m}"] = [float((A["cdprune"] - A[m]).mean()), *np.percentile(d, [2.5, 97.5]).tolist(), float((d <= 0).mean())]
print(json.dumps(out, indent=1)); Path(sys.argv[-1]).write_text(json.dumps(out, indent=1))
