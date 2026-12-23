"""Paired cluster bootstrap (resampling test episodes) for paper Table 3 (CSLR): spotting mAP (pooled_groups.py),
F1@0.5 IoU (pr.py) and hit rate (free_ret.py target_named_logits), per-clip quantities recomputed with the same rules."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / "packages/ltx-trainer/scripts/readout")); sys.path.insert(0, str(root / "packages/ltx-trainer/src"))
from ltx_trainer.readout.glossing import Sign, iou
from glossing_groups import read_rows, UNK
G = root / "data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json"
gid = {}
for k, grp in enumerate(json.loads(G.read_text())["gloss_groups"]):
    for m in grp: gid.setdefault(m, k)
group = lambda lb: gid.get(lb, gid.get("g:" + lb, lb))
def ap(hits, n):
    tp = np.cumsum(hits); prec = tp / np.arange(1, len(hits) + 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float((prec * hits).sum() / n)
RUNS = sys.argv[1].split(","); B = int(sys.argv[2]); out = Path(sys.argv[3])
per = {}
for m in RUNS:
    rd = Path(m) if Path(m).is_dir() else root / "outputs/readout/native" / m
    sd = root / json.loads((rd / "args.json").read_text())["set_dir"]
    label_tok = {s["label"]: s["token"] for p in ("train", "val", "test") for r in read_rows(sd / f"{p}.jsonl") for s in r["signs"]}
    tg_ = defaultdict(set)
    for lb, w in label_tok.items():
        if w != UNK: tg_[w].add(group(lb))
    z = np.load(rd / "map_scores.npz"); paths = z["paths"].tolist(); words = [str(w) for w in z["words"]]; best = z["best"]
    test = {r["path"]: r for r in read_rows(sd / "test.jsonl")}
    # F1 counts per clip (pr.py)
    preds = {int(i): [Sign(s, e, w) for s, e, w, _ in v] for i, v in json.loads(str(z["preds"])).items()}
    f1c = {}
    for i, p in enumerate(paths):
        r = test[p]; golds = [(Sign(s["start"], s["end"], s["token"]), group(s["label"])) for s in r["signs"]]
        hit = lambda x, g: x.word == g[0].word or g[1] in tg_.get(x.word, ())
        pairs = sorted(((iou(x, y[0]), a, b) for a, x in enumerate(preds[i]) for b, y in enumerate(golds) if hit(x, y) and iou(x, y[0]) >= 0.5), reverse=True)
        up, ug, tp = set(), set(), 0
        for _, a, b in pairs:
            if a not in up and b not in ug: up.add(a); ug.add(b); tp += 1
        f1c[p] = (tp, len(preds[i]), len(golds))
    # mAP (pooled_groups.py)
    widx = {w: k for k, w in enumerate(words)}; members = defaultdict(list)
    for w, gs in tg_.items():
        for g in gs: members[g].append(widx[w])
    idx = [i for i, p in enumerate(paths) if "gloss200" in test[p]]
    lab = {i: test[paths[i]]["gloss200"]["label"] for i in idx}
    idx = [i for i in idx if members.get(group(lab[i]))]
    cls = sorted({group(lab[i]) for i in idx}, key=str)
    mp = {"paths": [paths[i] for i in idx], "tg": [group(lab[i]) for i in idx]}
    mp["scores"] = {c: best[np.ix_(idx, members[c])].max(1) for c in cls}
    # hit rate (free_ret.py target_named_logits)
    free = {d["path"]: d for d in torch.load(rd / "free_states.pt", weights_only=False)}
    hitc = {p: float(any(group(test[p]["gloss200"]["label"]) in tg_.get(w, ()) for w in free[p]["words"])) for p in mp["paths"]}
    per[m] = dict(f1=f1c, map=mp, hit=hitc, cls=cls)
    print(m, "clips", len(f1c), "map clips", len(idx), "classes", len(cls), flush=True)
ep = lambda p: p.split("/")[0]
eps = sorted({ep(p) for m in RUNS for p in per[m]["f1"]})
print("episodes", len(eps))
def metrics(m, w):  # w: episode -> multiplicity
    d = per[m]
    t = np.array([[*d["f1"][p]] for p in d["f1"]], float); ww = np.array([w.get(ep(p), 0) for p in d["f1"]])
    tp, npd, ng = (t * ww[:, None]).sum(0); P, R = tp / npd, tp / ng; f1 = 2 * P * R / (P + R)
    mp = d["map"]; cw = np.array([w.get(ep(p), 0) for p in mp["paths"]]); tgs = np.array(mp["tg"], dtype=object)
    aps = []
    for c in d["cls"]:
        pos = (tgs == c); npos = int((pos * cw).sum())
        if npos == 0: continue
        sc = mp["scores"][c]; o = np.argsort(-sc, kind="stable")
        hits = np.repeat(pos[o].astype(float), cw[o]); aps.append(ap(hits, npos))
    hr = np.array([d["hit"][p] for p in mp["paths"]]); hit = float((hr * cw).sum() / cw.sum())
    return np.array([float(np.mean(aps)), f1, hit])
full = {m: metrics(m, {e: 1 for e in eps}) for m in RUNS}
for m in RUNS: print(m, "full (mAP, F1@0.5, hit)", full[m].round(6).tolist(), flush=True)
rng = np.random.default_rng(0); samp = {m: [] for m in RUNS}
for b in range(B):
    w = defaultdict(int)
    for e in rng.choice(eps, len(eps)): w[e] += 1
    for m in RUNS: samp[m].append(metrics(m, w))
    if b % 100 == 0: print("boot", b, flush=True)
res = {"B": B, "episodes": len(eps), "full": {m: full[m].tolist() for m in RUNS}, "ci95": {}, "diff_ci95": {}}
for m in RUNS:
    a = np.array(samp[m]); res["ci95"][m] = np.percentile(a, [2.5, 97.5], 0).tolist()
for m in RUNS[1:]:
    d = np.array(samp[RUNS[0]]) - np.array(samp[m])
    res["diff_ci95"][f"{RUNS[0]}-{m}"] = {"diff": (full[RUNS[0]] - full[m]).tolist(), "ci": np.percentile(d, [2.5, 97.5], 0).tolist(), "p_le0": (d <= 0).mean(0).tolist()}
out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
