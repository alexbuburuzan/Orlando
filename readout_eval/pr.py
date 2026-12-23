import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "packages/ltx-trainer/scripts/readout")); sys.path.insert(0, str(root / "packages/ltx-trainer/src"))
from ltx_trainer.readout.glossing import Sign, iou
from glossing_groups import read_rows, UNK
G = root / Path("data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json")
gid = {}
for k, grp in enumerate(json.loads(G.read_text())["gloss_groups"]):
    for m in grp: gid.setdefault(m, k)
group = lambda lb: gid.get(lb, gid.get("g:" + lb, lb))
for m in sys.argv[1:] or ("vjepa21", "shubert", "cdprune"):
    run = Path(m) if Path(m).is_dir() else root / "outputs/readout/native" / m
    a = json.loads((run / "args.json").read_text()); set_dir = root / a["set_dir"]
    label_tok = {s["label"]: s["token"] for part in ("train", "val", "test") for r in read_rows(set_dir / f"{part}.jsonl") for s in r["signs"]}
    tg = defaultdict(set)
    for lb, w in label_tok.items():
        if w != UNK: tg[w].add(group(lb))
    z = np.load(run / "map_scores.npz")
    paths = z["paths"].tolist(); ps = set(paths)
    test = [r for r in read_rows(set_dir / "test.jsonl") if r["path"] in ps]
    preds = {int(i): [Sign(s, e, w) for s, e, w, _ in v] for i, v in json.loads(str(z["preds"])).items()}
    golds = [[(Sign(s["start"], s["end"], s["token"]), group(s["label"])) for s in r["signs"]] for r in test]
    hit = lambda p, g: p.word == g[0].word or g[1] in tg.get(p.word, ())
    tp = npred = ngold = 0
    for i in range(len(test)):
        pairs = sorted(((iou(x, y[0]), a_, b_) for a_, x in enumerate(preds[i]) for b_, y in enumerate(golds[i]) if hit(x, y) and iou(x, y[0]) >= 0.5), reverse=True)
        up, ug = set(), set()
        for _, a_, b_ in pairs:
            if a_ not in up and b_ not in ug: up.add(a_); ug.add(b_); tp += 1
        npred += len(preds[i]); ngold += len(golds[i])
    p, r = tp / npred, tp / ngold
    print(m, "windows", len(test), "written", npred, "annotated", ngold, "correct", tp, "P", p, "R", r, "F1", 2*p*r/(p+r))
