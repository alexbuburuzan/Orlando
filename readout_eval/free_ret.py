"""Retrieval-space free glossing: each freely written sign's state -> label prototypes (other signers' anchor states), max over group members; target named if any written sign lands in the target's group. Pooled, final groups, the anchor's 3,168 clips."""
import json, sys
from collections import defaultdict
from pathlib import Path
import torch, torch.nn.functional as F
root = Path(__file__).resolve().parents[1]
gid = {}
for k, grp in enumerate(json.loads((root / "data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json").read_text())["gloss_groups"]):
    for m in grp:
        gid.setdefault(m, k)
group = lambda lb: str(gid.get(lb, gid.get("g:" + lb, lb)))
signer = dict(ln.strip().split(":") for ln in (root / "data/BOBSL/identities/episode2signer_verified.txt").read_text().splitlines() if ":" in ln)
DROP = {"c_001_026_004_calendar-month", "c_008_066_001_cinema", "e_007_028_003_every", "q_001_035_000_quicker"}
for run in sys.argv[1:]:
    rd = Path(run) if Path(run).is_dir() else root / "outputs/readout/native" / run
    sd = root / json.loads((rd / "args.json").read_text())["set_dir"]
    label_tok = {s["label"]: s["token"] for p in ("train", "val", "test") for r in map(json.loads, open(sd / f"{p}.jsonl")) for s in r["signs"]}
    tok_groups = defaultdict(set)
    for lb, w in label_tok.items():
        if w != "<unk>":
            tok_groups[w].add(group(lb))
    c = torch.load(rd / "retrieval_emb.pt", weights_only=False)
    free = {d["path"]: d for d in torch.load(rd / "free_states.pt", weights_only=False)}
    keep = [i for i, r in enumerate(c["rows"]) if r["gloss200"]["label"] not in DROP]
    rows = [c["rows"][i] for i in keep]
    labs = sorted({r["gloss200"]["label"] for r in rows}); yl = torch.tensor([labs.index(r["gloss200"]["label"]) for r in rows])
    grps = sorted({group(l) for l in labs}); lab_g = torch.tensor([grps.index(group(l)) for l in labs])
    spk = [signer[r["video"]] for r in rows]
    e = F.normalize(c["emb"]["context/hidden"][keep].float(), dim=-1)
    Y = F.one_hot(yl, len(labs)).float()
    ret = logit = 0; nslots = 0
    proto_cache = {}
    for i, r in enumerate(rows):
        d = free[r["path"]]; tg = group(r["gloss200"]["label"])
        logit += any(tg in tok_groups.get(w, ()) for w in d["words"])
        if spk[i] not in proto_cache:
            gal = torch.tensor([s != spk[i] for s in spk])
            proto_cache[spk[i]] = (F.normalize(Y[gal].T @ e[gal], dim=-1), Y[gal].sum(0) == 0)
        proto, empty = proto_cache[spk[i]]
        h = d["hidden"]
        if len(h):
            sim = F.normalize(h.float(), dim=-1) @ proto.T
            sim[:, empty] = -float("inf")
            gs = torch.full((len(h), len(grps)), -float("inf")).scatter_reduce(1, lab_g.expand(len(h), -1), sim, "amax")
            ret += any(grps[k] == tg for k in gs.argmax(1).tolist())
            nslots += len(h)
    out = {"clips": len(rows), "groups": len(grps), "target_named_logits": logit / len(rows), "target_named_retrieval": ret / len(rows),
           "mean_written_signs": nslots / len(rows)}
    (rd / "free_retrieval.json").write_text(json.dumps(out, indent=1)); print(run, json.dumps(out), flush=True)
