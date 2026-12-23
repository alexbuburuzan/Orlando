"""Usage examples per BSL 1000 group: sign-aligned subtitles holding its highest-scoring SignMatch spots (train episodes).

One example per episode, the subtitle whose span holds the spot's midpoint; CSLR2 episodes and non-train splits excluded.
"""
import argparse
import csv
import json
import pickle
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from t2g_paths import GROUPS, MANUAL as CSLR2, SPLITS, SPOTTINGS as SPOTS, SUBTITLES as SUBS


def secs(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-group", type=int, default=5)
    ap.add_argument("--min-score", type=float, default=0.7)
    a = ap.parse_args()
    cslr = {p.stem for p in Path(CSLR2).glob("*/*.csv")}
    train = set(json.load(open(SPLITS))["train"]) - cslr
    d = pickle.load(open(SUBS, "rb"))
    subs = defaultdict(list)
    for ep, s, e, t in zip(d["episode_name"], d["start"], d["end"], d["subtitle"]):
        if ep in train:
            subs[ep].append((secs(s), secs(e), t))
    for v in subs.values():
        v.sort()
    starts = {ep: [x[0] for x in v] for ep, v in subs.items()}
    groups = json.loads(GROUPS.read_text())
    member = {m: int(gid) for gid, g in groups.items() for m in g["members"]}

    cand = defaultdict(list)
    for r in csv.DictReader(open(SPOTS)):
        ep, g = r["video_file"][:-4], member.get(r["label"])
        if g is None or ep not in subs or float(r["score"]) < a.min_score:
            continue
        mid = (float(r["start_time"]) + float(r["end_time"])) / 2
        i = bisect_right(starts[ep], mid) - 1
        if i >= 0 and subs[ep][i][1] > mid:
            cand[g].append((float(r["score"]), ep, r["label"], round(mid, 2), subs[ep][i][2]))
    out = {}
    for gid, g in groups.items():
        by_label = defaultdict(list)
        for c in sorted(cand[int(gid)], reverse=True):
            by_label[c[2]].append(c)
        labels = sorted(by_label, key=lambda l: -len(by_label[l]))  # most-spotted member first, then round robin
        seen, ex, rank = set(), [], 0
        while len(ex) < a.per_group and any(rank < len(by_label[l]) for l in labels):
            for lab in labels:
                if rank < len(by_label[lab]) and len(ex) < a.per_group:
                    sc, ep, _, t, text = by_label[lab][rank]
                    if ep not in seen:
                        seen.add(ep); ex.append({"score": round(sc, 3), "episode": ep, "label": lab, "time": t, "subtitle": text})
            rank += 1
        out[gid] = {"caption": g["caption"], "members": g["members"], "alternatives": g.get("alternatives", []),
                    "n_spots": len(cand[int(gid)]), "examples": ex}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print("groups", len(out), "with >= 3 examples", sum(len(v["examples"]) >= 3 for v in out.values()))


if __name__ == "__main__":
    main()
