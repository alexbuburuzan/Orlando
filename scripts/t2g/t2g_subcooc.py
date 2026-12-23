"""English word -> BSL 1000 group by co-occurrence over BOBSL: groups SignMatch spots while the word is in the subtitle.

Sign-aligned subtitles of the train episodes (CSLR2 episodes excluded, so CSLR2 slots stay a clean check); a word is a
lemma of a subtitle token; a spot counts for the subtitle holding its midpoint. Per word: n(w), and per group c(w, g),
P(g | w) and lift = P(g | w) / P(g).
"""
import argparse
import csv
import json
import pickle
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem import WordNetLemmatizer

from t2g_usage import CSLR2, SPLITS, SPOTS, SUBS, secs
from t2g_paths import GROUPS

LEM = WordNetLemmatizer()


def lemmas(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z][a-z']*", text.lower()):
        out.update({w, LEM.lemmatize(w, "v"), LEM.lemmatize(w, "n")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.6)
    ap.add_argument("--min-count", type=int, default=3, help="keep (word, group) pairs seen at least this often")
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
    member = {m: int(gid) for gid, g in json.loads(GROUPS.read_text()).items() for m in g["members"]}
    spotted = defaultdict(set)  # (episode, subtitle index) -> groups
    for r in csv.DictReader(open(SPOTS)):
        ep, g = r["video_file"][:-4], member.get(r["label"])
        if g is None or ep not in subs or float(r["score"]) < a.min_score:
            continue
        mid = (float(r["start_time"]) + float(r["end_time"])) / 2
        i = bisect_right(starts[ep], mid) - 1
        if i >= 0 and subs[ep][i][1] > mid:
            spotted[ep, i].add(g)
    n_w, n_g, c = Counter(), Counter(), defaultdict(Counter)
    n = 0
    for ep, v in subs.items():
        for i, (_, _, text) in enumerate(v):
            ws, gs = lemmas(text), spotted.get((ep, i), set())
            n += 1; n_w.update(ws); n_g.update(gs)
            for w in ws:
                c[w].update(gs)
    out = {w: [{"group": g, "count": k, "p": round(k / n_w[w], 4), "lift": round(k / n_w[w] / (n_g[g] / n), 1)}
               for g, k in cg.most_common(10) if k >= a.min_count] for w, cg in c.items()}
    out = {w: v for w, v in out.items() if v}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"subtitles": n, "n_w": {w: n_w[w] for w in out}, "words": out}) + "\n")
    print("subtitles", n, "with a spot", len(spotted), "words kept", len(out))


if __name__ == "__main__":
    main()
