"""Tables of the ASL route (App. A.5): word -> gloss group co-occurrence over the YouTube-ASL training captions, usage
examples and median durations per gloss group, and the training spottings with their caption for the in-context clips.

The ASL counterpart of t2g_subcooc.py, t2g_usage.py and t2g_tables.py. A caption is one (video, segment); every training
caption counts for its words, also without a spotting, and a spotting counts for the caption of its own segment.
Training videos: md5 of the video id, 96 / 2 / 2 % train / val / test.
"""
import csv
import glob
import hashlib
import json
import re
import statistics as st
from collections import Counter, defaultdict

import pandas as pd

from asl_match import lemmas
from t2g_paths import (ASL_CAPTIONS, ASL_GROUPS, ASL_SEGMENT_FRAMES, ASL_SPOTTINGS, ASL_SPOTTINGS_DEDUP, ASL_TABLES,
                       ASL_WINDOWS)


def train(video: str) -> bool:
    return int(hashlib.md5(video.encode()).hexdigest(), 16) % 100 >= 4


def captions() -> dict[tuple[str, int], str]:
    """{(video, segment): caption} of the training videos."""
    def read(f):
        try:
            return pd.read_csv(f, sep="\t", quoting=3, usecols=["id", "segment_number", "text"])
        except Exception:  # noqa: BLE001 - an empty or broken segment file
            return None
    d = pd.concat([x for x in map(read, glob.glob(f"{ASL_CAPTIONS}/*.csv")) if x is not None])
    d["segment_number"] = pd.to_numeric(d["segment_number"], errors="coerce")
    d = d.dropna(subset=["segment_number", "text"])
    d["segment_number"] = d.segment_number.astype(int)
    d = d.drop_duplicates(["id", "segment_number"])
    d = d[d.id.map(train)]
    return {(i, s): t for i, s, t in zip(d.id, d.segment_number, d.text)}


def main() -> None:
    ASL_TABLES.mkdir(parents=True, exist_ok=True)
    save = lambda name, x: (ASL_TABLES / name).write_text(json.dumps(x) + "\n")
    cap = captions()
    groups = json.load(open(ASL_GROUPS))
    member = {m: int(g) for g, u in groups.items() for m in u["members"]}

    # co-occurrence, on the spottings without repeats
    sp = pd.read_csv(ASL_SPOTTINGS_DEDUP, usecols=["id", "segment_number", "label", "score"])
    sp["key"] = list(zip(sp.id, sp.segment_number.astype(int)))
    sp = sp[(sp.score >= 0.6) & sp.key.map(lambda k: k in cap)].copy()
    sp["group"], sp["text"] = sp.label.map(member), sp.key.map(cap)
    spotted = defaultdict(set)
    for k, l in zip(sp.key, sp.label):
        if l in member:
            spotted[k].add(member[l])
    n, n_w, n_g, c = len(cap), Counter(), Counter(), defaultdict(Counter)
    for k, text in cap.items():
        ws, gs = lemmas(text), spotted.get(k, ())
        n_w.update(ws); n_g.update(gs)
        for w in ws if gs else ():
            c[w].update(gs)
    words = {w: [{"group": g, "count": k, "p": k / n_w[w], "lift": (k / n_w[w]) / (n_g[g] / n)} for g, k in cg.most_common(10) if k >= 3]
             for w, cg in c.items()}
    save("cooc_groups.json", {"captions": n, "words": {w: v for w, v in words.items() if v}})

    # usage examples: the most confident spottings of a group with different captions
    usage = {}
    for gid, u in groups.items():
        x, ex, seen = sp[sp.group == int(gid)].sort_values("score", ascending=False), [], set()
        for t, s, l in zip(x.text, x.score, x.label):
            t = re.sub(r"\s+", " ", str(t)).strip()
            if t.lower() not in seen and len(t) >= 8 and len(ex) < 5:
                seen.add(t.lower()); ex.append({"score": float(s), "label": l, "caption": t})
        usage[gid] = {"caption": u["caption"], "members": u["members"], "n_spots": int(len(x)), "examples": ex}
    save("group_usage.json", usage)

    # every training spotting with its caption
    d = pd.read_csv(ASL_SPOTTINGS)
    key = pd.Series(list(zip(d.id, d.segment_number.astype(int))), index=d.index)
    d = d[key.map(lambda k: k in cap)].copy()
    d["text"] = key.map(cap)
    d.to_pickle(ASL_TABLES / "spottings_train.pkl")
    save("label_counts.json", {l: int(k) for l, k in d.label.value_counts().items()})

    # segment lengths in seconds, so that a clip window stays inside its segment
    save("segment_durations.json", {s: n / 25 for s, n in json.load(open(ASL_SEGMENT_FRAMES)).items() if n})

    # median length per group over the generator's training clips, in frames at 50 fps
    csv.field_size_limit(1 << 30)
    seen, by = set(), defaultdict(list)
    for row in csv.DictReader(open(ASL_WINDOWS)):
        for s in json.loads(row["spots"]):
            k = (row["unit"], s["label"], s["start"], s["end"])
            if s.get("group") is not None and k not in seen:
                seen.add(k); by[s["group"]].append(2 * (s["end"] - s["start"] + 1))
    save("durations.json", {"group": {str(g): st.median(v) for g, v in by.items()}, "global": st.median(x for v in by.values() for x in v)})
    print(f"{n} training captions, {len(spotted)} with a spotted group, {len(d)} spottings, {len(by)} groups timed")


if __name__ == "__main__":
    main()
