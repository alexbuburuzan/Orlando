"""One in-context clip per word that has a sign but no gloss group (Appendix A.3), BSL.

The clip is the most confident SignMatch spotting of the word in a BOBSL training subtitle that contains it: a spotting
whose dictionary entry is named by the word, else one with the word among its keywords (of the entry spotted most often).
Spottings of vocabulary signs, of pointing, and longer than 41 frames are not used. The word's BSLDict entry comes next,
and is also the fallback when a spotting cannot be cut out.

Writes ``<out>/clips.json`` ({word: [options, best first]}) and ``<out>/clip_windows.csv``, the 41-frame windows to cut.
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

from t2g_eval import LABEL
from t2g_paths import DICTIONARY, DICTIONARY_VIDEOS, GROUPS, SPLITS, SPOTTINGS, SUBTITLES
from t2g_specs import MAX_FRAMES, english_words, frames, slug, test_rows
from t2g_usage import secs

LEM = WordNetLemmatizer()
WINDOW, MAX_SPAN = 41, 41
COLS = ["dataset", "unit", "video_path", "track_id", "fps", "win_start", "win_end", "win_frames", "n_spots", "n_targets", "n_groups",
        "n_cuts", "oversize", "spots", "extra", "video_file", "label"]


def lem(w: str) -> set[str]:
    return {w, LEM.lemmatize(w, "v"), LEM.lemmatize(w, "n")}


def lemmas(text: str) -> set[str]:
    return set().union(*(lem(w) for w in re.findall(r"[a-z][a-z']*", text.lower())))


def base(label: str) -> str:
    return re.sub(r"-?\d+$", "", LABEL.sub("", label.lower())).replace("-", " ").replace("_", " ").strip()


def clean(tok: str) -> str:
    return re.sub(r"[^a-z' /-]", "", tok.lower().replace("’", "'").strip()).strip(" /-'")


def keys(word: str) -> set[str]:
    """What a subtitle must contain: a lemma of the word's first alternative, or the whole as a phrase."""
    c = clean(word)
    first, phrase = clean(c.split("/")[0]), " ".join(p for p in re.split(r"[/ ]+", c) if p)
    out = (lem(first) if " " not in first else {first}) if first else set()
    return out | ({phrase} if phrase and phrase != first else set())


def words_of(rows: list[dict], every_subtitle: bool) -> list[str]:
    out = {}
    for r in rows:
        named = [s for s in r["signs"] if not s["reference"]]
        toks = [s["gloss"] for s in r["signs"] if s["reference"]]
        if every_subtitle and (not named or sum(map(frames, r["signs"])) > MAX_FRAMES - 16):
            toks += [w for w, _ in r["dropped"]] + english_words(r["sentence"])
        out.update(dict.fromkeys(t for t in toks if clean(t)))
    return list(out)


def spottings(words: dict[str, set[str]], banned: set[str]) -> dict[str, list[tuple]]:
    """{key: [(score, label, episode, start, end, subtitle)]}: spottings centred in a training subtitle that holds the key."""
    train = set(json.load(open(SPLITS))["train"])
    d, subs = pickle.load(open(SUBTITLES, "rb")), defaultdict(list)
    for ep, s, e, t in zip(d["episode_name"], d["start"], d["end"], d["subtitle"]):
        if ep in train:
            subs[ep].append((secs(s), secs(e), t))
    allkeys = set().union(*words.values())
    single = {k for k in allkeys if " " not in k}
    starts, held = {}, {}
    for ep, v in subs.items():
        v.sort()
        starts[ep] = [x[0] for x in v]
        held[ep] = [(lemmas(t) & single) | {k for k in allkeys - single if k in t.lower()} for _, _, t in v]
    out = defaultdict(list)
    for r in csv.DictReader(open(SPOTTINGS)):
        ep, lab = r["video_file"][:-4], r["label"].lower()
        s0, s1 = int(r["start_frame"]), int(r["end_frame"])
        if ep not in subs or lab in banned or re.match(r"[a-z]+:", lab) or s1 - s0 + 1 > MAX_SPAN:
            continue
        mid = (float(r["start_time"]) + float(r["end_time"])) / 2
        i = bisect_right(starts[ep], mid) - 1
        if i >= 0 and subs[ep][i][1] > mid:
            for k in held[ep][i]:
                out[k].append((float(r["score"]), lab, ep, s0, s1, subs[ep][i][2]))
    return out


def pick(ks: set[str], ctx: dict, keywords: dict[str, set[str]]) -> dict | None:
    pool = [x for k in ks for x in ctx.get(k, [])]
    name = [x for x in pool if base(x[1]) in ks]
    kw = [x for x in pool if base(x[1]) not in ks and keywords.get(x[1], set()) & ks]
    if kw and not name:  # keyword senses drift: keep the entry spotted most often in such subtitles
        n = Counter(x[1] for x in kw)
        kw = [x for x in kw if n[x[1]] == max(n.values())]
    if not (name or kw):
        return None
    score, lab, ep, s0, s1, text = max(name or kw)
    w0 = max(0, (s0 + s1) // 2 - WINDOW // 2)
    return {"kind": "spotting", "match": "name" if name else "keyword", "label": lab, "unit": ep, "spot": [s0, s1], "score": score,
            "window": [w0, w0 + WINDOW - 1], "subtitle": text}


class Dictionary:
    """BSLDict entry of a word or its singular: the entry of that exact name, its signing closest to 50 frames."""

    def __init__(self) -> None:
        have, self.by = {f.stem for f in DICTIONARY_VIDEOS.glob("*.mp4")}, defaultdict(list)
        self.keywords = {}
        for r in csv.DictReader(open(DICTIONARY)):
            self.keywords[r["id_gloss"].lower()] = {clean(k) for k in r["keywords"].split(",") if clean(k)}
            if r["video_name"] in have:
                self.by[re.sub(r"-\d+$", "", r["id_gloss"].split("_", 4)[-1]).lower().replace("-", " ")].append(r)

    def __call__(self, word: str) -> dict | None:
        w = word.lower()
        forms = [w] + ([w[:-3] + "y"] if w.endswith("ies") else []) + ([w[:-2]] if w.endswith("es") else []) + ([w[:-1]] if w.endswith("s") else [])
        f = next((f for f in forms if f in self.by), None)
        if f is None:
            return None
        dur = lambda r: abs(int(r["last_active"]) - int(r["first_active"]) + 1 - 50)
        r = min(self.by[f], key=lambda r: (base(r["id_gloss"]) != w, dur(r), r["video_name"]))
        return {"kind": "dictionary", "label": r["id_gloss"], "video": r["video_name"], "frames": [int(r["first_active"]), int(r["last_active"])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--every-subtitle", action="store_true", help="also the words t2g_specs.py --every-subtitle may need")
    a = ap.parse_args()
    words = {w: keys(w) for w in words_of(test_rows([json.loads(l) for l in open(a.schedule)]), a.every_subtitle)}
    vocab = {m for g in json.loads(GROUPS.read_text()).values() for m in g["members"]}  # as in the paper, not lower-cased: a few capitalised entries stay
    dictionary = Dictionary()
    ctx = spottings(words, vocab) if words else {}
    clips, st = {}, Counter()
    for w, ks in words.items():
        spot, entry = pick(ks, ctx, dictionary.keywords), dictionary(w)
        st[spot["match"] if spot else "dictionary" if entry else "none"] += 1
        clips[w] = [x for x in (spot, entry) if x]
        for x in clips[w]:
            x["file"] = f"bsl_icl_{slug(w)}/" + (f"bobsl__{x['unit']}__{x['spot'][0]:08d}.pt" if x["kind"] == "spotting" else f"bsldict__{x['video']}.pt")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "clips.json").write_text(json.dumps(clips, indent=1, ensure_ascii=False) + "\n")
    with open(a.out / "clip_windows.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, COLS)
        wr.writeheader()
        for i, x in enumerate(v[0] for v in clips.values() if v and v[0]["kind"] == "spotting"):
            spot = {"label": x["label"], "start": x["spot"][0], "end": x["spot"][1], "score": round(x["score"], 4), "target": True, "group": 900000 + i}
            wr.writerow({"dataset": "bobsl", "unit": x["unit"], "video_path": f"{x['unit']}.mp4", "track_id": 0, "fps": 25.0,
                         "win_start": x["window"][0], "win_end": x["window"][1], "win_frames": WINDOW, "n_spots": 1, "n_targets": 1, "n_groups": 1,
                         "n_cuts": 0, "oversize": 0, "spots": json.dumps([spot]), "extra": "{}", "video_file": f"{x['unit']}.mp4", "label": x["label"]})
    print(f"{len(words)} words: {dict(st)}")


if __name__ == "__main__":
    main()
