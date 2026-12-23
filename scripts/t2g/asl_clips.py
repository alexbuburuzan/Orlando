"""One in-context clip per content word without a gloss group (App. A.5), ASL: the counterpart of t2g_clips.py.

The clip is the most confident YouTube-ASL training spotting whose caption contains the word and whose dictionary entry
is named by it, else has it among its keywords (at most 41 frames). The word's ASL dictionary entry comes next, and is
also the fallback when a spotting cannot be cut out.

Writes ``<out>/clips.json`` ({word: [options, best first]}) and ``<out>/clip_spottings.csv``, the spottings to cut:
signfuse/scripts/select_windows.py turns them into windows (scripts/english_to_gloss.sh).
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from nltk.corpus import wordnet as wn

from asl_match import FUNCTION, Matcher, base, keys, lemmas, norm
from t2g_paths import ASL_DICTIONARY_SPANS, ASL_TABLES
from t2g_specs import slug

MAX_SPAN, N_ENTRIES = 41, 3


class Spottings:
    def __init__(self, keywords: dict[str, set[str]]) -> None:
        d = pd.read_pickle(ASL_TABLES / "spottings_train.pkl")
        self.by_label, self.keywords = {l: g for l, g in d.groupby("label")}, keywords
        self.by_name = defaultdict(set)
        for l in self.by_label:
            self.by_name[norm(base(l))].add(l)

    def __call__(self, word: str) -> pd.Series | None:
        ks = keys(word)
        parts = [set(keys(p)) for p in word.replace("-", " ").replace("/", " ").split() if p not in FUNCTION] or [set(keys(w)) for w in word.split()]
        name = {l for k in ks for l in self.by_name.get(norm(k), ())}
        for match, labels in (("name", name), ("keyword", {l for k in ks for l in self.keywords.get(norm(k), ())} - name)):
            best = None
            for l in sorted(labels & self.by_label.keys()):  # sorted: equal scores give the same clip in every run
                for x in self.by_label[l].itertuples():
                    if (best is None or x.score > best.score) and x.end_frame - x.start_frame + 1 <= MAX_SPAN:
                        held = lemmas(x.text)
                        if all(p & held for p in parts):
                            best = x
            if best is not None:
                return best, match
        return None


class Dictionary:
    """ASL dictionary entries named by a word or, for nouns, its singular or plural; the signing closest to 50 frames first."""

    def __init__(self) -> None:
        self.idx = json.load(open(ASL_DICTIONARY_SPANS))["entries"]  # {entry: [frames, width, height, fps, lit from, to, signing from, to]}
        self.by = defaultdict(list)
        for g, e in self.idx.items():
            if e:
                self.by[re.sub(r"[^a-z0-9' ]", "", g.split("_")[-1].lower().replace("-", " ")).strip()].append(g)

    @staticmethod
    def forms(w: str) -> list[str]:
        out = [w]
        b = wn.morphy(w, "n") or w
        n = {p: sum(l.count() for s in wn.synsets(b, p) for l in s.lemmas() if l.name().lower() == b) for p in "nvasr"}
        other = max(n[p] for p in "vasr")
        if other >= 10 and n["n"] * 3 < other:  # not mainly a noun: SET is not SETS
            return out
        if w.endswith("ies"):
            out.append(w[:-3] + "y")
        if w.endswith("es") and w[:-2].endswith(("s", "x", "z", "ch", "sh", "o")):
            out.append(w[:-2])
        if w.endswith("s") and not w.endswith("ss"):
            out.append(w[:-1])
        out.append(w[:-1] + "ies" if w.endswith("y") and w[-2:-1] not in "aeiou" else w + ("es" if w.endswith(("s", "x", "z", "ch", "sh")) else "s"))
        return out

    def __call__(self, word: str) -> list[dict]:
        for k in dict.fromkeys([word, *keys(word)]):
            found = sorted((f != k, abs(self.idx[g][7] - self.idx[g][6] + 1 - 50), g) for f in self.forms(k) for g in self.by.get(f, []))
            if found:
                return [{"kind": "dictionary", "label": g, "video": g,
                         "frames": [max(self.idx[g][4], self.idx[g][6] - 2), min(self.idx[g][5], self.idx[g][7] + 2)]} for _, _, g in found[:N_ENTRIES]]
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    words = list(dict.fromkeys(s["gloss"] for l in open(a.schedule) for s in json.loads(l)["signs"] if s["reference"]))
    find, dictionary = Spottings(Matcher().kw), Dictionary()
    clips, rows, st = {}, [], Counter()
    for w in words:
        hit, entries = find(w), dictionary(w)
        st[hit[1] if hit else "dictionary" if entries else "none"] += 1
        clips[w] = []
        if hit:
            x, match = hit
            rows.append(x._asdict())
            clips[w].append({"kind": "spotting", "match": match, "label": x.label, "unit": x.video_seg_id, "spot": [int(x.start_frame), int(x.end_frame)],
                             "score": float(x.score), "subtitle": x.text, "file": f"asl_icl_{slug(w)}/ytasl_spot__{x.video_seg_id}__{int(x.start_frame):06d}.pt"})
        clips[w] += [{**e, "file": f"asl_icl_{slug(w)}/asldict__{e['video']}.pt"} for e in entries]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "clips.json").write_text(json.dumps(clips, indent=1, ensure_ascii=False) + "\n")
    cols = ["start_frame", "end_frame", "duration_frames", "start_time", "end_time", "label", "score", "id", "video_file", "track_id", "segment_number",
            "fps", "video_seg_id", "source"]
    pd.DataFrame(rows, columns=cols).drop_duplicates().to_csv(a.out / "clip_spottings.csv", index=False)
    print(f"{len(words)} words: {dict(st)}")


if __name__ == "__main__":
    main()
