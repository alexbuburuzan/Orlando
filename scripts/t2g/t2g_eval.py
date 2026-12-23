"""Score English -> BSL gloss outputs against CSLR2 manual glosses: exact, synonym-aware, and on the BSL 1000 groups.

Rows are paired across runs by (sentence, ref); intervals are a 1,000-sentence bootstrap, deltas paired to the first run.
"""
import argparse
import math
import json
import pickle
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from t2g_paths import CSLR2, GROUPS

STEM = SnowballStemmer("english").stem
LABEL = re.compile(r"^[a-z]_\d{3}_\d{3}_\d{3}_")
FLAG = re.compile(r"\[[A-Z][A-Z-]{3,}\]")  # annotator flags, e.g. [SUB-DOES-NOT-MATCH-SIGNS], [NOT-SIGNED]


def forms(tok: str, phrases: frozenset = frozenset()) -> set[str]:
    """``Angry/Cross?`` -> {angry, cross, angry cross}: CSLR2 uses ``/`` for alternatives and for multi-word signs."""
    tok = re.sub(r"[^\w/' -]", "", tok.lower()).strip("/")
    parts = [p for p in tok.split("/") if p]
    if len(parts) > 1 and "-".join(parts) in phrases:
        return {" ".join(parts)}
    out = set(parts)
    if len(parts) > 1:
        out.add(" ".join(parts))
    return {re.sub(r"[-_]", " ", f).strip() for f in out} - {""}


def sentence_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


class Lexicon:
    """Per form: Snowball stem, CSLR2 synonym classes and the BSL 1000 groups (caption + member words) it names."""

    def __init__(self) -> None:
        self.phrases = frozenset(w for w in pickle.load(open(CSLR2 / "vocab/8697_vocab.pkl", "rb"))["words"] if "-" in w)
        syn = pickle.load(open(CSLR2 / "syns/synonym_pickle_english_and_signdict_and_signbank.pkl", "rb"))
        self.cls = defaultdict(set)
        for i, (k, vs) in enumerate(syn.items()):
            for w in [k, *vs]:
                self.cls[self.norm(w)].add(i)
        self.grp = defaultdict(set)
        for gid, g in json.loads(GROUPS.read_text()).items():
            words = {g["caption"]} | {re.sub(r"^g:|-\d+$", "", LABEL.sub("", m)) for m in g["members"]}
            for w in words:
                self.grp[self.norm(w)].add(int(gid))

    @staticmethod
    def norm(w: str) -> str:
        return " ".join(STEM(x) for x in re.sub(r"[-_]", " ", w.lower()).split())

    def syn_keys(self, tok: str) -> frozenset:
        keys = set()
        for f in forms(tok, self.phrases):
            n = self.norm(f)
            keys.add(("s", n))
            keys.update(("c", c) for c in self.cls.get(n, ()))
        return frozenset(keys)

    def groups(self, tok: str) -> frozenset:
        return frozenset(g for f in forms(tok, self.phrases) for g in self.grp.get(self.norm(f), ()))


def soft_edit(h: list[frozenset], r: list[frozenset]) -> int:
    d = list(range(len(r) + 1))
    for i, hw in enumerate(h, 1):
        prev, d[0] = d[0], i
        for j, rw in enumerate(r, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (0 if hw & rw else 1))
            prev, d[j] = d[j], cur
    return d[len(r)]


def soft_lcs(h: list[frozenset], r: list[frozenset]) -> int:
    d = [[0] * (len(r) + 1) for _ in range(len(h) + 1)]
    for i in range(1, len(h) + 1):
        for j in range(1, len(r) + 1):
            d[i][j] = d[i - 1][j - 1] + 1 if h[i - 1] & r[j - 1] else max(d[i - 1][j], d[i][j - 1])
    return d[-1][-1]


def soft_match(h: list[frozenset], r: list[frozenset]) -> int:
    """Greedy one-to-one matches, hyp order, first unused matching ref token."""
    used, n = set(), 0
    for hw in h:
        for j, rw in enumerate(r):
            if j not in used and hw & rw:
                used.add(j); n += 1
                break
    return n


def counts(h: list[frozenset], r: list[frozenset]) -> dict:
    m = soft_match(h, r)
    return {"edit": soft_edit(h, r), "nh": len(h), "nr": len(r), "m": m, "lcs": min(soft_lcs(h, r), m)}


def bleu_counts(h: list[str], r: list[str]) -> list[int]:
    out = [len(h), len(r)]
    for n in range(1, 5):
        hc = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rc = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        out += [sum(min(c, rc[k]) for k, c in hc.items()), max(len(h) - n + 1, 0)]
    return out


def agg(rows: list[dict], level: str) -> dict:
    s = defaultdict(float)
    for x in rows:
        for k, v in x[level].items():
            s[k] += v
    if level == "exact":
        hl, rl = s["hl"], s["rl"]
        ms = [s[f"m{n}"] for n in range(1, 5)]
        ts = [s[f"t{n}"] for n in range(1, 5)]
        bleu = 0.0 if min(ms) == 0 else 100 * (1.0 if hl > rl else math.exp(1 - rl / max(hl, 1))) * math.exp(
            sum(math.log(m / t) for m, t in zip(ms, ts)) / 4)
        return {"bleu4": bleu, "wer": 100 * s["edit"] / s["nr"]}
    p = s["m"] / max(s["nh"], 1)
    r = s["m"] / max(s["nr"], 1)
    return {"wer": 100 * s["edit"] / max(s["nr"], 1), "P": 100 * p, "R": 100 * r,
            "F1": 100 * 2 * p * r / max(p + r, 1e-9), "order": 100 * s["lcs"] / max(s["m"], 1),
            "len_h": s["nh"] / len(rows), "len_r": s["nr"] / len(rows)}


def score_one(lex: Lexicon, hyp: str, ref: str) -> dict:
    h, r = hyp.lower().split(), ref.lower().split()
    b = bleu_counts(h, r)
    exact = {"hl": b[0], "rl": b[1], **{f"{k}{n}": b[2 + 2 * (n - 1) + i] for n in range(1, 5) for i, k in enumerate("mt")},
             "edit": soft_edit([frozenset([w]) for w in h], [frozenset([w]) for w in r]), "nr": len(r)}
    syn = counts([lex.syn_keys(t) for t in h], [lex.syn_keys(t) for t in r])
    hg = [g for g in (lex.groups(t) for t in h) if g]
    rg = [g for g in (lex.groups(t) for t in r) if g]
    return {"exact": exact, "syn": syn, "group": counts(hg, rg), "ref_cov": (len(rg), len(r))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path.jsonl; the first is the bootstrap reference")
    ap.add_argument("--skip", type=int, default=0, help="drop the first N rows of every file (the 5 demo sentences)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=1, help="join K consecutive subtitles of an episode (needs start times)")
    a = ap.parse_args()
    lex = Lexicon()

    runs, meta = {}, {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        rows = [x for x in (json.loads(l) for l in open(path)) if not FLAG.search(x["sentence"])][a.skip:]
        runs[name] = {(x["sentence"], x["ref"]): x["hyp"] for x in rows}
        meta.update({(x["sentence"], x["ref"]): (x.get("episode", ""), x.get("start")) for x in rows if "start" in x})
    keys = sorted(set.intersection(*(set(v) for v in runs.values())))
    if a.chunk > 1:
        keys.sort(key=lambda k: meta[k])
        blocks, cur = [], []
        for k in keys:
            if cur and (meta[k][0] != meta[cur[0]][0] or len(cur) == a.chunk):
                blocks.append(cur); cur = []
            cur.append(k)
        blocks.append(cur)
        runs = {n: {(" ".join(k[0] for k in b), " ".join(k[1] for k in b)): " ".join(v[k] for k in b) for b in blocks}
                for n, v in runs.items()}
        keys = [(" ".join(k[0] for k in b), " ".join(k[1] for k in b)) for b in blocks]
    systems = {"empty": ["" for _ in keys],
               "copy": [" ".join(sentence_tokens(s)) for s, _ in keys],
               "copy_content": [" ".join(w for w in sentence_tokens(s) if w not in ENGLISH_STOP_WORDS) for s, _ in keys]}
    systems = {**{n: [v[k] for k in keys] for n, v in runs.items()}, **systems}
    scored = {n: [score_one(lex, h, r) for h, (_, r) in zip(hs, keys)] for n, hs in systems.items()}
    cov = [x["ref_cov"] for x in scored["empty"]]

    rng = random.Random(0)
    idx = [[rng.randrange(len(keys)) for _ in keys] for _ in range(a.boot)]
    first = next(iter(runs))
    res = {"n": len(keys), "chunk": a.chunk, "ref_tokens_in_1000": round(sum(c for c, _ in cov) / sum(n for _, n in cov), 6),
           "groups": str(GROUPS), "systems": {}}
    lo, hi = int(0.025 * a.boot), int(0.975 * a.boot) - 1
    for n, rows in scored.items():
        out = {}
        for level in ["exact", "syn", "group"]:
            point, ref_point = agg(rows, level), agg(scored[first], level)
            boots = [(agg([rows[i] for i in ix], level), agg([scored[first][i] for i in ix], level)) for ix in idx]
            out[level] = {}
            for k, v in point.items():
                if k.startswith("len"):
                    out[level][k] = round(v, 6)
                    continue
                vs = sorted(b[k] for b, _ in boots)
                out[level][k] = [round(v, 6), round(vs[lo], 6), round(vs[hi], 6)]
                if n != first:
                    d = sorted(b[k] - rb[k] for b, rb in boots)
                    out[level][f"{k}_vs_{first}"] = [round(v - ref_point[k], 6), round(d[lo], 6), round(d[hi], 6)]
        res["systems"][n] = out
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    hdr = f"{'system':16s} {'BLEU':>6s} {'WER':>6s} | {'synWER':>6s} {'synF1':>6s} {'ord':>5s} | {'gWER':>6s} {'gP':>5s} {'gR':>5s} {'gF1':>5s} {'ord':>5s} {'len':>5s}"
    print(f"n = {len(keys)}, reference tokens inside the BSL 1000: {res['ref_tokens_in_1000']}")
    print(hdr)
    for n, o in res["systems"].items():
        e, s, g = o["exact"], o["syn"], o["group"]
        print(f"{n:16s} {e['bleu4'][0]:6.2f} {e['wer'][0]:6.1f} | {s['wer'][0]:6.1f} {s['F1'][0]:6.1f} {s['order'][0]:5.1f} | "
              f"{g['wer'][0]:6.1f} {g['P'][0]:5.1f} {g['R'][0]:5.1f} {g['F1'][0]:5.1f} {g['order'][0]:5.1f} {g['len_h']:5.2f}")


if __name__ == "__main__":
    main()
