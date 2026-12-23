"""Gloss word -> BSL 1000 group chosen in context: the rules propose candidates, Gemma picks one or none.

Candidates per word (no CSLR2-derived resource, so the silver set stays a clean check): the t2g_match.py rule pick,
groups named exactly by the word, groups with the word as a member label (top 3 by spot count), BOBSL subtitle
co-occurrence (top 3 by P at lift >= 5), CSLR2 dictionary synonyms (top 2) and the t2g_semantic.py substitute with its
embedding neighbours; at most 8, shown in a seeded random order. Each candidate is shown with its name, its other member
words and 3 BOBSL subtitles during which it was spotted (t2g_usage.py, CSLR2 episodes excluded). Gemma 4 12B reads the
English subtitle, the gloss sequence and the word, and the answer is the letter with the highest next-token probability
after "Answer: (" (no free text to parse). ``none`` = no candidate means the word here.

The pipeline's choice is ``gated``: the group named exactly by the word (first-pass name, not one
renamed to keep names unique), else the rule pick, each kept unless Gemma gives it < 1 %; else Gemma's own choice
(a candidate, or none). Silver 71.0 % / strict 83.2 % (rules 76.6 / 88.7; the silver labels share SignMatch's
confusions with the co-occurrence rule), blind hand check of 300 test subtitles ~93 % acceptable vs ~79 % (rater
not a signer).

Modes: ``silver`` (P-t2g-match silver slots: CSLR2 manual gloss words with the sentence), ``icl`` (Gemma's
in-context gloss outputs of CSLR2 test subtitles, a seeded sample, plus any --extra rows) and ``test`` (all of them;
--shard i/n splits by subtitle). ``Chooser`` gives the gated choice for one subtitle.
"""
import argparse
import json
import pickle
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import torch

from t2g_eval import LABEL, forms
from t2g_match import NUMBERS, Matcher, clean
from t2g_paths import CSLR2, GEMMA, GROUPS, SEMANTIC, SILVER, USAGE

LETTERS = "ABCDEFGHI"
TAU = 0.01  # a group Gemma gives less than this is rejected
INSTR = (
    "We translate an English subtitle into British Sign Language (BSL). A gloss sequence lists the signs in signing "
    "order, each written as an English word. For one gloss word, choose the sign a BSL interpreter would use for it "
    "in this subtitle.\n\n"
    "The candidates come from a fixed vocabulary of signs. Each is shown with its name, other English words it is "
    "listed under, and subtitles of BBC programmes during which an interpreter produced that sign (the sign matches "
    "one word or idea of that subtitle). Judge a sign by what its examples show it means; a name can mislead, because "
    "one sign carries several meanings and some names were chosen only to keep names unique.\n\n"
    "The signer also mouths the English word, so a sign with the same meaning, or a slightly more general one, is "
    "fine (lioness -> ANIMAL). A sign for a different meaning of the word, or for a word that often appears near it, "
    "is wrong. Choose \"none\" if no candidate means this word in this subtitle."
)
member_word = lambda m: re.sub(r"^g:|-\d+$|\d+$", "", LABEL.sub("", m)).replace("-", " ").lower()


class Pick:
    def __init__(self, k: int = 8) -> None:
        self.m, self.k = Matcher(), k
        self.usage = json.load(open(USAGE))
        self.sem = json.load(open(SEMANTIC)) if SEMANTIC.exists() else {}
        syn = pickle.load(open(CSLR2 / "syns/synonym_pickle_english_and_signdict_and_signbank.pkl", "rb"))
        self.syn = defaultdict(set)
        for k_, vs in syn.items():
            for w in [k_, *vs]:
                self.syn[self.m.lex.norm(w)].update(v for v in [k_, *vs])

    def candidates(self, tok: str) -> tuple[list[tuple[int, str]], int | None, str]:
        """[(group, source)], the rule pick and its rule."""
        word = clean(tok)
        if not word:
            return [], None, "reference"
        rule_g, rule = self.m(tok)
        if rule_g is None and self.m.kind(tok) == "content" and self.sem.get(word, {}).get("group") is not None:
            rule_g, rule = self.sem[word]["group"], "semantic"
        out: list[tuple[int, str]] = []
        add = lambda gs, src: out.extend((g, src) for g in gs if str(g) in self.usage and g not in [x for x, _ in out])
        ks, n = self.m.keys(word), self.m.lex.norm
        if rule_g is not None:
            add([rule_g], "rule:" + rule)
        add(sorted({g for k in ks for g in self.m.cap.get(n(k), ())}), "caption")
        mem = Counter()
        for k in ks:
            mem.update(self.m.mem.get(n(k), {}))
        add([g for g, _ in mem.most_common(3)], "member")
        if not set(word.replace("/", " ").split()) <= NUMBERS:
            co = {}
            for k in ks:
                for x in self.m.sub.get(k, []):
                    if x["count"] >= 5 and x["lift"] >= 5:
                        co[x["group"]] = max(co.get(x["group"], 0), x["p"])
            add(sorted(co, key=co.get, reverse=True)[:3], "cooc")
        sy = Counter()
        for f in sorted(forms(word, self.m.lex.phrases)):
            for s in sorted(self.syn.get(n(f), ())):
                for g in sorted(self.m.lex.grp.get(n(s), ())):
                    sy[g] += 1
        add([g for g, _ in sy.most_common(2)], "synonym")
        s = self.sem.get(word)
        if s:
            add(([s["group"]] if s.get("group") is not None else []) + s["neighbours"][:3], "semantic")
        return out[: self.k], rule_g, rule

    def show(self, g: int, n_ex: int) -> str:
        u = self.usage[str(g)]
        also = sorted({member_word(m) for m in u["members"]} - {u["caption"].lower(), ""})
        ex = " | ".join(f"\"{e['subtitle'][:160]}\"" for e in u["examples"][:n_ex])
        return f"{u['caption'].upper()}" + (f" (also listed as: {', '.join(also[:8])})" if also else "") + f". Examples: {ex}"

    def prompt(self, sentence: str, glosses: list[str], pos: int, cands: list[int], n_ex: int) -> str:
        lines = [INSTR, "", f"Subtitle: {sentence}", f"Gloss sequence: {' '.join(glosses)}",
                 f"Word: \"{glosses[pos]}\" (gloss {pos + 1} of {len(glosses)})", "", "Candidates:"]
        lines += [f"({L}) {self.show(g, n_ex)}" for L, g in zip(LETTERS, cands)]
        lines += [f"({LETTERS[len(cands)]}) none of these", "", "Answer with one letter."]
        return "\n".join(lines)


@lru_cache
def renamed(groups: str = str(GROUPS)) -> frozenset[int]:
    """Groups whose name was changed to keep names unique."""
    return frozenset(int(k) for k, g in json.load(open(groups)).items() if g.get("name_source") != "first")


def gated(x: dict, tau: float = TAU, groups: str = str(GROUPS)) -> tuple[int | None, str]:
    """Gated choice from a scored item (candidates, shown, probs, rule_pick, pick) and its source."""
    p = lambda g: x["probs"][x["shown"].index(g)] if g in x["shown"] else 0.0
    for g, src in x["candidates"]:
        if src in ("caption", "rule:caption") and g not in renamed(groups) and p(g) >= tau:
            return g, "name"
    if x["rule_pick"] is not None and p(x["rule_pick"]) >= tau:
        return x["rule_pick"], "rule"
    return x["pick"], "gemma" if x["pick"] is not None else "rejected"


class Scorer:
    """Gemma 4 12B letter probabilities over the shown candidates (+ none)."""

    def __init__(self, batch: int = 8, groups: str = str(GROUPS)) -> None:
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.batch, self.groups = batch, groups
        self.tok = AutoTokenizer.from_pretrained(GEMMA); self.tok.padding_side = "left"
        self.lm = AutoModelForImageTextToText.from_pretrained(GEMMA, dtype=torch.bfloat16, device_map="auto").eval()  # one 48 GB GPU, or split over CUDA_VISIBLE_DEVICES
        self.ids = {L: sorted({t[0] for t in (self.tok.encode(L, add_special_tokens=False), self.tok.encode(" " + L, add_special_tokens=False)) if len(t) == 1})
                    for L in LETTERS}

    def __call__(self, todo: list[dict]):
        """Fills probs / pick / mass / gated of each item; yields (n done, chunk)."""
        for b in range(0, len(todo), self.batch):
            chunk = todo[b : b + self.batch]
            texts = [self.tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True)
                     + "Answer: (" for x in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.lm.device)
            with torch.no_grad():
                logits = self.lm(**enc, logits_to_keep=1).logits[:, -1].float()
            for x, lg in zip(chunk, logits):
                k = len(x["shown"]) + 1
                p = torch.stack([torch.logsumexp(lg[self.ids[L]], 0) for L in LETTERS[:k]]).softmax(0)
                j = int(p.argmax())
                x["probs"] = [round(float(v), 6) for v in p]
                x["pick"] = x["shown"][j] if j < len(x["shown"]) else None
                x["mass"] = round(float(lg.softmax(0)[sum((self.ids[L] for L in LETTERS[:k]), [])].sum()), 6)  # share on the answer letters
                x["gated"], x["gated_src"] = gated(x, groups=self.groups)
            yield b + len(chunk), chunk


def prepare(P: "Pick", x: dict, n_ex: int) -> bool:
    """Adds candidates / shown (seeded order) / rule pick / prompt to an item; False if it has no candidate."""
    cs, rg, rule = P.candidates(x["glosses"][x["pos"]])
    order = [g for g, _ in cs]
    random.Random(x["id"]).shuffle(order)
    x.update(candidates=[[g, s] for g, s in cs], shown=order, rule_pick=rg, rule=rule)
    if order:
        x["prompt"] = P.prompt(x["sentence"], x["glosses"], x["pos"], order, n_ex)
    return bool(order)


class Chooser:
    """Gated group per gloss token of one subtitle: [(group or None, source) or None (no candidate: rules apply)]."""

    def __init__(self, n_ex: int = 3, batch: int = 8) -> None:
        self.P, self.score, self.n_ex = Pick(), Scorer(batch), n_ex

    def __call__(self, sentence: str, toks: list[str], key: str = "") -> list:
        items = [{"id": f"{key}_{i}", "sentence": sentence, "glosses": toks, "pos": i} for i in range(len(toks))]
        todo = [x for x in items if prepare(self.P, x, self.n_ex)]
        for _ in self.score(todo):
            pass
        return [(x["gated"], x["gated_src"]) if x["shown"] else None for x in items]


def items_silver() -> list[dict]:
    return [{"id": f"silver{i}", "sentence": x["sentence"], "glosses": x["glosses"], "pos": x["pos"], "gold": x["group"],
             "strict": None} for i, x in enumerate(json.load(open(SILVER)))]


def items_icl(path: str, n: int, extra: list, shard: tuple[int, int] = (0, 1)) -> list[dict]:
    """n seeded test subtitles plus --extra rows; n = 0: every row, the shard-th of n_shards by row index."""
    rows = [json.loads(l) for l in open(path)]
    key = lambda x: (x["episode"], round(x["start"], 3))
    if n:
        keep = {key(x) for x in random.Random(0).sample(rows, n)} | {(e, round(s, 3)) for e, s in extra}
    else:
        keep = {key(x) for i, x in enumerate(rows) if i % shard[1] == shard[0]}
    out = []
    for x in rows:
        if key(x) not in keep:
            continue
        toks = [t.strip("/") for t in re.sub(r"^\d+\.\s+", "", x["hyp"]).split()]
        for i, t in enumerate(toks):
            out.append({"id": f"{x['episode']}_{x['start']:.3f}_{i}", "episode": x["episode"], "start": x["start"],
                        "sentence": x["sentence"], "glosses": toks, "pos": i,
                        "gold": None, "extra": key(x) in {(e, round(s, 3)) for e, s in extra}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["silver", "icl", "test"], required=True)
    ap.add_argument("--glosses", default="", help="icl, test: outputs.jsonl of t2g_finetune.py --mode icl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300, help="icl: subtitles sampled (seed 0)")
    ap.add_argument("--extra", type=str, default="", help="icl: json list of [episode, start] rows added to the sample")
    ap.add_argument("--shard", type=str, default="0/1", help="test: i/n, every n-th subtitle from the i-th")
    ap.add_argument("--n-ex", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N items only (smoke)")
    a = ap.parse_args()
    P = Pick()
    shard = tuple(map(int, a.shard.split("/")))
    if a.mode == "silver":
        items = items_silver()
    elif a.mode == "icl":
        items = items_icl(a.glosses, a.n, json.loads(a.extra) if a.extra else [])
    else:
        items = items_icl(a.glosses, 0, [], shard)
    if a.limit:
        items = random.Random(1).sample(items, min(a.limit, len(items)))
    todo = [x for x in items if prepare(P, x, a.n_ex)]
    print(f"{len(items)} items, {len(todo)} with candidates; mean candidates {sum(len(x['shown']) for x in todo) / max(1, len(todo)):.2f}", flush=True)
    score = Scorer(a.batch)
    a.out.mkdir(parents=True, exist_ok=True)
    name = "picks.jsonl" if a.mode != "test" else f"picks_{shard[0]}of{shard[1]}.jsonl"
    with open(a.out / name, "w") as f:
        for done, chunk in score(todo):
            for x in chunk:
                f.write(json.dumps({kk: v for kk, v in x.items() if kk != "prompt" or x is todo[0]}, ensure_ascii=False) + "\n")  # one prompt kept
            print(f"{done}/{len(todo)}", flush=True)
    for x in items:
        if not x["shown"]:
            x["pick"] = x["gated"] = None
    nc = "no_candidates.json" if a.mode != "test" else f"no_candidates_{shard[0]}of{shard[1]}.json"
    (a.out / nc).write_text(json.dumps([{k: v for k, v in x.items() if k != "prompt"} for x in items if not x["shown"]], ensure_ascii=False))
    if a.mode == "silver":
        n = len(items)
        ok = lambda key: sum(x.get(key) == x["gold"] for x in items)
        print(json.dumps({"n": n, "rules_top1": ok("rule_pick") / n, "gemma_top1": ok("pick") / n, "gated_top1": ok("gated") / n,
                          "gemma_answered": sum(x.get("pick") is not None for x in items) / n,
                          "candidate_recall": sum(x["gold"] in x["shown"] for x in items) / n}, indent=1))


if __name__ == "__main__":
    main()
