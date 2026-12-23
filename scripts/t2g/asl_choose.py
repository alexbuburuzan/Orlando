"""ASL glosses -> timed sign schedule, in the format of t2g_schedule.py: the gloss group of each word chosen in context by
Gemma (the prompt and the rule of t2g_pick.py), and the group's median duration (App. A.5).

A number becomes its words (300 -> THREE HUNDRED, 4.09 -> FOUR POINT ZERO NINE). A hyphenated gloss is one sign when a
group is named by it, else its parts. A sign shown in context lasts the median over all spottings.
"""
import argparse
import html
import json
import random
import re
from collections import Counter
from pathlib import Path

from asl_match import ONES, TENS, Matcher, base, clean
from t2g_paths import ASL_GROUPS, ASL_TABLES
from t2g_pick import LETTERS, Scorer
from t2g_specs import MIN_SIGN

ORDINALS = dict(zip("1 2 3 4 5 6 7 8 9 10".split(), "first second third fourth fifth sixth seventh eighth ninth tenth".split()))
INSTR = (
    "We translate an English sentence into American Sign Language (ASL). A gloss sequence lists the signs in signing "
    "order, each written as an English word. For one gloss word, choose the sign an ASL signer would use for it "
    "in this sentence.\n\n"
    "The candidates come from a fixed vocabulary of signs. Each is shown with its name, other English words it is "
    "listed under, and captions of YouTube videos during which a signer produced that sign (the sign matches "
    "one word or idea of that caption). Judge a sign by what its examples show it means; a name can mislead, because "
    "one sign carries several meanings and some names were chosen only to keep names unique.\n\n"
    "The signer also mouths the English word, so a sign with the same meaning, or a slightly more general one, is "
    "fine (lioness -> ANIMAL). A sign for a different meaning of the word, or for a word that often appears near it, "
    "is wrong. Choose \"none\" if no candidate means this word in this sentence."
)


def number_words(n: int) -> list[str]:
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    unit, name = next((u, w) for u, w in ((1000000, "million"), (1000, "thousand"), (100, "hundred")) if n >= u)
    return number_words(n // unit) + [name] + (number_words(n % unit) if n % unit else [])


def number_tokens(raw: str) -> list[str] | None:
    """The words of a number, also of 7x50 and 1st; a digit Gemma glued to a word is cut off (1sometimes, 0range)."""
    t = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", raw).lower().replace(",", "")
    if re.fullmatch(r"\d+", t):
        return number_words(int(t))
    if re.fullmatch(r"\d+\.\d+", t):
        a, b = t.split(".")
        return number_words(int(a)) + ["point"] + [ONES[int(c)] for c in b]
    if m := re.fullmatch(r"(\d+)x(\d+)", t):
        return number_words(int(m[1])) + ["by"] + number_words(int(m[2]))
    if m := re.fullmatch(r"(\d+)(st|nd|rd|th)", t):
        return [ORDINALS.get(m[1], " ".join(number_words(int(m[1]))) + "th")]
    if m := re.fullmatch(r"0([a-z]{3,})", t):
        return ["o" + m[1]]
    if m := re.fullmatch(r"\d+([a-z]{3,})", t):
        return [m[1]]
    return None


def tokens(gloss: str, m: Matcher) -> list[str]:
    out = []
    for raw in re.sub(r"^\s*\d+\.\s+", "", gloss).split():  # "1. YOU ...": list numbering Gemma sometimes adds
        if (n := number_tokens(raw)) is not None:
            out += [w for w in map(clean, n) if w]
        elif c := clean(raw):
            split = "-" in c and not m.candidates(c)[0]
            out += [p for p in map(clean, c.split("-")) if p] if split else [c]
    return out


def prompt(text: str, glosses: list[str], pos: int, shown: list[int], usage: dict) -> str:
    def show(g: int) -> str:
        u = usage[str(g)]
        also = sorted({base(m) for m in u["members"]} - {u["caption"].lower(), ""})
        ex = " | ".join(f"\"{html.unescape(e['caption'])[:160]}\"" for e in u["examples"][:3])
        return f"{u['caption'].upper()}" + (f" (also listed as: {', '.join(also[:8])})" if also else "") + f". Examples: {ex}"

    lines = [INSTR, "", f"Sentence: {text}", f"Gloss sequence: {' '.join(glosses)}",
             f"Word: \"{glosses[pos]}\" (gloss {pos + 1} of {len(glosses)})", "", "Candidates:"]
    lines += [f"({L}) {show(g)}" for L, g in zip(LETTERS, shown)]
    return "\n".join([*lines, f"({LETTERS[len(shown)]}) none of these", "", "Answer with one letter."])


def items_of(row: dict, m: Matcher, usage: dict) -> list[dict]:
    """One item per word: the rule pick, the candidates in a seeded order, and the prompt when there are any."""
    toks, out = tokens(row["gloss"], m), []
    for i, t in enumerate(toks):
        cands, rule_pick, rule = m.candidates(t)
        x = {"id": f"{row['id']}_{i}", "tok": t, "rule_pick": rule_pick, "rule": rule, "candidates": cands, "shown": [g for g, _ in cands]}
        random.Random(x["id"]).shuffle(x["shown"])
        if x["shown"]:
            x["prompt"] = prompt(row["text"], [t.upper() for t in toks], i, x["shown"], usage)
        out.append(x)
    return out


def schedule(row: dict, items: list[dict], m: Matcher, dur: dict) -> dict:
    signs, dropped = [], []
    for x in items:
        g, rule = (x["gated"], "gated:" + x["gated_src"]) if x["shown"] else (x["rule_pick"], x["rule"])
        kind = None if g is not None else m.kind(x["tok"], row["text"])
        if kind not in (None, "content"):
            dropped.append([x["tok"], kind])
            continue
        named = {"group": g, "caption": m.caption[g], "reference": False} if g is not None else {"group": None, "caption": x["tok"], "reference": True}
        n = max(MIN_SIGN, round(dur["group"].get(str(g), dur["global"]))) if g is not None else round(dur["global"])
        signs.append({"gloss": x["tok"], **named, "mouthing": x["tok"].split("/")[0].replace("-", " "), "rule": rule, "frames": n})
    return {"name": row["id"], "sentence": row["text"], "hyp": row["gloss"], "signs": signs, "dropped": dropped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("glosses", type=Path, help="asl_translate.py output")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    m, usage = Matcher(), json.load(open(ASL_TABLES / "group_usage.json"))
    rows = json.load(open(a.glosses))
    items = [items_of(r, m, usage) for r in rows]
    todo = sorted((x for xs in items for x in xs if x["shown"]), key=lambda x: len(x["prompt"]))
    print(f"{len(rows)} sentences, {sum(map(len, items))} words, {len(todo)} with candidates", flush=True)
    for done, _ in Scorer(a.batch, str(ASL_GROUPS))(todo):
        if done % 100 < a.batch:
            print(f"{done}/{len(todo)}", flush=True)
    dur = json.load(open(ASL_TABLES / "durations.json"))
    out = [schedule(r, xs, m, dur) for r, xs in zip(rows, items)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(dict(Counter("in context" if s["reference"] else "named" for r in out for s in r["signs"])), sum(len(r["dropped"]) for r in out), "dropped")


if __name__ == "__main__":
    main()
