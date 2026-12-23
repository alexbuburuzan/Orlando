"""Gloss outputs -> timed sign schedule: group by t2g_match.py, the gloss word as mouthing, median SignMatch span each.

Group choice: ``chosen`` (one entry per token) gives the in-context gated choice of t2g_pick.py, the default since
2026-11-08: (group, source) for a token with candidates, None for one without (the rules below apply). A token whose
candidates were all rejected is treated as a word with no group, except that a content word is dropped (its substitute
was among the rejected candidates). --picks reads t2g_pick.py --mode test outputs; without it, the rules alone.

Frames are inclusive: sign 1 covers [X, Y], sign 2 starts at Y + 1 + --gap frames. A gloss with no group: pronouns,
function words and names are dropped (listed in ``dropped``); a word with video is a ``reference: true`` sign timed by
its word's SignMatch spots, else the median; a content word takes its t2g_semantic.py substitute, else is dropped.
"""
import argparse
import json
import re
from pathlib import Path

from t2g_match import Matcher, clean
from t2g_paths import GROUP_MEDIAN as SIGNMATCH, WORD_MEDIAN as WORDS


def tokens(gloss: str) -> list[str]:
    return [t.strip("/") for t in re.sub(r"^\d+\.\s+", "", gloss).split()]


def schedule(match: Matcher, gloss: str, sentence: str, dur: dict, words: dict, fps: float, gap: int,
             chosen: list | None = None) -> tuple[list[dict], list]:
    signs, dropped, t = [], [], 0
    toks = tokens(gloss)
    assert chosen is None or len(chosen) == len(toks)
    for i, tok in enumerate(toks):
        c = chosen[i] if chosen else None
        if c is not None:
            (g, src), rule = c, "gated:" + c[1]
        else:
            g, rule = match(tok)
        if g is None:
            rule = match.kind(tok, sentence)
            if c is not None and rule == "content":
                dropped.append([tok, "rejected"])
                continue
            if rule == "content" and match.semantic.get(clean(tok)) is not None:
                g, rule = match.semantic[clean(tok)], "semantic"
            elif rule != "video":
                dropped.append([tok, rule])
                continue
        parts = tok.split("/")  # mouth the first alternative, or the whole CSLR2 multi-word sign
        mouth = " ".join(parts) if "-".join(parts) in match.lex.phrases else parts[0]
        if g is not None:
            s, src, item = dur[g], "group", {"group": g, "caption": match.caption[g], "reference": False}
        else:
            w = next((f for f in match.keys(tok) if f in words["words"]), None)
            s, src = (words["words"][w][0], "word") if w else (words["global_median_s"], "global")
            item = {"group": None, "caption": tok, "reference": True}
        n = max(1, round(s * fps))
        signs.append({"gloss": tok, **item, "mouthing": mouth, "rule": rule, "start": t, "end": t + n - 1, "duration_from": src})
        t += n + gap
    return signs, dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", help="jsonl with a 'hyp' gloss string per row (t2g_finetune.py --mode icl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=25.0, help="frame rate of the schedule (SignMatch spans are 25 fps)")
    ap.add_argument("--gap", type=int, default=0, help="frames between signs")
    ap.add_argument("--picks", default="", help="dir of t2g_pick.py --mode test picks_*.jsonl: gated group choice")
    a = ap.parse_args()
    picks = {}
    for f in sorted(Path(a.picks).glob("picks_*of*.jsonl")) if a.picks else []:
        for x in map(json.loads, open(f)):
            picks[(x["episode"], round(x["start"], 3), x["pos"])] = (x["gated"], x["gated_src"])
    match = Matcher()
    dur = {int(k): v[0] for k, v in json.load(open(SIGNMATCH)).items()}
    words = json.load(open(WORDS))
    with open(a.out, "w") as f:
        for x in map(json.loads, open(a.outputs)):
            ch = [picks.get((x["episode"], round(x["start"], 3), i)) for i in range(len(tokens(x["hyp"])))] if picks else None
            signs, dropped = schedule(match, x["hyp"], x["sentence"], dur, words, a.fps, a.gap, ch)
            f.write(json.dumps({**x, "fps": a.fps, "signs": signs, "dropped": dropped}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
