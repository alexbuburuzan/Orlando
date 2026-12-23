"""Retrieve-and-join timing: each sign lasts its BSL 1000 group's median CSLR2 slot (train + val), signs back to back.

CSLR2 slots are stretched so neighbours touch (sign + transition, no pauses), so no gap is added between signs.
Scored on the CSLR2 test slots against one global median for every sign.
"""
import argparse
import csv
import glob
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from t2g_eval import FLAG, Lexicon
from t2g_paths import MANUAL as CSLR2

PAT = re.compile(r"([^\[\]]+)\[([\d.]+)--([\d.]+)\]")


def subtitles(split: str) -> list[list[tuple[str, float]]]:
    """Per unflagged subtitle: (gloss token, slot seconds) in time order."""
    out = []
    for f in sorted(glob.glob(f"{CSLR2}/{split}/*.csv")):
        for row in csv.DictReader(open(f)):
            if FLAG.search(row["english sentence"]):
                continue
            g = [(w.strip().lower(), float(e) - float(s)) for w, s, e in PAT.findall(row["approx gloss sequence"])]
            if g:
                out.append(g)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-count", type=int, default=3, help="groups with fewer training slots use the global median")
    ap.add_argument("--signmatch", help="{group: [median SignMatch span s, count]} from the generator's training windows")
    a = ap.parse_args()
    lex = Lexicon()
    first = lambda tok: min(lex.groups(tok), default=None)  # a token naming several groups takes the lowest id
    slots = defaultdict(list)
    train = [x for s in ("train", "val") for x in subtitles(s)]
    for sub in train:
        for tok, d in sub:
            slots[first(tok)].append(d)
    glob_med = st.median(d for v in slots.values() for d in v)
    table = {g: st.median(v) for g, v in slots.items() if g is not None and len(v) >= a.min_count}
    sm = {int(k): v[0] for k, v in json.load(open(a.signmatch)).items()} if a.signmatch else {}
    # SignMatch spans are the sign without its transition: map them to CSLR2 slots with a line fit on train + val
    xy = [(sm[first(t)], d) for sub in train for t, d in sub if first(t) in sm]
    mx, my = st.mean(x for x, _ in xy), st.mean(y for _, y in xy)
    slope = sum((x - mx) * (y - my) for x, y in xy) / sum((x - mx) ** 2 for x, _ in xy)
    smp = lambda g: my + slope * (sm[g] - mx) if g in sm else glob_med

    preds = {"global": lambda g: glob_med, "group": lambda g: table.get(g, glob_med), "signmatch": smp}
    err = {k: [] for k in preds}
    span = {k: [] for k in preds}
    cover = [0, 0]
    for sub in subtitles("test"):
        tot = dict.fromkeys(preds, 0.0)
        for tok, d in sub:
            g = first(tok)
            cover[0] += g in table; cover[1] += 1
            for k, f in preds.items():
                p = f(g)
                err[k].append(abs(p - d)); tot[k] += p
        real = sum(d for _, d in sub)
        for k in span:
            span[k].append(abs(tot[k] - real) / real)
    res = {"n_train_slots": sum(len(v) for v in slots.values()), "n_groups_timed": len(table), "global_median_s": round(glob_med, 3),
           "signmatch_fit": [round(my - slope * mx, 3), round(slope, 3)],
           "test_signs_with_signmatch": round(sum(first(t) in sm for sub in subtitles("test") for t, _ in sub) / cover[1], 3),
           "test_signs": cover[1], "test_signs_with_group_time": round(cover[0] / cover[1], 3),
           **{f"{k}_sign_mae_s": round(st.mean(v), 3) for k, v in err.items()},
           **{f"{k}_sign_median_abs_err_s": round(st.median(v), 3) for k, v in err.items()},
           **{f"{k}_subtitle_span_rel_err": round(st.median(v), 3) for k, v in span.items()}}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "durations.json").write_text(json.dumps({"global_median_s": glob_med, "min_count": a.min_count,
                                                    "group_median_s": {str(g): round(v, 3) for g, v in sorted(table.items())}}, indent=1) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
