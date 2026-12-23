"""Label tables of the BSL route: how often each dictionary label was spotted, and the median SignMatch span per gloss
group and per word over the generator's training clips. A span is the spotting's end minus start time, as SignMatch gives it.
"""
import csv
import json
import re
import statistics as st
from collections import Counter, defaultdict

from t2g_eval import LABEL
from t2g_paths import GROUP_MEDIAN, GROUPS, LABEL_COUNTS, SPOTTINGS, WINDOWS, WORD_MEDIAN

MIN_SCORE = 0.6  # SignMatch similarity floor of the generator's training spottings


def word(label: str) -> str:
    """Label -> the word its span is stored under: dictionary code, last hyphenated part and number removed."""
    return re.sub(r"\d+$", "", re.sub(r"^g:|-[^-]*$", "", LABEL.sub("", label))).lower()


def main() -> None:
    LABEL_COUNTS.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(r["label"] for r in csv.DictReader(open(SPOTTINGS)) if float(r["score"]) >= MIN_SCORE)
    LABEL_COUNTS.write_text(json.dumps(counts) + "\n")

    csv.field_size_limit(1 << 30)
    groups = json.loads(GROUPS.read_text())
    by_group, by_word, seen_g, seen_l = defaultdict(list), defaultdict(list), set(), set()
    for r in csv.DictReader(open(WINDOWS)):
        for s in json.loads(r["spots"]):  # windows overlap: a spotting counts once
            sec, g, lab = (s["end"] - s["start"]) / float(r["fps"]), str(s["group"]), s["label"]
            if g in groups and (r["unit"], g, s["start"]) not in seen_g:
                seen_g.add((r["unit"], g, s["start"])); by_group[g].append(sec)
            if not lab.startswith("pt:") and (r["unit"], lab, s["start"]) not in seen_l:  # pt: = pointing
                seen_l.add((r["unit"], lab, s["start"])); by_word[word(lab)].append(sec)
    med = lambda v: [round(st.median(v), 6), len(v)]
    GROUP_MEDIAN.write_text(json.dumps({g: med(v) for g, v in by_group.items()}) + "\n")
    WORD_MEDIAN.write_text(json.dumps({"global_median_s": round(st.median(x for v in by_word.values() for x in v), 6),
                                       "words": {w: med(v) for w, v in by_word.items()}}) + "\n")
    print(f"{len(counts)} labels; {len(by_group)} groups, {sum(map(len, by_group.values()))} spottings; {len(by_word)} words")


if __name__ == "__main__":
    main()
