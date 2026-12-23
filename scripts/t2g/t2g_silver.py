"""Silver word -> group pairs for t2g_pick.py --mode silver: CSLR2 train slots whose middle half holds the midpoint of a
SignMatch spotting (score >= 0.75) of a BSL 1000 group. They check the word -> group step; nothing is tuned on test.
"""
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

from t2g_finetune import PAT
from t2g_paths import MANUAL, SILVER, SPOTTINGS, USAGE

MIN_SCORE = 0.75


def main() -> None:
    usage = json.loads(USAGE.read_text())
    member = {m: int(g) for g, u in usage.items() for m in u["members"]}
    files = sorted(glob.glob(f"{MANUAL}/train/*.csv"))
    episodes, spots = {Path(f).stem for f in files}, defaultdict(list)
    for r in csv.DictReader(open(SPOTTINGS)):
        ep, g = r["video_file"][:-4], member.get(r["label"])
        if g is not None and ep in episodes and float(r["score"]) >= MIN_SCORE:
            spots[ep].append(((float(r["start_time"]) + float(r["end_time"])) / 2, g, r["label"], float(r["score"])))
    out = []
    for f in files:
        ep = Path(f).stem
        for row in csv.DictReader(open(f)):
            gl = PAT.findall(row["approx gloss sequence"])
            for i, (w, s, e) in enumerate(gl):
                s, e = float(s), float(e)
                q = (e - s) / 4
                hit = [(sc, g, lab) for t, g, lab, sc in spots[ep] if s + q <= t < e - q]
                if hit:
                    sc, g, lab = max(hit)
                    out.append({"word": w.strip().lower(), "sentence": row["english sentence"].strip(),
                                "glosses": [x[0].strip().lower() for x in gl], "pos": i, "group": g,
                                "caption": usage[str(g)]["caption"], "label": lab, "score": round(sc, 3), "episode": ep})
    SILVER.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    print(len(out), "pairs,", len({x["word"] for x in out}), "words,", len({x["group"] for x in out}), "groups")


if __name__ == "__main__":
    main()
