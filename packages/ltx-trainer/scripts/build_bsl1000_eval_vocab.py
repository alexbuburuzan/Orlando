"""Eval vocabulary for the bsl1000 group line: one prompted entry per group, the full member list for ranking.

A group is prompted by its caption word (verbatim, as trained) under a representative member label that has a
SignMatch dictionary entry; ``rank_vocab.json`` + ``gloss_groups.json`` let signmatch_eval.py rank every member
and collapse them per group (``gtop`` / ``gspan`` = a hit on any member of the prompted group).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_protocol as ep
from signmatch_eval import DEFAULT_DICT_CACHES

SUBSET = Path("data/subsets/bsl1000")


def n_available_tag(n: int) -> str:
    for tag, lo in (("200+", 200), ("100-199", 100), ("50-99", 50), ("25-49", 25)):
        if n >= lo:
            return tag
    return "12-24"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--groups-json", type=Path, default=SUBSET / "source/groups.json")
    ap.add_argument("--selection-json", type=Path, default=SUBSET / "source/selection.json")
    ap.add_argument("--targets-csv", type=Path, default=ep.SELECTION_DIR.parent / "bsl1000/targets.csv")
    ap.add_argument("--dict-cache", type=Path, nargs="+", default=DEFAULT_DICT_CACHES)
    ap.add_argument("--out-dir", type=Path, default=SUBSET)
    args = ap.parse_args()

    groups = json.loads(args.groups_json.read_text())
    keep = set(json.loads(args.selection_json.read_text())["keep"])
    in_dict: set[str] = set()
    for d in args.dict_cache:
        in_dict |= set(np.load(d / "names.npy").tolist())
    lens: dict[str, list[int]] = defaultdict(list)
    with args.targets_csv.open() as f:
        for r in csv.DictReader(f):
            lens[r["label"]].append(ep.out_len(int(r["end_frame"]) - int(r["start_frame"]) + 1))

    vocab, rank_vocab, gloss_groups = {}, {}, []
    for gid, g in sorted(groups.items(), key=lambda kv: int(kv[0])):
        members = sorted(g["members"])
        missing = [m for m in members if m not in in_dict]
        if missing:
            raise SystemExit(f"group {gid} ({g['caption']}): members without a dictionary entry: {missing}")
        kept = g.get("kept_by_label", {})
        rep = max(members, key=lambda m: (kept.get(m, 0), -members.index(m)))
        spans = [n for m in members for n in lens.get(m, [])]
        if not spans:
            raise SystemExit(f"group {gid} ({g['caption']}): no spottings in {args.targets_csv}")
        tags = (["orig10"] if g["caption"] in keep else []) + [n_available_tag(g["n_available"])]
        span_len = max(ep.PACK_MIN_LEN, round(sum(spans) / len(spans)))
        entry = {"groups": tags, "span_len": span_len, "n_spottings": len(spans)}
        if rep in vocab:
            raise SystemExit(f"representative {rep} already used; groups share a member")
        vocab[rep] = {**entry, "caption": g["caption"], "group_id": int(gid), "members": members}
        for m in members:
            rank_vocab[m] = {**entry, "groups": [f"group:{gid}"], "n_spottings": len(lens.get(m, []))}
        gloss_groups.append(members)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "vocab.json").write_text(json.dumps(vocab, indent=1))
    (args.out_dir / "rank_vocab.json").write_text(json.dumps(rank_vocab, indent=1))
    (args.out_dir / "gloss_groups.json").write_text(json.dumps({"gloss_groups": gloss_groups}))
    caps = [v["caption"] for v in vocab.values()]
    print(  # noqa: T201
        f"{len(vocab)} groups, {len(rank_vocab)} member labels, {sum(c in in_dict for c in caps)} captions are "
        f"dictionary names, {sum(r == v['caption'] for r, v in vocab.items())} representatives equal the caption; "
        f"span_len mean {np.mean([v['span_len'] for v in vocab.values()]):.1f} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
