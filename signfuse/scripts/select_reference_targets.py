#!/usr/bin/env python
"""Keep the top-scoring spottings per label from a select_groups.py targets.csv: the windows references are cut from.

    python scripts/select_reference_targets.py outputs/selections/bsl1000_unseen/targets.csv \
        --per-label 5 --out outputs/selections/bsl1000_unseen/targets_refs.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("targets", type=Path)
    p.add_argument("--per-label", type=int, default=5)
    p.add_argument(
        "--per-unit",
        type=int,
        default=1,
        help="spottings of one label kept per unit (video)",
    )
    p.add_argument("--datasets", nargs="*", default=["bobsl"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    with args.targets.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = [r for r in reader if r["dataset"] in args.datasets]
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    kept = []
    for label, rs in sorted(by_label.items()):
        per_unit: Counter = Counter()
        for r in sorted(rs, key=lambda r: -float(r["score"])):
            if per_unit[r["unit"]] >= args.per_unit:
                continue
            kept.append(r)
            per_unit[r["unit"]] += 1
            if sum(per_unit.values()) >= args.per_label:
                break
    kept.sort(key=lambda r: (r["dataset"], r["unit"], int(r["start_frame"])))
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    print(
        f"{len(kept)} spottings over {len(by_label)} labels from {len(rows)} -> {args.out}"
    )


if __name__ == "__main__":
    main()
