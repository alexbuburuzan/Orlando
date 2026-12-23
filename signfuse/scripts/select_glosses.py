#!/usr/bin/env python
"""Pick a frequency-stratified gloss set and its target spottings, and write both to disk.

Gloss ids sharing a base name (``pay``, ``p_003_057_007_pay``) are grouped and only the id with
the most (deduplicated) spottings is retained, so a name is one sign. Retained ids are bucketed by
spotting count and the same number of glosses is drawn from every bucket; ids in the top bucket
keep only their ``--cap`` highest-scoring spottings, lower buckets keep everything.

    python scripts/select_glosses.py \
        --data-config configs/data/bobsl.yaml --data-config configs/data/youtube_bsl.yaml \
        --out-dir outputs/selections/bsl1007

Outputs: ``glosses.txt`` (the whitelist, e.g. for a dictionary component), ``targets.csv`` (the
retained spottings, for ``scripts/select_windows.py --targets-csv``) and ``selection.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omegaconf import OmegaConf

from signfuse.data.datasets.spottings import _filtered_rows, eligible_units, source_for
from signfuse.data.prompts import strip_variant
from signfuse.data.window_select import Spot, dedup_spots
from signfuse.utils.config import load_config
from signfuse.utils.paths import resolve_path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("select_glosses")

# (lo, hi) spotting-count buckets, inclusive; glosses below the lowest are excluded.
BUCKETS = [(200, None), (100, 199), (50, 99), (25, 49), (12, 24)]

FIELDS = ["dataset", "unit", "start_frame", "end_frame", "label", "score"]


def _corpus_config(spec: str, overrides: list[str]):
    """Load ``path`` or ``path:component`` (a mixture component's dataset block)."""
    path, _, component = spec.rpartition(":") if ":" in spec else ("", "", spec)
    cfg = load_config(path or component)
    if path:
        cfg = cfg.components[component].dataset
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))


def _load_events(spec: str, split: str, overrides: list[str]):
    """Every deduplicated spotting of one corpus, as ``(dataset, unit, Spot)``."""
    cfg = _corpus_config(spec, overrides)
    if cfg.filter.get("label_whitelist"):
        raise SystemExit(f"{spec} sets filter.label_whitelist; the selection must see "
                         "the whole vocabulary")
    src = source_for(cfg)
    units = eligible_units(cfg, split, src)
    csv_path = resolve_path(cfg.root) / cfg.spottings_csv
    per_unit: dict[str, list[Spot]] = defaultdict(list)
    for unit, spot, _ in _filtered_rows(csv_path, cfg.filter, units, src):
        per_unit[unit].append(Spot(spot.start, spot.end, spot.label, spot.score))
    events = [(src.name, unit, s) for unit in sorted(per_unit)
              for s in dedup_spots(per_unit[unit])]
    logger.info("%s: %d units, %d spottings after per-unit dedup", src.name, len(per_unit),
                len(events))
    return events


def _dictionary_stems(config_path: str) -> set[str]:
    """Entry ids available in a dictionary corpus (primary tree plus supplement)."""
    cfg = load_config(config_path)
    stems = {p.stem for p in (resolve_path(cfg.root) / cfg.video_dir).glob("*.mp4")}
    sup = cfg.get("supplement") or {}
    if sup.get("enabled", False):
        stems |= {p.stem for p in resolve_path(sup["video_dir"]).glob("*.mp4")}
    return stems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-config", action="append", required=True,
                   help="spottings corpus YAML, or <mixture yaml>:<component>; repeat to pool "
                        "corpora (one language per run)")
    p.add_argument("--dict-config", help="dictionary YAML, to report entry coverage of the selection")
    p.add_argument("--split", default="train")
    p.add_argument("--per-group", type=int, default=200, help="glosses drawn from each bucket")
    p.add_argument("--cap", type=int, default=200,
                   help="spottings kept per gloss in the top bucket, highest scores first")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--override", nargs="*", default=[], help="OmegaConf dotlist, applied to every config")
    args = p.parse_args()

    events = []
    for config_path in args.data_config:
        events += _load_events(config_path, args.split, args.override)

    counts = Counter(s.label for _, _, s in events)

    # `pt:*` / `g:*` are pointing and gesture annotations, not lexical glosses: they have no
    # English word to caption or mouth, and `g:well` would shadow `well`. They stay in the
    # windowing pool (a window should still avoid slicing them) but are never selected.
    lexical = {label for label in counts if ":" not in label}
    if len(lexical) < len(counts):
        logger.info("excluded %d non-lexical ids (pt:/g:)", len(counts) - len(lexical))

    # One sign per base name: of `pay` / `p_003_057_007_pay`, the best-annotated id survives.
    # Case-insensitive — `book` and `b_008_000_013_Book` are the same word.
    by_name: dict[str, list[str]] = defaultdict(list)
    for label in lexical:
        by_name[strip_variant(label).lower()].append(label)
    retained = {max(labels, key=lambda g: (counts[g], g)) for labels in by_name.values()}
    logger.info("%d gloss ids -> %d base names", len(counts), len(by_name))

    selected: dict[str, list[str]] = {}
    for lo, hi in BUCKETS:
        pool = sorted(g for g in retained if lo <= counts[g] <= (hi if hi is not None else counts[g]))
        tag = f"{lo}+" if hi is None else f"{lo}-{hi}"
        rng = random.Random(args.seed ^ zlib.crc32(tag.encode()))
        selected[tag] = sorted(rng.sample(pool, min(args.per_group, len(pool))))
        if len(pool) < args.per_group:
            logger.warning("bucket %s holds only %d retained glosses (< %d)", tag, len(pool),
                           args.per_group)

    chosen = {g for names in selected.values() for g in names}
    top_tag = f"{BUCKETS[0][0]}+"
    kept_events = []
    per_gloss: dict[str, list] = defaultdict(list)
    for ev in events:
        if ev[2].label in chosen:
            per_gloss[ev[2].label].append(ev)
    for gloss in sorted(per_gloss):
        evs = per_gloss[gloss]
        if gloss in selected[top_tag] and len(evs) > args.cap:
            evs = sorted(evs, key=lambda e: (-e[2].score, e[0], e[1], e[2].start))[: args.cap]
        kept_events += evs
    kept_events.sort(key=lambda e: (e[0], e[1], e[2].start, e[2].end, e[2].label))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "glosses.txt").write_text("".join(f"{g}\n" for g in sorted(chosen)))
    with (out_dir / "targets.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for dataset, unit, s in kept_events:
            writer.writerow({"dataset": dataset, "unit": unit, "start_frame": s.start,
                             "end_frame": s.end, "label": s.label, "score": round(s.score, 6)})

    per_dataset = Counter(e[0] for e in kept_events)
    stats = {
        "seed": args.seed, "per_group": args.per_group, "cap": args.cap,
        "configs": args.data_config, "overrides": args.override,
        "glosses": {tag: names for tag, names in selected.items()},
        "bucket_sizes": {tag: len(names) for tag, names in selected.items()},
        "spottings": {"total": len(kept_events), **per_dataset},
        "gloss_counts": {g: counts[g] for g in sorted(chosen)},
    }
    if args.dict_config:
        stems = _dictionary_stems(args.dict_config)
        missing = sorted(g for g in chosen if g not in stems)
        stats["dictionary"] = {"covered": len(chosen) - len(missing), "missing": missing}
        logger.info("dictionary coverage: %d/%d selected glosses have an entry",
                    len(chosen) - len(missing), len(chosen))
    (out_dir / "selection.json").write_text(json.dumps(stats, indent=1))

    logger.info("glosses: %d (%s)", len(chosen),
                ", ".join(f"{t}: {n}" for t, n in stats["bucket_sizes"].items()))
    logger.info("target spottings: %d (%s)", len(kept_events),
                ", ".join(f"{d}: {n}" for d, n in sorted(per_dataset.items())))
    logger.info("wrote %s", out_dir)


if __name__ == "__main__":
    main()
