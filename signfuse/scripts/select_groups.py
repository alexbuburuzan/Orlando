#!/usr/bin/env python
"""Pick the largest merged sign groups, their top-scoring spottings and one caption word per group.

Groups come from the dictionary merge JSON (``gloss_groups``); a spotting counts for the group of its
label. Per unit, overlapping spottings of one group (or one base name) keep only the most confident,
any pair at IoU >= 0.5 likewise. The ``--top`` groups with most spottings plus ``--keep`` (the original
experiment glosses, whatever their count) each retain ``--cap`` spottings: up to ``--yt-quota`` from
YouTube-BSL first, the rest by score. Caption words are assigned greedily from the dictionary keywords
(plus base names), heaviest (group, keyword) pairs first, one group per word.

YouTube spottings (YouTube-ASL, YouTube-BSL) are counted and picked only in videos that can be read: indexed at
an allowed rendition (``renditions`` in ``configs/data/youtube_{asl,bsl}.yaml``: 720p only, so annotations on
360p-only videos never become targets) and, for ASL, measured at a usable content rate (``content_fps.json``,
``slowmo.min_content_fps``). BOBSL is broadcast video with no index and is not filtered.
``scripts/select_windows.py`` and the dataset apply the same rule, through ``signfuse.data.source_index``.

    python scripts/select_groups.py \
        --groups data/BOBSL/derived/merge_review/merged_groups_2026-09-07.json \
        --out-dir outputs/selections/bsl1000
    python scripts/select_groups.py --lang asl \
        --groups data/YouTube-ASL/derived/merge_review/merged_groups_2026-10-21.json \
        --out-dir outputs/selections/asl1000

Outputs: ``targets.csv`` (for ``scripts/select_windows.py --targets-csv``), ``groups.json`` (group ->
members, caption word, counts), ``glosses.txt`` (member ids, the dictionary whitelist), ``selection.json``.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from signfuse.data.prompts import strip_variant
from signfuse.data.source_index import usable_videos
from signfuse.utils.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("select_groups")

ORIG10 = ("know", "decide", "show", "give", "man", "book", "woman", "settle", "always", "understand")
LANGS = {  # spotting corpora, dictionary CSV, default --keep and --top per language
    "bsl": {
        "corpora": {
            "bobsl": "data/BOBSL/final_bobsl_spottings.csv",
            "youtube_bsl": "data/YouTube-BSL/final_youtubebsl_spottings.csv",
        },
        "dict_csv": "data/bsl_dictionaries/full_bsl_dictionaries.csv",
        "keep": list(ORIG10),
        "top": 990,
        "data_config": "configs/data/youtube_bsl.yaml",
        "source_fps": "data/YouTube-BSL/derived/source_fps.json",
        "indexed": "youtube_bsl",  # the corpus source_fps covers; BOBSL is not filtered
    },
    "asl": {
        "corpora": {"youtube_asl": "data/YouTube-ASL/final_youtubeasl_spottings.csv"},
        "dict_csv": "data/YouTube-ASL/full_asl_dictionaries.csv",
        "keep": [],
        "top": 1000,
        # videos that may be read: an allowed rendition (``renditions`` in data_config, 720p only) and a usable
        # content rate (``slowmo.min_content_fps``); the same rule select_windows.py and the dataset apply
        "data_config": "configs/data/youtube_asl.yaml",
        "source_fps": "data/YouTube-ASL/derived/source_fps.json",
        "content_fps": "data/YouTube-ASL/derived/content_fps.json",
        "indexed": "youtube_asl",
    },
}
FIELDS = ["dataset", "unit", "start_frame", "end_frame", "label", "score"]
_PATH_CODE = re.compile(r"^[a-z]+_\d+_\d+_\d+_")
_VARIANT = re.compile(r"\d{2,}[a-z]?$")


def base_name(label: str) -> str:
    return _VARIANT.sub("", _PATH_CODE.sub("", label)).lower().replace("-", " ")


def _iou(a: tuple, b: tuple) -> float:
    inter = min(a[2], b[2]) - max(a[1], b[1]) + 1
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[1] + 1) + (b[2] - b[1] + 1) - inter)


def dedup(spots: list[tuple], max_span: int) -> list[tuple]:
    """(score, start, end, label, group, name) per unit; keeps the most confident of overlapping duplicates."""
    kept: list[tuple] = []
    starts: list[int] = []
    for sp in sorted(spots, key=lambda x: -x[0]):
        lo = bisect.bisect_left(starts, sp[1] - max_span)
        hi = bisect.bisect_right(starts, sp[2])
        if any(_iou(sp, k) >= 0.5 or ((k[4] == sp[4] or k[5] == sp[5]) and _iou(sp, k) > 0)
               for k in kept[lo:hi]):
            continue
        at = bisect.bisect_left(starts, sp[1])
        kept.insert(at, sp)
        starts.insert(at, sp[1])
    return kept


def load_events(path: Path, group_of: dict[str, int], min_score: float, max_dur: int,
                videos: set[str] | None = None) -> dict[str, list[tuple]]:
    per_unit: dict[str, list[tuple]] = defaultdict(list)
    n = 0
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            label = row["label"]
            if ":" in label or label not in group_of:
                continue
            if videos is not None and row["id"] not in videos:
                continue
            start, end, score = int(row["start_frame"]), int(row["end_frame"]), float(row["score"])
            if end - start + 1 > max_dur or score < min_score:
                continue
            unit = row.get("video_seg_id") or row["id"]  # YouTube units are segment tracks, frames segment-relative
            per_unit[unit].append((score, start, end, label, group_of[label], strip_variant(label).lower()))
            n += 1
    deduped = {u: dedup(s, max_dur) for u, s in per_unit.items()}
    logger.info("%s: %d units, %d spottings kept, %d after dedup", path.name, len(per_unit), n,
                sum(len(s) for s in deduped.values()))
    return deduped


def assign_names(
    groups: list[list[str]], kept: dict[int, Counter], keywords: dict[str, list[str]], first: dict[int, str],
    min_coverage: float,
) -> dict[int, dict]:
    """One caption word per group. `first` maps a group to the word it claims before anyone; then a plain
    (uncoded, unnumbered) member's own name, then the heaviest word: kept spottings whose label lists it."""
    weights: dict[int, Counter] = {}
    plain: dict[int, set[str]] = {}
    for gi, per_label in kept.items():
        w: Counter = Counter()
        plain[gi] = {base_name(m) for m in groups[gi] if m == base_name(m)}
        for m in groups[gi]:
            for k in set(keywords.get(m, [])) | {base_name(m)}:
                w[k] += per_label.get(m, 0)
        weights[gi] = w
    total = {gi: sum(c.values()) for gi, c in kept.items()}
    pairs = sorted(((n, gi, k) for gi, w in weights.items() for k, n in w.items() if n >= min_coverage * total[gi]),
                   key=lambda x: (x[2] not in plain[x[1]], -x[0], len(x[2]), x[2]))
    taken: dict[str, int] = {}
    names: dict[int, dict] = {}
    for gi, k in first.items():
        names[gi] = {"caption": k, "coverage": round(weights[gi][k] / total[gi], 3), "ambiguous": False}
        taken[k] = gi
    for n, gi, k in pairs:
        if gi in names or k in taken:
            continue
        names[gi] = {"caption": k, "coverage": round(n / total[gi], 3), "ambiguous": False}
        taken[k] = gi
    for gi, per_label in kept.items():  # below min_coverage: the heaviest word not already another group's caption
        if gi in names:
            continue
        free = [(n, k) for k, n in weights[gi].items() if n > 0 and k not in taken]
        if free:
            n, k = max(free, key=lambda x: (x[0], -len(x[1]), x[1]))
            names[gi] = {"caption": k, "coverage": round(n / total[gi], 3), "ambiguous": False, "low_coverage": True}
            taken[k] = gi
            continue
        top = base_name(max(per_label, key=per_label.get))
        n = 2
        while f"{top}{n:02d}" in taken:
            n += 1
        names[gi] = {"caption": f"{top}{n:02d}", "coverage": 0.0, "ambiguous": True}
        taken[names[gi]["caption"]] = gi
    for gi, entry in names.items():
        entry["alternatives"] = [k for k, _ in weights[gi].most_common(6) if k != entry["caption"]]
    return names


def write_outputs(args: argparse.Namespace, groups: list[list[str]], selected: list[int], keep_groups: set[int],
                  counts: Counter, kept_events: list[tuple], kept_labels: dict[int, Counter],
                  names: dict[int, dict]) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "targets.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for dataset, unit, score, start, end, label, _, _ in kept_events:
            writer.writerow({"dataset": dataset, "unit": unit, "start_frame": start, "end_frame": end,
                             "label": label, "score": round(score, 6)})
    (args.out_dir / "glosses.txt").write_text("".join(f"{m}\n" for gi in selected for m in sorted(groups[gi])))
    out_groups = {}
    for gi in selected:
        per_ds = Counter(e[0] for e in kept_events if e[6] == gi)
        out_groups[str(gi)] = {
            **names[gi], "members": sorted(groups[gi]), "n_available": counts[gi], "n_kept": sum(per_ds.values()),
            "kept_by_dataset": dict(per_ds), "kept_by_label": dict(kept_labels[gi]), "kept_group": gi in keep_groups,
        }
    (args.out_dir / "groups.json").write_text(json.dumps(out_groups, indent=1))
    with (args.out_dir / "groups_summary.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["group", "caption", "ambiguous", "coverage", "n_available", "kept_bobsl", "kept_youtube",
                         "members", "alternatives"])
        for gi, v in sorted(out_groups.items(), key=lambda kv: -kv[1]["n_available"]):
            writer.writerow([gi, v["caption"], int(v["ambiguous"]), v["coverage"], v["n_available"],
                             v["kept_by_dataset"].get("bobsl", 0), v["n_kept"] - v["kept_by_dataset"].get("bobsl", 0),
                             " | ".join(v["members"]), ", ".join(v["alternatives"])])
    per_dataset = Counter(e[0] for e in kept_events)
    stats = {
        "lang": args.lang, "groups_json": str(args.groups), "top": args.top, "keep": args.keep, "cap": args.cap,
        "yt_quota": args.yt_quota, "min_score": args.min_score, "max_duration": args.max_duration,
        "exclude": [str(f) for f in args.exclude], "max_count": args.max_count,
        "source_fps": args.source_fps, "renditions": args.renditions, "content_fps": args.content_fps,
        "min_content_fps": args.min_content_fps,
        "n_groups": len(selected), "spottings": {"total": len(kept_events), **per_dataset},
        "ambiguous_names": sorted(names[gi]["caption"] for gi in selected if names[gi]["ambiguous"]),
        "below_cap": {str(gi): counts[gi] for gi in selected if counts[gi] < args.cap},
    }
    (args.out_dir / "selection.json").write_text(json.dumps(stats, indent=1))
    logger.info("target spottings: %d (%s); %d ambiguous names; wrote %s", len(kept_events),
                ", ".join(f"{d}: {n}" for d, n in sorted(per_dataset.items())), len(stats["ambiguous_names"]),
                args.out_dir)



def eligible_videos(args: argparse.Namespace, lang: dict) -> set[str] | None:
    """Videos whose spottings may become targets, or None for no filter. Fills the resolved settings into
    ``args`` so ``selection.json`` records them."""
    args.source_fps = lang.get("source_fps") if args.source_fps is None else (args.source_fps or None)
    if not args.source_fps:
        return None
    dcfg = load_config(lang["data_config"]) if lang.get("data_config") else {}
    if args.renditions is None:
        args.renditions = list(dcfg.get("renditions") or [])
    if args.content_fps is None:
        args.content_fps = lang.get("content_fps")
    if args.min_content_fps is None:
        args.min_content_fps = float((dcfg.get("slowmo") or {}).get("min_content_fps") or 0)
    skip = bool((dcfg.get("slowmo") or {}).get("skip_repeats", False))
    videos = usable_videos(args.source_fps, args.renditions, args.content_fps, args.min_content_fps, skip)
    logger.info("targets only from %d videos (renditions %s, content rate >= %g fps)", len(videos),
                args.renditions or "any", args.min_content_fps if args.content_fps else 0)
    return videos


def corpus_videos(args: argparse.Namespace, lang: dict) -> dict[str, set[str] | None]:
    """Per corpus, the videos whose spottings may become targets (None: no filter). Only the corpus the
    ``source_fps`` index covers (``indexed``) is filtered."""
    videos = eligible_videos(args, lang)
    return {name: videos if name == lang.get("indexed") else None for name in lang["corpora"]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", type=Path, required=True, help="merged gloss_groups JSON (serve.py --export)")
    p.add_argument("--lang", choices=sorted(LANGS), default="bsl", help="sets the corpora and the defaults below")
    p.add_argument("--dict-csv", type=Path, default=None, help="default from --lang")
    p.add_argument("--top", type=int, default=None, help="groups with most spottings, besides --keep (bsl 990, asl 1000)")
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="groups.json files whose groups are skipped")
    p.add_argument("--max-count", type=int, default=None, help="skip groups with more spottings than this")
    p.add_argument("--keep", nargs="*", default=None,
                   help="labels whose groups are always selected (bsl: the original ten, asl: none)")
    p.add_argument("--cap", type=int, default=200, help="spottings kept per group")
    p.add_argument("--yt-quota", type=int, default=20, help="YouTube-BSL spottings guaranteed per group when available")
    p.add_argument("--min-coverage", type=float, default=0.5, help="a caption word must cover this share of the group")
    p.add_argument("--min-score", type=float, default=0.6)
    p.add_argument("--max-duration", type=int, default=60)
    p.add_argument("--source-fps", default=None,
                   help="source_fps.json: only YouTube spottings in videos it indexes at an allowed rendition "
                        "count (default: the language's derived index; '' turns the video filter off)")
    p.add_argument("--renditions", nargs="*", default=None, help="allowed renditions (default: data_config's)")
    p.add_argument("--content-fps", default=None, help="content_fps.json: also drop videos at an unusable rate")
    p.add_argument("--min-content-fps", type=float, default=None, help="default: data_config's slowmo.min_content_fps")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    lang = LANGS[args.lang]
    args.dict_csv = args.dict_csv or Path(lang["dict_csv"])
    args.top = lang["top"] if args.top is None else args.top
    args.keep = lang["keep"] if args.keep is None else args.keep

    gj = json.loads(args.groups.read_text())
    groups: list[list[str]] = gj["gloss_groups"]
    banned = set(gj.get("dataset_remove", [])) | set(gj.get("fingerspelling", []))
    group_of = {m: gi for gi, g in enumerate(groups) for m in g if m not in banned}
    with args.dict_csv.open(newline="") as fh:
        keywords = {r["id_gloss"]: [k.strip().lower() for k in r["keywords"].split(",") if k.strip()]
                    for r in csv.DictReader(fh)}

    videos = corpus_videos(args, lang)
    events: list[tuple] = []  # (dataset, unit, score, start, end, label, group, name)
    for dataset, rel in lang["corpora"].items():
        for unit, spots in load_events(Path(rel), group_of, args.min_score, args.max_duration, videos[dataset]).items():
            events += [(dataset, unit, *s) for s in spots]
    counts = Counter(e[6] for e in events)
    keep_groups = {group_of[label] for label in args.keep}
    excluded = {int(gi) for f in args.exclude for gi in json.loads(f.read_text())}
    if args.max_count is not None:
        excluded |= {gi for gi in counts if counts[gi] > args.max_count}
    ranked = sorted((gi for gi in counts if gi not in keep_groups and gi not in excluded), key=lambda gi: (-counts[gi], gi))
    selected = sorted(keep_groups | set(ranked[: args.top]))
    logger.info("%d groups selected (%d kept + top %d); smallest has %d spottings", len(selected),
                len(keep_groups), args.top, min(counts[gi] for gi in selected))

    per_group: dict[int, list[tuple]] = defaultdict(list)
    for e in events:
        if e[6] in selected:
            per_group[e[6]].append(e)
    kept_events: list[tuple] = []
    kept_labels: dict[int, Counter] = {}
    for gi in selected:
        evs = sorted(per_group[gi], key=lambda e: (-e[2], e[0], e[1], e[3]))
        yt = [e for e in evs if e[0] == "youtube_bsl"][: args.yt_quota]
        chosen = yt + [e for e in evs if e not in yt][: max(0, args.cap - len(yt))]
        kept_events += chosen
        kept_labels[gi] = Counter(e[5] for e in chosen)
    kept_events.sort(key=lambda e: (e[0], e[1], e[3], e[4], e[5]))
    first = {group_of[label]: base_name(label) for label in args.keep}
    names = assign_names(groups, kept_labels, keywords, first, args.min_coverage)

    write_outputs(args, groups, selected, keep_groups, counts, kept_events, kept_labels, names)


if __name__ == "__main__":
    main()
