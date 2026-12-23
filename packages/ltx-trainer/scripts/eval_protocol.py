"""The BSL gloss-timing eval protocol: vocabulary, frequency groups, span layout, suite plans.

Shared by ``eval.py`` and ``signmatch_eval.py``; stdlib only, so the SignMatch overlay
venv can import it. The vocabulary source defaults to the bsl1007 selection
(``BSL_SELECTION_DIR`` overrides).
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import zlib
from collections import defaultdict
from pathlib import Path

NUM_FRAMES = 81
ORIG10 = ("know", "decide", "show", "give", "man", "book", "woman", "settle", "always", "understand")
EXCLUDED = {"man02"}  # captions as "man", quarantined from the latent set
SELECTION_DIR = Path(os.environ.get("BSL_SELECTION_DIR", "signfuse/outputs/selections/bsl1007")).expanduser()
APPENDED_MANIFEST = "appended_10gloss_promptv2.txt"  # in the latent leaf: the migrated 10-gloss clips
GROUP_ORDER = ("orig10", "200+", "100-199", "50-99", "25-49", "12-24", "unseen")

EARLY_START, LATE_END = 8, NUM_FRAMES - 2  # single-gloss placements
PACK_START, PACK_END, PACK_GAP, PACK_MIN_LEN = 4, NUM_FRAMES - 3, 4, 6  # multi-gloss layout
COND_FRAME_IDX = 250  # the signer reference is appended past the window, the geometry cross_clip_cond_p trains
MIX4_REF250, T2V = "mix4_ref250_seeded", "t2v_seeded"
TRAIN_REAL, TRAIN_DERANGED = "mix4_ref250_train_real_seeded", "mix4_ref250_train_deranged_seeded"
TRAIN_PROD_SUITES = (TRAIN_REAL, TRAIN_DERANGED)  # planned by train_prod_eval.py, not plan_suite
# suite -> (cond frame idx or None for text-only, glosses per clip)
SUITES = {MIX4_REF250: (COND_FRAME_IDX, 1), T2V: (None, 1), TRAIN_REAL: (COND_FRAME_IDX, None)}
SUITES[TRAIN_DERANGED] = (COND_FRAME_IDX, None)
DEFAULT_SUITES = (MIX4_REF250, T2V)
# In-context twin of mix4_ref250: a gloss reference below the frame at the span, with the placeholder
# caption (the reference is the only sign cue).
ICL_PLACEHOLDER = "mix4_ref250_icl_placeholder_seeded"
ICL_SUITES = {ICL_PLACEHOLDER: (COND_FRAME_IDX, 1, "placeholder")}
# Text-only, one seeded random span per gloss, one clip per drawn reference; no gloss name, default [SPEECH].
T2V_ICL3 = "t2v_icl3_placeholder_seeded"
ICL_SUITES[T2V_ICL3] = (None, 1, "placeholder")
RANDOM_SPAN_SUITES = {T2V_ICL3: 3}  # suite -> references (= clips) per gloss
SUITES.update({k: v[:2] for k, v in ICL_SUITES.items()})
# Twins of the plain suites whose [SPEECH] names the group's mouthed word at its peak (needs mouthing_vocab.json).
T2V_MOUTH, MIX4_REF250_MOUTH = "t2v_mouth_seeded", "mix4_ref250_mouth_seeded"
MOUTH_SUITES = {T2V_MOUTH: T2V, MIX4_REF250_MOUTH: MIX4_REF250}
SUITES.update({k: SUITES[v] for k, v in MOUTH_SUITES.items()})
MOUTH_PEAK_REL = 0.5  # the prompted mouthing peak sits half-way through the span (data median 0.55)
POSITIONS = ("early", "mid", "late")

_APPENDED = re.compile(r"_(\d{8})_(\d{8})_(\d{8})_(\d{8})_([^/]+)\.pt$")


def out_len(native_len: int) -> int:
    """Inclusive native span length -> length in 81-frame (2x slow-motion) output coords."""
    return 2 * native_len - 1


NATIVE_FRAMES = 41  # the w/o-BiT generators (2026-11-07) train on 41 real 25 fps frames


def to_native(s: int, e: int) -> tuple[int, int]:
    """An 81-frame (BiT) span -> the 41-frame native span: BiT frame 2k is source frame k, an odd start rounds
    down and an odd end up (encode_nobit.py lo / hi, so the captions match what those generators trained on)."""
    return s // 2, (e + 1) // 2


def native_clip(clip: dict, vocab: dict) -> dict:
    """A planned 81-frame clip moved to 41-frame coords: spans and localisation candidates halved alike."""
    if "candidates" in clip:
        cands = clip["candidates"]
    elif len(clip["glosses"]) == 1:
        cands = list(single_spans(vocab[clip["glosses"][0]]["span_len"]).values())
    else:
        cands = clip["spans"]
    return {
        **clip,
        "spans": [list(to_native(*s)) for s in clip["spans"]],
        "candidates": [list(to_native(*s)) for s in cands],
    }


def build_vocab(latent_root: Path, selection_dir: Path = SELECTION_DIR) -> dict[str, dict]:
    """label -> {groups, span_len, n_spottings}; span_len = rounded mean output-coord span."""
    sel = json.loads((selection_dir / "selection.json").read_text())
    groups: dict[str, list[str]] = defaultdict(list)
    for tag, labels in sel["glosses"].items():
        for g in labels:
            groups[g].append(tag)
    for g in ORIG10:
        groups[g].insert(0, "orig10")
    lens: dict[str, list[int]] = defaultdict(list)
    with (selection_dir / "targets.csv").open() as f:
        for r in csv.DictReader(f):
            lens[r["label"]].append(int(r["end_frame"]) - int(r["start_frame"]) + 1)
    selected = set(lens)  # the migrated clips only set lengths for glosses the selection did not draw
    for line in (latent_root / APPENDED_MANIFEST).read_text().splitlines():
        m = _APPENDED.search(line)
        if m and m.group(5) not in selected:
            lens[m.group(5)].append(int(m.group(4)) - int(m.group(3)) + 1)
    vocab = {}
    for g in sorted(groups):
        if g in EXCLUDED:
            continue
        if not lens.get(g):
            raise SystemExit(f"no spottings found for gloss {g!r}; cannot set its span length")
        vocab[g] = {
            "groups": groups[g],
            "span_len": max(PACK_MIN_LEN, round(sum(out_len(n) for n in lens[g]) / len(lens[g]))),
            "n_spottings": len(lens[g]),
        }
    return vocab


def single_spans(span_len: int) -> dict[str, tuple[int, int]]:
    """The three placements of one span: early / mid / late, inclusive."""
    n = min(span_len, LATE_END - EARLY_START + 1)
    return {
        "early": (EARLY_START, EARLY_START + n - 1),
        "mid": (NUM_FRAMES // 2 - n // 2, NUM_FRAMES // 2 - n // 2 + n - 1),
        "late": (LATE_END - n + 1, LATE_END),
    }


def pack_spans(span_lens: list[int]) -> tuple[list[tuple[int, int]], float]:
    """Lay K spans out in order inside [PACK_START, PACK_END] with >= PACK_GAP between them.

    Spans are shrunk by one common factor when their sum overflows; leftover room is spread
    evenly into the gaps, so the first span starts early and the last ends late.
    """
    k = len(span_lens)
    avail = PACK_END - PACK_START + 1 - PACK_GAP * (k - 1)
    scale = min(1.0, avail / sum(span_lens))
    lens = [max(PACK_MIN_LEN, int(n * scale)) for n in span_lens]
    slack = avail - sum(lens)
    if slack < 0:
        raise ValueError(f"{k} spans of {span_lens} cannot fit even at minimum length")
    gaps = [PACK_GAP + slack // (k - 1) + (i < slack % (k - 1)) for i in range(k - 1)]
    spans, pos = [], PACK_START
    for i, n in enumerate(lens):
        spans.append((pos, pos + n - 1))
        pos += n + (gaps[i] if i < k - 1 else 0)
    return spans, round(scale, 4)


def _groups_of(labels: list[str], seed: int, k: int) -> list[list[str]]:
    """Seeded random k-tuples covering every label once (padded with the first labels)."""
    order = list(labels)
    random.Random(seed ^ zlib.crc32(f"pack{k}".encode())).shuffle(order)
    while len(order) % k:
        order.append(order[len(order) % k - 1] if len(order) >= k else order[0])
    return [order[i : i + k] for i in range(0, len(order), k)]


def plan_suite(suite: str, vocab: dict, labels: list[str], seed: int = 0) -> list[dict]:
    """Every clip of one suite, in a deterministic order (sharding indexes into this list)."""
    cond_idx, k = SUITES[suite]
    clips = []
    if suite in RANDOM_SPAN_SUITES:
        for g in labels:
            n = min(vocab[g]["span_len"], LATE_END - EARLY_START + 1)
            s0 = random.Random(seed ^ zlib.crc32(f"{suite}/{g}".encode())).randint(EARLY_START, LATE_END - n + 1)
            span = (s0, s0 + n - 1)
            for i in range(RANDOM_SPAN_SUITES[suite]):
                clip = _clip(suite, cond_idx, f"{g}__ref{i}", [g], [span], ["rand"], 1.0, seed)
                clips.append({**clip, "candidates": [list(span)], "ref_pick": i})
        return clips
    if k == 1:
        for g in labels:
            for pos, span in single_spans(vocab[g]["span_len"]).items():
                clips.append(_clip(suite, cond_idx, f"{g}__{pos}", [g], [span], [pos], 1.0, seed))
        return clips
    for tup in _groups_of(labels, seed, k):
        for r in range(k):
            rot = tup[r:] + tup[:r]
            spans, scale = pack_spans([vocab[g]["span_len"] for g in rot])
            positions = [f"p{i}" for i in range(k)]
            clips.append(_clip(suite, cond_idx, "+".join(rot), rot, spans, positions, scale, seed))
    return clips


def _clip(
    suite: str,
    cond_idx: int | None,
    name: str,
    glosses: list[str],
    spans: list,
    positions: list[str],
    scale: float,
    seed: int,
) -> dict:
    clip = {
        "name": name,
        "suite": suite,
        "cond_frame_idx": cond_idx,
        "glosses": list(glosses),
        "spans": [list(s) for s in spans],
        "positions": list(positions),
        "scale": scale,
        "prompt_seed": seed ^ zlib.crc32(name.encode()),
    }
    if suite in ICL_SUITES:
        clip["icl"] = ICL_SUITES[suite][2]
    return clip


def build_plan(vocab: dict, suites: list[str], groups: list[str] | None = None, seed: int = 0) -> list[dict]:
    labels = [g for g in vocab if not groups or set(vocab[g]["groups"]) & set(groups)]
    return [c for s in suites for c in plan_suite(s, vocab, labels, seed)]


def clip_path(step_dir: Path, clip: dict) -> Path:
    sub = f"{clip['suite']}_{clip['cond_mode']}" if "cond_mode" in clip else clip["suite"]  # pre-2026-09-05 layout
    return step_dir / sub / f"{clip['name']}.mp4"


def write_json_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def load_manifest(step_dir: Path) -> dict:
    return json.loads((step_dir / "manifest.json").read_text())
