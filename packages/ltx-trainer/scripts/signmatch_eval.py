"""Quantitative SignMatch scoring of eval outputs (manifest-driven, see eval_protocol.py).

One batched forward per clip gives a row per prompted gloss; metrics and aggregates
land in ``<step_dir>/signmatch_eval/``. Needs the signmatch overlay venv:

    third_party/signmatch_oxford/.venv/bin/python packages/ltx-trainer/scripts/signmatch_eval.py \\
        outputs/<experiment>/run_<ts>/eval/step01000
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_protocol as ep

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SIGNMATCH = Path("third_party/signmatch_oxford").expanduser()
DERIVED = Path("data/bsl_dictionaries/derived/signmatch").expanduser()
DEFAULT_DICT_CACHES = [DERIVED / "signbank", DERIVED / "bsldict"]
DEFAULT_PAIRS = DERIVED / "pairs_csvonly_ge0.8.csv"
CUTOUT_ROOT = Path("data/cutouts")
LEGACY_RE = re.compile(r"(?P<gloss>[a-z]+)__f(?P<s>\d+)-(?P<e>\d+)\.mp4")
_CODE = re.compile(r"^[a-z]_\d{3}_\d{3}_\d{3}_")
_VARIANT = re.compile(r"\d+[a-z]?$")


def base_word(label: str) -> str:
    return _VARIANT.sub("", _CODE.sub("", label)).lower()


# ----------------------------------------------------------------------------- inputs


def find_step_dirs(paths: list[Path]) -> list[Path]:
    dirs = []
    for p in paths:
        if (p / "manifest.json").exists() or list(p.glob("*.mp4")):
            dirs.append(p)
        else:
            dirs.extend(sorted(d for d in p.glob("**/eval/step*") if d.is_dir()))
    if not dirs:
        raise SystemExit(f"no step directories under {[str(p) for p in paths]}")
    return dirs


def legacy_manifest(step_dir: Path) -> dict:
    """Synthesise a manifest for the old flat layout (10 glosses x 3 fixed spans, frame0 only)."""
    clips, spans = [], set()
    for vp in sorted(step_dir.glob("*.mp4")):
        m = LEGACY_RE.fullmatch(vp.name)
        if m:
            spans.add((int(m["s"]), int(m["e"])))
            clips.append((vp, m["gloss"], int(m["s"]), int(m["e"])))
    spans = sorted(spans)
    vocab = {g: {"groups": ["orig10"], "span_len": 30, "n_spottings": 0} for _, g, _, _ in clips}
    out = []
    for vp, g, s, e in clips:
        out.append(
            {
                "name": vp.stem,
                "path": str(vp),
                "suite": "s1",
                "cond_mode": "frame0",
                "glosses": [g],
                "spans": [[s, e]],
                "positions": [ep.POSITIONS[spans.index((s, e))]],
                "scale": 1.0,
                "candidates": [list(x) for x in spans],
            }
        )
    return {"vocab": vocab, "clips": out, "legacy": True}


def manifest_interp(m: dict, cli: int | None) -> int:
    """Rendered frames per real frame: the manifest's (41-frame w/o-BiT renders: 1), else 2 (81-frame BiT)."""
    stored = m.get("interp", 2)
    if cli is not None and cli != stored:
        raise SystemExit(f"--interp {cli} contradicts the manifest's {stored} ({m.get('num_frames')} frames)")
    return stored


def load_clips(step_dir: Path) -> dict:
    """The manifest, with every clip's path and its localisation candidate spans filled in."""
    if not (step_dir / "manifest.json").exists():
        return legacy_manifest(step_dir)
    m = ep.load_manifest(step_dir)
    if m.get("num_frames", ep.NUM_FRAMES) != ep.NUM_FRAMES and any("candidates" not in c for c in m["clips"]):
        raise SystemExit(f"{step_dir}: {m['num_frames']}-frame manifest without candidates; 81-frame ones would be wrong")
    for c in m["clips"]:
        c.setdefault("path", str(ep.clip_path(step_dir, c)))
        if "candidates" not in c:
            if len(c["glosses"]) == 1:
                c["candidates"] = [list(s) for s in ep.single_spans(m["vocab"][c["glosses"][0]]["span_len"]).values()]
            else:
                c["candidates"] = [list(s) for s in c["spans"]]
    return m


def embed_dictionary(glosses: list[str], caches: list[Path]) -> torch.Tensor:
    """Rows of the merged encode_dict_npy.py caches, in ``glosses`` order (L2-normalised)."""
    index = {}
    for d in caches:
        if not (d / "embeddings.npy").exists():
            raise SystemExit(f"no dictionary cache at {d}; build it with signmatch_oxford/scripts/encode_dict_npy.py")
        emb, names = np.load(d / "embeddings.npy"), np.load(d / "names.npy").tolist()
        for i, n in enumerate(names):
            index.setdefault(n, emb[i])
    missing = [g for g in glosses if g not in index]
    if missing:
        raise SystemExit(
            f"glosses missing from every dictionary cache: {missing[:10]}{'...' if len(missing) > 10 else ''}"
        )
    return torch.from_numpy(np.stack([index[g] for g in glosses]))


def near_duplicate_clusters(glosses: list[str], pairs_csv: Path) -> list[int]:
    """Cluster id per gloss: union of same-base-word and dictionary-cosine>=0.8 pairs."""
    parent = list(range(len(glosses)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    idx = {g: i for i, g in enumerate(glosses)}
    by_word: dict[str, list[int]] = defaultdict(list)
    for g, i in idx.items():
        by_word[base_word(g)].append(i)
    pairs = [v for v in by_word.values() if len(v) > 1]
    if pairs_csv.exists():
        with pairs_csv.open() as f:
            for r in csv.DictReader(f):
                if r["name_a"] in idx and r["name_b"] in idx:
                    pairs.append([idx[r["name_a"]], idx[r["name_b"]]])
    for group in pairs:
        for j in group[1:]:
            parent[find(j)] = find(group[0])
    return [find(i) for i in range(len(glosses))]


def read_frames(path: str, stride: int) -> torch.Tensor:
    """mp4 or .npy.zst cut-out -> preprocessed native-rate frames ``[T, 3, 224, 224]``."""
    from signmatch.video import preprocess_frames, read_video_frames

    if path.endswith(".npy.zst"):
        raw = subprocess.run(["zstd", "-dcq", path], capture_output=True, check=True).stdout
        return preprocess_frames(list(np.load(io.BytesIO(raw))[::stride]))
    return preprocess_frames(read_video_frames(path, frame_stride=stride))


# ----------------------------------------------------------------------------- scoring


def centered_window(frames: torch.Tensor, center: float, window: int) -> torch.Tensor:
    start = round(center - (window - 1) / 2)
    idx = torch.arange(start, start + window).clamp(0, frames.shape[0] - 1)
    return frames[idx]


def interval_iou(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    return inter / (a1 - a0 + b1 - b0 - inter)


def span_center_iou(center: float, s: int, e: int, interp: int) -> float:
    """IoU of two sign-duration intervals: one at `center`, one at the span's."""
    half = (e - s + 1) / interp / 2
    c_gt = (s + e) / 2 / interp
    return interval_iou(center - half, center + half, c_gt - half, c_gt + half)


def average_precision(dets: list[tuple[float, bool]], n_pos: int) -> float:
    tp = fp = 0
    ap = 0.0
    for _, is_tp in sorted(dets, key=lambda d: -d[0]):
        if is_tp:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return ap / n_pos if n_pos else 0.0


def rank_of(scores: torch.Tensor, i: int) -> int:
    return int((scores > scores[i]).sum()) + 1


RANK_VERSION = 4  # 4 = window embeddings stored (scores rebuilt at aggregation); older shards must be re-scored


def min_window_rank(S: torch.Tensor, i: int) -> int:
    """Best rank of gloss i in any single window of a [W, G] stack (top-k = in some window's k best)."""
    return int((S[:, i, None] < S).sum(1).min()) + 1


def gloss_group_ids(glosses: list[str], path: Path | None) -> list[int] | None:
    """Dense similarity-group id per gloss from a ``gloss_groups`` JSON; unmatched glosses stay singletons."""
    if path is None:
        return None
    member = {m: gid for gid, grp in enumerate(json.load(path.open())["gloss_groups"]) for m in grp}
    ids: dict[int | str, int] = {}
    return [ids.setdefault(member.get(g, f"solo:{g}"), len(ids)) for g in glosses]


def collapse_groups(S: torch.Tensor, groups: list[int]) -> torch.Tensor:
    """Max over group members: [..., n_glosses] scores -> [..., n_groups]."""
    gidx = torch.tensor(groups)
    out = torch.full((*S.shape[:-1], max(groups) + 1), -torch.inf, dtype=S.dtype)
    return out.scatter_reduce_(-1, gidx.expand_as(S), S, "amax")


def score_clip(native: torch.Tensor, clip: dict, model, D: torch.Tensor, args) -> dict:  # noqa: ANN001
    """One batched forward -> similarity stacks for the accuracy, candidate-span and sliding windows."""
    from signmatch import match
    from signmatch.video import WINDOW

    last = max(native.shape[0] - WINDOW, 0)
    acc_starts = list(range(0, last + 1, args.acc_stride))
    if acc_starts[-1] != last:
        acc_starts.append(last)
    acc = [centered_window(native, a0 + (WINDOW - 1) / 2, WINDOW) for a0 in acc_starts]
    loc = []
    for ls, le in clip["candidates"]:
        seg = native[round(ls / args.interp) : le // args.interp + 1]
        if seg.shape[0] >= WINDOW:
            seg = centered_window(seg, (seg.shape[0] - 1) / 2, WINDOW)
        left = (WINDOW - seg.shape[0]) // 2
        right = WINDOW - seg.shape[0] - left
        loc.append(torch.cat([seg[:1].repeat(left, 1, 1, 1), seg, seg[-1:].repeat(right, 1, 1, 1)]))
    pad = WINDOW // 2  # edge-pad so window centers can reach the outer spans
    padded = torch.cat([native[:1].repeat(pad, 1, 1, 1), native, native[-1:].repeat(pad, 1, 1, 1)])
    starts = list(range(0, padded.shape[0] - WINDOW + 1, args.slide_stride))
    centers = [a0 + (WINDOW - 1) / 2 - pad for a0 in starts]
    batch = torch.stack([*acc, *loc, *[padded[a2 : a2 + WINDOW] for a2 in starts]])
    E = model.encode_continuous(batch.permute(0, 2, 1, 3, 4).contiguous().to(args.device), args.chunk_size).cpu()
    n_acc, n_loc = len(acc), len(loc)
    sc = {"E_acc": E[:n_acc], "E_loc": E[n_acc : n_acc + n_loc], "E_slide": E[n_acc + n_loc :], "centers": centers}
    return {**sc, **scores_from_embeddings(sc, D)}


def scores_from_embeddings(sc: dict, D: torch.Tensor) -> dict:
    """Similarity stacks against dictionary ``D`` from the stored window embeddings (CPU, any dictionary)."""
    from signmatch import match  # noqa: PLC0415

    return {f"S_{k}": match(sc[f"E_{k}"].float(), D) for k in ("acc", "loc", "slide")}


def target_rows(
    clip: dict,
    sc: dict,
    glosses: list[str],
    clusters: list[int],
    orig10_idx: list[int],
    interp: int,
    groups: list[int] | None = None,
) -> list[dict]:
    """One row per prompted gloss of the clip."""
    rows = []
    S_acc, S_loc, S_slide = sc["S_acc"], sc["S_loc"], sc["S_slide"]
    pooled = S_acc.max(0).values
    pred = int(pooled.argmax())
    if groups is not None:
        G_acc, G_loc = collapse_groups(S_acc, groups), collapse_groups(S_loc, groups)
    for g, span, pos in zip(clip["glosses"], clip["spans"], clip["positions"], strict=True):
        gi = glosses.index(g)
        j = clip["candidates"].index(list(span))
        b = int(S_slide[:, gi].argmax())
        row = {
            "name": clip["name"],
            "suite": clip["suite"],
            "gloss": g,
            "position": pos,
            "span": f"{span[0]}-{span[1]}",
            "scale": clip.get("scale", 1.0),
            "n_glosses": len(clip["glosses"]),
            "pred": glosses[pred],
            "rank": min_window_rank(S_acc, gi),
            "cluster_hit": clusters[pred] == clusters[gi],
            "target": round(float(pooled[gi]), 4),
            "span_rank": rank_of(S_loc[j], gi),
            "peak_iou": round(span_center_iou(sc["centers"][b], span[0], span[1], interp), 4),
            "peak_center": round(sc["centers"][b] * interp, 2),  # video frame of the best window for the prompted gloss (timing offset check, 14 Nov)
        }
        if groups is not None:
            row["grank"] = min_window_rank(G_acc, groups[gi])
            row["gspan_rank"] = rank_of(G_loc[j], groups[gi])
        if gi in orig10_idx:
            row["rank10"] = min_window_rank(S_acc[:, orig10_idx], orig10_idx.index(gi))
        rows.append(row)
    return rows


def agg(rows: list[dict]) -> dict:
    m = len(rows)
    out = {
        "n": m,
        "top1": sum(r["rank"] == 1 for r in rows) / m,
        "top3": sum(r["rank"] <= 3 for r in rows) / m,
        "top10": sum(r["rank"] <= 10 for r in rows) / m,
        "mrr": statistics.mean(1 / r["rank"] for r in rows),
        "cluster_top1": statistics.mean(r["cluster_hit"] for r in rows),
        "span_top1": sum(r["span_rank"] == 1 for r in rows) / m,
        "span_top3": sum(r["span_rank"] <= 3 for r in rows) / m,
        "span_top10": sum(r["span_rank"] <= 10 for r in rows) / m,
        "peak_iou": statistics.mean(r["peak_iou"] for r in rows),
        "mean_target": statistics.mean(r["target"] for r in rows),
    }
    grp = [r for r in rows if "grank" in r]
    if grp:
        for k in (1, 3, 10):
            out[f"gtop{k}"] = sum(r["grank"] <= k for r in grp) / len(grp)
    gspan = [r for r in rows if "gspan_rank" in r]
    if gspan:
        for k in (1, 3, 10):
            out[f"gspan_top{k}"] = sum(r["gspan_rank"] <= k for r in gspan) / len(gspan)
    ten = [r for r in rows if "rank10" in r]
    if ten:
        out["top1_10way"] = sum(r["rank10"] == 1 for r in ten) / len(ten)
        out["n_10way"] = len(ten)
    return out


def suite_map(clips: list[dict], scores: list[dict], glosses: list[str], ious: list[float], interp: int) -> dict:
    """Per-gloss AP over every clip's peak window, averaged over the glosses prompted in the suite."""
    prompted = sorted({g for c in clips for g in c["glosses"]})
    aps = {t: [] for t in ious}
    for g in prompted:
        gi = glosses.index(g)
        dets, n_pos = [], 0
        for c, sc in zip(clips, scores, strict=True):
            b = int(sc["S_slide"][:, gi].float().argmax())
            iou = 0.0
            if g in c["glosses"]:
                n_pos += 1
                s, e = c["spans"][c["glosses"].index(g)]
                iou = span_center_iou(sc["centers"][b], s, e, interp)
            dets.append((float(sc["S_slide"][b, gi]), iou))
        for t in ious:
            aps[t].append(average_precision([(s_, i >= t) for s_, i in dets], n_pos))
    return {f"{t:g}": statistics.mean(v) for t, v in aps.items()}


def _raw_entry(c: dict, sc: dict) -> dict:
    """What the aggregator needs per clip: identity + the SignMatch embedding of every window inferred (fp16,
    L2-normalised 512-d) so ranks / mAP can be recomputed on CPU against any dictionary."""
    return {
        "name": c["name"],
        "suite": c["suite"],
        "glosses": c["glosses"],
        "spans": c["spans"],
        "E_acc": sc["E_acc"].half(),
        "E_loc": sc["E_loc"].half(),
        "E_slide": sc["E_slide"].half(),
        "centers": sc["centers"],
    }


def _vocab_tables(m: dict, args: argparse.Namespace) -> tuple[list[str], list[int], list[int], list[int] | None]:
    if args.vocab_root:  # score against a full latent set's vocabulary (e.g. legacy 10-gloss dirs vs 1007-way)
        m["vocab"] = {**m["vocab"], **ep.build_vocab(args.vocab_root)}
    if args.rank_vocab_json:  # extra ranking labels (bsl1000 group members); the manifest's entries win
        m["vocab"] = {**json.loads(args.rank_vocab_json.read_text()), **m["vocab"]}
    glosses = sorted(m["vocab"])
    clusters = near_duplicate_clusters(glosses, args.pairs_csv)
    orig10_idx = [glosses.index(g) for g in ep.ORIG10 if g in glosses]
    return glosses, clusters, orig10_idx, gloss_group_ids(glosses, args.gloss_groups)


def _shard_dict(rows: list[dict], raw: list[dict], glosses: list[str], args: argparse.Namespace) -> dict:
    return {"rows": rows, "raw": raw, "glosses": glosses, "rank_version": RANK_VERSION, "acc_stride": args.acc_stride}


def score_shard(step_dir: Path, out_dir: Path, model, args) -> Path:  # noqa: ANN001
    """Score this shard's rendered clips and dump rows + sliding-window stacks for the aggregator."""
    m = load_clips(step_dir)
    args.interp = manifest_interp(m, args.interp_cli)
    glosses, clusters, orig10_idx, groups = _vocab_tables(m, args)
    D = embed_dictionary(glosses, args.dict_cache)
    k, n = (int(x) for x in args.shard.split("/"))
    clips = [c for i, c in enumerate(m["clips"]) if i % n == k]
    todo = [c for c in clips if Path(c["path"]).exists()]
    print(f"{step_dir}: shard {k}/{n} -> {len(todo)}/{len(clips)} clips rendered, {len(glosses)} glosses")
    rows, raw = [], []
    for i, c in enumerate(todo):
        sc = score_clip(read_frames(c["path"], args.interp), c, model, D, args)
        rows += target_rows(c, sc, glosses, clusters, orig10_idx, args.interp, groups)
        raw.append(_raw_entry(c, sc))
        if i % 100 == 0 or i == len(todo) - 1:
            a = agg(rows)
            print(f"  [{i + 1}/{len(todo)}] top1 {a['top1']:.1%}  span1 {a['span_top1']:.1%}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"shard{k}of{n}.pt"
    torch.save(_shard_dict(rows, raw, glosses, args), path)
    print(f"  wrote {path}")
    return path


def eval_step(step_dir: Path, out_dir: Path, model, args) -> dict:  # noqa: ANN001
    """Aggregate: from ``shard*.pt`` files when present (no GPU needed), else score everything here."""
    m = load_clips(step_dir)
    args.interp = manifest_interp(m, args.interp_cli)
    glosses, clusters, orig10_idx, groups = _vocab_tables(m, args)
    vocab = m["vocab"]
    shard_files = sorted(out_dir.glob("shard*of*.pt"))
    D = embed_dictionary(glosses, args.dict_cache)
    rows, raw = [], []
    if shard_files:
        by_key = {(c["suite"], c["name"]): c for c in m["clips"]}  # names repeat across suites
        for f in shard_files:
            d = torch.load(f, map_location="cpu", weights_only=False)
            if d.get("rank_version", 1) < RANK_VERSION or d.get("acc_stride") != args.acc_stride:
                raise SystemExit(
                    f"{f}: rank_version {d.get('rank_version', 1)} / acc_stride {d.get('acc_stride')} "
                    f"(need {RANK_VERSION} / {args.acc_stride}) -- stale shard; move it aside and re-score with --shard"
                )
            raw += d["raw"]
        # Rows are rebuilt from the stored embeddings against the current dictionary/vocab (the shard's own
        # rows were only used for progress logging), so dictionary or --gloss-groups changes need no GPU.
        for r in raw:
            r.update(scores_from_embeddings(r, D))
            clip = by_key[(r["suite"], r["name"])]
            rows += target_rows(clip, r, glosses, clusters, orig10_idx, args.interp, groups)
        print(f"{step_dir}: aggregating {len(shard_files)} shard files, {len(raw)} clips")
    else:
        print(
            f"{step_dir}: {len(m['clips'])} clips, {len(glosses)} glosses, {len(set(clusters))} near-duplicate clusters"
        )
        todo = [c for c in m["clips"] if Path(c["path"]).exists()]
        for i, c in enumerate(todo):
            sc = score_clip(read_frames(c["path"], args.interp), c, model, D, args)
            rows += target_rows(c, sc, glosses, clusters, orig10_idx, args.interp, groups)
            raw.append({**_raw_entry(c, sc), "S_slide": sc["S_slide"]})
            if i % 100 == 0 or i == len(todo) - 1:
                a = agg(rows)
                print(f"  [{i + 1}/{len(todo)}] top1 {a['top1']:.1%}  span1 {a['span_top1']:.1%}")
    if len(raw) < len(m["clips"]):
        print(f"  WARNING: {len(m['clips']) - len(raw)} clips of the manifest are not scored (not rendered yet?)")
    clips = raw  # scored clips carry suite / glosses / spans themselves
    scores = raw

    known = list(ep.SUITES)  # retired suites (s1/s3/s4 in old manifests) sort first, by name
    suites = sorted({c["suite"] for c in clips}, key=lambda s: (s in known, known.index(s) if s in known else s))
    summary = {
        "step_dir": str(step_dir),
        "num_classes": len(glosses),
        "interp": args.interp,
        "iou_thresholds": args.ious,
        "n_clips": len(clips),
        "suites": {},
    }
    for s in suites:
        s_clips = [c for c in clips if c["suite"] == s]
        s_scores = [sc for c, sc in zip(clips, scores, strict=True) if c["suite"] == s]
        s_rows = [r for r in rows if r["suite"] == s]
        by_group = {}
        for grp in ep.GROUP_ORDER:
            sub = [r for r in s_rows if grp in vocab[r["gloss"]]["groups"]]
            if sub:
                by_group[grp] = agg(sub)
        by_pos = {
            p: agg(sub)
            for p in sorted({r["position"] for r in s_rows})
            if (sub := [r for r in s_rows if r["position"] == p])
        }
        by_scale = {}
        for tag, lo, hi in (("unscaled", 1.0, 1.01), ("0.8-1", 0.8, 1.0), ("0.6-0.8", 0.6, 0.8), ("<0.6", 0.0, 0.6)):
            sub = [r for r in s_rows if lo <= r["scale"] < hi]
            if sub:
                by_scale[tag] = agg(sub)
        n = len(s_clips[0]["glosses"])
        all_ok = statistics.mean(all(r["span_rank"] == 1 for r in s_rows if r["name"] == c["name"]) for c in s_clips)
        summary["suites"][s] = {
            "glosses_per_clip": n,
            "n_clips": len(s_clips),
            "map": suite_map(s_clips, s_scores, glosses, args.ious, args.interp),
            "overall": agg(s_rows),
            "clip_all_spans_top1": all_ok,
            "by_group": by_group,
            "by_position": by_pos,
            "by_scale": by_scale,
        }
        o = summary["suites"][s]["overall"]
        grp = f"g-top1/10 {o['gtop1']:.1%}/{o['gtop10']:.1%} " if "gtop1" in o else ""
        print(
            f"  {s} ({n}/clip, n={o['n']}): top1 {o['top1']:.1%} top10 {o['top10']:.1%} {grp}"
            f"cluster {o['cluster_top1']:.1%} span-top1/3/10 {o['span_top1']:.1%}/{o['span_top3']:.1%}/"
            f"{o['span_top10']:.1%} iou {o['peak_iou']:.2f} mAP "
            + " ".join(f"@{t} {v:.3f}" for t, v in summary["suites"][s]["map"].items())
        )
        for grp, a in by_group.items():
            print(
                f"      {grp:8s} n={a['n']:5d} top1 {a['top1']:.1%} top10 {a['top10']:.1%} "
                f"span1 {a['span_top1']:.1%}" + (f" 10way {a['top1_10way']:.1%}" if "top1_10way" in a else "")
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (out_dir / "per_target.csv").open("w", newline="") as fh:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if args.save_scores and not shard_files:
        torch.save(_shard_dict(rows, raw, glosses, args), out_dir / "shard0of1.pt")
    print(f"  wrote {out_dir}")
    return summary


# ----------------------------------------------------------------------------- oracle


def oracle_manifest(vocab: dict, per_gloss: int, latent_root: Path) -> dict:
    """Real single-sign training cut-outs (81 output frames) as pseudo-clips, spans in output coords."""
    clips: dict[str, list[dict]] = defaultdict(list)
    for src in ("bobsl", "youtube_bsl"):
        with (ep.SELECTION_DIR / f"windows_{src}.csv").open() as f:
            for r in csv.DictReader(f):
                spots = json.loads(r["spots"])
                if len(spots) != 1 or spots[0]["label"] not in vocab or len(clips[spots[0]["label"]]) >= per_gloss:
                    continue
                w0, w1 = int(r["win_start"]), int(r["win_end"])
                hits = list((CUTOUT_ROOT / src / r["unit"]).glob(f"{r['unit']}_{w0:08d}_{w1:08d}__*.npy.zst"))
                if not hits:
                    continue
                s, e = 2 * (spots[0]["start"] - w0), min(2 * (spots[0]["end"] - w0), ep.NUM_FRAMES - 1)
                clips[spots[0]["label"]].append(
                    {
                        "name": hits[0].name.split("__")[0],
                        "path": str(hits[0]),
                        "glosses": [spots[0]["label"]],
                        "spans": [[s, e]],
                    }
                )
    for line in (latent_root / ep.APPENDED_MANIFEST).read_text().splitlines():
        m = ep._APPENDED.search(line)
        if not m or m.group(5) not in vocab or len(clips[m.group(5)]) >= per_gloss:
            continue
        stem = Path(line.strip()).stem
        hits = list((REPO_ROOT / "data/BOBSL/processed/cutouts" / stem.split("_")[0]).glob(f"{stem}__*.npy.zst"))
        if hits:
            w0, s, e = int(m.group(1)), int(m.group(3)), int(m.group(4))
            clips[m.group(5)].append(
                {
                    "name": stem,
                    "path": str(hits[0]),
                    "glosses": [m.group(5)],
                    "spans": [[2 * (s - w0), min(2 * (e - w0), ep.NUM_FRAMES - 1)]],
                }
            )
    out = []
    for g in sorted(clips):
        for c in clips[g]:
            c.update(
                {
                    "suite": "s1",
                    "cond_mode": "real",
                    "positions": ["real"],
                    "scale": 1.0,
                    "candidates": [c["spans"][0]]
                    + [
                        list(x)
                        for x in ep.single_spans(vocab[g]["span_len"]).values()
                        if abs(x[0] - c["spans"][0][0]) > 8
                    ],
                }
            )
            out.append(c)
    missing = [g for g in vocab if not clips.get(g)]
    print(
        f"oracle: {len(out)} cut-outs for {len(vocab) - len(missing)} glosses; "
        f"{len(missing)} glosses without a cut-out on this cluster"
    )
    return {"vocab": vocab, "clips": out, "oracle": True, "missing": missing}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "paths", nargs="*", type=Path, help="eval step directories, or run/experiment dirs to scan"
    )
    p.add_argument("--signmatch-repo", type=Path, default=DEFAULT_SIGNMATCH)
    p.add_argument(
        "--checkpoint", type=Path, default=None, help="default: <signmatch-repo>/checkpoints/signmatch_rgb.pt"
    )
    p.add_argument(
        "--dict-cache",
        type=Path,
        nargs="+",
        default=DEFAULT_DICT_CACHES,
        help="encode_dict_npy.py output dirs, merged (first hit wins)",
    )
    p.add_argument("--pairs-csv", type=Path, default=DEFAULT_PAIRS, help="dict_similarity.py pairs for cluster_top1")
    p.add_argument(
        "--vocab-root",
        type=Path,
        default=None,
        help="latent leaf whose full vocabulary to rank against (merged over the manifest's; for legacy dirs)",
    )
    p.add_argument(
        "--gloss-groups",
        type=Path,
        default=None,
        help="gloss_groups JSON (e.g. phase6_DICTIONARY_CYB_v0); adds group-collapsed gtop/gspan metrics",
    )
    p.add_argument(
        "--rank-vocab-json",
        type=Path,
        default=None,
        help="vocab JSON whose labels join the ranking (build_bsl1000_eval_vocab.py rank_vocab.json)",
    )
    p.add_argument(
        "--interp",
        type=int,
        default=None,
        help="temporal interpolation factor of the renders (default: the manifest's, else 2); must match it",
    )
    p.add_argument("--acc-stride", type=int, default=2, help="window stride (native frames) of the accuracy stack")
    p.add_argument("--slide-stride", type=int, default=1, help="window stride (native frames) of the mAP sliding stack")
    p.add_argument("--ious", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    p.add_argument("--chunk-size", type=int, default=16, help="clips per backbone forward")
    p.add_argument(
        "--shard",
        default=None,
        help="k/n: score only every n-th clip and write shard<k>of<n>.pt; run again without --shard "
        "(any device) to aggregate the shard files into the summary",
    )
    p.add_argument("--save-scores", action="store_true", help="also dump the window embeddings (shard0of1.pt)")
    p.add_argument("--oracle", type=int, default=0, help="score N real cut-outs per gloss instead of renders")
    p.add_argument("--oracle-out", type=Path, default=REPO_ROOT / "outputs/oracle_bsl1007")
    p.add_argument(
        "--oracle-groups",
        nargs="+",
        default=None,
        choices=list(ep.GROUP_ORDER),
        help="restrict the oracle to these frequency groups",
    )
    p.add_argument(
        "--latent-root",
        type=Path,
        default=Path("data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25"),
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.interp_cli = args.interp
    args.interp = args.interp if args.interp is not None else 2  # oracle manifests: 81-frame cut-outs

    sys.path.insert(0, str(args.signmatch_repo))
    model = None

    def load_model():  # noqa: ANN202
        from signmatch import SignMatch

        ckpt = args.checkpoint or args.signmatch_repo / "checkpoints" / "signmatch_rgb.pt"
        print(f"loading {ckpt} on {args.device}")
        return SignMatch.from_checkpoint(ckpt, device=args.device)

    if args.oracle:
        vocab = ep.build_vocab(args.latent_root)
        if args.oracle_groups:
            vocab = {g: v for g, v in vocab.items() if set(v["groups"]) & set(args.oracle_groups)}
        args.oracle_out.mkdir(parents=True, exist_ok=True)
        ep.write_json_atomic(args.oracle_out / "manifest.json", oracle_manifest(vocab, args.oracle, args.latent_root))
        eval_step(args.oracle_out, args.oracle_out / "signmatch_eval", load_model(), args)
        return
    if not args.paths:
        raise SystemExit("give step directories, or --oracle N")
    for d in find_step_dirs(args.paths):
        if args.shard:
            score_shard(d, d / "signmatch_eval", model or (model := load_model()), args)
        elif sorted((d / "signmatch_eval").glob("shard*of*.pt")):
            eval_step(d, d / "signmatch_eval", None, args)
        else:
            eval_step(d, d / "signmatch_eval", model or (model := load_model()), args)


if __name__ == "__main__":
    main()
