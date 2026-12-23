"""Counterfactual references for the f161 windows from ``gather_f161.py`` + ``embed_f161.py`` parts (P-cf-refs-f161).

Per spot, within its language and group: other video, other face (InsightFace >= ``--face-max`` is the same signer),
other background, DINOv3 < ``--app-max``, SignMatch >= ``--sm-min``; top ``--k`` distinct spots by SignMatch.
``--labels`` replaces a corpus's spots with a relabelled windows CSV's (parts from several gathers are pooled by key).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

LANGUAGE = {"bobsl": "bsl", "youtube_bsl": "bsl", "youtube_asl": "asl"}


def load_parts(gathers: list[Path], datasets: set[str] | None = None) -> dict:
    meta, sm, app, face, has_face, has_sm = [], [], [], [], [], []
    parts = [p for g in gathers for p in sorted(g.glob("*/s*_p*.npz"))]
    for p in parts:
        if datasets and p.parent.name not in datasets:
            continue
        if p.name.endswith((".tmp.npz", ".emb.npz")):
            continue
        e = p.with_suffix(".emb.npz")
        if not e.exists():
            continue
        d, x = np.load(p), np.load(e)
        if len(x["app"]) != len(d["has_sm"]) or e.stat().st_mtime < p.stat().st_mtime:
            raise ValueError(f"{e} is stale for {p}: delete it and rerun embed_f161.py")
        meta += json.loads(str(d["meta"]))
        sm.append(x["sm_edge"])
        has_sm.append(x["has_sm"])
        app.append(x["app"])
        face.append(d["face"])
        has_face.append(d["has_face"])
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros((0,))  # noqa: E731
    return {
        "meta": meta,
        "sm": cat(sm),
        "has_sm": cat(has_sm),
        "app": cat(app),
        "face": cat(face),
        "has_face": cat(has_face),
    }


def failed_signmatch(path: Path | None) -> set[tuple[str, str, str, int]]:
    """``(dataset, stem, label, start)`` of spottings the window search left below 0.5 (the drop rule)."""
    out = set()
    if path is None:
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            if float(r["ctx_best"]) < 0.5:
                out.add((r["dataset"], r["key"], r["label"], int(r["start"])))
    return out


def dropped_by_lists(specs: list[str]) -> set[tuple[str, str, str, int]]:
    """``dataset=csv`` drop lists (columns key, label, start, keep; ``signmatch_drop045``, ``score_new_spots.py``)."""
    out = set()
    for spec in specs:
        ds, path = spec.split("=", 1)
        with open(path) as f:
            out |= {(ds, r["key"], r["label"], int(r["start"])) for r in csv.DictReader(f) if r["keep"] == "0"}
    return out


def relabel(meta: list[dict], specs: list[str]) -> tuple[list[int], int]:
    """Indices of the spots that ``dataset=windows.csv`` still lists (target flag taken from it), and the listed
    spots no part holds; spots of other corpora are kept as they are."""
    csv.field_size_limit(1 << 30)
    listed: dict[tuple[str, str, str, int], bool] = {}
    for spec in specs:
        ds, path = spec.split("=", 1)
        with open(path) as f:
            for r in csv.DictReader(f):
                ws, we = int(r["win_start"]), int(r["win_end"])
                stem = f"{r['unit']}_{ws:08d}_{we:08d}"
                for sp in json.loads(r["spots"]):
                    listed[(ds, stem, sp["label"], int(sp["start"]) - ws)] = bool(sp["target"])
    corpora = {spec.split("=", 1)[0] for spec in specs}
    keep, seen = [], set()
    for i, m in enumerate(meta):
        if m["dataset"] not in corpora:
            keep.append(i)
            continue
        k = (m["dataset"], m["stem"], m["label"], m["start"])
        if k in listed and k not in seen:
            seen.add(k)
            m["target"] = listed[k]
            keep.append(i)
    return keep, len(listed) - len(seen)


def repeats(pick: list, face: torch.Tensor, has_face: torch.Tensor, face_max: float) -> bool:
    """Whether two of a spot's picks are the same signer by face."""
    ix = torch.tensor([c for c, _, _ in pick])
    f = face[ix] @ face[ix].T
    same = (f >= face_max) & has_face[ix][:, None] & has_face[ix][None, :]
    return bool(same.triu(1).any())


def main() -> None:  # noqa: PLR0912, PLR0915
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gather", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rescored", type=Path, default=Path("data/smws/scored/rescored_spottings.csv"))
    p.add_argument("--no-rescored", action="store_true", help="ignore --rescored (use --drop lists instead)")
    p.add_argument("--drop", nargs="*", default=[], help="dataset=csv drop lists (keep == 0 never serves)")
    p.add_argument("--labels", nargs="*", default=[], help="dataset=windows.csv: that corpus's spots and targets")
    p.add_argument("--datasets", nargs="*", default=None, help="only these corpora")
    p.add_argument("--group-map", type=Path, default=None, help="label -> group JSON, replacing the parts' groups")
    p.add_argument("--app-max", type=float, default=0.6)
    p.add_argument("--sm-min", type=float, default=0.7)
    p.add_argument("--bg-min", type=float, default=40.0)
    p.add_argument("--face-max", type=float, default=0.25)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--diverse", action="store_true", help="skip a candidate whose face matches an earlier pick")
    p.add_argument("--f81", type=Path, nargs="*", default=[], help="f81 sub-window CSVs: also write their pairing file")
    args = p.parse_args()

    d = load_parts(args.gather, set(args.datasets) if args.datasets else None)
    if args.labels:
        keep, missing = relabel(d["meta"], args.labels)
        print(f"--labels: {len(keep)} of {len(d['meta'])} spots kept, {missing} listed spots in no part")  # noqa: T201
        d = {k: [d["meta"][i] for i in keep] if k == "meta" else d[k][keep] for k in d}
    if args.group_map:
        gmap = json.loads(args.group_map.read_text())
        for m in d["meta"]:
            m["group"] = gmap[m["label"]]
    meta = d["meta"]
    n = len(meta)
    failed = (set() if args.no_rescored else failed_signmatch(args.rescored)) | dropped_by_lists(args.drop)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sm = torch.nn.functional.normalize(torch.from_numpy(d["sm"].astype(np.float32)), dim=1)
    app = torch.from_numpy(d["app"].astype(np.float32))
    face = torch.from_numpy(d["face"].astype(np.float32))
    has_face = torch.from_numpy(d["has_face"])
    has_sm = torch.from_numpy(d["has_sm"])
    bg = torch.tensor([m["bg_rgb"] for m in meta], dtype=torch.float32)
    vid_code = {v: i for i, v in enumerate(sorted({m["video_id"] for m in meta}))}
    vid = torch.tensor([vid_code[m["video_id"]] for m in meta])
    key_code = {k: i for i, k in enumerate(sorted({m["key"] for m in meta}))}
    keyc = torch.tensor([key_code[m["key"]] for m in meta])
    dropped = torch.tensor([(m["dataset"], m["stem"], m["label"], m["start"]) in failed for m in meta])
    serves = ~torch.tensor([m["partial"] for m in meta]) & ~dropped & has_sm

    by_group = defaultdict(list)
    for i, m in enumerate(meta):
        by_group[(LANGUAGE[m["dataset"]], m["group"])].append(i)

    picks: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
    reasons = defaultdict(int)
    for idx in by_group.values():
        ix = torch.tensor(idx)
        s = (sm[ix].to(dev) @ sm[ix].to(dev).T).cpu()
        a = (app[ix].to(dev) @ app[ix].to(dev).T).cpu()
        f = (face[ix].to(dev) @ face[ix].to(dev).T).cpu()
        hf = has_face[ix]
        gates = {
            "video": vid[ix][:, None] != vid[ix][None, :],
            "face": ~((f >= args.face_max) & hf[:, None] & hf[None, :]),
            "bg": torch.cdist(bg[ix], bg[ix]) > args.bg_min,
            "app": a < args.app_max,
            "serves": serves[ix][None, :].expand(len(idx), -1),
            "sm": (s >= args.sm_min) & has_sm[ix][:, None],
        }
        ok = torch.ones(len(idx), len(idx), dtype=torch.bool)
        for name, g in gates.items():
            ok &= g
            reasons[f"pairs_after_{name}"] += int(ok.sum())
        score = torch.where(ok, s, torch.tensor(-2.0))
        order = score.topk(
            min(len(idx), 4 * args.k + 16), dim=1
        ).indices  # room for the same spot in overlapping windows
        for r, t in enumerate(idx):
            seen, chosen = set(), []
            for c in order[r].tolist():
                if score[r, c] < -1:
                    break
                k = int(keyc[idx[c]])
                if k in seen:
                    continue
                if args.diverse and any(not gates["face"][c, o] for o in chosen):
                    continue
                seen.add(k)
                chosen.append(c)
                picks[t].append((idx[c], round(float(s[r, c]), 4), round(float(a[r, c]), 4)))
                if len(picks[t]) == args.k:
                    break

    clips: dict[str, list] = {}
    for t, m in enumerate(meta):
        clips.setdefault(f"{m['video_id']}/{m['stem']}.pt", []).append(
            {
                "label": m["label"],
                "group": m["group"],
                "target": m["target"],
                "dataset": m["dataset"],
                "span": [m["start"], m["end"]],
                "refs": [
                    {
                        "key": meta[c]["key"],
                        "label": meta[c]["label"],
                        "dataset": meta[c]["dataset"],
                        "clip": f"{meta[c]['video_id']}/{meta[c]['stem']}.pt",
                        "span": [meta[c]["start"], meta[c]["end"]],
                        "sm": sv,
                        "app": av,
                    }
                    for c, sv, av in picks[t]
                ],
            }
        )
    summary = {}
    for ds in sorted({m["dataset"] for m in meta}):
        rows = [i for i, m in enumerate(meta) if m["dataset"] == ds]
        uniq = {meta[i]["key"]: i for i in rows}
        matched = [bool(picks[i]) for i in uniq.values()]
        tgt = [bool(picks[i]) for i in uniq.values() if meta[i]["target"]]
        summary[ds] = {
            "spots": len(uniq),
            "matched": round(float(np.mean(matched)), 4),
            "targets_matched": round(float(np.mean(tgt)), 4) if tgt else None,
            "extras_matched": round(
                float(np.mean([bool(picks[i]) for i in uniq.values() if not meta[i]["target"]])), 4
            ),
            "refs_per_spot": round(float(np.mean([len(picks[i]) for i in uniq.values()])), 3),
            "windows": len({meta[i]["stem"] for i in rows}),
            "windows_all_extras_matched": None,
            "no_face": int((~has_face[rows]).sum()),
            "serving": int(serves[rows].sum()),
        }
        per_win = defaultdict(list)
        for i in rows:
            if not meta[i]["target"]:
                per_win[meta[i]["stem"]].append(bool(picks[i]))
        summary[ds]["windows_all_extras_matched"] = round(float(np.mean([all(v) for v in per_win.values()])), 4)
        multi = [picks[i] for i in uniq.values() if len(picks[i]) > 1]
        summary[ds]["multi_pick_signer_repeat"] = (
            round(float(np.mean([repeats(x, face, has_face, args.face_max) for x in multi])), 4) if multi else None
        )
    summary["pairs"] = dict(reasons)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    params = {k: str(v) for k, v in vars(args).items() if k != "out"}
    args.out.write_text(json.dumps({"params": params, "summary": summary, "clips": clips}))
    print(json.dumps(summary, indent=1))  # noqa: T201
    if args.f81:
        write_f81(args, meta, picks, args.out.with_name(args.out.stem + "_f81.json"))


def write_f81(args: argparse.Namespace, meta: list[dict], picks: list, out: Path) -> None:
    """The same picks for the f81 sub-windows: a sub-window spot takes the refs of its f161 spot (same key)."""
    refs_of = {}
    for t, m in enumerate(meta):
        refs_of.setdefault(m["key"], picks[t])
    csv.field_size_limit(1 << 30)
    clips, n, hit = {}, 0, 0
    for path in args.f81:
        with open(path) as f:
            for r in csv.DictReader(f):
                ws, we = int(r["win_start"]), int(r["win_end"])
                ds, unit = r["dataset"], r["unit"]
                video = unit.split("_seg")[0] if ds != "bobsl" else unit
                rows = []
                for s in json.loads(r["spots"]):
                    key = f"{ds}__{unit}__{int(s['start']):08d}"
                    n += 1
                    hit += key in refs_of
                    rows.append(
                        {
                            "label": s["label"],
                            "group": s.get("group"),
                            "target": bool(s["target"]),
                            "span": [int(s["start"]) - ws, int(s["end"]) - ws],
                            "refs": [
                                {
                                    "key": meta[c]["key"],
                                    "label": meta[c]["label"],
                                    "dataset": meta[c]["dataset"],
                                    "clip": f"{meta[c]['video_id']}/{meta[c]['stem']}.pt",
                                    "span": [meta[c]["start"], meta[c]["end"]],
                                    "sm": sv,
                                    "app": av,
                                }
                                for c, sv, av in refs_of.get(key, [])
                            ],
                        }
                    )
                clips[f"{video}/{unit}_{ws:08d}_{we:08d}.pt"] = rows
    summary = {"f81_spots": n, "found_in_f161": hit}
    out.write_text(json.dumps({"params": {"from": str(args.out)}, "summary": summary, "clips": clips}))
    print(json.dumps(summary))  # noqa: T201


if __name__ == "__main__":
    main()
