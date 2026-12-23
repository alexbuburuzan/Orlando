"""Padding choice and candidate distributions from ``embed_candidates.py`` output (pilot or full).

Padding: per SignMatch fit, same-group vs other-group separation over cross-video spot pairs and spot->dictionary
group retrieval. Distributions: background distance, appearance and production cosine of same-group candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ltx_trainer import logger

DICT_CACHES = [
    Path("data/bsl_dictionaries/derived/signmatch").expanduser() / d for d in ("signbank", "bsldict")
]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
BG_SAME = 40.0  # RGB distance below which two cutout backgrounds count as the same colour


def load(emb_dir: Path) -> dict:
    parts = [torch.load(p, weights_only=False) for p in sorted(emb_dir.glob("shard*_part*.pt"))]
    meta = [m for p in parts for m in p["meta"]]
    return {
        "meta": meta,
        "bg": torch.cat([p["bg_rgb"] for p in parts]).float(),
        "app": torch.cat([p["app"] for p in parts]).float(),
        "sm": {v: torch.cat([p["sm"][v] for p in parts]).float() for v in parts[0]["sm"]},
    }


def dict_cache(labels: list[str]) -> torch.Tensor:
    index = {}
    for d in DICT_CACHES:
        emb, names = np.load(d / "embeddings.npy"), np.load(d / "names.npy").tolist()
        for i, n in enumerate(names):
            index.setdefault(n, emb[i])
    return torch.nn.functional.normalize(torch.from_numpy(np.stack([index[x] for x in labels])).float(), dim=-1)


def quantiles(x: torch.Tensor) -> dict:
    if x.numel() == 0:
        return {"n": 0}
    q = torch.quantile(x.float()[:1_000_000], torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))
    return {
        "n": int(x.numel()),
        "mean": round(x.mean().item(), 4),
        **{f"q{int(k * 100)}": round(v.item(), 4) for k, v in zip([0.05, 0.25, 0.5, 0.75, 0.95], q, strict=True)},
    }


def padding_report(d: dict, win: torch.Tensor, dic: torch.Tensor, group: torch.Tensor, video: list[str]) -> dict:
    vid = torch.tensor([hash(v) for v in video])
    other_video = vid[win][:, None] != vid[win][None, :]
    same_group = group[win][:, None] == group[win][None, :]
    dict_groups = group[dic]
    labels = [d["meta"][i]["label"] for i in dic.tolist()]
    cache = dict_cache(labels)
    out = {}
    for v, e in d["sm"].items():
        s = e[win] @ e[win].T
        pairs = other_video.triu(1)
        y, sc = same_group[pairs].numpy(), s[pairs].numpy()
        s_nn = s.masked_fill(~other_video, -2)
        nn_top1 = (group[win][s_nn.argmax(1)] == group[win]).float().mean().item()
        top5 = group[win][s_nn.topk(5, dim=1).indices]
        p5 = (top5 == group[win][:, None]).float().mean().item()
        row = {
            "auc_same_vs_other_group": round(roc_auc_score(y, sc), 4),
            "nn_top1": round(nn_top1, 4),
            "precision_at_5": round(p5, 4),
        }
        for name, de in (("dict_cutout", e[dic]), ("dict_cache", cache)):
            sd = e[win] @ de.T
            per_group = torch.full((len(win), int(group.max()) + 1), -2.0)
            per_group.scatter_reduce_(1, dict_groups.expand(len(win), -1), sd, reduce="amax")
            row[f"spot2{name}_top1"] = round((per_group.argmax(1) == group[win]).float().mean().item(), 4)
        out[v] = row
    return out


def distributions(
    d: dict,
    variant: str,
    win: torch.Tensor,
    dic: torch.Tensor,
    group: torch.Tensor,
    video: list[str],
    app_thresholds: list[float],
    sm_min: float,
    k: int,
) -> tuple[dict, dict]:
    e, app, bg = d["sm"][variant], d["app"], d["bg"]
    labels = [m["label"] for m in d["meta"]]
    cache = dict_cache([labels[i] for i in dic.tolist()])
    n = len(d["meta"])
    is_dict = torch.zeros(n, dtype=torch.bool)
    is_dict[dic] = True
    vid = torch.tensor([hash(v) for v in video])
    rows = {
        "app_same_video": [],
        "app_other_video": [],
        "app_dict": [],
        "sm_same_group": [],
        "sm_dict_cutout": [],
        "sm_dict_cache": [],
        "sm_best_other_group": [],
        "bg_dist": [],
    }
    survivors = {t: [] for t in app_thresholds}
    picked = {t: {"sm": [], "app": [], "dict_share": []} for t in app_thresholds}
    dict_pos = {int(i): j for j, i in enumerate(dic.tolist())}
    for t in win.tolist():
        cand = ((group == group[t]) & (vid != vid[t])).nonzero().squeeze(1)
        same_video = ((group == group[t]) & (vid == vid[t])).nonzero().squeeze(1)
        same_video = same_video[same_video != t]
        a = app[cand] @ app[t]
        s = e[cand] @ e[t]
        cd = is_dict[cand]
        if cd.any():
            s_cache = cache[[dict_pos[int(i)] for i in cand[cd].tolist()]] @ e[t]
            rows["sm_dict_cache"].append(s_cache)
            rows["sm_dict_cutout"].append(s[cd])
        rows["app_same_video"].append(app[same_video] @ app[t])
        rows["app_other_video"].append(a[~cd])
        rows["app_dict"].append(a[cd])
        rows["sm_same_group"].append(s[~cd])
        other = (group[win] != group[t]).nonzero().squeeze(1)
        rows["sm_best_other_group"].append((e[win[other]] @ e[t]).max().view(1))
        dist = (bg[cand] - bg[t]).norm(dim=1)
        rows["bg_dist"].append(dist)
        ok_rule = (dist > BG_SAME) & (s >= sm_min)
        for thr in app_thresholds:
            ok = ok_rule & (a < thr)
            survivors[thr].append(int(ok.sum()))
            if not ok.any():
                continue
            idx = ok.nonzero().squeeze(1)
            top = idx[s[idx].topk(min(k, len(idx))).indices]
            picked[thr]["sm"].append(s[top])
            picked[thr]["app"].append(a[top])
            picked[thr]["dict_share"].append(cd[top].float())
    cat = {k2: torch.cat(v) if v else torch.empty(0) for k2, v in rows.items()}
    bg_same = (cat["bg_dist"] <= BG_SAME).float().mean().item()
    report = {k2: quantiles(v) for k2, v in cat.items()}
    report["share_candidates_same_bg"] = round(bg_same, 4)
    report["selection"] = {}
    for thr in app_thresholds:
        sv = torch.tensor(survivors[thr]).float()
        p = picked[thr]
        report["selection"][str(thr)] = {
            "survivors": quantiles(sv),
            "targets_with_none": int((sv == 0).sum()),
            "picked_sm": quantiles(torch.cat(p["sm"])) if p["sm"] else {},
            "picked_app": quantiles(torch.cat(p["app"])) if p["app"] else {},
            "picked_dict_share": round(torch.cat(p["dict_share"]).mean().item(), 4) if p["dict_share"] else None,
        }
    return report, cat


def plot(cat: dict, out: Path, variant: str) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    panels = [
        (
            "Appearance (DINOv3 cosine)",
            [("same video", "app_same_video"), ("other video", "app_other_video"), ("dictionary", "app_dict")],
        ),
        (
            f"Production (SignMatch cosine, {variant})",
            [
                ("same group, spots", "sm_same_group"),
                ("best of other groups", "sm_best_other_group"),
                ("dictionary cutout", "sm_dict_cutout"),
                ("dictionary cache", "sm_dict_cache"),
            ],
        ),
        ("Background RGB distance", [("same-group candidates", "bg_dist")]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, (title, series) in zip(axes, panels, strict=True):
        for colour, (name, key) in zip(SERIES[: len(series)], series, strict=True):
            x = cat[key].numpy()
            if len(x):
                ax.hist(
                    x, bins=60, density=True, histtype="step", linewidth=2, color=colour, label=f"{name} (n={len(x)})"
                )
        ax.set_title(title, fontsize=11, loc="left")
        ax.grid(alpha=0.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("emb_dir", type=Path)
    p.add_argument("--variant", default="edge", help="SignMatch fit used for the distributions")
    p.add_argument("--app-thresholds", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 1.01])
    p.add_argument("--sm-min", type=float, default=0.7)
    p.add_argument("--k", type=int, default=4)
    args = p.parse_args()

    d = load(args.emb_dir)
    meta = d["meta"]
    group = torch.tensor([m["group"] for m in meta])
    video = [m["video_id"] for m in meta]
    win = torch.tensor([i for i, m in enumerate(meta) if m["dataset"] != "bsldict"])
    dic = torch.tensor([i for i, m in enumerate(meta) if m["dataset"] == "bsldict"])
    logger.info(f"{len(meta)} spots: {len(win)} window, {len(dic)} dictionary, {len(set(group.tolist()))} groups")
    pad = padding_report(d, win, dic, group, video)
    logger.info(json.dumps(pad, indent=1))
    dist, cat = distributions(d, args.variant, win, dic, group, video, args.app_thresholds, args.sm_min, args.k)
    logger.info(json.dumps(dist, indent=1))
    (args.emb_dir / "analysis.json").write_text(json.dumps({"padding": pad, "distributions": dist}, indent=1))
    plot(cat, args.emb_dir / f"distributions_{args.variant}.png", args.variant)


if __name__ == "__main__":
    main()
