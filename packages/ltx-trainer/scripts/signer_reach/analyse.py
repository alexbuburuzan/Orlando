"""Face-registered signer reach: occupancy on the canvas, candidate masks, held-out token recall vs the ring rule.

.venv/bin/python packages/ltx-trainer/scripts/signer_reach/analyse.py --sil <silhouettes dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DELTA, H, W, canvas_to_image, face_frame, image_to_canvas

CORPORA = ["bobsl", "youtube_bsl", "bsldict", "signbank"]
IMG, TOK, SRC = 512, 32, 2  # cutout side, token side, stored mask cell (px)
GRID = IMG // TOK


def registration(name: str, bbox: np.ndarray, kps: np.ndarray, ref: dict) -> tuple[np.ndarray, float]:
    """Face centre and scale of one frame under a registration variant; scales are matched to the box scale's
    median (``ref``) so every variant uses the same canvas."""
    c_box, s_box = face_frame(bbox)
    if name == "box":
        return c_box, float(s_box)
    if name == "box_h":
        return c_box, float(bbox[3] - bbox[1]) * ref["box_h"]
    if name == "kps":
        c = kps.mean(0)
        return c, float(np.sqrt(((kps - c) ** 2).sum(-1).mean())) * ref["kps"]
    if name == "eyes":
        return (kps[0] + kps[1]) / 2, float(np.linalg.norm(kps[1] - kps[0])) * ref["eyes"]
    if name == "trans":
        return c_box, ref["s0"]
    if name == "none":
        return np.array([IMG / 2, IMG / 2]), ref["s0"]
    raise ValueError(name)


def unpack(a: np.ndarray) -> np.ndarray:
    return np.unpackbits(a, axis=-1).astype(np.uint8)


def to_canvas(m: np.ndarray, c: np.ndarray, s: float, px: float) -> np.ndarray:
    """A ``px``-cell image mask -> canvas, dilated first so nearest sampling keeps every occupied cell."""
    k = max(1, int(np.ceil(s * DELTA / px)))
    if k > 1:
        m = cv2.dilate(m, np.ones((k, k), np.uint8))
    return cv2.warpAffine(m, image_to_canvas(c, s, px), (W, H), flags=cv2.INTER_NEAREST, borderValue=0)


def to_image(r: np.ndarray, c: np.ndarray, s: float) -> np.ndarray:
    """Canvas mask -> 512² image mask."""
    return cv2.warpAffine(r, canvas_to_image(c, s), (IMG, IMG), flags=cv2.INTER_NEAREST, borderValue=0)


def tokens(px: np.ndarray) -> np.ndarray:
    """Square mask -> ``[GRID, GRID]``: a token holds any set pixel."""
    k = px.shape[0] // GRID
    return px.reshape(GRID, k, GRID, k).any((1, 3))


def finish(raw: np.ndarray, hull: bool, margin: float) -> np.ndarray:
    """Support mask -> holes filled, optionally its convex hull, grown by ``margin`` face units."""
    m = ndimage.binary_fill_holes(raw).astype(np.uint8)
    if hull and m.any():
        pts = cv2.findNonZero(m)
        m = np.zeros_like(m)
        cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
    if margin > 0:
        r = round(margin / DELTA)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m


def main() -> None:  # noqa: PLR0912, PLR0915
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sil", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--registrations", nargs="+", default=["box", "box_h", "kps", "eyes", "trans", "none"])
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 10])
    p.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recs = json.loads((args.sil / "windows.json").read_text())
    z = dict(np.load(args.sil / "silhouettes.npz"))  # an NpzFile decompresses the whole array on every index
    n = len(recs)
    bbox0, kps0, score0 = z["bbox"][:, 0], z["kps"][:, 0], z["score"][:, 0]
    assert (z["face_idx"][:, 0] == 0).all()
    st, off = z["frame_stats"], z["offsets"]
    corpus = np.array([r["corpus"] for r in recs])
    split = np.array([r["split"] for r in recs])
    valid = (score0 >= args.min_score) & (z["n_frames"] > 0)
    kept_frames = np.array([st[off[i] : off[i + 1], 5].sum() for i in range(n)])
    valid &= kept_frames > 0
    group_key = np.array([str(r["group"]) if r["group"] >= 0 else "sb:" + r["label"] for r in recs])

    _, s_box = face_frame(bbox0)
    bh = bbox0[:, 3] - bbox0[:, 1]
    kc = kps0.mean(1)
    ref = {
        "s0": float(np.median(s_box[valid])),
        "box_h": float(np.median(s_box[valid] / bh[valid])),
        "kps": float(np.median(s_box[valid] / np.sqrt(((kps0 - kc[:, None]) ** 2).sum(-1).mean(-1))[valid])),
        "eyes": float(np.median(s_box[valid] / np.linalg.norm(kps0[:, 1] - kps0[:, 0], axis=-1)[valid])),
    }
    stats = {
        "windows": {c: int((corpus == c).sum()) for c in CORPORA},
        "valid": {c: int((valid & (corpus == c)).sum()) for c in CORPORA},
        "frames": {c: int(z["n_frames"][corpus == c].sum()) for c in CORPORA},
        "kept_frames": {c: int(kept_frames[corpus == c].sum()) for c in CORPORA},
        "face_box_px": {
            c: [float(x) for x in np.quantile(s_box[valid & (corpus == c)], [0.05, 0.5, 0.95])] for c in CORPORA
        },
        "ref": ref,
    }
    touch = st[:, 4]
    stats["touch_frac"] = {
        c: {side: float(((touch[np.concatenate([np.arange(off[i], off[i + 1]) for i in np.flatnonzero(corpus == c)])]
                          >> b) & 1).mean()) for b, side in enumerate(["top", "bottom", "left", "right"])}
        for c in CORPORA
    }  # fmt: skip
    print(json.dumps(stats, indent=1), flush=True)  # noqa: T201

    # per-registration occupancy from the train split; the box registration also keeps per-corpus / frame maps
    occ, regs = {}, {}
    for name in args.registrations:
        reg = [registration(name, bbox0[i], kps0[i], ref) for i in range(n)]
        regs[name] = reg
        win_hits = np.zeros((H, W), np.int32)
        grp_hits = np.zeros((H, W), np.int32)
        order = np.argsort(group_key, kind="stable")
        cur, cur_u = None, np.zeros((H, W), bool)
        for i in order:
            if not (valid[i] and split[i] == "train"):
                continue
            u = to_canvas(unpack(z["union"][i]), reg[i][0], reg[i][1], SRC).astype(bool)
            win_hits += u
            if group_key[i] != cur:
                grp_hits += cur_u
                cur, cur_u = group_key[i], np.zeros((H, W), bool)
            cur_u |= u
        grp_hits += cur_u
        occ[name] = {"win": win_hits, "grp": grp_hits}
        print(f"occupancy {name}: train windows {int((valid & (split == 'train')).sum())}", flush=True)  # noqa: T201

    reg = regs["box"]
    per_corpus = {c: {k: np.zeros((H, W), np.int64) for k in ("win", "vis", "frame", "frame_vis")} for c in CORPORA}
    for i in range(n):
        if not valid[i]:
            continue
        c, s = reg[i]
        pc = per_corpus[corpus[i]]
        u = to_canvas(unpack(z["union"][i]), c, s, SRC)
        vis = to_canvas(np.ones((IMG // SRC, IMG // SRC), np.uint8), c, s, SRC)
        cnt = cv2.warpAffine(z["counts"][i].astype(np.float32), image_to_canvas(c, s, 4), (W, H),
                             flags=cv2.INTER_NEAREST, borderValue=0)  # fmt: skip
        pc["win"] += u
        pc["vis"] += vis
        pc["frame"] += cnt.astype(np.int64)
        pc["frame_vis"] += vis.astype(np.int64) * int(kept_frames[i])
    np.savez_compressed(args.out / "occupancy.npz",
                        **{f"{name}_{k}": v for name, o in occ.items() for k, v in o.items()},
                        **{f"corpus_{c}_{k}": v for c, pc in per_corpus.items() for k, v in pc.items()})  # fmt: skip

    # held-out evaluation
    test = np.flatnonzero(valid & (split == "test"))
    fp_tok = {i: tokens(unpack(z["union"][i])) for i in test}
    f0_tok = {i: tokens(unpack(z["f0"][i])) for i in test}
    union_px = {i: unpack(z["union"][i]) for i in test}
    rows = []

    def score(name: str, keep_of: callable, extra: dict) -> None:
        per = defaultdict(lambda: defaultdict(list))
        for i in test:
            keep = keep_of(i)
            f = fp_tok[i]
            u = union_px[i]
            keep_px = np.kron(keep, np.ones((TOK // SRC, TOK // SRC), np.uint8)).astype(bool)
            d = per[corpus[i]]
            d["keep"].append(keep.mean())
            d["tok_recall"].append((f & keep).sum() / max(f.sum(), 1))
            d["px_miss"].append(int((u.astype(bool) & ~keep_px).sum()))
            d["px"].append(int(u.sum()))
            d["fp"].append(f.mean())
        for c, d in per.items():
            rows.append({"method": name, **extra, "corpus": c, "windows": len(d["keep"]),
                         "keep": float(np.mean(d["keep"])), "keep_p95": float(np.quantile(d["keep"], 0.95)),
                         "footprint": float(np.mean(d["fp"])), "tok_recall": float(np.mean(d["tok_recall"])),
                         "full_recall": float(np.mean(np.array(d["tok_recall"]) >= 1)),
                         "px_recall": 1 - sum(d["px_miss"]) / max(sum(d["px"]), 1)})  # fmt: skip

    score("footprint", lambda i: fp_tok[i], {})
    for r in range(6):
        score(
            "rings",
            lambda i, r=r: ndimage.binary_dilation(f0_tok[i], np.ones((3, 3)), r) if r else f0_tok[i],
            {"rings": r},
        )
    for name in args.registrations:
        for kind in ("win", "grp"):
            for k in args.ks:
                for hull in (False, True):
                    for margin in args.margins:
                        if name != "box" and (kind != "win" or hull or margin not in (0.0, 0.25)):
                            continue
                        mask = finish(occ[name][kind] >= k, hull, margin)
                        rg = regs[name]
                        score("reach", lambda i, mask=mask, rg=rg: tokens(to_image(mask, rg[i][0], rg[i][1])),
                              {"registration": name, "support": kind, "k": k, "hull": hull, "margin": margin,
                               "area": float(mask.sum() * DELTA * DELTA)})  # fmt: skip
        print(f"evaluated {name}", flush=True)  # noqa: T201
    (args.out / "eval.json").write_text(json.dumps(rows, indent=0))

    # windows that alone define the boundary: occupied cells no other train window reaches (box registration)
    hits = occ["box"]["win"]
    lonely = []
    for i in np.flatnonzero(valid & (split == "train")):
        u = to_canvas(unpack(z["union"][i]), reg[i][0], reg[i][1], SRC).astype(bool)
        only = int((u & (hits == 1)).sum())
        if only:
            lonely.append({"i": int(i), "stem": recs[i]["stem"], "corpus": recs[i]["corpus"], "label": recs[i]["label"],
                           "unique_cells": only, "unique_area": only * DELTA * DELTA,
                           "kept_frames": int(kept_frames[i]), "frames": int(z["n_frames"][i]),
                           "face_score": float(score0[i]), "face_s": float(reg[i][1])})  # fmt: skip
    lonely.sort(key=lambda d: -d["unique_cells"])
    (args.out / "lonely.json").write_text(json.dumps(lonely, indent=0))
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"done: {len(rows)} eval rows, {len(lonely)} windows own a cell", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
