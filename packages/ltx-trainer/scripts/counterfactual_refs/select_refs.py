"""Pick counterfactual references per spot: same group, other video and background, unlike signer, same production.

Candidates need appearance cosine < ``--app-max`` and SignMatch cosine >= ``--sm-min``; the top ``--k`` by SignMatch
are kept, best first. A spot with none gets an empty list and trains without a reference. Edge-cut spots get
references but never serve as one, SignBank entries are dropped, and two spots by the same signer never pair: by
BOBSL's verified ids when both spots have one, else by InsightFace identity (``face_ids.py``).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from analyse_candidates import BG_SAME, load

from ltx_trainer import logger
from ltx_trainer.datasets import SIGNBANK_IDS

FACE_MAX = 0.25


def spots_by_group(meta: list[dict]) -> dict[int, list[int]]:
    """Spot indices per group, SignBank entries dropped (evaluation only, never a target or a reference)."""
    by_group = defaultdict(list)
    signbank = 0
    for i, m in enumerate(meta):
        if m["dataset"] == "bsldict" and m["video_id"] in SIGNBANK_IDS:
            signbank += 1
        else:
            by_group[m["group"]].append(i)
    logger.info(f"Dropped {signbank} SignBank entries")
    return by_group


def bobsl_signers(path: str, meta: list[dict]) -> list[str | None]:
    """Per spot, the verified signer id of its BOBSL episode (``None`` elsewhere, or with ``path`` empty)."""
    lines = Path(path).read_text().splitlines() if path else []
    ids = dict(line.strip().split(":") for line in lines if line.strip())
    return [ids.get(m["video_id"]) if m["dataset"] == "bobsl" else None for m in meta]


def other_signer_mask(
    idx: list[int], signer: list[str | None], face: torch.Tensor | None, has_face: torch.Tensor | None, face_max: float
) -> torch.Tensor:
    """``[n, n]`` pairs by different signers: verified ids decide when both spots have one, faces everywhere else."""
    r = range(len(idx))
    sid = [signer[i] for i in idx]
    both_ids = torch.tensor([[sid[i] is not None and sid[j] is not None for j in r] for i in r])
    other = torch.tensor([[sid[i] != sid[j] for j in r] for i in r]) | ~both_ids
    if face is not None:
        ix = torch.tensor(idx)
        hf = has_face[ix]
        same_face = (face[ix] @ face[ix].T >= face_max) & hf[:, None] & hf[None, :]
        other &= both_ids | ~same_face
    return other


def load_faces(emb_dir: Path, prefix: str, meta: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Per spot, its window's mean face embedding from ``face_ids.py`` (all shards required) and whether it has one."""
    files = sorted(p for p in emb_dir.glob(f"{prefix}*.npz") if ".tmp" not in p.name)
    m = re.search(r"of(\d+)\.npz$", files[0].name) if files else None
    if not files or (m and len(files) != int(m.group(1))):
        raise FileNotFoundError(f"{emb_dir}/{prefix}*.npz: {len(files)} files, need every shard (or pass --faces '')")
    items = json.loads((emb_dir / "items.json").read_text())
    row = {(it["dataset"], it["stem"]): i for i, it in enumerate(items)}
    emb = torch.zeros(len(items), 512)
    ok = torch.zeros(len(items), dtype=torch.bool)
    for f in files:
        d = np.load(f)
        det = torch.from_numpy(d["score"] > 0)
        e = (torch.from_numpy(d["emb"].astype(np.float32)) * det[..., None]).sum(1)
        ix = torch.from_numpy(d["index"]).long()
        emb[ix], ok[ix] = torch.nn.functional.normalize(e, dim=1), det.any(1)
    rows = torch.tensor([row[(m["dataset"], m["stem"])] for m in meta])
    logger.info(f"Faces {prefix}: {int(ok.sum())}/{len(items)} windows with a face")
    return emb[rows], ok[rows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("emb_dir", type=Path)
    p.add_argument("--out", type=Path, default=None, help="default: <emb_dir>/counterfactual_refs.json")
    p.add_argument("--variant", default="edge")
    p.add_argument("--app-max", type=float, default=0.6)
    p.add_argument("--sm-min", type=float, default=0.7)
    p.add_argument("--bg-min", type=float, default=BG_SAME)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--signer-ids", default="data/BOBSL/identities/episode2signer_verified.txt", help="'' disables")
    p.add_argument(
        "--faces", default="faces_buffalo_l_det640", help="face_ids.py output prefix in emb_dir; '' disables"
    )
    p.add_argument("--face-max", type=float, default=FACE_MAX)
    args = p.parse_args()

    d = load(args.emb_dir)
    meta, e, app, bg = d["meta"], d["sm"][args.variant], d["app"], d["bg"]
    signer = bobsl_signers(args.signer_ids, meta)
    face, has_face = load_faces(args.emb_dir, args.faces, meta) if args.faces else (None, None)
    by_group = spots_by_group(meta)

    clips: dict[str, list] = {}
    matched = 0
    for idx in by_group.values():
        ix = torch.tensor(idx)
        s, a = e[ix] @ e[ix].T, app[ix] @ app[ix].T
        other = torch.tensor([[meta[i]["video_id"] != meta[j]["video_id"] for j in idx] for i in idx])
        other_signer = other_signer_mask(idx, signer, face, has_face, args.face_max)
        whole = torch.tensor([not meta[j].get("partial", False) for j in idx])  # an edge-cut sign is never a reference
        ok = (
            other
            & other_signer
            & whole
            & (torch.cdist(bg[ix], bg[ix]) > args.bg_min)
            & (s >= args.sm_min)
            & (a < args.app_max)
        )
        for r, t in enumerate(idx):
            picks, seen = [], set()
            cand = ok[r].nonzero().squeeze(1)
            for c in cand[s[r, cand].argsort(descending=True)].tolist():
                key = meta[idx[c]]["key"]
                if key not in seen:
                    seen.add(key)
                    picks.append(c)
                if len(picks) == args.k:
                    break
            matched += bool(picks)
            m = meta[t]
            clip = clips.setdefault(f"{m['video_id']}/{m['stem']}.pt", [])
            clip.append(
                {
                    "label": m["label"],
                    "group": m["group"],
                    "target": m["target"],
                    "span": [m["start"], m["end"]],
                    "refs": [
                        {
                            "key": meta[idx[c]]["key"],
                            "label": meta[idx[c]]["label"],
                            "dataset": meta[idx[c]]["dataset"],
                            "clip": f"{meta[idx[c]]['video_id']}/{meta[idx[c]]['stem']}.pt",
                            "span": [meta[idx[c]]["start"], meta[idx[c]]["end"]],
                            "sm": round(s[r, c].item(), 4),
                            "app": round(a[r, c].item(), 4),
                        }
                        for c in picks
                    ],
                }
            )
    n = sum(len(c) for c in clips.values())
    n_clips_ok = sum(all(x["refs"] for x in c) for c in clips.values())
    summary = {
        "spots": n,
        "clips": len(clips),
        "spots_matched": matched,
        "clips_all_matched": n_clips_ok,
        "refs_per_spot": round(sum(len(x["refs"]) for c in clips.values() for x in c) / n, 3),
    }
    out = args.out or args.emb_dir / "counterfactual_refs.json"
    params = {k: v for k, v in vars(args).items() if k not in ("emb_dir", "out")}
    out.write_text(json.dumps({"params": params, "summary": summary, "clips": clips}))
    logger.info(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
