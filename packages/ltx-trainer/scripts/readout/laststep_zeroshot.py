"""The paper's pose head, unchanged, on the generator's last distilled step: does it transfer without retraining?

Gloss200 test windows with pose labels go through laststep.LastStep (teacher-forced, sigma 0.421875) at the paper
store's 24 blocks, its PCA and its trained pose head (`models.pt` "pose"). Rows: `paper` (the head on its own stored
features, same windows), `as_is`, and `moment_matched` (each PCA channel re-standardised to the paper store's mean / sd
over these windows: label-free, transductive). Writes `<out>/summary.json` (unrounded).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from laststep import LastStep, caption_map
from train_glossing import FeatureStore, read_rows
from train_native_readouts import PoseHead
from train_pose_readout import Metrics, load_labels

from ltx_trainer import logger
from ltx_trainer.readout.mano import ManoLayer
from ltx_trainer.readout.sources import find_cutout, load_cutout

FRAMES = 81


def batch1(lab: dict) -> dict:
    return {k: v[None].cuda() for k, v in lab.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set-dir", type=Path, default=Path("data/subsets/glossing_v1"))
    ap.add_argument("--paper", type=Path, default=Path("outputs/readout/native/cdprune"))
    ap.add_argument("--store", type=Path, default=Path("outputs/readout/glossing/feats_native_cdprune"))
    ap.add_argument("--labels", type=Path, default=Path("data/readout/pose_nlf_wilor"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    store = FeatureStore(args.store / "generic")
    rows = [r for r in read_rows(args.set_dir / "test.jsonl") if "gloss200" in r and r["path"] in store]
    rows = [r for r in rows if (args.labels / r["path"]).is_file()]
    rows = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
    logger.info(f"{len(rows)} labelled gloss200 test windows")

    pca = torch.load(args.store / "pca.pt", map_location="cuda", weights_only=False)
    w = pca["v"] / pca["sd"][:, :, None]
    off = torch.einsum("ld,lde->le", pca["mu"], w)
    head = PoseHead(1024, len(pca["blocks"]), 8, 384, 4).cuda().eval()
    head.load_state_dict(torch.load(args.paper / "models.pt", map_location="cuda", weights_only=False)["pose"])
    model, cap = LastStep(pca["blocks"]), caption_map()

    mano = ManoLayer().cuda()
    met = {k: Metrics(mano) for k in ("paper", "as_is", "moment_matched")}
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"laststep_zs_{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    mom = {k: torch.zeros(2, len(pca["blocks"]), 1024, dtype=torch.float64, device="cuda") for k in ("new", "paper")}
    count, kept = 0, []
    with torch.no_grad():
        for i, r in enumerate(rows):
            frames = torch.from_numpy(load_cutout(find_cutout(r["path"]), num_frames=FRAMES).copy())
            raw = model.teacher_forced(r, frames, cap)  # [24, 11, 16, 16, 4096] bf16
            x = torch.stack([raw[li].float() @ w[li] - off[li] for li in range(len(pca["blocks"]))])
            xp = torch.from_numpy(store[r["path"]].copy()).cuda().float()
            lab = batch1(load_labels(args.labels, r["path"], list(range(FRAMES))))
            met["as_is"].add(head(x[None]), lab)
            met["paper"].add(head(xp[None]), lab)
            for k, f in (("new", x), ("paper", xp)):
                f = f.reshape(len(pca["blocks"]), -1, 1024).double()
                mom[k][0] += f.sum(1)
                mom[k][1] += (f * f).sum(1)
            count += x[0].numel() // 1024
            torch.save(x.half().cpu(), tmp / f"{i}.pt")
            kept.append(i)
            if i % 20 == 0:
                logger.info(f"{i + 1}/{len(rows)} as_is {met['as_is'].summary().get('hands_mpjpe', 0):.2f} "
                            f"paper {met['paper'].summary().get('hands_mpjpe', 0):.2f} mm (hands MPJPE so far)")  # fmt: skip
        mean = {k: m[0] / count for k, m in mom.items()}
        sd = {k: (m[1] / count - mean[k] ** 2).clamp_min(1e-8).sqrt() for k, m in mom.items()}
        scale = (sd["paper"] / sd["new"]).float()[:, None, None, None]
        shift = (mean["paper"] - mean["new"] * sd["paper"] / sd["new"]).float()[:, None, None, None]
        for i in kept:
            x = torch.load(tmp / f"{i}.pt").cuda().float() * scale + shift
            lab = batch1(load_labels(args.labels, rows[i]["path"], list(range(FRAMES))))
            met["moment_matched"].add(head(x[None]), lab)
            (tmp / f"{i}.pt").unlink()
    summary = {
        "windows": [r["path"] for r in rows],
        "sigma_forwards": model.sigmas,
        "block_mean_cos_new_vs_paper": torch.nn.functional.cosine_similarity(mean["new"], mean["paper"], dim=-1).tolist(),
        "block_sd_ratio_new_over_paper": (sd["new"] / sd["paper"]).mean(-1).tolist(),
        **{k: m.summary() for k, m in met.items()},
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    logger.info("ZEROSHOT " + json.dumps({k: {q: summary[k][q] for q in ("hands_mpjpe", "hands_pa_mpjpe", "body_mpjpe")}
                                         for k in met}))  # fmt: skip


if __name__ == "__main__":
    main()
