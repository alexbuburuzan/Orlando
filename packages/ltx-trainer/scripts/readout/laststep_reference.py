"""Extra-pass reference for laststep_generate.py: the paper's pose readout on the decoded generated clips, then the
in-loop heads scored against it.

The paper readout is rebuilt from its store's own `pca.pt` arguments (readout checkpoint + pruned CleanDIFT adapter, clean
input, 512 -> 384 -> 512, 24 blocks, PCA-1024) and its trained `pose` head. Per in-loop head, over all 81 frames:
wrist-aligned hand joint error, its Procrustes-aligned version, hand 2D px, body joint error (mm), and the hand
jitter of both. Writes `<dir>/reference.pt` (paper poses) and `<dir>/agreement.json` (unrounded).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glossing_features import WindowEncoder
from laststep_generate import read_mp4
from train_native_readouts import PoseHead
from train_pose_readout import procrustes_error

from ltx_trainer import logger


def paper_args(pca: dict) -> argparse.Namespace:
    a = pca["args"]
    lit = lambda k: ast.literal_eval(a[k])  # noqa: E731
    none = lambda v: None if v == "None" else v  # noqa: E731
    return argparse.Namespace(
        config=Path(a["config"]), lora=Path(a["lora"]), extra_lora=Path(a["extra_lora"]), quantization=a["quantization"],
        blocks=lit("blocks"), skip_blocks=lit("skip_blocks"), grid=int(a["grid"]), pca_out=int(a["pca_out"]),
        input_res=int(a["input_res"]), sigma=float(a["sigma"]), cond_sigma=none(a["cond_sigma"]), ablate="",
        latent_root=None, caption_cache=Path(a["caption_cache"]),
    )  # fmt: skip


def jitter(j: torch.Tensor) -> torch.Tensor:
    """[F, ..., 3] m -> mean norm of the second temporal difference (mm)."""
    return ((j[2:] - 2 * j[1:-1] + j[:-2]) * 1000).norm(dim=-1).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path, help="laststep_generate.py --out")
    ap.add_argument("--store", type=Path, default=Path("outputs/readout/glossing/feats_native_cdprune"))
    ap.add_argument("--paper", type=Path, default=Path("outputs/readout/native/cdprune/models.pt"))
    args = ap.parse_args()

    pca = torch.load(args.store / "pca.pt", map_location="cuda", weights_only=False)
    w = pca["v"] / pca["sd"][:, :, None]
    off = torch.einsum("ld,lde->le", pca["mu"], w)
    head = PoseHead(w.shape[-1], len(pca["blocks"]), 8, 384, 4).cuda().eval()
    head.load_state_dict(torch.load(args.paper, map_location="cuda", weights_only=False)["pose"])
    enc = WindowEncoder(paper_args(pca), torch.device("cuda"))

    ref_path = args.dir / "reference.pt"
    ref = torch.load(ref_path, weights_only=False) if ref_path.exists() else {}
    items = sorted(args.dir.glob("*.pose.pt"))
    with torch.no_grad():
        for p in items:
            name = p.name[: -len(".pose.pt")]
            if name in ref:
                continue
            frames = read_mp4(args.dir / f"{name}.mp4")[None]
            x = enc([name], frames)[0]
            x = torch.stack([x[li].float() @ w[li] - off[li] for li in range(len(pca["blocks"]))])
            ref[name] = {q: v[0].float().cpu() for q, v in head(x[None]).items()}
        torch.save(ref, ref_path)

    agree: dict[str, dict] = {}
    for p in items:
        name = p.name[: -len(".pose.pt")]
        r = ref[name]
        for hname, o in torch.load(p, weights_only=False)["pose"].items():
            a = agree.setdefault(hname, {})
            hj, rj = o["hand_joints"], r["hand_joints"]  # [F, 2, 21, 3] m, wrist-rooted
            terms = {
                "hands_mpjpe": (hj - rj).norm(dim=-1).mean() * 1000,
                "hands_pa_mpjpe": procrustes_error(hj.flatten(0, 1), rj.flatten(0, 1)).mean() * 1000,
                "hands_2d_px": (o["hand_j2d"] - r["hand_j2d"]).norm(dim=-1).mean(),
                "body_mpjpe": (o["body_joints"] - r["body_joints"]).norm(dim=-1).mean() * 1000,
                "hands_jitter": jitter(hj),
                "hands_jitter_reference": jitter(rj),
            }
            for k, v in terms.items():
                a.setdefault(k, []).append(float(v))
    out = {h: {k: sum(v) / len(v) for k, v in m.items()} | {"clips": len(next(iter(m.values())))} for h, m in agree.items()}
    (args.dir / "agreement.json").write_text(json.dumps(out, indent=1))
    logger.info("AGREEMENT " + json.dumps(out))


if __name__ == "__main__":
    main()
