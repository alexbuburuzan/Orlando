"""Write the trainer's reach prior (``ltx_trainer/reach_prior.npz``) and score it on the held-out windows through
``ltx_trainer.bg_tokens.prior_tokens``, the function training and sampling call.

Counts are built from the train split without SignBank, which is evaluation only.

PYTHONPATH=packages/ltx-trainer/src .venv/bin/python packages/ltx-trainer/scripts/signer_reach/export_prior.py \
    --sil data/signer_reach/v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse import CORPORA, to_canvas, tokens, unpack
from common import DELTA, U0, V0, H, W, face_frame, reach_tokens

from ltx_trainer.bg_tokens import PRIOR_PATH, prior_tokens, reach_prior


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sil", type=Path, required=True)
    p.add_argument("--out", type=Path, default=PRIOR_PATH)
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    args = p.parse_args()

    recs = json.loads((args.sil / "windows.json").read_text())
    z = dict(np.load(args.sil / "silhouettes.npz"))
    n = len(recs)
    bbox0, score0 = z["bbox"][:, 0], z["score"][:, 0]
    st, off = z["frame_stats"], z["offsets"]
    kept = np.array([st[off[i] : off[i + 1], 5].sum() for i in range(n)])
    valid = (score0 >= args.min_score) & (z["n_frames"] > 0) & (kept > 0)
    split = np.array([r["split"] for r in recs])
    corpus = np.array([r["corpus"] for r in recs])
    train = np.flatnonzero(valid & (split == "train") & (corpus != "signbank"))

    counts = np.zeros((H, W), np.int32)
    for i in train:
        c, s = face_frame(bbox0[i])
        counts += to_canvas(unpack(z["union"][i]), c, float(s), 2).astype(bool)
    np.savez_compressed(args.out, counts=counts.astype(np.uint16), u0=U0, v0=V0, delta=DELTA, windows=len(train))
    reach_prior.cache_clear()
    print(f"wrote {args.out}: {len(train)} train windows, max count {counts.max()}", flush=True)  # noqa: T201

    test = np.flatnonzero(valid & (split == "test"))
    fp = {i: tokens(unpack(z["union"][i])) for i in test}
    for i in test[:200]:  # the runtime warp must match the analysis warp exactly
        face = {"box": bbox0[i].tolist(), "score": float(score0[i])}
        assert (prior_tokens(face, 20, False, 0.5) == reach_tokens(reach_prior(20, False)[0], bbox0[i])).all(), i
    rows = []
    for k in args.ks:
        for mirror in (False, True):
            keep, lossless = [], []
            for i in test:
                m = prior_tokens({"box": bbox0[i].tolist(), "score": float(score0[i])}, k, mirror, args.min_score)
                keep.append(m.mean())
                lossless.append(not (fp[i] & ~m).any())
            keep, lossless = np.array(keep), np.array(lossless)
            row = {"k": k, "mirror": mirror, "keep": float(keep.mean()), "lossless": float(lossless.mean())}
            row.update({c: [float(keep[corpus[test] == c].mean()), float(lossless[corpus[test] == c].mean())]
                        for c in CORPORA})  # fmt: skip
            rows.append(row)
            per = "  ".join(f"{c[:4]} {100 * row[c][0]:.1f}/{100 * row[c][1]:.1f}" for c in CORPORA)
            head = f"k {k:3d} mirror {mirror!s:5s} keep {100 * row['keep']:5.1f} lossless {100 * row['lossless']:5.1f}"
            print(f"{head}  {per}", flush=True)  # noqa: T201
    (args.sil / "reach_prior_eval.json").write_text(json.dumps({"train_windows": len(train), "test_windows": len(test),
                                                                "rows": rows}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
