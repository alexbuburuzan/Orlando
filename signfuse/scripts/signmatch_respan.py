"""Re-embed the spots of cut-outs whose spans moved (``remap_skip_repeats.py``) into new ``__signmatch.npz`` sidecars
under ``--out-root``: the cut side only, from the stored cut-out (the raw fits are NaN). ``signmatch_flags.py
--override <out-root>`` then reads them in place of the originals, which are never written."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from signfuse.preprocessing.arrays import load_video  # noqa: E402
from signfuse.preprocessing.cache import SIGNMATCH_SUFFIX  # noqa: E402
from signfuse.preprocessing.signmatch import (FITS, MEAN, RATE, STD, ctx_indices, edge_indices, load_sidecar,  # noqa: E402
                                              save_sidecar, square224)

csv.field_size_limit(1 << 30)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True, help="remapped window CSV")
    p.add_argument("--cutouts", type=Path, required=True, help="cutout cache root")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--signmatch-src", default="third_party/signmatch_oxford")
    p.add_argument("--checkpoint", default="third_party/signmatch_oxford/checkpoints/signmatch_rgb.pt")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if a.out_root.resolve() == a.cutouts.resolve():
        p.error("--out-root must differ from --cutouts")
    import torch

    sys.path.insert(0, str(Path(a.signmatch_src).expanduser()))
    from signmatch import SignMatch

    model = SignMatch.from_checkpoint(str(Path(a.checkpoint).expanduser()), "cuda")
    with a.csv.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if json.loads(r["extra"]).get("skip_repeats")]
    rows = rows[a.shard::a.shards]
    done = missing = 0
    for k, r in enumerate(rows):
        key = f"{r['unit']}_{int(r['win_start']):08d}_{int(r['win_end']):08d}"
        video = key.split("_seg")[0]
        src = a.cutouts / a.dataset / video / f"{key}{SIGNMATCH_SUFFIX}"
        dst = a.out_root / a.dataset / video / src.name
        if dst.exists():
            continue
        cut = [c for c in src.parent.glob(f"{key}__*.mkv") if not c.name.endswith("__alpha.mkv")] if src.exists() else []
        if not cut:
            missing += 1
            continue
        old = load_sidecar(src)
        step, speed, lead, real = float(old["step"]), int(old["speed"]), int(old["lead_trim"]), int(old["real_frames"])
        w0, n_src = int(r["win_start"]), int(r["win_end"]) - int(r["win_start"]) + 1
        spans = [(s, max(0, s["start"] - w0), min(n_src - 1, s["end"] - w0)) for s in json.loads(r["spots"])]
        spans = [t for t in spans if t[2] >= t[1]]
        out = {"label": np.array([str(s["label"]) for s, _, _ in spans]),
               "start": np.array([a_ for _, a_, _ in spans], np.int32), "end": np.array([b for _, _, b in spans], np.int32),
               "target": np.array([bool(s.get("target", True)) for s, _, _ in spans]),
               "csv_score": np.array([float(s["score"]) if s.get("score") is not None else np.nan for s, _, _ in spans], np.float32),
               "n25": np.array([max(1, round((b - a_ + 1) * step * RATE)) for _, a_, b in spans], np.int32),
               "step": np.float32(step), "speed": np.int32(speed), "lead_trim": np.int32(lead), "real_frames": np.int32(real)}
        for fit in FITS:
            out[f"{fit}_raw"] = np.full((len(spans), 512), np.nan, np.float16)
            out[f"{fit}_cut"] = np.zeros((len(spans), 512), np.float16)
        if spans:
            frames, _ = load_video(cut[0])
            to_cut = np.clip(np.arange(n_src) * speed - lead, 0, real - 1)
            c224 = square224([frames[j] for j in to_cut])
            clips = []
            for _, a_, b in spans:
                for idx in (edge_indices(a_, b, step), ctx_indices(a_, b, step, n_src)):
                    clips.append(torch.from_numpy((c224[idx].astype(np.float32) / 255 - MEAN) / STD).permute(3, 0, 1, 2))
            with torch.no_grad():
                q = model.encode_continuous(torch.stack(clips).cuda()).cpu().numpy().astype(np.float16)
            q = q.reshape(len(spans), len(FITS), -1)
            for i, fit in enumerate(FITS):
                out[f"{fit}_cut"] = q[:, i]
        save_sidecar(out, dst)
        done += 1
        if k % 200 == 0:
            print(f"{k}/{len(rows)}", flush=True)
    print(f"done {done}, no cut-out {missing}, of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
