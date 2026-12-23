"""Splice baseline: rebuild each long-form plan from single-sign clips, joined by a cut, a crossfade or RIFE frames.

Sign i keeps its planned frames; clip i serves every frame up to the switch frame to sign i+1 (span midpoint). The
crossfade / RIFE modes replace the ``--k`` frames centred on each switch. Writes ``<out>/<mode>/<name>.mp4`` (crf 14, 25 fps).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import find_mp4, load_spec, read_mp4, switch_frames  # noqa: E402
from single_spec import sign_keys  # noqa: E402

RIFE_REPO = Path("signfuse/slow_motion/ECCV2022-RIFE")
RIFE_WEIGHTS = Path("checkpoints/rife_models/train_log")
CRF, FPS = 14, 25


class Rife:
    def __init__(self) -> None:
        sys.path.insert(0, str(RIFE_REPO))
        from model.RIFE import Model  # noqa: PLC0415

        self.m = Model()
        sd = torch.load(RIFE_WEIGHTS / "flownet.pkl", map_location="cpu")
        self.m.flownet.load_state_dict({k.replace("module.", ""): v for k, v in sd.items() if "module." in k})
        self.m.eval()
        self.m.device()

    @torch.inference_mode()
    def __call__(self, a: np.ndarray, b: np.ndarray, ts: list[float]) -> list[np.ndarray]:
        h, w = a.shape[:2]
        ph, pw = -(-h // 32) * 32, -(-w // 32) * 32

        def t(x: np.ndarray) -> torch.Tensor:
            dev = next(self.m.flownet.parameters()).device
            y = torch.from_numpy(np.ascontiguousarray(x)).to(dev).permute(2, 0, 1)[None].float() / 255
            return torch.nn.functional.pad(y, (0, pw - w, 0, ph - h))

        i0, i1 = t(a), t(b)
        return [(self.m.inference(i0, i1, timestep=s)[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
                .cpu().numpy()[:h, :w] for s in ts]


def build(seq: dict, n: int, singles: dict[tuple, np.ndarray], single_span: dict[tuple, int], mode: str, k: int,
          rife: Rife | None) -> np.ndarray:
    keys, spans = sign_keys(seq), seq["spans"]
    sw = switch_frames(spans)
    owner = np.searchsorted(np.array(sw), np.arange(n), side="right")  # sign index owning each frame

    def frame(i: int, t: int) -> np.ndarray:
        v = singles[keys[i]]
        return v[int(np.clip(t - spans[i][0] + single_span[keys[i]], 0, len(v) - 1))]

    out = np.stack([frame(int(owner[t]), t) for t in range(n)])
    if mode == "cut":
        return out
    for i, c in enumerate(sw):
        lo, hi = max(c - k // 2, 1), min(c + (k - k // 2), n - 1)
        if mode == "xfade":
            for t in range(lo, hi):
                al = (t - lo + 0.5) / (hi - lo)
                out[t] = ((1 - al) * frame(i, t) + al * frame(i + 1, t)).round().astype(np.uint8)
        elif mode == "rife":
            ts = [(j + 1) / (hi - lo + 1) for j in range(hi - lo)]
            out[lo:hi] = np.stack(rife(frame(i, lo - 1), frame(i + 1, hi), ts))
        else:
            raise ValueError(mode)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=Path, required=True, help="long-form render dir (spec.json + <arm>/<name>.mp4)")
    ap.add_argument("--single", type=Path, required=True, help="single-sign render dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["cut", "xfade", "rife"])
    ap.add_argument("--k", type=int, default=8, help="transition frames replaced per join (xfade / rife)")
    ap.add_argument("--match", default="*", help="fnmatch pattern on clip names")
    a = ap.parse_args()
    from ltx_pipelines.utils.media_io import encode_video  # noqa: PLC0415

    by_key = {}
    for s in load_spec(a.single / "spec.json"):
        by_key[sign_keys(s)[0]] = s
    seqs = [s for s in load_spec(a.seq / "spec.json") if fnmatch.fnmatch(s["name"], a.match)]
    singles, single_span = {}, {}
    rife = Rife() if "rife" in a.modes else None
    log = []
    for seq in seqs:
        n = len(read_mp4(find_mp4(a.seq, seq["name"])))
        for key in sign_keys(seq):
            if key not in singles:
                s = by_key[key]
                singles[key], single_span[key] = read_mp4(find_mp4(a.single, s["name"])), s["spans"][0][0]
        for mode in a.modes:
            dst = a.out / mode / f"{seq['name']}.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            v = build(seq, n, singles, single_span, mode, a.k, rife)
            part = dst.with_suffix(".part.mp4")
            encode_video(video=torch.from_numpy(v).float() / 255, fps=FPS, audio=None, output_path=str(part), video_chunks_number=1,
                         crf=CRF)
            part.replace(dst)
        log.append({"name": seq["name"], "frames": n, "switch": switch_frames(seq["spans"]),
                    "singles": [by_key[k]["name"] for k in sign_keys(seq)]})
        print(seq["name"], n, flush=True)
    (a.out / "splice.json").write_text(json.dumps({"seq": str(a.seq), "single": str(a.single), "k": a.k,
                                                   "modes": a.modes, "clips": log}, indent=1))


if __name__ == "__main__":
    main()
