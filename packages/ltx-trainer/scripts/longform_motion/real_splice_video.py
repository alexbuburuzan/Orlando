"""Same-signer splices as video (real_splice.py's picks): real sentence, hard cut, crossfade and RIFE over K frames
centred on each switch (splice.py's rules at 25 fps), from the square-pixel BOBSL crops. Writes
<out>/<arm>/<name>.mp4 (25 fps), spec.json (spans on a 50 fps timeline, as our specs) and track lists for ssk_track.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splice import Rife  # noqa: E402

VID = Path("data/BOBSL/videos/spatial_crop_videos-25fps-18crf")
FPS, S = 25, 444


def read(ep: str, f0: int, n: int) -> np.ndarray:
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{f0 / FPS:.4f}", "-i", str(VID / f"{ep}.mp4"), "-frames:v", str(n),
           "-vf", f"scale={S}:{S}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]  # fmt: skip
    x = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.uint8)
    return x.reshape(-1, S, S, 3)


def write(frames: np.ndarray, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", str(dst)]  # fmt: skip
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


class Matte:
    """signfuse CutoutPipeline at 512, native rate (factor 1), one palette colour per sentence; a trimmed clip raises."""

    def __init__(self, scratch: Path) -> None:
        sys.path.insert(0, "signfuse/src")
        from signfuse.preprocessing.colours import BG_COLOURS  # noqa: PLC0415
        from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline  # noqa: PLC0415

        self.colours = sorted(BG_COLOURS.items())
        self.pipe = CutoutPipeline(CutoutConfig(resolution=512, factor=1), scratch)
        self.colour = self.colours[0]

    def __call__(self, x: np.ndarray, name: str) -> np.ndarray:
        cut, rec = self.pipe.run(list(x), name, factor=1, colour=self.colour, target_len=None)
        if rec["lead_trim"] or len(cut) != len(x):
            raise ValueError(f"{name}: matte trimmed {len(x) - len(cut)} frames")
        return np.stack(cut)


def build(e: dict, rife: Rife, k: int, matte: "Matte | None" = None) -> tuple:
    f0, f1 = e["real"]
    prep = (lambda x, n: matte(x, n)) if matte else (lambda x, n: x)  # noqa: E731
    real = prep(read(e["ep"], f0, f1 - f0 + 1), "real")
    cores, ext = [], []
    for p in e["picks"]:
        s, t = round(p["start"] * FPS), round(p["end"] * FPS)
        x = prep(read(p["ep"], s - k, t - s + 2 * k), f"pick{len(ext)}")
        ext.append(x)
        cores.append(x[k : k + t - s])
    cut = np.concatenate(cores)
    lens = [len(c) for c in cores]
    sw = np.cumsum(lens)[:-1]
    xf, rf = cut.copy(), cut.copy()
    for i, c in enumerate(sw):
        lo, hi = max(c - k // 2, 1), min(c + (k - k // 2), len(cut) - 1)
        for t in range(lo, hi):
            al = (t - lo + 0.5) / (hi - lo)
            fa = ext[i][k + (t - (c - lens[i]))]  # clip i continued past its end
            fb = ext[i + 1][k + (t - c)]  # clip i+1 started early
            xf[t] = ((1 - al) * fa + al * fb).round().astype(np.uint8)
        ts = [(j + 1) / (hi - lo + 1) for j in range(hi - lo)]
        rf[lo:hi] = np.stack(rife(cut[lo - 1], cut[hi], ts))
    return real, cut, xf, rf, lens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data/longform_motion/real_splice"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--cutout", action="store_true", help="matte every clip with signfuse's CutoutPipeline first")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    ex = [e for e in json.loads((a.src / "examples.json").read_text()) if "cut" in e["ratio"]]
    page = {e["text"] for e in json.loads((a.src / "page" / "data.json").read_text())}
    ex = [e for e in ex if e["text"] in page] + [e for e in ex if e["text"] not in page][: a.n - len(page)]
    rife, k, spec = Rife(), a.k, []
    matte = Matte(Path(os.environ.get("TMPDIR", "/tmp")) / f"rsv_{os.getpid()}") if a.cutout else None
    for m, e in enumerate(ex):
        name = f"rs{m:03d}"
        if m % sn != si:
            continue
        if matte:
            matte.colour = matte.colours[m % len(matte.colours)]
        try:
            built = build(e, rife, k, matte)
        except (ValueError, IndexError, RuntimeError) as err:
            print(m, "skip", err, flush=True)
            continue
        real, cut, xf, rf, lens = built
        f0 = e["real"][0]
        for arm, v in (("real", real), ("cut", cut), ("xfade", xf), ("rife", rf)):
            write(v, a.out / arm / f"{name}.mp4")
        o, spans = 0, []
        for L in lens:
            spans.append([2 * o, 2 * (o + L - 1)])
            o += L
        real_spans = [[2 * (round(x * FPS) - f0), 2 * (round(y * FPS) - f0 - 1)] for x, y in e["real_glosses"]]
        spec.append({"name": name, "spans": spans, "real_spans": real_spans, "text": e["text"], "glosses": e["glosses"],
                     "same_episode": all(p["same_episode"] for p in e["picks"])})  # fmt: skip
        print(m, name, e["text"][:50], flush=True)
    tag = "" if sn == 1 else f"_{si}"
    (a.out / f"spec{tag}.json").write_text(json.dumps(spec, indent=1))
    (a.out / f"spec_real{tag}.json").write_text(json.dumps([s | {"spans": s["real_spans"]} for s in spec], indent=1))
    for arm in ("real", "cut", "xfade", "rife"):
        (a.out / f"list_{arm}{tag}.txt").write_text("".join(f"{s['name']} {a.out / arm / s['name']}.mp4 25\n" for s in spec))
    print("VIDEO_DONE", flush=True)


if __name__ == "__main__":
    main()
