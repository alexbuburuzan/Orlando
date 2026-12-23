"""The chosen clips (clips.json) -> the in-context clip store that ``orlando.py --ref-root`` reads, BSL and ASL.

As the generator's training clips: the sign's own frames of its cut-out (2x slow motion), resampled to 8k + 1 frames and
encoded. A dictionary clip is cut out here, at its own speed and at most 41 frames. The options of a word are tried in
order, and ``<out>/map.json`` holds the clip of every word that has one. Finished clips are skipped on a rerun.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in ("packages/ltx-trainer/src", "packages/ltx-core/src", "packages/ltx-pipelines/src", "packages/ltx-trainer/scripts", "signfuse/src", "signfuse/scripts"):
    sys.path.insert(0, str(ROOT / p))
from signfuse.data.references import resample_indices  # noqa: E402
from signfuse.preprocessing.arrays import load_video, load_zst  # noqa: E402
from signfuse.preprocessing.cache import find_cutout  # noqa: E402

from t2g_paths import ASL, ASL_DICTIONARY_VIDEOS, DICTIONARY_VIDEOS  # noqa: E402

MAX_FRAMES = 41


def cutout_span(row: dict, spot: dict, speed: int, n: int) -> tuple[int, int] | None:
    """First and last cut-out frame of the sign. A ``skip_repeats`` window holds the video's distinct frames only, so the
    sign is found by time there; None if part of it lies outside."""
    ex = json.loads(row["extra"] or "{}")
    if ex.get("skip_repeats"):
        import decord  # type: ignore
        from remap_skip_repeats import distinct_indices, remap

        decord.bridge.set_bridge("torch")
        vr = decord.VideoReader(str(ASL / "videos" / row["video_path"]), num_threads=1)
        fps, t0, step, w0 = float(vr.get_avg_fps()), ex["seg_t0"], ex["seg_step"], int(row["win_start"])
        idx = distinct_indices(vr, round((t0 + w0 * step) * fps), int(row["win_end"]) - w0 + 1)
        if t0 + spot["start"] * step < idx[0] / fps - step or t0 + (spot["end"] + 1) * step > (idx[-1] + 1) / fps + step:
            return None
        spot = remap({**row, "spots": json.dumps([spot])}, idx, fps)[0][0]
    a = min((spot["start"] - int(row["win_start"])) * speed, n - 1)
    return a, max(a, min((spot["end"] - int(row["win_start"])) * speed, n - 1))


class Clips:
    def __init__(self, folder: Path, cutouts: Path, videos: Path, scratch: Path) -> None:
        self.cutouts, self.videos, self.scratch, self.pipe, self.windows = cutouts, videos, scratch, None, {}
        if (folder / "clip_windows.csv").exists():
            for r in csv.DictReader(open(folder / "clip_windows.csv")):
                for s in json.loads(r["spots"]):
                    self.windows[r["unit"], s["label"].lower(), round(float(s["score"]), 4)] = r, s

    def spotting(self, x: dict) -> np.ndarray:
        """The sign's frames of its cut-out (signfuse/scripts/preview_preprocessing.py)."""
        key = x["unit"], x["label"].lower(), round(x["score"], 4)
        if key not in self.windows:
            raise RuntimeError("no window: its video is missing or too slow")
        row, spot = self.windows[key]
        clip = f"{row['unit']}_{int(row['win_start']):08d}_{int(row['win_end']):08d}"
        path = find_cutout(self.cutouts, row["dataset"], Path(row["video_path"]).stem, clip, covering=False)
        if path is None:
            raise RuntimeError("no cut-out")
        arr = load_zst(path) if path.name.endswith(".npy.zst") else load_video(path)[0]
        span = cutout_span(row, spot, max(int(json.loads(row["extra"] or "{}").get("slowmo_speed", 2)), 1), len(arr))
        if span is None:
            raise RuntimeError("part of the sign lies outside its window")
        return arr[span[0]: span[1] + 1]

    def dictionary(self, x: dict) -> np.ndarray:
        from signfuse.preprocessing.pipeline import CutoutConfig, CutoutPipeline

        self.pipe = self.pipe or CutoutPipeline(CutoutConfig(resolution=512, factor=1, device="cuda:0"), scratch=self.scratch)
        cap, frames = cv2.VideoCapture(str(self.videos / f"{x['video']}.mp4")), []
        while (got := cap.read())[0]:
            frames.append(cv2.cvtColor(got[1], cv2.COLOR_BGR2RGB))
        a, b = x["frames"]
        clip = np.stack(self.pipe.run(frames[a: b + 1], f"dict-{x['video']}", factor=1)[0])
        return clip if len(clip) <= MAX_FRAMES else clip[np.round(np.linspace(0, len(clip) - 1, MAX_FRAMES)).astype(int)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="folder of clips.json and clip_windows.csv")
    ap.add_argument("--language", choices=["bsl", "asl"], default="bsl")
    ap.add_argument("--cutouts", type=Path, required=True, help="cut-out folder of preview_preprocessing.py")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import eval as qe  # noqa: A004
    from ltx_trainer.model_loader import load_video_vae_encoder

    words = json.loads((a.folder / "clips.json").read_text())
    clips = Clips(a.folder, a.cutouts.resolve(), DICTIONARY_VIDEOS if a.language == "bsl" else ASL_DICTIONARY_VIDEOS, a.out.resolve() / ".work")
    vae, done = None, {}
    for w, options in words.items():
        for x in options:
            dst = a.out / x["file"]
            if not dst.exists():
                try:
                    clip = clips.spotting(x) if x["kind"] == "spotting" else clips.dictionary(x)
                    clip = clip[resample_indices(len(clip), 8)]
                    if vae is None:
                        vae = load_video_vae_encoder(Path(os.environ.get("LTX_CKPT_DIR", ROOT / "checkpoints/LTX-2.5")) / qe.VIDEO_VAE,
                                                     device="cuda", dtype=torch.bfloat16)
                    t = torch.from_numpy(clip.copy()).permute(3, 0, 1, 2).unsqueeze(0).to("cuda", torch.bfloat16) / 255 * 2 - 1
                    with torch.inference_mode():
                        lat = vae(t.contiguous())[0].cpu()
                    if not 2 <= lat.shape[1] <= 17:
                        raise RuntimeError(f"{len(clip)} frames")
                except Exception as e:  # noqa: BLE001 - one clip that cannot be cut must not stop the rest
                    print(f"{w}: {x['kind']} {x['label']} not used: {e}", flush=True)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"latents": lat.clone(), "num_frames": lat.shape[1], "height": 16, "width": 16, "num_pixel_frames": len(clip),
                            "resolution": 512, "fps": 25.0, "gloss": x["label"], "source": x["kind"]}, dst)
                print(f"{w}: {x['kind']} {x['label']}, {len(clip)} frames", flush=True)
            done[w] = x["file"]
            break
    if clips.pipe is not None:
        clips.pipe.close()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "map.json").write_text(json.dumps(done, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(done)} of {len(words)} words have a clip")


if __name__ == "__main__":
    main()
