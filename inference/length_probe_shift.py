"""length_probe with an inference-time caption shift (env SHIFT_T, frames): every frame number in the caption and the
RoPE time of latents 1.. move by T, latent 0 (frame 0, the held reference image) stays at time 0, as the trainer does
(keyframe_conditioning.py caption_shift). Scoring spans stay video-relative (manifest unchanged)."""
import dataclasses, os, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/ltx-trainer/scripts"))
T = int(os.environ.get("SHIFT_T", "0"))
from ltx_core.tools import VideoLatentTools  # noqa: E402
_orig = VideoLatentTools.create_initial_state
_logged = []

def _create(self, *a, **k):
    st = _orig(self, *a, **k)
    if T:
        pos = st.positions.clone()
        assert pos.ndim == 4 and pos.shape[1] == 3, pos.shape
        later = pos[:, 0, :, 0] > 0  # latent 0 starts at time 0; latents 1.. start later
        pos[:, 0][later] += T / self.fps
        st = dataclasses.replace(st, positions=pos)
        if not _logged:
            _logged.append(1)
            print(f"[shift] T={T}: {int(later[0].sum())} of {later.shape[1]} tokens shifted by {T / self.fps:.3f} s; "
                  f"time range {float(pos[0, 0, :, 0].min()):.3f}-{float(pos[0, 0, :, 1].max()):.3f}", flush=True)
    return st

VideoLatentTools.create_initial_state = _create

def shift_caption(prompt: str, t: int) -> str:
    out = re.sub(r"Between frames (\d+) and (\d+)", lambda m: f"Between frames {int(m[1]) + t} and {int(m[2]) + t}", prompt)
    return re.sub(r"At frame (\d+)", lambda m: f"At frame {int(m[1]) + t}", out)

import sequence_gen as sg  # noqa: E402
_gen = sg.generate
_shown = []

def _generate(pipe, prompt, *a, **k):
    p = shift_caption(prompt, T)
    if not _shown:
        _shown.append(1)
        print("[shift] caption:", p.replace("\n", " | "), flush=True)
    return _gen(pipe, p, *a, **k)

sg.generate = _generate
import length_probe as lp  # noqa: E402
lp.sg.generate = _generate
lp.main()
