"""Keyframe placement test: length_probe(_shift) plus one extra appended keyframe of the SAME
reference image at frame EXTRA_KF (env), on top of the clip's own conditioning (frame 0 held in place). With SHIFT_T
(length_probe_shift.py) latents 1.. and the caption frame numbers move by T, as in training (caption_shift); the
appended keyframe's time is its frame index only (keyframe_cond.py), as in training (window_end + shift + gap)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/ltx-trainer/scripts"))
K = int(os.environ["EXTRA_KF"])
import sequence_gen as sg  # noqa: E402
_gen = sg.generate

class _Pipe:
    def __init__(self, p): self._p = p
    def __getattr__(self, n): return getattr(self._p, n)
    def __call__(self, *a, images=(), **k):
        from ltx_pipelines.utils.args import ImageConditioningInput
        images = list(images)
        assert len(images) == 1 and images[0].frame_idx == 0, images
        images.append(ImageConditioningInput(images[0].path, K, 1.0))
        if not getattr(_Pipe, "_shown", False):
            _Pipe._shown = True; print("[extra_kf] images:", [(i.path.split('/')[-1], i.frame_idx) for i in images], flush=True)
        return self._p(*a, images=images, **k)

def _generate(pipe, *a, **k):
    return _gen(_Pipe(pipe), *a, **k)

sg.generate = _generate
sys.argv[0] = str(Path(__file__).with_name("length_probe_shift.py"))
import runpy  # noqa: E402
runpy.run_path(str(Path(__file__).with_name("length_probe_shift.py")), run_name="__main__")
