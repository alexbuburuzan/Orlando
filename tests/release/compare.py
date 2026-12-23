"""Frame-level comparison of rendered mp4s: python compare.py <label> <dirA> <dirB> [names...] -> one JSON line per clip."""
import json, sys
from pathlib import Path
import av, numpy as np
def frames(p):
    with av.open(str(p)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
label, a, b, names = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]
rows = []
for n in names:
    pa, pb = a / f"{n}.mp4", b / f"{n}.mp4"
    if not (pa.exists() and pb.exists()):
        rows.append({"label": label, "clip": n, "missing": [str(p) for p in (pa, pb) if not p.exists()]}); continue
    x, y = frames(pa).astype(np.int16), frames(pb).astype(np.int16)
    r = {"label": label, "clip": n, "frames": [len(x), len(y)], "shape": list(x.shape[1:])}
    if x.shape == y.shape:
        d = np.abs(x - y); mse = float((d.astype(np.float64) ** 2).mean())
        r.update(identical=bool(d.max() == 0), max_abs=int(d.max()), mean_abs=float(d.mean()),
                 frames_identical=int((d.reshape(len(d), -1).max(1) == 0).sum()),
                 psnr=float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse)))
    rows.append(r); print(json.dumps(r), flush=True)
with open(Path(sys.argv[0]).parent / "results.jsonl", "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
