"""Joint-motion smoothness from NLF + WiLoR tracks (every 2nd frame = 25 fps): jerk, acceleration and SPARC at sign joins.

``windows`` turns track files into per-window rows (joins and sign centres; real BOBSL joins come from glossing_v1
spottings); ``score`` compares arms against real, paired by window id across generated arms.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_spec, switch_frames  # noqa: E402

FPS = 25.0
WRISTS, ELBOWS, SHOULDERS = (20, 21), (18, 19), (16, 17)
TIPS = (4, 8, 12, 16, 20)
HALF = 8  # window half-width in 50 fps frames (+-160 ms)
SEG = 41  # SPARC segment in tracked frames (= 81 generator frames)
REAL_GAP = (-6, 10)  # consecutive real spottings count as a join if next start - previous end is in this range


def load_track(path: Path) -> dict:
    z = np.load(path)
    sh = z["nlf_joints2d"][:, SHOULDERS]
    ok = z["nlf_valid"]
    scale = float(np.median(np.linalg.norm(sh[ok, 0] - sh[ok, 1], axis=-1))) if ok.sum() >= 5 else np.nan
    body = np.where(ok[:, None, None], z["nlf_joints2d"][:, WRISTS + ELBOWS], np.nan) / scale  # [T, 4, 2]
    hands = []
    for s in ("left", "right"):
        kp, v = z[f"{s}_keypoints_2d"], z[f"{s}_valid"]
        hands.append(np.where(v[:, None, None], kp[:, TIPS] - kp[:, :1], np.nan) / scale)  # fingertips about the wrist
    return {"frames": z["frames"], "body": body, "fingers": np.concatenate(hands, 1), "scale": scale}


def resample_track(tr: dict, fps: float) -> dict:
    """A track at ``fps`` (every frame) -> 25 fps by polyphase resampling (anti-aliased); frames in 50 fps coords."""
    from fractions import Fraction  # noqa: PLC0415

    from scipy.signal import resample_poly  # noqa: PLC0415

    r = Fraction(FPS / fps).limit_denominator(20)
    out = {"scale": tr["scale"]}
    for k in ("body", "fingers"):
        x = tr[k].reshape(len(tr[k]), -1)
        bad = np.isnan(x).any(1)
        long_gap = np.isnan(fill_short(x).reshape(len(x), -1)).any(1)
        t = np.arange(len(x))
        full = np.stack([np.interp(t, t[~bad], x[~bad, c]) for c in range(x.shape[1])], 1) if (~bad).sum() > 1 else x
        y = resample_poly(full, r.numerator, r.denominator, axis=0, padtype="line")
        src = np.clip(np.round(np.arange(len(y)) * r.denominator / r.numerator).astype(int), 0, len(x) - 1)
        y[long_gap[src]] = np.nan
        out[k] = y.reshape(len(y), *tr[k].shape[1:])
    out["frames"] = 2 * np.arange(len(out["body"]))
    return out


def derivs(x: np.ndarray) -> dict[str, np.ndarray]:
    """|velocity|, |acceleration|, |jerk| per tracked frame (NaN where a needed frame is missing), joints averaged."""
    v = np.diff(x, axis=0) * FPS
    a = np.diff(v, axis=0) * FPS
    j = np.diff(a, axis=0) * FPS
    n = len(x)
    out = {}
    for k, d, off in (("speed", v, 0), ("acc", a, 1), ("jerk", j, 1)):
        m = np.full(n, np.nan)
        mag = np.linalg.norm(d, axis=-1).mean(-1)  # mean over joints, NaN if any joint missing
        m[off:off + len(mag)] = mag
        out[k] = m
    out["step"] = np.r_[np.nan, np.linalg.norm(np.diff(x, axis=0), axis=-1).max(-1)]
    return out


def sparc(speed: np.ndarray, fs: float = FPS, padlevel: int = 4, fc: float = 10.0, amp_th: float = 0.05) -> float:
    """Spectral arc length (Balasubramanian et al. 2015); closer to 0 = smoother."""
    if np.isnan(speed).any() or len(speed) < 8 or speed.max() <= 0:
        return np.nan
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(0, fs, fs / nfft)
    mf = np.abs(np.fft.fft(speed, nfft))
    mf = mf / mf.max()
    sel = f <= fc
    f, mf = f[sel], mf[sel]
    idx = np.nonzero(mf >= amp_th)[0]
    f, mf = f[idx[0]:idx[-1] + 1], mf[idx[0]:idx[-1] + 1]
    return float(-np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(mf) ** 2)))


def fill_short(x: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Linear fill of NaN runs up to ``max_gap`` frames (per column), longer gaps stay NaN."""
    x = x.copy()
    flat = x.reshape(len(x), -1)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        bad = np.isnan(col)
        if not bad.any() or bad.all():
            continue
        i = 0
        while i < len(col):
            if bad[i]:
                j = i
                while j < len(col) and bad[j]:
                    j += 1
                if 0 < i and j < len(col) and j - i <= max_gap:
                    col[i:j] = np.interp(np.arange(i, j), [i - 1, j], [col[i - 1], col[j]])
                i = j
            else:
                i += 1
    return flat.reshape(x.shape)


def window_rows(tr: dict, centres: list[tuple[str, int]]) -> list[dict]:
    """One row per (id, centre frame in 50 fps coords): peaks over +-HALF frames and SPARC over the SEG segment."""
    fr = tr["frames"]
    body, fing = fill_short(tr["body"]), fill_short(tr["fingers"])
    db, df = derivs(body), derivs(fing)
    wr_speed = np.linalg.norm(np.diff(body[:, :2], axis=0), axis=-1) * FPS  # [T-1, 2] per wrist
    rows = []
    for wid, c in centres:
        k = np.nonzero(np.abs(fr - c) <= HALF)[0]
        row = {"id": wid, "centre": int(c)}
        for name, d in (("arm", db), ("finger", df)):
            for m in ("acc", "jerk", "step"):
                vals = d[m][k]
                row[f"{name}_{m}"] = float(np.nanmax(vals)) if np.isfinite(vals).sum() >= max(2, len(k) // 2) else None
        s0 = int(np.clip(int(np.argmin(np.abs(fr - c))) - SEG // 2, 0, max(len(fr) - SEG, 0)))  # clamped into the clip
        row["seg_start"], row["sparc"] = s0, None
        if s0 + SEG - 1 <= len(wr_speed):
            sp = [sparc(wr_speed[s0:s0 + SEG - 1, w]) for w in range(2)]
            row["sparc"] = float(np.nanmean(sp)) if np.isfinite(sp).any() else None
        rows.append(row)
    return rows


def sliding(prefix: str, n: int, step: int = 16) -> list[tuple[str, int, str]]:
    return [(f"{prefix}__a{c:04d}", c, "all") for c in range(HALF, n - HALF, step)]


def gen_centres(spec: dict, n: int) -> list[tuple[str, int, str]]:
    sw = switch_frames(spec["spans"])
    out = [(f"{spec['name']}__j{i:02d}", c, "join") for i, c in enumerate(sw)]
    out += [(f"{spec['name']}__s{i:02d}", (a + b) // 2, "sign") for i, (a, b) in enumerate(spec["spans"])]
    return [o for o in out if HALF <= o[1] <= n - 1 - HALF]


def real_centres(signs: list[dict]) -> list[tuple[str, int, str]]:
    s = sorted(signs, key=lambda r: r["start"])
    out = []
    for i, (p, q) in enumerate(zip(s[:-1], s[1:])):
        if REAL_GAP[0] <= q["start"] - p["end"] <= REAL_GAP[1]:
            out.append((f"j{i}", int(np.ceil((p["end"] + q["start"] + 1) / 2)), "join"))
    out += [(f"s{i}", (r["start"] + r["end"]) // 2, "sign") for i, r in enumerate(s)]
    return [o for o in out if HALF <= o[1] <= 80 - HALF]


def windows(a: argparse.Namespace) -> None:
    rows = []
    if a.real:
        meta = {}
        for line in Path(a.real).open():
            r = json.loads(line)
            meta[Path(r["path"]).stem] = r["signs"]
        for p in sorted(a.tracks.glob("*.npz")):
            stem = p.stem.split("__", 1)[-1]  # crop_realism names real clips <video>__<stem>
            if stem not in meta:
                continue
            cs = real_centres(meta[stem]) + sliding("", 81)
            for r, (_, _, kind) in zip(window_rows(load_track(p), [(f"{p.stem}__{w}", c) for w, c, _ in cs]), cs):
                rows.append({**r, "kind": kind, "clip": p.stem})
    elif a.external:
        for line in a.external.read_text().splitlines():
            name, fps = line.split()[:2]
            tr = resample_track(load_track(a.tracks / f"{name}.npz"), float(fps))
            n = int(tr["frames"][-1]) + 1
            cs = sliding(name, n)
            for r, (_, _, kind) in zip(window_rows(tr, [(w, c) for w, c, _ in cs]), cs):
                rows.append({**r, "kind": kind, "clip": name})
    else:
        for spec in [s for s in load_spec(a.spec) if fnmatch.fnmatch(s["name"], a.match)]:
            p = a.tracks / f"{spec['name']}.npz"
            if not p.exists():
                print("missing", p, flush=True)
                continue
            tr = load_track(p)
            n = int(tr["frames"][-1]) + 1
            cs = gen_centres(spec, n) + sliding(spec["name"], n)
            for r, (_, _, kind) in zip(window_rows(tr, [(w, c) for w, c, _ in cs]), cs):
                rows.append({**r, "kind": kind, "clip": spec["name"]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"arm": a.arm, "rows": rows}))
    print(a.arm, len(rows), "windows ->", a.out)


METRICS = ("arm_jerk", "arm_acc", "arm_step", "finger_jerk", "finger_acc", "sparc")


def dedupe(rows: list[dict], m: str) -> list[dict]:
    """SPARC is per segment: windows of one clip that clamp to the same segment count once (real clips are one segment)."""
    if m != "sparc":
        return rows
    seen, out = set(), []
    for r in rows:
        k = (r["clip"], r["seg_start"], r["kind"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def score(a: argparse.Namespace) -> None:
    arms = {}
    for p in a.arms:
        z = json.loads(Path(p).read_text())
        arms.setdefault(z["arm"], []).extend(z["rows"])
    real = arms[a.real_arm]
    rng = np.random.default_rng(0)
    res = {"real_arm": a.real_arm, "base": a.base, "metrics": {}}
    for m in METRICS:
        hi = m != "sparc"  # high = rough for every metric but SPARC (closer to 0 = smoother)
        rv = np.array([r[m] for r in dedupe(real, m) if r["kind"] == "join" and r[m] is not None])
        thr = np.percentile(rv, 95 if hi else 5)
        res["metrics"][m] = {"real_join_p95" if hi else "real_join_p5": float(thr)}
        base = {r["id"]: r[m] for r in arms[a.base] if r[m] is not None} if a.base in arms else {}
        for arm, rows in arms.items():
            rows = dedupe(rows, m)
            for kind in ("join", "sign", "all"):
                v = np.array([r[m] for r in rows if r["kind"] == kind and r[m] is not None])
                if not len(v):
                    continue
                e = {"n": int(len(v)), "median": float(np.median(v)), "mean": float(v.mean()),
                     "share_past_real": float(np.mean(v > thr) if hi else np.mean(v < thr))}
                boot = [np.median(rng.choice(v, len(v))) for _ in range(a.boot)]
                e["median_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                if arm not in (a.base, a.real_arm) and base:
                    pr = [(r[m], base[r["id"]]) for r in rows if r["kind"] == kind and r[m] is not None and r["id"] in base]
                    if pr:
                        d = np.array([x - y for x, y in pr])
                        bd = [np.median(rng.choice(d, len(d))) for _ in range(a.boot)]
                        e[f"paired_median_diff_vs_{a.base}"] = float(np.median(d))
                        e["paired_ci95"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
                        e["n_paired"] = len(d)
                res["metrics"][m][f"{arm}/{kind}"] = e
        print(m, json.dumps({k: (round(v["median"], 4), v["n"], round(v["share_past_real"], 3))
                             for k, v in res["metrics"][m].items() if isinstance(v, dict)}), flush=True)
    a.out.write_text(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("windows")
    w.add_argument("--tracks", type=Path, required=True)
    w.add_argument("--spec", type=Path, default=None, help="long-form spec (generated arms)")
    w.add_argument("--real", type=Path, default=None, help="glossing_v1 jsonl (real arm; tracks named <video>__<stem>)")
    w.add_argument("--external", type=Path, default=None, help="lines '<track name> <fps>': native-rate tracks, resampled")
    w.add_argument("--match", default="*", help="fnmatch pattern on clip names")
    w.add_argument("--arm", required=True)
    w.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("score")
    s.add_argument("--arms", nargs="+", required=True)
    s.add_argument("--real-arm", default="real")
    s.add_argument("--base", default="windowed")
    s.add_argument("--boot", type=int, default=1000)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    windows(a) if a.cmd == "windows" else score(a)


if __name__ == "__main__":
    main()
