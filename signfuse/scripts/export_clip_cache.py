"""Export per-window source clips as lossless mp4 shards, streamed to a remote.

Extracts each windows-CSV clip's source frames (YUV kept lossless via ``libx264 -qp 0``, no RGB
round-trip), packs them into tar shards with a manifest, and uploads shard-by-shard so local
staging never exceeds ~3 shards. Resumable: shards already on the remote are skipped.

``--remote`` is ``user@host:path`` (ssh/rsync, needs passwordless keys) or an rclone dest.

  python scripts/export_clip_cache.py \
      --windows outputs/selections/bsl1000/windows_bobsl.csv \
      --video-dir data/BOBSL/spatial_crop_videos-25fps-18crf \
      --remote user@host:data/BOBSL/clips_bsl1000 \
      --staging data/clip_export/bobsl

  --mode files --file-list bsldict_files.txt   # verbatim copies (dictionary entries)
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import random
import shutil
import subprocess
import sys
import tarfile
import threading
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

FRAME_EXACT_PIX_FMTS = {"yuv420p"}  # anything else would be converted, breaking bit-exactness


@dataclass
class Window:
    clip_id: str
    win_start: int
    win_end: int  # inclusive, as in the windows CSV: the span is [win_start, win_end]
    idxs: list[int] | None = None  # absolute source indices (segment-timed corpora), else contiguous


@dataclass
class VideoJob:
    video_path: Path
    windows: list[Window] = field(default_factory=list)


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,pix_fmt,color_range,color_space,"
         "color_transfer,color_primaries", "-of", "json", str(path)],
        capture_output=True, check=True).stdout
    return json.loads(out)["streams"][0]


def colour_args(info: dict) -> list[str]:
    """Carry the source's colour tags into the encode — decord picks its YUV->RGB matrix off them."""
    flags = [("color_range", "-color_range"), ("color_space", "-colorspace"),
             ("color_transfer", "-color_trc"), ("color_primaries", "-color_primaries")]
    out = []
    for key, flag in flags:
        v = info.get(key)
        if v and v != "unknown":
            out += [flag, v]
    return out


def video_grid(video_path: Path) -> tuple[float, int]:
    import decord  # type: ignore

    vr = decord.VideoReader(str(video_path), num_threads=1)
    return float(vr.get_avg_fps()), len(vr)


def resolve_idxs(grid: tuple[float, int], w0: int, w1: int, t0: float, step: float) -> list[int]:
    fps, total = grid
    return [i for i in (round((t0 + k * step) * fps) for k in range(w0, w1 + 1)) if 0 <= i < total]


def extract_video(job: VideoJob, out_dir: Path) -> tuple[dict, list[str]]:
    """One streaming YUV decode of the source; each window's frames go to its own qp0 encoder."""
    info = probe(job.video_path)
    if info["pix_fmt"] not in FRAME_EXACT_PIX_FMTS:
        return {}, [f"SKIP {job.video_path.name}: pix_fmt={info['pix_fmt']} not frame-exact"]
    w, h = info["width"], info["height"]
    frame_size = w * h * 3 // 2

    spans = []  # (first, last, window) over absolute source frames
    for win in job.windows:
        if win.idxs is not None:
            if not win.idxs:
                continue
            spans.append((min(win.idxs), max(win.idxs), win))
        else:
            spans.append((win.win_start, win.win_end, win))
    if not spans:
        return {}, []
    spans.sort(key=lambda s: s[0])
    last_needed = max(s[1] for s in spans)

    dec = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(job.video_path),
         "-f", "rawvideo", "-pix_fmt", info["pix_fmt"], "-"],
        stdout=subprocess.PIPE, bufsize=frame_size * 4)

    def encoder(win: Window) -> subprocess.Popen:
        return subprocess.Popen(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", info["pix_fmt"], "-s", f"{w}x{h}", "-r", "25", "-i", "-",
             "-c:v", "libx264", "-qp", "0", "-preset", "veryfast", *colour_args(info),
             str(out_dir / f"{win.clip_id}.mp4"), "-y"],
            stdin=subprocess.PIPE)

    manifest, errors = {}, []

    def finalize(win: Window, proc: subprocess.Popen, n_written: int):
        proc.stdin.close()
        if proc.wait() != 0 or n_written == 0:
            errors.append(f"encode failed: {win.clip_id} ({n_written} frames)")
            return
        base = min(win.idxs) if win.idxs is not None else win.win_start
        entry = {"file": f"{win.clip_id}.mp4", "base": base,
                 "win_start": win.win_start, "win_end": win.win_end}
        if win.idxs is not None:
            entry["idxs_rel"] = [i - base for i in win.idxs]
        manifest[win.clip_id] = entry

    active: list[tuple[int, int, Window, subprocess.Popen]] = []  # (first, last, win, proc)
    pending = list(spans)
    f = 0
    while pending or active:
        buf = dec.stdout.read(frame_size)
        if len(buf) < frame_size:
            # source ended early: an overrunning window keeps what exists (loader zero-pads)
            for first, last, win, proc in active:
                finalize(win, proc, f - first)
            for _, _, win in pending:
                errors.append(f"EOF at frame {f} before {win.clip_id} started")
            break
        while pending and pending[0][0] == f:
            first, last, win = pending.pop(0)
            active.append((first, last, win, encoder(win)))
        still = []
        for first, last, win, proc in active:
            proc.stdin.write(buf)
            if last == f:
                finalize(win, proc, f - first + 1)
            else:
                still.append((first, last, win, proc))
        active = still
        f += 1
        if f > last_needed:
            break
    dec.stdout.close()  # a full pipe blocks even ffmpeg's SIGTERM shutdown, so close then kill
    dec.kill()
    dec.wait()
    return manifest, errors


def selfcheck(video_path: Path, out_dir: Path, entry: dict) -> bool:
    """Decoded frames of the extracted clip must be byte-identical to the source's."""
    import decord  # type: ignore
    import numpy as np

    src = decord.VideoReader(str(video_path), num_threads=1)
    cut = decord.VideoReader(str(out_dir / entry["file"]), num_threads=1)
    if "idxs_rel" in entry:
        src_idxs = [entry["base"] + i for i in entry["idxs_rel"]]
        cut_idxs = entry["idxs_rel"]
    else:
        n = min(entry["win_end"] + 1, len(src)) - entry["win_start"]
        src_idxs, cut_idxs = list(range(entry["win_start"], entry["win_start"] + n)), list(range(n))
    a = src.get_batch(src_idxs).asnumpy()
    b = cut.get_batch(cut_idxs).asnumpy()
    return a.shape == b.shape and np.array_equal(a, b)


_SSH = ["ssh", "-o", "BatchMode=yes"]


def is_ssh_remote(remote: str) -> bool:
    return "@" in remote.split(":", 1)[0]


def ssh_parts(remote: str) -> tuple[str, str]:
    host, path = remote.split(":", 1)
    return host, path.removeprefix("~/")


def upload_cmd(remote: str, tar: Path) -> list[str]:
    if is_ssh_remote(remote):
        host, path = ssh_parts(remote)
        return ["rsync", "-a", "--partial", "-e", " ".join(_SSH), str(tar), f"{host}:{path}/"]
    return ["rclone", "copyto", str(tar), f"{remote}/{tar.name}"]


class Uploader(threading.Thread):
    """Drains finished shard tars to the remote and deletes them; None is the sentinel."""

    def __init__(self, remote: str | None, maxsize: int):
        super().__init__(daemon=True)
        self.q: queue.Queue[Path | None] = queue.Queue(maxsize=maxsize)
        self.remote = remote
        self.failed: list[str] = []

    def run(self):
        while (tar := self.q.get()) is not None:
            if self.remote is None:
                continue
            try:
                for attempt in range(3):
                    if subprocess.run(upload_cmd(self.remote, tar)).returncode == 0:
                        tar.unlink()
                        break
                else:
                    self.failed.append(tar.name)
            except Exception as e:
                self.failed.append(f"{tar.name}: {e}")


def remote_shards(remote: str | None) -> set[str]:
    """Existing shard names on the remote (creating the dir), so a rerun skips them."""
    if remote is None:
        return set()
    if is_ssh_remote(remote):
        host, path = ssh_parts(remote)
        r = subprocess.run([*_SSH, host, f"mkdir -p {path} && ls -1 {path}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"cannot reach {remote}: {r.stderr.strip()}")
        return set(r.stdout.split())
    r = subprocess.run(["rclone", "lsf", remote], capture_output=True, text=True)
    return set(r.stdout.split()) if r.returncode == 0 else set()


def load_jobs(windows_csv: Path, video_dir: Path) -> list[VideoJob]:
    by_video: dict[str, VideoJob] = {}
    grids: dict[str, tuple[float, int]] = {}
    for row in csv.DictReader(open(windows_csv)):
        w0, w1 = int(row["win_start"]), int(row["win_end"])
        clip_id = f'{row["unit"]}_{w0:08d}_{w1:08d}'
        job = by_video.setdefault(row["video_path"], VideoJob(video_dir / row["video_path"]))
        if any(w.clip_id == clip_id for w in job.windows):
            continue
        extra = json.loads(row["extra"]) if row["extra"] else {}
        win = Window(clip_id, w0, w1)
        if "seg_step" in extra:
            if row["video_path"] not in grids:
                grids[row["video_path"]] = video_grid(job.video_path)
            win.idxs = resolve_idxs(grids[row["video_path"]], w0, w1,
                                    extra["seg_t0"], extra["seg_step"])
        job.windows.append(win)
    return [by_video[k] for k in sorted(by_video)]


def make_shards(jobs: list[VideoJob], shard_clips: int) -> list[list[VideoJob]]:
    shards, cur, n = [], [], 0
    for job in jobs:
        cur.append(job)
        n += len(job.windows)
        if n >= shard_clips:
            shards.append(cur)
            cur, n = [], 0
    if cur:
        shards.append(cur)
    return shards


def _extract_one(args: tuple[VideoJob, Path]) -> tuple[VideoJob, dict, list[str]]:
    job, out_dir = args
    try:
        manifest, errors = extract_video(job, out_dir)
    except Exception as e:  # a broken source video must not kill the shard
        return job, {}, [f"FAIL {job.video_path.name}: {e}"]
    return job, manifest, errors


def run_windows_mode(args: argparse.Namespace) -> int:
    staging = Path(args.staging)
    staging.mkdir(parents=True, exist_ok=True)
    prefix = Path(args.windows).stem
    jobs = load_jobs(Path(args.windows), Path(args.video_dir))
    shards = make_shards(jobs, args.shard_clips)
    total_clips = sum(len(j.windows) for j in jobs)
    print(f"{total_clips} clips over {len(jobs)} videos -> {len(shards)} shards", flush=True)

    done = remote_shards(args.remote)
    uploader = Uploader(args.remote, maxsize=2)
    uploader.start()
    rng = random.Random(0)
    all_errors: list[str] = []

    for i, shard in enumerate(shards):
        name = f"{prefix}_{i:05d}.tar"
        if name in done:
            continue
        shard_dir = staging / name.removesuffix(".tar")
        shutil.rmtree(shard_dir, ignore_errors=True)
        shard_dir.mkdir(parents=True)
        manifest: dict = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job, m, errors in pool.map(_extract_one, ((j, shard_dir) for j in shard)):
                manifest.update(m)
                all_errors.extend(errors)
                for e in errors:
                    print(e, file=sys.stderr, flush=True)
        for _ in range(args.selfcheck_per_shard):
            job = rng.choice(shard)
            checkable = [w for w in job.windows if w.clip_id in manifest]
            if not checkable:
                continue
            entry = manifest[rng.choice(checkable).clip_id]
            if not selfcheck(job.video_path, shard_dir, entry):
                raise RuntimeError(f"selfcheck FAILED on {entry['file']} in {name}")
        (shard_dir / "manifest.json").write_text(json.dumps(manifest))
        tar_path = staging / name
        with tarfile.open(tar_path, "w") as tf:
            tf.add(shard_dir, arcname=shard_dir.name)
        shutil.rmtree(shard_dir)
        uploader.q.put(tar_path)
        print(f"shard {i + 1}/{len(shards)} staged: {len(manifest)} clips, "
              f"{tar_path.stat().st_size / 1048576:.0f} MB", flush=True)

    uploader.q.put(None)
    uploader.join()
    if uploader.failed:
        print(f"upload FAILED for: {uploader.failed}", file=sys.stderr)
    print(f"done; {len(all_errors)} extraction errors")
    return 1 if (uploader.failed or all_errors) else 0


def run_files_mode(args: argparse.Namespace) -> int:
    staging = Path(args.staging)
    staging.mkdir(parents=True, exist_ok=True)
    files = [Path(l.strip()) for l in open(args.file_list) if l.strip()]
    if not files:
        raise RuntimeError(f"empty file list: {args.file_list}")
    done = remote_shards(args.remote)
    uploader = Uploader(args.remote, maxsize=2)
    uploader.start()
    prefix = Path(args.file_list).stem
    for i in range(0, len(files), args.shard_clips):
        name = f"{prefix}_{i // args.shard_clips:05d}.tar"
        if name in done:
            continue
        tar_path = staging / name
        with tarfile.open(tar_path, "w") as tf:
            for f in files[i:i + args.shard_clips]:
                tf.add(f, arcname=f.name)
        uploader.q.put(tar_path)
    uploader.q.put(None)
    uploader.join()
    if uploader.failed:
        print(f"upload FAILED for: {uploader.failed}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["windows", "files"], default="windows")
    ap.add_argument("--windows", help="windows CSV (mode=windows)")
    ap.add_argument("--video-dir", help="source video root (mode=windows)")
    ap.add_argument("--file-list", help="one path per line, copied verbatim (mode=files)")
    ap.add_argument("--remote", default=None,
                    help="user@host:path (ssh) or rclone dest; omit to keep tars in staging")
    ap.add_argument("--staging", required=True, help="bounded local staging dir")
    ap.add_argument("--shard-clips", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--selfcheck-per-shard", type=int, default=1,
                    help="random clips per shard verified byte-identical to the source decode")
    args = ap.parse_args()
    if args.mode == "windows":
        if not (args.windows and args.video_dir):
            ap.error("--windows and --video-dir required in windows mode")
        return run_windows_mode(args)
    if not args.file_list:
        ap.error("--file-list required in files mode")
    return run_files_mode(args)


if __name__ == "__main__":
    sys.exit(main())
