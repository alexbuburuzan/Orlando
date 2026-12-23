"""Re-download the YouTube-SL corpus at up to 720p, skipping ids that offer nothing above 360p.

Resumable: every id's outcome is kept in a state JSON, so a re-run only touches what is unfinished.
An id is only recorded as gone after a second, slower pass confirms it while other downloads in the
same run are succeeding — a throttled or logged-out run cannot mark the corpus dead.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Gone only on a stated reason. Bare "Video unavailable" is what YouTube also returns when it is
# simply refusing us, so treating it as deletion invents dead videos under load — measured at scale.
GONE = re.compile(
    r"removed by the uploader|has been removed by|been terminated|does not exist"
    r"|Incomplete YouTube ID|no longer available because",
    re.I,
)
# Exists, but this account/region cannot fetch it; retrying forever will not help either.
BLOCKED = re.compile(
    r"Private video|video is private|members-only|available to this channel's members|Join this channel"
    r"|not made this video available in your country|blocked it (?:in|on)"
    r"|confirm your age|age-restricted|Sign in to confirm your age",
    re.I,
)
# Session-wide, so every worker is limited, not just this id. The bot check is the same thing wearing
# a different message: it lands on all workers at once and retrying through it only deepens it.
RATE_LIMITED = re.compile(
    r"rate.limited by YouTube|isn.t available, try again later"
    r"|Sign in to confirm you.re not a bot|HTTP Error 429|Too Many Requests",
    re.I,
)
RATE_LIMIT_PAUSE = 900.0
# Worth another attempt: throttling, bot checks, transport failures.
TRANSIENT = re.compile(
    r"Sign in to confirm you.re not a bot|HTTP Error 429|Too Many Requests|rate.?limit"
    r"|timed out|timeout|Connection reset|Connection refused|Temporary failure|Remote end closed"
    r"|Unable to (?:download|connect)|SSL|EOF occurred|Read error|giving up|The read operation",
    re.I,
)

_stop = threading.Event()
_lock = threading.Lock()
_succeeded = 0
_resume_at = 0.0


def classify(stderr: str) -> str:
    """Only a stated reason is permanent; everything else, named or not, is worth retrying."""
    if BLOCKED.search(stderr):
        return "blocked"
    if GONE.search(stderr):
        return "gone"
    return "transient"


def hold_off() -> None:
    """Block while a session-wide rate limit is in force, without spending an id's retries on it."""
    while not _stop.is_set():
        with _lock:
            delay = _resume_at - time.time()
        if delay <= 0:
            return
        time.sleep(min(delay, 5.0))


def ytdlp(args: list[str], auth: list[str], timeout: int) -> tuple[int, str, str]:
    global _resume_at
    hold_off()
    try:
        p = subprocess.run(["yt-dlp", *auth, *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 1, "", "timed out"
    except FileNotFoundError:
        sys.exit("yt-dlp not on PATH")
    if RATE_LIMITED.search(p.stderr):
        with _lock:
            if _resume_at < time.time():
                print(f"rate-limited by YouTube: pausing all workers "
                      f"{RATE_LIMIT_PAUSE / 60:.0f} min", flush=True)
            _resume_at = max(_resume_at, time.time() + RATE_LIMIT_PAUSE)
    return p.returncode, p.stdout, p.stderr


def best_height(vid: str, auth: list[str], timeout: int) -> tuple[int | None, str, str]:
    """Tallest format on offer, or ``(None, kind, message)`` when it cannot be read."""
    rc, out, err = ytdlp(
        ["-q", "--no-warnings", "--skip-download", "--print", "%(height)s", "-f", "bv*/b",
         f"https://www.youtube.com/watch?v={vid}"], auth, timeout)
    heights = [int(h) for h in out.split() if h.isdigit()]
    if rc == 0 and heights:
        return max(heights), "", ""
    return None, classify(err), err.strip().splitlines()[-1][:200] if err.strip() else "no formats"


def fetch(vid: str, out_dir: Path, max_h: int, auth: list[str], timeout: int) -> tuple[str, str]:
    """Download into a scratch dir and move the finished file in, so out_dir holds no partials."""
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".dl-") as tmp:
        rc, _, err = ytdlp(
            ["-q", "--no-warnings", "--no-playlist", "--merge-output-format", "mp4",
             "-f", f"bv*[height<={max_h}]+ba/b[height<={max_h}]",
             "-o", f"{tmp}/{vid}.%(ext)s", f"https://www.youtube.com/watch?v={vid}"], auth, timeout)
        files = [p for p in Path(tmp).iterdir() if p.is_file() and not p.name.endswith(".part")]
        if rc == 0 and files:
            dst = out_dir / f"{vid}{files[0].suffix}"
            os.replace(files[0], dst)
            return "done", ""
        return classify(err), err.strip().splitlines()[-1][:200] if err.strip() else "no output file"


def process(vid: str, out_dir: Path, args, auth: list[str]) -> dict:
    global _succeeded
    last = ""
    for attempt in range(args.retries):
        if _stop.is_set():
            return {"status": "pending", "error": "interrupted"}
        height, kind, msg = best_height(vid, auth, args.timeout)
        if height is None:
            if kind != "transient":
                return {"status": kind, "error": msg}
            last = msg
            time.sleep(min(2 ** attempt * args.backoff, 120) * random.uniform(0.6, 1.4))
            continue
        if height <= args.skip_at_or_below:
            return {"status": "skip_low", "height": height}
        status, msg = fetch(vid, out_dir, args.max_height, auth, args.timeout)
        if status == "done":
            with _lock:
                _succeeded += 1
            return {"status": "done", "height": height}
        if status != "transient":
            return {"status": status, "height": height, "error": msg}
        last = msg
        time.sleep(min(2 ** attempt * args.backoff, 120) * random.uniform(0.6, 1.4))
    return {"status": "pending", "error": f"{args.retries} transient failures: {last}"[:220]}


def canary(ids: list[str], auth: list[str], timeout: int, n: int = 6) -> tuple[bool, str]:
    """Does anything at all resolve? Bad cookies make live videos report as 'not available'."""
    reason = "no id sampled"
    for vid in random.sample(ids, min(n, len(ids))):
        height, _, msg = best_height(vid, auth, timeout)
        if height is not None:
            return True, ""
        reason = msg
        with _lock:  # a pause armed means session-wide: the next probe would only block on it
            limited = _resume_at > time.time()
        if limited:
            return False, f"rate-limited by YouTube ({msg})"
    return False, reason


def save(state: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, sort_keys=True))
    os.replace(tmp, path)


def load_ids(args) -> list[str]:
    ids: list[str] = []
    seen: set[str] = set()
    for f in args.from_csv or []:
        with Path(f).expanduser().open(newline="") as fh:
            for row in csv.DictReader(fh):
                if row["id"] not in seen:
                    seen.add(row["id"])
                    ids.append(row["id"])
    for f in args.ids_file or []:
        for line in Path(f).expanduser().read_text().split():
            if line and line not in seen:
                seen.add(line)
                ids.append(line)
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--state", required=True, help="JSON of id -> outcome; also the resume point")
    ap.add_argument("--from-csv", action="append", help="spottings CSV to take the `id` column from")
    ap.add_argument("--ids-file", action="append", help="file of whitespace-separated video ids")
    ap.add_argument("--cookies", help="cookies.txt export; needed for age-gated and bot-checked ids")
    ap.add_argument("--cookies-from-browser", help="e.g. firefox — only works with a local browser")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=4, help="attempts per id before leaving it pending")
    ap.add_argument("--backoff", type=float, default=5.0, help="seconds, doubled per retry")
    ap.add_argument("--timeout", type=int, default=900, help="per yt-dlp call")
    ap.add_argument("--max-height", type=int, default=720)
    ap.add_argument("--skip-at-or-below", type=int, default=360,
                    help="skip ids offering nothing taller; the existing copy is already this good")
    ap.add_argument("--js-runtime", help="passed to yt-dlp --js-runtimes, e.g. node:/path/to/node")
    ap.add_argument("--remote-components", default="ejs:github",
                    help="yt-dlp challenge solver; without it YouTube offers no video formats")
    ap.add_argument("--allow-missing-js", action="store_true",
                    help="skip on a format list yt-dlp says may be incomplete")
    ap.add_argument("--skip-canary", action="store_true",
                    help="run even though no sampled id resolved; gone verdicts become unreliable")
    ap.add_argument("--sleep-requests", type=float, default=0.5)
    ap.add_argument("--shard", default=None,
                    help="'i/N': keep only shard i of N (sorted for determinism), for job arrays")
    ap.add_argument("--limit", type=int, help="only process this many outstanding ids")
    ap.add_argument("--recheck", action="store_true",
                    help="re-test ids previously recorded gone or blocked, and stop")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state).expanduser()
    if args.shard:  # one state file per shard: the whole dict is rewritten, so it cannot be shared
        try:
            shard_i, shard_n = (int(x) for x in args.shard.split("/"))
        except ValueError:
            raise SystemExit(f"--shard expects 'i/N', got {args.shard!r}")
        if not 0 <= shard_i < shard_n:
            raise SystemExit(f"--shard out of range: {args.shard}")
        state_path = state_path.with_name(f"{state_path.stem}_{shard_i:03d}{state_path.suffix}")
    state: dict[str, dict] = json.loads(state_path.read_text()) if state_path.exists() else {}

    # Without a JS runtime yt-dlp may report only some formats, which would skip tall videos as 360p.
    if not (args.js_runtime or shutil.which("deno") or args.allow_missing_js):
        sys.exit(
            "no JavaScript runtime found (yt-dlp enables only deno by default), so the format list\n"
            "may be incomplete and --skip-at-or-below would discard videos that do have 720p.\n"
            "Install one:  curl -fsSL https://deno.land/install.sh | sh\n"
            "or point at an existing one:  --js-runtime node:/path/to/node\n"
            "or accept the risk with --allow-missing-js"
        )

    auth = ["--sleep-requests", str(args.sleep_requests)]
    if args.js_runtime:
        auth += ["--js-runtimes", args.js_runtime]
    if args.remote_components:
        auth += ["--remote-components", args.remote_components]
    if args.cookies:
        # yt-dlp writes the jar back after every call, so a session YouTube invalidates returns
        # stripped of its auth cookies and every later request runs logged out. Work off a copy.
        work = state_path.with_name(f".cookies_{state_path.stem}.txt")
        shutil.copy2(Path(args.cookies).expanduser(), work)
        auth += ["--cookies", str(work)]
    if args.cookies_from_browser:
        auth += ["--cookies-from-browser", args.cookies_from_browser]
    if not (args.cookies or args.cookies_from_browser):
        print("no cookies given: age-gated ids will fail and bot checks are likelier", flush=True)

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: _stop.set())

    ids = load_ids(args)
    if args.shard:
        ids = sorted(ids)[shard_i::shard_n]
        print(f"shard {shard_i}/{shard_n}: {len(ids)} ids", flush=True)
    if args.recheck:
        todo = [i for i in ids if state.get(i, {}).get("status") in ("gone", "blocked")]
        print(f"rechecking {len(todo)} ids previously called gone/blocked", flush=True)
    else:
        have = {p.stem for p in out_dir.glob("*.mp4")}
        for vid in have:  # a file on disk outranks a stale state entry
            if state.get(vid, {}).get("status") != "done":
                state[vid] = {"status": "done", "height": state.get(vid, {}).get("height")}
        todo = [i for i in ids
                if state.get(i, {}).get("status") in (None, "pending") and i not in have]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(ids)} ids, {len(todo)} to process, {args.workers} workers", flush=True)

    if todo and not args.skip_canary:
        ok, reason = canary(todo, auth, args.timeout)
        if not ok and RATE_LIMITED.search(reason):
            sys.exit(f"canary: the session is rate-limited by YouTube, so nothing would download.\n"
                     f"Wait it out (up to an hour) and re-run.\n  {reason}")
        if not ok:
            sys.exit(
                "canary failed: no sampled id returned any format, so this setup cannot tell a "
                "deleted\nvideo from a rejected request. Check --cookies (expired?), the JS runtime "
                f"and\n--remote-components before running, or pass --skip-canary to override.\n"
                f"  last error: {reason}"
            )

    done = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process, v, out_dir, args, auth): v for v in todo}
        for fut in as_completed(futures):
            vid = futures[fut]
            try:
                state[vid] = fut.result()
            except Exception as e:  # a crashed worker must not lose the rest of the run
                state[vid] = {"status": "pending", "error": f"worker: {type(e).__name__}: {e}"}
            done += 1
            if done % 25 == 0:
                save(state, state_path)
                rate = done / max(time.time() - started, 1e-9)
                print(f"  {done}/{len(todo)}  {rate*3600:.0f}/h  ok={_succeeded}", flush=True)
    save(state, state_path)

    # A permanent verdict is only trustworthy if the pipe was working; re-test the rest slowly.
    suspect = [v for v in todo if state.get(v, {}).get("status") in ("gone", "blocked")]
    if suspect and _succeeded == 0:
        print(f"\nno download succeeded this run — {len(suspect)} permanent verdicts are not "
              f"trustworthy, reverting them to pending (check cookies/network)", flush=True)
        for v in suspect:
            state[v] = {"status": "pending", "error": "unverified: run had zero successes"}
    elif suspect and not _stop.is_set():
        print(f"\nverifying {len(suspect)} permanent verdicts sequentially", flush=True)
        for v in suspect:
            if _stop.is_set():
                break
            time.sleep(args.backoff)
            height, kind, msg = best_height(v, auth, args.timeout)
            if height is not None:
                state[v] = {"status": "pending", "error": "verify: formats reappeared"}
            elif kind == "transient":
                state[v] = {"status": "pending", "error": f"verify: transient ({msg})"}
            else:
                state[v] = {"status": kind, "error": msg, "verified": True}
    save(state, state_path)

    counts: dict[str, int] = {}
    for rec in state.values():
        counts[rec.get("status", "?")] = counts.get(rec.get("status", "?"), 0) + 1
    print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"state: {state_path}")
    if counts.get("pending"):
        print(f"{counts['pending']} still pending — re-run to retry them")


if __name__ == "__main__":
    main()
