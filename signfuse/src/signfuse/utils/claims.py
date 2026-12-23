"""Shards claimed one at a time from a shared directory, so workers on several partitions drain one pool."""

from __future__ import annotations

import os
import time
from pathlib import Path

STALE_S = 1800  # a claim untouched this long belongs to a dead worker (preempted, timed out) and is retaken


class Claims:
    """Shards handed out through atomic ``mkdir`` under ``root``: ``<s>.<g>`` is generation ``g`` of shard ``s``'s
    claim, touched after every clip; ``<s>.done`` marks a finished shard. A claim untouched for ``stale_s`` is
    retaken as generation ``g + 1``; two workers racing for it both try that ``mkdir`` and only one wins."""

    def __init__(self, root: str | Path, n: int, stale_s: float = STALE_S) -> None:
        self.root, self.n, self.stale_s, self.held = Path(root), n, stale_s, None
        self.root.mkdir(parents=True, exist_ok=True)

    def take(self) -> int | None:
        """The next shard this worker now holds, or ``None`` when every one is done or held by a live worker."""
        gens: dict[str, list[int]] = {}
        for name in os.listdir(self.root):
            s, _, g = name.partition(".")
            gens.setdefault(s, []).append(int(g) if g.isdigit() else -1 if g == "done" else -2)
        for s in range(self.n):
            seen = gens.get(str(s), [])
            if -1 in seen:
                continue
            last = max((g for g in seen if g >= 0), default=None)
            if last is not None and time.time() - (self.root / f"{s}.{last}").stat().st_mtime < self.stale_s:
                continue
            claim = self.root / f"{s}.{0 if last is None else last + 1}"
            try:
                claim.mkdir()
            except FileExistsError:
                continue
            self.held = claim
            return s
        return None

    def beat(self) -> None:
        os.utime(self.held)

    def finish(self, s: int) -> None:
        (self.root / f"{s}.done").touch()
