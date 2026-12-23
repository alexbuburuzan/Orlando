"""Pre-extracted source clips (``scripts/export_clip_cache.py``), for machines without the videos.

A store is a directory of untarred shards, each ``<shard>/<clip_id>.mp4`` beside a
``manifest.json``; entries decode byte-identical to the source video, so a store hit and a source
decode are interchangeable. ``idxs_rel`` carries a segment-timed clip's resolved source frames.
"""
from __future__ import annotations

import json
from pathlib import Path

_UNIT_SUFFIX = len("_00000000_00000000")  # clip id = f"{unit}_{w0:08d}_{w1:08d}"


def load_index(store: Path) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for mf in sorted(store.glob("*/manifest.json")) + sorted(store.glob("manifest.json")):
        for cid, entry in json.loads(mf.read_text()).items():
            index[cid] = {**entry, "path": mf.parent / entry["file"]}
    return index


def units(store: Path) -> set[str]:
    """The windowing units the store holds clips for, parsed off the id suffix."""
    return {cid[:-_UNIT_SUFFIX] for cid in load_index(store)}
