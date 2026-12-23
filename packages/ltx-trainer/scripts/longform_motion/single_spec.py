"""Single-sign spec for the splice baseline: each distinct sign of a long-form spec alone in an 81-frame clip.

A sign is (gloss, caption, mouthing, signer image); its span keeps the planned length, centred as the t2g_e2e control.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NF = 81


def sign_keys(spec: dict) -> list[tuple]:
    caps = spec.get("captions") or [None] * len(spec["glosses"])
    mouths = spec.get("mouthings") or [None] * len(spec["glosses"])
    return [(g, c, m, spec["cond_image"]) for g, c, m in zip(spec["glosses"], caps, mouths, strict=True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed-base", type=int, default=8000)
    a = ap.parse_args()
    seen: dict[tuple, dict] = {}
    for path in a.spec:
        for spec in json.loads(path.read_text()):
            for key, (s0, s1) in zip(sign_keys(spec), spec["spans"], strict=True):
                n = s1 - s0 + 1
                if key in seen:
                    if seen[key]["len"] != n:
                        raise SystemExit(f"{key}: span length {n} vs {seen[key]['len']}")
                    continue
                seen[key] = {"len": n, "mouth": spec.get("mouth"), "prompt_seed": spec.get("prompt_seed", 0),
                             "scale": spec.get("scale", 1.0)}
    signers = sorted({k[3] for k in seen})
    out, keys = [], {}
    for i, (key, info) in enumerate(seen.items()):
        g, cap, mouth, img = key
        start = (NF - info["len"]) // 2
        tag = Path(img).name.split("__")[0]
        name = f"s{i:03d}_{tag}"
        clip = {"name": name, "glosses": [g], "spans": [[start, start + info["len"] - 1]], "scale": info["scale"],
                "cond_image": img, "seed": a.seed_base + 10 * i + signers.index(img), "prompt_seed": info["prompt_seed"],
                "mouth": info["mouth"], "arms": [f"L{NF}_win_loccap"]}
        if cap is not None:
            clip["captions"] = [cap]
        if mouth is not None:
            clip["mouthings"] = [mouth]
        out.append(clip)
        keys[name] = list(key)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "spec.json").write_text(json.dumps(out, indent=1))
    (a.out / "keys.json").write_text(json.dumps(keys, indent=1))
    print(f"{len(out)} single clips ({len(signers)} signers) -> {a.out}")


if __name__ == "__main__":
    main()
