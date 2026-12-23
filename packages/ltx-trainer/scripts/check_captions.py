"""Refuse prompts that name a sign by anything but its final-group caption (the words the generator was trained on).

Usage: check_captions.py <manifest / plan / spec .json>...  (exit 1 on any mismatch). Each clip's glosses are
matched to the prompt's gloss clauses by span; "novel" for b_008_000_013_Book passes, "book" fails.
"""
import json
import re
import sys
from pathlib import Path

GROUPS = Path("signfuse/outputs/selections/bsl1000_final_reuse_720p_2026-10-26/groups.json")
CLAUSE = re.compile(r'Between frames (\d+) and (\d+), the interpreter performs the gloss "([^"]+)"')


def clips(obj):  # noqa: ANN001, ANN201
    if isinstance(obj, dict):
        if "glosses" in obj and ("prompt" in obj or "captions" in obj or "words" in obj):
            yield obj
        for v in obj.values():
            yield from clips(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from clips(v)


def load(p: Path):  # noqa: ANN201
    t = p.read_text()
    return json.loads(t[t.index("\n{") + 1:] if not t.lstrip().startswith(("{", "[")) else t)


def main() -> None:
    groups = json.loads(GROUPS.read_text())
    cap = {m: g["caption"] for g in groups.values() for m in g["members"]}
    bad = n = 0
    for arg in sys.argv[1:]:
        for c in clips(load(Path(arg))):
            if c.get("prompt"):
                said = {(int(a), int(b)): w for a, b, w in CLAUSE.findall(c["prompt"])}
                pairs = [(g, said.get(tuple(map(int, s)))) for g, s in zip(c["glosses"], c.get("spans", []))]
            else:
                pairs = list(zip(c["glosses"], c.get("captions") or c["words"]))
            for g, w in pairs:
                n += 1
                want = cap.get(g)
                if w is not None and want is not None and w != want:
                    bad += 1
                    print(f'{c.get("name", "?")}: gloss {g} prompted "{w}", the generator calls it "{want}"')
    print(f"{bad} of {n} gloss words do not match the generator's captions")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
