"""Timed signs + in-context clips -> the spec of ``inference/orlando.py long_form`` (Appendix A.4), BSL and ASL.

Signs run back to back from frame 4 at 50 fps, and each word is mouthed during its sign. A sentence longer than 721 frames
has every sign shortened by one factor of at least 0.8, or is split into consecutive videos (``<name>__p1of2``, ...).
A word whose clip could not be made is left out (listed under ``source``).

``--every-subtitle`` (BSL) is how the paper's back-translation set was made, so that each of the 4,274 test subtitles has
a video. A subtitle that has no sign left, or is too long, also signs the words the schedule dropped, by their in-context
clips; with still no sign, "yeah" is signed YES, and otherwise the words of the English subtitle are signed by their clips.
"""
import argparse
import json
import re
import zlib
from collections import Counter
from pathlib import Path

from t2g_match import FUNCTION, PRONOUNS
from t2g_schedule import tokens

START, TAIL, MAX_FRAMES, MIN_SCALE, MIN_SIGN = 4, 4, 721, 0.8, 8
FLAG = re.compile(r"\[[A-Z][A-Z-]{3,}\]")  # CSLR2 annotator flags, e.g. [NOT-SIGNED]
YES = re.compile(r"\b(yeah|yes|yep)\b")


def slug(word: str) -> str:
    return word.replace("/", "-").replace(" ", "-")


def row_name(row: dict) -> str:
    return row.get("name") or f"{row['episode']}_{row['start']:.3f}"


def english_words(sentence: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z']*", sentence.lower()) if w not in FUNCTION and w not in PRONOUNS and len(w) > 2]


def test_rows(rows: list[dict]) -> list[dict]:
    """Without the CSLR2 subtitles an annotator flagged and without repeats (two rows with one name)."""
    out = {}
    for r in rows:
        if not (r.get("ref") and FLAG.search(r["sentence"])):
            out.setdefault(row_name(r), r)
    return list(out.values())


def frames(sign: dict) -> int:
    """Length at 50 fps: the BSL schedule is in 25 fps frames, the ASL one gives 50 fps frames directly."""
    return sign.get("frames") or 2 * (sign["end"] - sign["start"] + 1)


def items_of(row: dict, clips: dict, lang: str) -> tuple[list[dict], list[str]]:
    """The signs to generate, and the words left out for want of a clip."""
    items, missing = [], []
    for s in row["signs"]:
        if not s["reference"]:
            items.append({"gloss": s["caption"], "n": frames(s), "mouth": s["mouthing"]})
        elif s["gloss"] in clips:
            items.append({"gloss": f"{lang}_icl_{slug(s['gloss'])}", "ref": clips[s["gloss"]], "n": frames(s), "mouth": s["mouthing"]})
        else:
            missing.append(s["gloss"])
    return items, missing


def rescue(row: dict, clips: dict, default: int, yes: int) -> list[dict]:
    """``--every-subtitle``: signs of a subtitle that the steps of the appendix leave empty or too long."""
    clip = lambda w: {"gloss": f"bsl_icl_{slug(w)}", "ref": clips[w], "n": default, "mouth": w.split("/")[0]}
    signs, dropped, items = list(row["signs"]), [w for w, _ in row["dropped"]], []
    for tok in tokens(row["hyp"]):  # every word of the translation is a sign or dropped
        if signs and signs[0]["gloss"] == tok:
            items += items_of({"signs": [signs.pop(0)]}, clips, "bsl")[0]
        elif (w := dropped.pop(0)) in clips:
            items.append(clip(w))
    if not items and YES.search((row["hyp"] + " " + row["sentence"]).lower()):
        items = [{"gloss": "yes", "n": yes, "mouth": "yes"}]
    return items or [clip(w) for w in english_words(row["sentence"]) if w in clips]


def spec(name: str, items: list[dict], scale: float, lang: str) -> tuple[dict, int, int]:
    """(spec, video length, length of the signs)."""
    spans, t = [], START
    for x in items:
        n = max(MIN_SIGN, round(scale * x["n"]))
        spans.append([t, t + n - 1]); t += n
    v = {"name": name, "language": lang, "glosses": [x["gloss"] for x in items], "spans": spans,
         "mouthings": [x["mouth"] for x in items]}
    if any(x.get("ref") for x in items):
        v["refs"] = [x.get("ref") for x in items]
    return v, (spans[-1][1] + TAIL + 7) // 8 * 8 + 1, t - START


def fit(name: str, items: list[dict], lang: str) -> tuple[dict | None, float]:
    """The spec at the largest scale tried that fits one video; None if that is below MIN_SCALE."""
    scale = 1.0
    v, nf, signs = spec(name, items, scale, lang)
    while nf > MAX_FRAMES and scale >= MIN_SCALE:
        scale *= min(0.99, (MAX_FRAMES - 1 - 8 - 7) / signs)
        v, nf, signs = spec(name, items, scale, lang)
    return (v if nf <= MAX_FRAMES and scale >= MIN_SCALE else None), scale


def videos(name: str, items: list[dict], lang: str) -> list[tuple[dict, float]]:
    v, scale = fit(name, items, lang)
    if v is not None:
        return [(v, scale)]
    for k in range(2, len(items) + 1):
        cut = [round(j * len(items) / k) for j in range(k + 1)]
        parts = [fit(f"{name}__p{j + 1}of{k}", items[cut[j]:cut[j + 1]], lang) for j in range(k)]
        if all(p is not None for p, _ in parts):
            return parts
    raise ValueError(f"{name}: a sign longer than {MAX_FRAMES} frames")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("schedule", type=Path, help="t2g_schedule.py or asl_schedule.py output")
    ap.add_argument("--clips", type=Path, help="clip folder of t2g_encode_clips.py (its map.json); without it, in-context signs are left out")
    ap.add_argument("--cond-image", nargs="+", required=True, help="reference images, shared out over the videos")
    ap.add_argument("--language", choices=["bsl", "asl"], default="bsl")
    ap.add_argument("--every-subtitle", action="store_true", help="give every test subtitle a video, as for Tab. 1 (see above)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = test_rows([json.loads(l) for l in open(a.schedule)])
    clips = json.loads((a.clips / "map.json").read_text()) if a.clips else {}
    if a.every_subtitle:
        from t2g_paths import GROUP_MEDIAN, GROUPS, WORD_MEDIAN
        to50 = lambda sec: 2 * max(1, round(sec * 25))
        yes = next(g for g, u in json.loads(GROUPS.read_text()).items() if u["caption"] == "yes")
        lengths = to50(json.loads(WORD_MEDIAN.read_text())["global_median_s"]), to50(json.loads(GROUP_MEDIAN.read_text())[yes][0])
    specs, st = [], Counter()
    for r in rows:
        name = row_name(r)
        items, missing = items_of(r, clips, a.language)
        if a.every_subtitle and (not items or spec(name, items, 1.0, a.language)[1] > MAX_FRAMES):
            items = rescue(r, clips, *lengths); st["rescued"] += bool(items)
        if not items:
            st["no sign"] += 1; print(f"no sign: {name}: {r['sentence']!r}")
            continue
        parts = videos(name, items, a.language)
        st["split"] += len(parts) > 1; st["shortened"] += any(s < 1 for _, s in parts)
        for v, scale in parts:
            specs.append({**v, "seed": zlib.crc32(name.encode()), "source": {
                "text": r["sentence"], "gloss": r["hyp"], "dropped": r["dropped"], "no_clip": missing, "time_scale": scale}})
    for j, i in enumerate(sorted(range(len(specs)), key=lambda i: zlib.crc32(specs[i]["name"].encode()))):
        specs[i]["cond_image"] = a.cond_image[j % len(a.cond_image)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(specs, indent=1, ensure_ascii=False) + "\n")
    print(f"{a.out}: {len(rows)} sentences, {len(specs)} videos, {dict(st)}")


if __name__ == "__main__":
    main()
