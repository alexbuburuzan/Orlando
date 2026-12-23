"""LLM judge for English -> BSL gloss: 1-5 meaning scores, as the probability-weighted mean over the digit tokens.

``meaning``: how much of the English subtitle the gloss conveys (reference-free; literal English scores high by design).
``agree``: meaning overlap with the CSLR2 human gloss, extra content penalised like missing (glosses only, no English).
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

import torch

from t2g_paths import JUDGE

FLAG = re.compile(r"\[[A-Z][A-Z-]{3,}\]")
GLOSS = ("A BSL gloss sequence writes each sign of a British Sign Language translation as an English word, in signing "
         "order. Glosses drop function words (the, is, of), may reorder words, and one sign can stand for several "
         "English words; \"a/b\" is one sign with either reading. Do not penalise any of that: judge meaning only.")
SCALE = ("5 = all of it, 4 = most of it (a minor detail lost), 3 = the main point but notable parts missing or wrong, "
         "2 = only fragments, 1 = nothing or a different meaning.\nAnswer with one digit.")
SAME = ("5 = same meaning, 4 = nearly the same (a minor detail differs), 3 = the same main point but notable parts "
        "missing or added, 2 = only fragments shared, 1 = nothing shared.\nAnswer with one digit.")
ASK = {
    "meaning": lambda s, r, h: f"{GLOSS}\n\nEnglish subtitle: {s}\nGloss: {h}\n\nHow much of the subtitle's meaning does the gloss convey?\n{SCALE}",
    "agree": lambda s, r, h: f"{GLOSS}\n\nTwo gloss sequences of the same subtitle. A was written by a human annotator from "
                             f"what the interpreter actually signed; B is a candidate.\nA: {r}\nB: {h}\n\n"
                             f"How close in meaning are A and B? Count content in B that is not in A as much as content "
                             f"of A missing from B.\n{SAME}",
}


def systems(runs: dict, keys: list) -> dict:
    """The runs plus controls: literal English, its content words, the human gloss, and a mismatched-sentence hyp."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    words = lambda s: re.findall(r"[a-z0-9']+", s.lower())
    first = runs[next(iter(runs))]
    perm = list(range(len(keys)))
    random.Random(0).shuffle(perm)
    return {**{n: [v[k] for k in keys] for n, v in runs.items()},
            "copy": [" ".join(words(s)) for s, _ in keys],
            "copy_content": [" ".join(w for w in words(s) if w not in ENGLISH_STOP_WORDS) for s, _ in keys],
            "reference": [r for _, r in keys],
            "shuffled": [first[keys[j]] for j in perm]}


@torch.no_grad()
def score(tok, lm, prompts: list[str], bs: int) -> list[float]:
    digits = [tok.encode(str(d), add_special_tokens=False) for d in range(1, 6)]
    assert all(len(d) == 1 for d in digits), digits
    digits = torch.tensor([d[0] for d in digits])
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [0.0] * len(prompts)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        p = lm(**enc).logits[:, -1].float()[:, digits.to(lm.device)].softmax(-1)
        for i, v in zip(idx, (p * torch.arange(1, 6, device=p.device)).sum(-1).tolist()):
            out[i] = v
        if b // bs % 50 == 0:
            print(f"score {b + bs}/{len(prompts)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=outputs.jsonl; the first is the bootstrap reference and the shuffled control")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    runs = {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        runs[name] = {(x["sentence"], x["ref"]): x["hyp"] for x in map(json.loads, open(path)) if not FLAG.search(x["sentence"])}
    keys = sorted(set.intersection(*(set(v) for v in runs.values())))
    if a.limit:
        keys = random.Random(0).sample(keys, a.limit)
    sysm = systems(runs, keys)

    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(JUDGE); tok.padding_side = "left"
    caps = os.environ.get("T2G_GPU_MEM", "").split(",")  # e.g. 10GiB,12GiB to split the model over small GPUs
    mem = {i: caps[min(i, len(caps) - 1)] for i in range(torch.cuda.device_count())} if caps[0] else None
    lm = AutoModelForImageTextToText.from_pretrained(JUDGE, dtype=torch.bfloat16, device_map="auto", max_memory=mem).eval()
    chat = lambda t: tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)

    res, rows = {"judge": JUDGE, "n": len(keys), "systems": {}}, {}
    for q, ask in ASK.items():
        for n, hyps in sysm.items():
            if q == "agree" and n == "reference":
                continue
            rows[q, n] = score(tok, lm, [chat(ask(s, r, h)) for (s, r), h in zip(keys, hyps)], a.bs)
            print(q, n, round(sum(rows[q, n]) / len(keys), 3), flush=True)
    rng = random.Random(0)
    idx = [[rng.randrange(len(keys)) for _ in keys] for _ in range(a.boot)]
    lo, hi, first = int(0.025 * a.boot), int(0.975 * a.boot) - 1, next(iter(runs))
    mean = lambda v, ix: sum(v[i] for i in ix) / len(ix)
    for (q, n), v in rows.items():
        bs_ = sorted(mean(v, ix) for ix in idx)
        d = res["systems"].setdefault(n, {})
        d[q] = [round(sum(v) / len(v), 6), round(bs_[lo], 6), round(bs_[hi], 6)]
        if n != first:
            ds = sorted(mean(v, ix) - mean(rows[q, first], ix) for ix in idx)
            d[f"{q}_vs_{first}"] = [round((sum(v) - sum(rows[q, first])) / len(v), 6), round(ds[lo], 6), round(ds[hi], 6)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(out / "scores.jsonl", "w") as f:
        for i, (s, r) in enumerate(keys):
            f.write(json.dumps({"sentence": s, "ref": r, **{n: sysm[n][i] for n in sysm},
                                **{f"{q}:{n}": round(v[i], 6) for (q, n), v in rows.items()}}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
