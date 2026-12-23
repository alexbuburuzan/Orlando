"""English -> ASL gloss with Gemma 4 12B, without examples: we have no human ASL glosses of English sentences (App. A.5).

Input: a text file with one English sentence per line, or a JSON list of {"id", "text"} (How2Sign's test sentences).
"""
import argparse
import json
import re
from pathlib import Path

import torch

from t2g_paths import GEMMA

# after Lifeprint's page on glossing (conventions of Baker & Cokely 1980); no fixed word-order rules
INSTR=("You write the American Sign Language (ASL) gloss of how a fluent Deaf signer would sign an English sentence. "
 "A gloss is the closest English label for each sign, in capitals, in the order the signs are produced, separated by "
 "spaces; it is not English syntax, and one sign often covers several English words. ASL word order depends on the "
 "construction, so do not apply fixed rules such as always moving question words or negation to the end. Questions, "
 "topics and much negation are shown on the face, not with extra signs: never add a question word, negation or any "
 "meaning that the English does not have. Leave out words that ASL does not sign, such as articles and the verb 'to "
 "be'. Plurals and tense are not marked on the gloss. Do not fingerspell: leave out names, brand names and any word "
 "that would have to be fingerspelled. Answer with the gloss sequence only, on one line.")


def sentences(path: str) -> list[dict]:
    if path.endswith(".json"):
        return [{"id": r["id"], "text": r["text"]} for r in json.load(open(path))]
    lines = [l.strip() for l in open(path) if l.strip()]
    return [{"id": f"{Path(path).stem}_{i:03d}", "text": s} for i, s in enumerate(lines, 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sentences")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    rows = sentences(a.sentences)
    tok = AutoTokenizer.from_pretrained(GEMMA); tok.padding_side = "left"
    lm = AutoModelForImageTextToText.from_pretrained(GEMMA, dtype=torch.bfloat16, device_map="auto").eval()
    ps = [tok.apply_chat_template([{"role": "user", "content": INSTR + f"\n\nEnglish: {r['text']}\nGloss:"}], tokenize=False,
                                  add_generation_prompt=True) for r in rows]
    out = []
    for i in range(0, len(ps), a.bs):
        enc = tok(ps[i:i + a.bs], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        with torch.no_grad():
            ids = lm.generate(**enc, max_new_tokens=80, do_sample=False)
        for row in ids[:, enc["input_ids"].shape[1]:]:
            txt = tok.decode(row, skip_special_tokens=True).strip().splitlines()
            txt = txt[1:] if txt and txt[0].strip().lower() == "thought" else txt
            out.append(re.sub(r"^gloss:\s*", "", txt[0] if txt else "", flags=re.I).strip())
        print(f"{len(out)}/{len(ps)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps([{**r, "gloss": g} for r, g in zip(rows, out)], indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
