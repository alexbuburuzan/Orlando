"""Offline substitute table for content words with no group and no video: Gemma picks among the 10 nearest groups or NONE.

Neighbours by Qwen3-Embedding-0.6B (word vs group caption + dictionary member words); the signer mouths the word over
the substitute, so the sign must mean the same or something more general (lioness -> ANIMAL).
"""
import argparse
import json
import os
import re

import torch

from t2g_eval import LABEL
from t2g_match import Matcher, clean
from t2g_paths import EMB, GEMMA, GROUPS, SEMANTIC
from t2g_schedule import tokens

TASK = "Instruct: Given an English word, retrieve the group of English words closest in meaning\nQuery: "
LETTERS = "ABCDEFGHIJ"
ASK = ("A signer translates English into British Sign Language but knows only a fixed set of signs. The English word below "
       "has no sign of its own in that set. The signer will mouth the English word while producing one sign from the set, "
       "so the sign must mean the same as the word or something more general that covers it (lioness -> ANIMAL, topsoil "
       "-> SOIL). A sign that is only associated with the word is wrong (hunter -> FOREST). If no sign fits, answer NONE."
       "\n\nWord: {word}\n\nSigns (name: the English words it is used for):\n{cands}\n\nAnswer with one letter or NONE.")
CLEAN = re.compile(r"^\**([A-J]|NONE)\b")


def answer(txt: str) -> str | None:
    """A letter or NONE: the whole reply, or the last word of a reply that reasons first (cut-off reasoning -> None)."""
    m = CLEAN.match(txt.strip()) or re.search(r"\b([A-J]|NONE)\W*$", txt.strip())
    return m.group(1) if m else None


def content_words(path: str) -> list[str]:
    """The words of translated subtitles that need a substitute: no gloss group, no clip, no function word or name."""
    m, out = Matcher(), set()
    for x in map(json.loads, open(path)):
        for tok in tokens(x["hyp"]):
            if clean(tok) and m(tok)[0] is None and m.kind(tok, x["sentence"]) == "content":
                out.add(clean(tok))
    return sorted(out)


def groups() -> tuple[list[int], list[str]]:
    g = json.loads(GROUPS.read_text())
    word = lambda m: re.sub(r"^g:|-\d+$|\d+$", "", LABEL.sub("", m)).replace("-", " ").lower()
    ids, docs = [], []
    for k in sorted(g, key=int):
        ws = list(dict.fromkeys([g[k]["caption"]] + [word(m) for m in g[k]["members"] if word(m)]))
        ids.append(int(k)); docs.append(", ".join(ws))
    return ids, docs


@torch.no_grad()
def neighbours(words: list[str], ids: list[int], docs: list[str], k: int = 10) -> list[list[int]]:
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(EMB, padding_side="left")
    model = AutoModel.from_pretrained(EMB, dtype=torch.float16).cuda().eval()

    def embed(texts):
        out = []
        for i in range(0, len(texts), 256):
            enc = tok(texts[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt").to("cuda")
            out.append(torch.nn.functional.normalize(model(**enc).last_hidden_state[:, -1].float(), dim=-1))
        return torch.cat(out)
    near = (embed([TASK + w for w in words]) @ embed(docs).T).topk(k, dim=-1).indices.tolist()
    del model; torch.cuda.empty_cache()
    return [[ids[j] for j in row] for row in near]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("words", nargs="?", help="json list or {word: ...} of words to map")
    ap.add_argument("--glosses", default="", help="instead: every content word of these translations (t2g_finetune.py outputs.jsonl)")
    ap.add_argument("--out", default=str(SEMANTIC))
    ap.add_argument("--update", action="store_true", help="keep words in --out whose reply was a clean answer, redo the rest")
    a = ap.parse_args()
    words = content_words(a.glosses) if a.glosses else list(json.load(open(a.words)))
    old = json.load(open(a.out)) if a.update and os.path.exists(a.out) else {}
    old = {w: v for w, v in old.items() if CLEAN.match(v["raw"].strip())}
    words = [w for w in words if w not in old]
    if not words:
        print("every content word has an entry"); return
    ids, docs = groups()
    doc = dict(zip(ids, docs))
    near = neighbours([w.replace("/", " ") for w in words], ids, docs)
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEMMA); tok.padding_side = "left"
    caps = os.environ.get("T2G_GPU_MEM", "").split(",")  # e.g. 10GiB,12GiB to split the model over small GPUs
    mem = {i: caps[min(i, len(caps) - 1)] for i in range(torch.cuda.device_count())} if caps[0] else None
    lm = AutoModelForImageTextToText.from_pretrained(GEMMA, dtype=torch.bfloat16, device_map="auto", max_memory=mem).eval()
    prompts = []
    for w, n in zip(words, near):
        cands = "\n".join(f"{L}. {doc[g].split(', ')[0].upper()}: {doc[g]}" for L, g in zip(LETTERS, n))
        prompts.append(tok.apply_chat_template([{"role": "user", "content": ASK.format(word=w, cands=cands)}], tokenize=False,
                                               add_generation_prompt=True))
    out = dict(old)
    for i in range(0, len(prompts), 16):
        enc = tok(prompts[i:i + 16], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        with torch.no_grad():
            ids_ = lm.generate(**enc, max_new_tokens=512, do_sample=False)
        for j, row in enumerate(ids_[:, enc["input_ids"].shape[1]:]):
            txt = tok.decode(row, skip_special_tokens=True).strip()
            ans, w, n = answer(txt.replace("thought", "")), words[i + j], near[i + j]
            pick = n[LETTERS.index(ans)] if ans and ans != "NONE" else None
            out[w] = {"group": pick, "neighbours": n, "raw": txt}
    json.dump(out, open(a.out, "w"), indent=1)
    print(len(out), "words,", sum(v["group"] is not None for v in out.values()), "mapped,", len(words), "asked this run")


if __name__ == "__main__":
    main()
