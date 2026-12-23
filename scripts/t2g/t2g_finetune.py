"""English -> BSL gloss with Gemma 4 12B on CSLR2: in-context (k TF-IDF-retrieved examples) or a LoRA fine-tune.

Pool / training pairs = CSLR2 manual glosses of the train + val episodes; scored on every test sentence (t2g_eval.py).
``--sentences FILE`` (one English sentence per line) translates your own sentences instead of the test set.
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch

from t2g_paths import GEMMA, MANUAL as CSLR2

DEVMAP = os.environ.get("T2G_DEVMAP", "cuda")  # "auto" splits the model over the visible GPUs (dev1's 16 GB A4000s)
PAT = re.compile(r"([^\[\]]+)\[([\d.]+)--([\d.]+)\]")
INSTR = ("You translate English subtitles of BBC programmes into British Sign Language (BSL) gloss sequences, in the "
         "annotation style of the BOBSL corpus: lowercase English words naming each sign, in the order the signs are "
         "produced, separated by spaces. BSL is not English in a different order: function words (is, the, a, of, to) "
         "are usually dropped, topics come first, questions and negation go at the end, and one sign often covers "
         "several English words. Names and unusual words are fingerspelled and written as the word itself. "
         "Answer with the gloss sequence only, on one line.")
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def read(split: str) -> list[dict]:
    out = []
    for f in sorted(glob.glob(f"{CSLR2}/{split}/*.csv")):
        for row in csv.DictReader(open(f)):
            g = [m[0].strip().lower() for m in PAT.findall(row["approx gloss sequence"])]
            if g and row["english sentence"].strip():
                out.append({"sentence": row["english sentence"].strip(), "ref": " ".join(g), "episode": Path(f).stem,
                            "start": float(row["start_sub"])})
    return out


def own_sentences(path: str) -> list[dict]:
    """One row per line of a text file, keyed like a subtitle (file name, line number) for the later steps."""
    lines = [l.strip() for l in open(path) if l.strip()]
    return [{"name": f"{Path(path).stem}_{i:03d}", "sentence": s, "ref": "", "episode": Path(path).stem, "start": float(i)}
            for i, s in enumerate(lines, 1)]


def pre_body(sent: str, shots: tuple = ()) -> str:
    ex = "\n\n".join(f"English: {s['sentence']}\nGloss: {s['ref']}" for s in shots)
    return INSTR + ("\n\nExamples:\n\n" + ex if shots else "") + f"\n\nNow translate this sentence.\nEnglish: {sent}\nGloss:"


def prompt(tok, sent: str, shots) -> str:
    return tok.apply_chat_template([{"role": "user", "content": pre_body(sent, shots)}], tokenize=False,
                                   add_generation_prompt=True)


def retrieve(pool: list[dict], sents: list[str], k: int) -> list[list[dict]]:
    """k most TF-IDF-similar pool sentences, most similar last; an identical sentence is never its own example."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2)).fit([p["sentence"] for p in pool])
    sims = (vec.transform(sents) @ vec.transform([p["sentence"] for p in pool]).T).toarray()
    low = [p["sentence"].lower() for p in pool]
    out = []
    for s, row in zip(sents, sims):
        order = [j for j in row.argsort()[::-1] if low[j] != s.lower()][:k]
        out.append([pool[j] for j in order][::-1])
    return out


def generate(tok, lm, prompts: list[str], bs: int, max_new: int = 64) -> list[str]:
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(lm.device)
        with torch.no_grad():
            ids = lm.generate(**enc, max_new_tokens=max_new, do_sample=False)
        for row in ids[:, enc["input_ids"].shape[1]:]:
            txt = tok.decode(row, skip_special_tokens=True).strip().splitlines()
            txt = txt[1:] if txt and txt[0].strip().lower() == "thought" else txt  # a reopened thought channel (0.1%)
            outs.append(re.sub(r"^(gloss:\s*|\d+\.\s+)", "", txt[0] if txt else "", flags=re.I).strip().lower())  # 0.7% start "1. "
        if i // bs % 20 == 0:
            print(f"generate {i + bs}/{len(prompts)}", flush=True)
    return outs


def finetune(tok, lm, train: list[dict], a):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.05, target_modules=LORA_TARGETS)
    lm = get_peft_model(lm, cfg)
    n = sum(p.numel() for p in lm.parameters() if p.requires_grad)
    assert n > 0, "no LoRA target matched"
    print(f"LoRA params {n / 1e6:.1f}M", flush=True)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lm.enable_input_require_grads()
    items = []
    for x in train:  # the inference prompt (empty thought channel included), then the gloss and end of turn
        p = tok(prompt(tok, x["sentence"], []), add_special_tokens=False)["input_ids"]
        items.append((p + tok(x["ref"] + "<turn|>", add_special_tokens=False)["input_ids"], len(p)))
    opt = torch.optim.AdamW([p for p in lm.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(items) / a.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    rng = random.Random(0)
    lm.train()
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        rng.shuffle(items)
        for i in range(0, len(items), a.bs):
            chunk = items[i:i + a.bs]
            L = max(len(ids) for ids, _ in chunk)
            ids = torch.full((len(chunk), L), tok.pad_token_id)
            lab = torch.full((len(chunk), L), -100)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for r, (x, np_) in enumerate(chunk):
                ids[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
                lab[r, np_:len(x)] = torch.tensor(x[np_:])
            out = lm(input_ids=ids.to(lm.device), attention_mask=att.to(lm.device), labels=lab.to(lm.device))
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(f"ep {ep} step {step}/{steps} loss {out.loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    lm.eval()
    lm.save_pretrained(Path(a.out) / "lora")
    return lm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["icl", "ft"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N test sentences, 64 training pairs")
    ap.add_argument("--sentences", default="", help="text file, one English sentence per line: translate these, not the test set")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    pool, test = read("train") + read("val"), own_sentences(a.sentences) if a.sentences else read("test")
    if a.limit:
        test, pool = test[:a.limit], (pool if a.mode == "icl" else pool[:64])
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(GEMMA); tok.padding_side = "left"
    caps = os.environ.get("T2G_GPU_MEM", "12GiB").split(",")  # per GPU; GPU 0 also holds the 262k-word logits
    mem = {i: caps[min(i, len(caps) - 1)] for i in range(torch.cuda.device_count())} if DEVMAP == "auto" else None
    lm = AutoModelForImageTextToText.from_pretrained(GEMMA, dtype=torch.bfloat16, device_map=DEVMAP, max_memory=mem).eval()

    sents = [x["sentence"] for x in test]
    if a.mode == "icl":
        shots = retrieve(pool, sents, a.k)
        hyps = generate(tok, lm, [prompt(tok, s, sh) for s, sh in zip(sents, shots)], bs=8)
    else:
        lm = finetune(tok, lm, pool, a)
        hyps = generate(tok, lm, [prompt(tok, s, []) for s in sents], bs=32)
    with open(out / "outputs.jsonl", "w") as f:
        for x, h in zip(test, hyps):
            f.write(json.dumps({**x, "hyp": h}, ensure_ascii=False) + "\n")
    (out / "args.json").write_text(json.dumps({**vars(a), "n_pool": len(pool), "n_test": len(test)}, indent=1) + "\n")


if __name__ == "__main__":
    main()
