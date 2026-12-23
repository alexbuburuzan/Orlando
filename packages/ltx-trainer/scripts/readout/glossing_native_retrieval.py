"""Gloss200 retrieval through a train_native_readouts.py decoder (P-gloss200-retrieval on the native runs).

Each gloss200 test clip is embedded at the decoder position that predicts its target word (aslcitizen_glossing.word_slot:
final hidden state `hidden`, last cross-attention output `xattn`), with prefix `span` = `[VISUAL] s e` of the target sign
alone, or `context` = the gold signs before it plus its span (the anchor prefix). Cosine nearest neighbour, every clip
by the query's signer removed from the gallery; positives = clips of the same label (`label`) or final group (`group`).
Seen and unseen sets separately and pooled (one gallery of 3,200). Embeddings cached in <run>/retrieval_emb.pt; writes
<run>/retrieval.json (unrounded). Usage: glossing_native_retrieval.py <run dir> ... [--batch-size N] [--groups]
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aslcitizen_glossing import word_slot
from glossing_groups import GROUPS, target_index
from glossing_map import load
from glossing_retrieval import SIGNERS, loo
from train_glossing import Windows, collate

from ltx_trainer.readout.glossing import PAD, Sign


@torch.no_grad()
def embed(run_dir: Path, device: torch.device, batch_size: int) -> tuple[list[dict], dict[str, torch.Tensor]]:
    a, _, tok, store, test, model = load(run_dir, device)
    items = [i for i, r in enumerate(test) if "gloss200" in r]
    dl = DataLoader(Windows([test[i] for i in items], store, tok), batch_size=batch_size or a["batch_size"], num_workers=8,
                    collate_fn=collate, pin_memory=True)  # fmt: skip
    acc, order = {}, []
    for feats, _, sub in dl:
        chunk = [items[j] for j in sub]
        pre = {"span": [], "context": []}
        for i in chunk:
            signs = sorted(test[i]["signs"], key=lambda x: (x["start"], x["end"]))
            ids, k = tok.encode([Sign(x["start"], x["end"], x["token"]) for x in signs]), target_index(test[i])
            pre["context"].append(ids[: 1 + 3 * k + 2])
            pre["span"].append(ids[:1] + ids[1 + 3 * k : 1 + 3 * k + 2])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mem = model.encode(feats.to(device, non_blocking=True).float())
            for name, p in pre.items():
                t = max(map(len, p))
                pt = torch.tensor([x + [PAD] * (t - len(x)) for x in p], device=device)
                last = torch.tensor([len(x) - 1 for x in p], device=device)
                if len(set(map(len, p))) == 1:
                    got = word_slot(model, mem, pt)
                else:  # ragged prefixes: one call per length so the word slot is the last position
                    got = {}
                    for n in sorted(set(map(len, p))):
                        sel = (last == n - 1).nonzero().flatten()
                        g = word_slot(model, mem[sel], pt[sel, :n])
                        for kk, v in g.items():
                            got.setdefault(kk, torch.zeros(len(p), v.shape[-1], device=device))[sel] = v.to(torch.float32)
                for kk, v in got.items():
                    acc.setdefault(f"{name}/{kk}", []).append(v.float().cpu())
        order += chunk
        print(f"embed {len(order)}/{len(items)}", flush=True)  # noqa: T201
    return [test[i] for i in order], {k: torch.cat(v) for k, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--groups", type=Path, default=Path(__file__).resolve().parents[4] / GROUPS)
    args = ap.parse_args()
    signer = dict(ln.strip().split(":") for ln in SIGNERS.read_text().splitlines() if ":" in ln)
    gid = {}
    for k, grp in enumerate(json.loads(args.groups.read_text())["gloss_groups"]):
        for m in grp:
            gid.setdefault(m, k)
    group = lambda lb: str(gid.get(lb, gid.get("g:" + lb, lb)))  # noqa: E731
    for run in args.runs:
        cache = run / "retrieval_emb.pt"
        if cache.exists():
            c = torch.load(cache, weights_only=False)
            rows, emb = c["rows"], c["emb"]
        else:
            rows, emb = embed(run, torch.device("cuda"), args.batch_size)
            torch.save({"rows": rows, "emb": emb}, cache)
        res = {"exclude": "signer", "groups_file": str(args.groups)}
        for split in ("seen", "unseen", "pooled"):
            idx = [i for i, r in enumerate(rows) if split == "pooled" or r["gloss200"]["set"] == split]
            spk = sorted({signer[rows[i]["video"]] for i in idx})
            vid = torch.tensor([spk.index(signer[rows[i]["video"]]) for i in idx])
            for pos, key in (("label", lambda lb: lb), ("group", group)):
                cls = sorted({key(rows[i]["gloss200"]["label"]) for i in idx})
                y = torch.tensor([cls.index(key(rows[i]["gloss200"]["label"])) for i in idx])
                for name in sorted(emb):
                    res[f"{split}/{pos}/{name}"] = loo(emb[name][idx], y, vid, "none") | {"classes": len(cls)}
        (run / "retrieval.json").write_text(json.dumps(res, indent=1))
        print(run, json.dumps({k: (round(v["R@1"], 2), round(v["mAP"], 2)) for k, v in res.items() if isinstance(v, dict)}),
              flush=True)  # fmt: skip  # noqa: T201


if __name__ == "__main__":
    main()
