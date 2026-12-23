"""Free (greedy) decoding of the gloss200 test windows with the hidden state at every written word slot saved, for
retrieval-space free glossing (each written sign matched to label prototypes). Writes <run>/free_states.pt.
Usage: glossing_free_states.py <run dir> ... [--batch-size N]
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glossing_map import decode_with_probs, load
from train_glossing import Windows, collate

from ltx_trainer.readout.glossing import PAD, VISUAL


@torch.no_grad()
def run(run_dir: Path, device: torch.device, batch_size: int) -> None:
    a, _, tok, store, test, model = load(run_dir, device)
    items = [i for i, r in enumerate(test) if "gloss200" in r]
    dl = DataLoader(Windows([test[i] for i in items], store, tok), batch_size=batch_size or a["batch_size"], num_workers=8,
                    collate_fn=collate, pin_memory=True)  # fmt: skip
    out = []
    lo, hi = tok.word0, tok.word0 + len(tok.words)
    for feats, _, sub in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = feats.to(device, non_blocking=True).float()
            seqs, _ = decode_with_probs(model, x, tok, a["max_signs"])
            t = max(map(len, seqs)) + 1
            full = torch.tensor([[VISUAL, *s] + [PAD] * (t - 1 - len(s)) for s in seqs], device=device)
            got = {}
            h = model.out_norm.register_forward_hook(lambda m, i, o: got.__setitem__("h", o))  # noqa: ARG005
            try:
                model.decode(model.encode(x), full)
            finally:
                h.remove()
        for b, j in enumerate(sub):
            ids = full[b].tolist()
            pos = [k for k in range(1, t) if lo <= ids[k] < hi]  # state at k-1 predicts the word at k
            signs = tok.decode(ids[1:])
            out.append({"path": test[items[j]]["path"], "words": [s.word for s in signs], "spans": [(s.start, s.end) for s in signs],
                        "hidden": got["h"][b, [k - 1 for k in pos]].float().cpu()})  # fmt: skip
        print(f"free {len(out)}/{len(items)}", flush=True)  # noqa: T201
    torch.save(out, run_dir / "free_states.pt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--batch-size", type=int, default=0)
    args = ap.parse_args()
    for r in args.runs:
        run(r, torch.device("cuda"), args.batch_size)


if __name__ == "__main__":
    main()
