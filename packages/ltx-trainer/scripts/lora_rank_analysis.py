"""Rank utilisation of LoRA deltas B@A per module, plus top-k subspace overlap between checkpoints."""

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

SafeOpen = Any

torch.set_num_threads(8)
MODULE_RE = re.compile(r"blocks\.(\d+)\.(attn1|attn2|ff)\.(to_q|to_k|to_v|to_out\.0|net\.0\.proj|net\.2)")


def modules(f: SafeOpen) -> list[str]:
    return sorted(k.removesuffix(".lora_A.weight") for k in f.keys() if k.endswith(".lora_A.weight"))  # noqa: SIM118


def factors(f: SafeOpen, name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # B@A = Qb (Rb Ra^T) Qa^T; the r x r core carries the whole spectrum.
    qb, rb = torch.linalg.qr(f.get_tensor(f"{name}.lora_B.weight").float())
    qa, ra = torch.linalg.qr(f.get_tensor(f"{name}.lora_A.weight").float().T)
    return qb, qa, rb, ra


def stats(s: torch.Tensor) -> dict:
    p = s / s.sum()
    e = s**2
    cum = e.cumsum(0) / e.sum()
    return {
        "erank": torch.exp(-(p * (p + 1e-12).log()).sum()).item(),
        "n90": int((cum < 0.9).sum().item()) + 1,
        "n99": int((cum < 0.99).sum().item()) + 1,
        "stable_rank": (e.sum() / e[0]).item(),
        "fro": e.sum().sqrt().item(),
        "smax": s[0].item(),
        "dead": int((s < 1e-3 * s[0]).sum().item()),
        "spectrum": [round(x, 6) for x in s.tolist()],
    }


def parse(name: str) -> dict:
    m = MODULE_RE.search(name)
    return {"block": int(m.group(1)), "part": m.group(2), "proj": m.group(3)}


def analyse(path: Path) -> dict:
    f = safe_open(str(path), "pt")
    out = {}
    for name in modules(f):
        _, _, rb, ra = factors(f, name)
        out[name] = {**parse(name), **stats(torch.linalg.svdvals(rb @ ra.T))}
    return out


def overlap(paths: dict[str, Path], pair: tuple[str, str], k: int) -> dict:
    fa, fb = safe_open(str(paths[pair[0]]), "pt"), safe_open(str(paths[pair[1]]), "pt")
    shared = sorted(set(modules(fa)) & set(modules(fb)))
    out = {}
    for name in shared:
        sides = []
        for f in (fa, fb):
            qb, qa, rb, ra = factors(f, name)
            u, _, vh = torch.linalg.svd(rb @ ra.T)
            sides.append((qb @ u[:, :k], qa @ vh[:k].T))
        left = ((sides[0][0].T @ sides[1][0]) ** 2).sum().item() / k
        right = ((sides[0][1].T @ sides[1][1]) ** 2).sum().item() / k
        out[name] = {**parse(name), "left": left, "right": right}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", action="append", required=True, help="LABEL=path/to/lora_weights_step_N.safetensors")
    parser.add_argument("--overlap", action="append", default=[], help="LABEL1,LABEL2 subspace overlap pair")
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {c.split("=", 1)[0]: Path(c.split("=", 1)[1]) for c in args.ckpt}
    result = {"topk": args.topk, "runs": {}, "overlap": {}}
    for label, path in paths.items():
        print(f"analysing {label}: {path}", flush=True)
        result["runs"][label] = analyse(path)
        grouped = collections.defaultdict(list)
        for rec in result["runs"][label].values():
            grouped[(rec["part"], rec["proj"])].append(rec["erank"])
        print(
            "  " + ", ".join(f"{p}/{q} erank {sum(v) / len(v):.1f}" for (p, q), v in sorted(grouped.items())),
            flush=True,
        )
    for pair in args.overlap:
        a, b = pair.split(",")
        print(f"overlap {a} vs {b}", flush=True)
        result["overlap"][pair] = overlap(paths, (a, b), args.topk)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
