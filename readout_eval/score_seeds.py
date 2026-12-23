"""Group-score every finished *_seeds4 run: per-seed top-1/top-3 over gloss groups, mean and sample std (ddof=1).
Unrounded values go to scores.json; the printout is for reading only."""
import json, os, sys, torch, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = (sys.argv[1].rstrip('/') + '/') if len(sys.argv) > 1 else str(ROOT / 'outputs/readout/probes') + '/'
G = None  # stored single-run logits (group_rescore) are not released; class maps come from build_groups.py
REF = {s: {'class': torch.tensor(v['class'])} for s, v in json.load(open(ROOT / 'outputs/readout/gloss200_groups.json')).items()}
KEYS = ['out/all_mix_norm_fast', 'out/all_mix_norm_init', 'out/upto36_mix_norm_fast', 'out/upto42_mix_norm_fast', 'out/all_mix_norm']

def group_scores(lg, y, cls):
    n = int(cls.max()) + 1
    cl = torch.full((lg.shape[0], n), -float('inf')).scatter_reduce(
        1, cls[None].expand(lg.shape[0], -1), lg.float(), reduce='amax', include_self=True)
    gt = cl.gather(1, cls[y][:, None])
    rank = (cl > gt).sum(1)
    return (rank == 0).float().mean().item(), (rank < 3).float().mean().item()

out = {}
for d in sorted(os.listdir(P)):
    if not d.endswith('_seeds4'): continue
    seeds = [P + d + f'/seed{i}/val_logits.pt' for i in range(4)]
    if not all(os.path.exists(s) for s in seeds): continue
    split = 'unseen' if '_unseen_' in d else 'seen'
    ref = REF[split]
    res = {}
    for i, s in enumerate(seeds):
        v = torch.load(s, map_location='cpu', weights_only=False)
        keys = [k for k in v['logits'] if k in KEYS or k.startswith('out/b')]
        for k in keys:
            res.setdefault(k, []).append(group_scores(v['logits'][k], v['labels'], ref['class']))
    run = d[:-len('_seeds4')]
    stored = None
    if G and os.path.exists(G + run + '/logits.pt'):
        st = torch.load(G + run + '/logits.pt', map_location='cpu', weights_only=False)
        stored = {k: group_scores(st['logits'][k], st['labels'], st['class'])[0] for k in res if k in st['logits']}
    o = {}
    for k, v in res.items():
        a = np.array(v) * 100
        o[k] = dict(top1=a[:, 0].tolist(), top3=a[:, 1].tolist(), top1_mean=a[:, 0].mean(), top1_sd=a[:, 0].std(ddof=1),
                    top3_mean=a[:, 1].mean(), top3_sd=a[:, 1].std(ddof=1),
                    stored_top1=None if stored is None or k not in stored else 100 * stored[k])
    out[run] = o
    print(f'== {run}')
    blocks = [k for k in o if k.startswith('out/b')]
    show = [k for k in o if not k.startswith('out/b')]
    if blocks:
        best = max(blocks, key=lambda k: o[k]['top1_mean']); show.append(best)
    for k in show:
        r = o[k]; st = '' if r['stored_top1'] is None else f"  stored seed {r['stored_top1']:.2f}"
        print(f"  {k:26s} top1 {r['top1_mean']:.2f} ± {r['top1_sd']:.2f}  top3 {r['top3_mean']:.2f} ± {r['top3_sd']:.2f}"
              f"  seeds {' '.join(f'{x:.2f}' for x in r['top1'])}{st}")
json.dump(out, open(P + 'scores.json', 'w'), indent=1)
