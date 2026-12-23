"""Paired claims on the 4-seed runs: per clip, correctness averaged over the 4 seeds; difference of means with a
95% bootstrap interval over clips (10k). Plus mixture weights averaged over seeds. Unrounded output."""
import json, torch, numpy as np
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = (sys.argv[1].rstrip('/') + '/') if len(sys.argv) > 1 else str(ROOT / 'outputs/readout/probes') + '/'
REF = {s: {'class': torch.tensor(v['class']), 'clips': [ln.split('\t')[0] for ln in (ROOT / f'data/subsets/gloss200_{s}/val.txt').read_text().splitlines() if ln.strip()]}
       for s, v in json.load(open(ROOT / 'outputs/readout/gloss200_groups.json')).items()}

def corr(run, key, split='seen'):
    ref = REF[split]; out = []
    for i in range(4):
        v = torch.load(P + f'{run}/seed{i}/val_logits.pt', map_location='cpu', weights_only=False)
        assert list(v['clips']) == list(ref['clips'])
        lg = v['logits'][key].float(); cls = ref['class']; n = int(cls.max()) + 1
        cl = torch.full((lg.shape[0], n), -float('inf')).scatter_reduce(1, cls[None].expand(lg.shape[0], -1), lg, reduce='amax', include_self=True)
        out.append(((cl > cl.gather(1, cls[v['labels']][:, None])).sum(1) == 0).numpy().astype(float))
    return np.mean(out, 0)

rng = np.random.default_rng(0)
EP = {}
for s_ in ('seen', 'unseen'):
    eps = [c.split('/')[0] for c in REF[s_]['clips']]; u = sorted(set(eps)); ix = {e: i for i, e in enumerate(u)}
    EP[s_] = np.array([ix[e] for e in eps]); print(s_, 'clips', len(eps), 'episodes', len(u),
        'clips/episode median', int(np.median(np.bincount(EP[s_]))), 'max', np.bincount(EP[s_]).max())
def paired(name, a, b, split='seen'):
    d = a - b; n = len(d); idx = rng.integers(0, n, (10000, n)); bs = d[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    e = EP[split]; ne = e.max() + 1; S = np.bincount(e, d, ne); C = np.bincount(e, minlength=ne)
    pick = rng.integers(0, ne, (10000, ne)); W = np.apply_along_axis(np.bincount, 1, pick, minlength=ne)
    eb = (W @ S) / (W @ C); elo, ehi = np.percentile(eb, [2.5, 97.5])
    print(f'{name}: {100*a.mean():.4f} - {100*b.mean():.4f} = {100*d.mean():+.4f}  clips [{100*lo:+.4f}, {100*hi:+.4f}]  episodes [{100*elo:+.4f}, {100*ehi:+.4f}]')

full = corr('gloss200_blocks_seen_25k_s0_t0.5_mixv3_seeds4', 'out/all_mix_norm_fast')
shared = corr('gloss200_blocks_seen_25k_s0_t0.5_mixv3_seeds4', 'out/all_mix_norm')
b30 = corr('gloss200_blocks_seen_25k_s0_t0.5_mixv3_seeds4', 'out/b30')
pr_ad = corr('gloss200_blocks_seen_cleandift_s0_tauto_skip5-17_exit36_allkept_seeds4', 'out/all_mix_norm_fast')
pr_no = corr('gloss200_blocks_seen_25k_s0_t0.5_skip5-17_seeds4', 'out/upto36_mix_norm_fast')
vj = corr('gloss200_blocks_seen_vjepa21_seeds4', 'out/all_mix_norm_fast')
paired('fast mix - best block b30', full, b30)
paired('best block b30 - shared-lr mix', b30, shared)
paired('pruned+adapter - full', pr_ad, full)
paired('pruned+adapter - pruned no adapter', pr_ad, pr_no)
paired('full - pruned no adapter', full, pr_no)
paired('Orlando seen - V-JEPA seen', full, vj)
un_o = corr('gloss200_blocks_unseen_25k_s0_t0.5_mixv3_seeds', 'out/all_mix_norm_fast', 'unseen')
un_v = corr('gloss200_blocks_unseen_vanilla_s0_t0.5_seeds4', 'out/all_mix_norm_fast', 'unseen')
un_j = corr('gloss200_blocks_unseen_vjepa21_seeds4', 'out/all_mix_norm_fast', 'unseen')
paired('unseen Orlando - vanilla', un_o, un_v, 'unseen')
paired('unseen vanilla - V-JEPA', un_v, un_j, 'unseen')
paired('unseen Orlando - V-JEPA', un_o, un_j, 'unseen')

