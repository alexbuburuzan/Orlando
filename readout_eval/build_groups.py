"""Class map for gloss200 seen / unseen under the final BSL gloss groups (2026-10-24 final).
Logit index = sorted(vocab.json) (LabelIndex). Each vocab id -> its set word (val.txt / train.txt label);
word w -> groups containing member w.lower() or 'g:'+w; union-find over words sharing a group.
Cross-check: groups containing the dictionary id itself."""
import json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
G = json.load(open(REPO / 'data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json'))['gloss_groups']
member_groups = {}
for gi, mem in enumerate(G):
    for m in mem:
        member_groups.setdefault(m, set()).add(gi)
out = {}
for s in ('seen', 'unseen'):
    sub = REPO / f'data/subsets/gloss200_{s}'
    labels = sorted(json.loads((sub / 'vocab.json').read_text()))
    meta = json.loads((sub / 'gloss_meta.json').read_text())
    id2word = {}
    for lst in ('train', 'val'):
        for ln in (sub / f'{lst}.txt').read_text().splitlines():
            if ln.strip():
                p, w = ln.split('\t')
                i = meta[p][0]
                assert id2word.setdefault(i, w) == w, (i, w)
    assert set(id2word) == set(labels), 'vocab ids != labelled ids'
    words = [id2word[l] for l in labels]
    parent = list(range(len(labels)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    gsets = []
    for i, w in enumerate(words):
        gs = member_groups.get(w.lower(), set()) | member_groups.get('g:' + w, set()) | member_groups.get(w, set())
        assert gs, f'{s}: no group for {w}'
        gsets.append(gs)
    by_group = {}
    for i, gs in enumerate(gsets):
        for g in gs:
            by_group.setdefault(g, []).append(i)
    for idx in by_group.values():
        for j in idx[1:]:
            parent[find(j)] = find(idx[0])
    roots = [find(i) for i in range(len(labels))]
    uniq = sorted(set(roots)); cls = [uniq.index(r) for r in roots]
    merges = {}
    for i, c in enumerate(cls):
        merges.setdefault(c, []).append(words[i])
    merges = sorted(sorted(v) for v in merges.values() if len(v) > 1)
    # id-based cross-check
    id_hits = sum(1 for l in labels if l in member_groups)
    id_agree = all((not (member_groups.get(l, set()) )) or (member_groups[l] & gsets[i]) for i, l in enumerate(labels))
    out[s] = {'labels': labels, 'words': words, 'class': cls, 'n_classes': len(uniq), 'merges': merges,
              'multi_group_words': {words[i]: sorted(gs) for i, gs in enumerate(gsets) if len(gs) > 1},
              'id_member_hits': id_hits, 'id_groups_agree_with_word_groups': bool(id_agree)}
    print(s, 'classes', len(uniq), 'merges', merges, 'multi', out[s]['multi_group_words'], 'id hits', id_hits, 'id agree', id_agree)
json.dump(out, open(REPO / 'outputs/readout/gloss200_groups.json', 'w'), indent=1)
