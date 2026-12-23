# readout_eval: the readout tables' scoring scripts

The scripts that turn the readout runs' outputs into the paper's numbers, as the paper ran them, with cluster paths
replaced by repository paths (repo root = this folder's parent; a run is given by name under
`outputs/readout/{native,probes}/` or by path). Gloss groups are the final BSL groups
(`data/BOBSL/derived/merge_review/merged_groups_2026-10-24_final.json`).

| Paper | Inputs | Script |
|---|---|---|
| Tab. 4 spotting mAP, anchor top-1 (352 groups, chance 0.28 %) | decoder run dir after `glossing_map.py` + `glossing_groups.py` | `pooled_groups.py <run>` |
| Tab. 4 F1 at IoU 0.5 | same | `pr.py <run>` |
| Tab. 4 hit rate (target written) | + `glossing_native_retrieval.py`, `glossing_free_states.py` | `free_ret.py <run>` |
| App. E.6 intervals (episode / gloss-group bootstrap) | the three runs above | `boot.py <run,run,...> <n> <out.json>`, `map_classboot.py <run>... <out.json>` |
| App. E classification (group top-1 / top-3, 4 probe seeds, mean and sd) | `block_sweep_probe.py ... --probe-seeds 0,1,2,3` runs (`seed<k>/val_logits.pt`) | `build_groups.py` once, then `score_seeds.py <probes dir>` |
| App. E paired claims (clip and episode bootstrap) | same | `claims.py <probes dir>` |

Checked 16 Dec 2026 on the paper's stored outputs: `pooled_groups.py` and `pr.py` give Tab. 4's Orlando row exactly
(spotting mAP 0.602767, F1 0.420542, hit rate 0.562184); `build_groups.py` rebuilds the paper's class maps exactly (seen 190, unseen 193
groups); `score_seeds.py` reproduces every seed's group top-1 / top-3 of the paper's `scores.json`.
