#!/bin/bash
#SBATCH --job-name=gloss-feats
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/glossing/feats-%A_%a.log
# Frozen-DiT features for the next-token glossing readout (glossing_features.py): the readout recipe (25k LoRA, clean
# input, AdaLN T 0.5, generic caption, all 48 blocks, grid 4, per-block PCA-512) on the 81-frame windows of SET.
#   1. PCA:    FIT=1 sbatch scripts/glossing_features.sh                      (one task, ~10 min)
#   2. shards: sbatch --array=0-7 scripts/glossing_features.sh                (NSHARDS=8 by default; resumable)
#   Caption so far (next-token readout): CAPTION=prefix TRAIN_STRIDE=2 (one item per sign, <path>#<k>)
#              PREFIX_TAIL=1: close it with the [SPEECH]/[SOUNDS]/[TEXT] lines (caption-CleanDIFT adapters)
#   Caption-swap control on the gloss200 test clips:
#              CAPTION=wrong SUBSET=gloss200 SPLITS=test NSHARDS=4 sbatch --array=0-3 scripts/glossing_features.sh
#   SET=data/subsets/glossing_v1  STORE=outputs/readout/glossing/feats_v1  LIMIT=<n> (smoke)  COND=0.5
#   CleanDIFT backbone: EXTRA_LORA=outputs/readout/cleandift/bsl1000_25k_r64_win1500/clean_lora.safetensors
#              STORE=outputs/readout/glossing/feats_v1_cleandift (AdaLN sigma from the adapter)
#   Controls: ABLATE=27:5,28:18 (text cross-attention heads zeroed), BASE=1 (no LoRA), BLOCKS=26-40 (default 0-47)
#   Generation checkpoint: CONFIG=packages/ltx-trainer/configs/resolved/generation_step33846.yaml
#            LORA=checkpoints/ltx/anneal_bslasl_f81/lora_weights_step_33846.safetensors
#   ~8.6 MB per window (fp16 [48, 11, 4, 4, 512]): ~340 GB for the 39k windows of glossing_v1.
#   Pruned CleanDIFT, every token: BLOCKS=0-4,18-36 SKIP=5-17 GRID=16 PCA_OUT=1024 INPUT_RES=384 EXTRA_LORA=<adapter>
#   V-JEPA 2.1 official 4 normed layers, every token (no PCA, no FIT): BACKBONE=vjepa21
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-}"
for d in "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "$PWD" "${SLURM_SUBMIT_DIR:-}"; do
  [[ -n "${REPO_ROOT}" || ! -f "${d}/packages/ltx-trainer/scripts/train.py" ]] || REPO_ROOT="${d}"
done
[[ -f "${REPO_ROOT}/packages/ltx-trainer/scripts/train.py" ]] || { echo "ERROR: no LTX-2.5 repo found" >&2; exit 1; }
cd "${REPO_ROOT}"
mkdir -p logs/glossing
SET=${SET:-data/subsets/glossing_v1}
STORE=${STORE:-outputs/readout/glossing/feats_v1}
R=${R:-outputs/ltx25_bsl1000_icl_r256_ffn_muon_eb64_lr2e-4_4xb200/run_20260920-125428}
LORA=${LORA:-$R/checkpoints/lora_weights_step_25000.safetensors}
CONFIG=${CONFIG:-$R/training_config.yaml}
[[ -f $SET/train.jsonl && -f $LORA ]] || { echo "ERROR: $SET or $LORA missing" >&2; exit 1; }
COMMON=(--set-dir "$SET" --store "$STORE" --config "$CONFIG"
        --sigma "${SIGMA:-0}" --cond-sigma "${COND:-0.5}" --blocks "${BLOCKS:-0-47}" --grid "${GRID:-4}" --pca-out "${PCA_OUT:-512}"
        --pca-fit-clips "${PCA_FIT:-160}" --backbone "${BACKBONE:-ltx}" --encode-batch "${ENCODE_BATCH:-2}"
        ${SKIP:+--skip-blocks $SKIP} ${INPUT_RES:+--input-res $INPUT_RES})
[[ ${BASE:-0} == 1 ]] || COMMON+=(--lora "$LORA")
[[ -z ${ABLATE:-} ]] || COMMON+=(--ablate "$ABLATE")
if [[ -n ${EXTRA_LORA:-} ]]; then
  [[ -f $EXTRA_LORA ]] || { echo "ERROR: $EXTRA_LORA missing" >&2; exit 1; }
  COMMON+=(--extra-lora "$EXTRA_LORA" --cond-sigma "${COND:-auto}")
fi
if [[ ${FIT:-0} == 1 ]]; then
  exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/glossing_features.py "${COMMON[@]}" --fit-pca
fi
SHARD=${SLURM_ARRAY_TASK_ID:-${SHARD:-0}}
exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/glossing_features.py "${COMMON[@]}" \
  --splits "${SPLITS:-train,val,test}" --subset "${SUBSET:-all}" --caption "${CAPTION:-generic}" \
  --shard "$SHARD" --num-shards "${NSHARDS:-8}" ${LIMIT:+--limit $LIMIT} ${TRAIN_STRIDE:+--train-stride $TRAIN_STRIDE} ${PREFIX_TAIL:+--prefix-tail}
