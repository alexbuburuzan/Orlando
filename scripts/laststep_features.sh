#!/bin/bash
#SBATCH --job-name=ls-feats
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=10
#SBATCH --mem=110G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/laststep/feats-%A_%a.log
# Last-distilled-step features (laststep.py, P-pose-laststep) of the glossing_v1 windows into STORE.
#   FIT=1 sbatch scripts/laststep_features.sh                               PCA on 160 train windows
#   sbatch --array=0-7 scripts/laststep_features.sh                         train + val
#   SPLITS=test SUBSET=gloss200 NSHARDS=2 sbatch --array=0-1 scripts/laststep_features.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f packages/ltx-trainer/scripts/train.py ]] || { echo "ERROR: run from the LTX-2.5 repo" >&2; exit 1; }
mkdir -p logs/laststep
STORE=${STORE:-outputs/readout/laststep/feats_b14-47s3}
COMMON=(--set-dir data/subsets/glossing_v1 --store "$STORE" --backbone laststep
        --config packages/ltx-trainer/configs/resolved/generation_step33846.yaml
        --lora checkpoints/ltx/anneal_bslasl_f81/lora_weights_step_33846.safetensors
        --blocks "${BLOCKS:-14,17,20,23,26,29,32,35,38,41,44,47}" --grid 16 --pca-out 1024 --pca-fit-clips 160
        --encode-batch 1)
if [[ ${FIT:-0} == 1 ]]; then
  exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/glossing_features.py "${COMMON[@]}" --fit-pca
fi
exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/glossing_features.py "${COMMON[@]}" \
  --splits "${SPLITS:-train,val}" --subset "${SUBSET:-all}" --shard "${SLURM_ARRAY_TASK_ID:-0}" \
  --num-shards "${NSHARDS:-8}" ${LIMIT:+--limit $LIMIT}
