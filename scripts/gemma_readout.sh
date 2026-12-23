#!/bin/bash
#SBATCH --job-name=gemma-ro
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/gemma_readout/%x-%A_%a.log
# Gemma next-token readout: Gemma query cache (gemma_readout_cache.py) and training (train_gemma_readout.py).
#   cache:  STAGE=windows|anchor NSHARDS=4 sbatch --array=0-3 scripts/gemma_readout.sh;  STAGE=asl|head sbatch ...
#   train:  STAGE=train STORE=<store>/<caption folder> OUT=<run dir> TRAIN_ARGS="..." sbatch scripts/gemma_readout.sh
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-}"
for d in "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "$PWD" "${SLURM_SUBMIT_DIR:-}"; do
  [[ -n "${REPO_ROOT}" || ! -f "${d}/packages/ltx-trainer/scripts/train.py" ]] || REPO_ROOT="${d}"
done
cd "${REPO_ROOT}"
mkdir -p logs/gemma_readout
CACHE=${CACHE:-outputs/readout/gemma_readout/cache_v2}
if [[ ${STAGE} == train ]]; then
  exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/train_gemma_readout.py \
    --cache "$CACHE" --store "${STORE:-outputs/readout/glossing/feats_v1_cleandift/generic}" --out-dir "$OUT" ${TRAIN_ARGS:-}
fi
exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/gemma_readout_cache.py "$STAGE" \
  --out "$CACHE" --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "${NSHARDS:-1}" ${EXTRA:-}
