#!/bin/bash
#SBATCH --job-name=shub-gl
#SBATCH --partition=low-prio-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/glossing/shubert-%A_%a.log
# SHuBERT glossing store (shubert_glossing_features.py): WORKERS processes per GPU claim shards; resumes from done masks.
#   sbatch --array=0-11 scripts/shubert_glossing.sh      (STORE overrides the default store)
#   SHUB_ARGS: extra arguments, e.g. "--set-dir data/subsets/glossing_v1_extra3200 --test-subset all --test-shards 4 --only test_shard_000_of_004,..."
set -uo pipefail
cd "${LTX_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PY=checkpoints/envs/shubert/bin/python
export PYTHONPATH=checkpoints/shubert/pylib OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-/tmp}"
STORE=${STORE:-outputs/readout/glossing/feats_native_shubert}
echo "[$(date -Is)] host $(hostname) job ${SLURM_JOB_ID:-local} gpu ${CUDA_VISIBLE_DEVICES:-?}"
for w in $(seq 1 "${WORKERS:-4}"); do
  "$PY" packages/ltx-trainer/scripts/readout/shubert_glossing_features.py --store "$STORE" ${SHUB_ARGS:-} 2>&1 \
    | grep --line-buffered -E "s/window|DONE|Error|Traceback" | sed -u "s/^/[w$w] /" &
  sleep 20
done
wait
