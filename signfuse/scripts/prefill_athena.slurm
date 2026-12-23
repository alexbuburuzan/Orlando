#!/bin/bash
#SBATCH --job-name=prefill
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-7
#SBATCH --output=outputs/slurm/prefill-athena-%A_%a.log

# Cutout prefill on athena, one GPU per array task: CONFIG=configs/data/<cfg>.yaml sbatch --array=0-7 scripts/prefill_athena.slurm
# Cached clips are skipped, so resubmit until the cache is full. SHARD_DENOM must stay equal to the array size.
# PROCS processes share the task's GPU, one shard each; PREFILL_ARGS go to every one (e.g. "--out DIR --persist video cutout.faces=...").
# CLAIMS=DIR SHARDS=N: every process claims shards from DIR until none is left (scripts/preview_preprocessing.py
# --claims), so arrays on gpu and low-prio-gpu drain one pool (submit the second with
# --partition=low-prio-gpu --requeue) and a preempted task's shard is retaken; SHARD_DENOM is then unused.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-signfuse}" || exit 1
V="../.venv/bin/python"
CONFIG="${CONFIG:?set CONFIG=configs/data/<cfg>.yaml}"
SHARD_DENOM="${SHARD_DENOM:-${SLURM_ARRAY_TASK_COUNT:-8}}"
PROCS="${PROCS:-1}"
pids=()
for j in $(seq 0 $((PROCS - 1))); do
  if [ -n "${CLAIMS:-}" ]; then
    split=(--claims "$CLAIMS" --shards "${SHARDS:?set SHARDS with CLAIMS}")
  else
    split=(--shard "$(( ${SLURM_ARRAY_TASK_ID:-0} * PROCS + j ))/$(( SHARD_DENOM * PROCS ))")
  fi
  # shellcheck disable=SC2086
  stdbuf -oL "$V" scripts/preview_preprocessing.py --config "$CONFIG" --num-clips 400000 "${split[@]}" ${PREFILL_ARGS:-} &
  pids+=($!)
  sleep 5  # staggered: the processes list the claims one after another
done
wait "${pids[@]}"
