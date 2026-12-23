#!/bin/bash
#SBATCH --job-name=face-prepass
#SBATCH --partition=low-prio-gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=c2-g8-01,c2-g4-26
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/faces/%x-%A_%a.log
# InsightFace pre-pass, PROCS processes sharing this task's GPU, one shard each (SHARD_DENOM x PROCS shards; resumable).
#   CONFIG=configs/data/asl1000_f161.yaml sbatch --array=0-7 scripts/face_prepass.slurm
# Any GPU CUDA 13 onnxruntime runs on (not the V100s, c2-g8-01; the Blackwell node is untested). Split one pass
# over partitions with a fixed SHARD_DENOM: SHARD_DENOM=24 sbatch --partition=gpu --array=0-11, then --array=12-23.
# FACE_PY: the insightface venv (civo: data/envs/insightface). FACE_ARGS go to every process (e.g. "--clip-ids FILE", "--from-cutout data/cutouts_f161").
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PROCS=${PROCS:-3}
N=$(( ${SHARD_DENOM:-${SLURM_ARRAY_TASK_COUNT:-1}} * PROCS ))
for j in $(seq 0 $((PROCS - 1))); do
  PYTHONPATH=src "${FACE_PY:-python}" scripts/face_prepass.py --config "${CONFIG}" \
      --shard $(( ${SLURM_ARRAY_TASK_ID:-0} * PROCS + j )) "$N" --workers "${WORKERS:-3}" ${FACE_ARGS:-} &
done
wait
