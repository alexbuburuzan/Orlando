#!/bin/bash
#SBATCH --job-name=ls-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=8:00:00
#SBATCH --requeue
#SBATCH --output=logs/laststep/gen-%A_%a.log
# Arm C of P-pose-laststep: isolated-sign renders (spec852 shard s0<task>) with every HEADS head read in the loop, then
# REF=1 runs the extra-pass reference + agreement over OUT. Resumable (skips clips with a .pose.pt).
#   HEADS="paper=... new=..." sbatch --array=0-2 scripts/laststep_generate.sh
#   REF=1 sbatch --dependency=afterok:<array> scripts/laststep_generate.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[[ -f packages/ltx-trainer/scripts/train.py ]] || { echo "ERROR: run from the LTX-2.5 repo" >&2; exit 1; }
mkdir -p logs/laststep
OUT=${OUT:-outputs/readout/laststep/gen_spec852}
if [[ ${REF:-0} == 1 ]]; then
  exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/laststep_reference.py "$OUT"
fi
S=$(printf "s%02d" "${SLURM_ARRAY_TASK_ID:-0}")
HEAD_ARGS=()
for h in ${HEADS:?}; do HEAD_ARGS+=(--head "$h"); done
exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/laststep_generate.py \
  --spec "data/geneval1000/final_groups/spec852_${S}.json" "${HEAD_ARGS[@]}" --out "$OUT" \
  --compare-dir "data/geneval1000/an33846/bsl_s2def/${S}/L81"
