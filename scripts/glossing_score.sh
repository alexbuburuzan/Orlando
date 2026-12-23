#!/bin/bash
#SBATCH --job-name=gl-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --requeue
#SBATCH --output=logs/glossing/score-%j.log
# Free-decoding mAP + group scores (glossing_map.py, glossing_groups.py) of native decoder run dirs, e.g. the
# scoring-only copies on the extra-3200 test set:
#   RUNS="outputs/readout/native/cdprune_x3200 outputs/readout/native/vae_x3200" sbatch scripts/glossing_score.sh
set -euo pipefail
cd "${LTX_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
for r in ${RUNS:?}; do
  bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/glossing_map.py "$r" --batch-size "${BS:-4}"
  bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/glossing_groups.py "$r" --batch-size "${BS:-4}"
done
echo GLOSSING_SCORE_DONE
