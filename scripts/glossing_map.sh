#!/bin/bash
#SBATCH --job-name=gl-map
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=logs/glossing/map-%j.log
# Free-decoding mAP of native glossing decoders: sbatch scripts/glossing_map.sh <run dir> ...
set -euo pipefail
cd "${LTX_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PYTHONPATH=$PWD/packages/ltx-trainer/src:$PWD/packages/ltx-core/src:$PWD/packages/ltx-pipelines/src TMPDIR=${TMPDIR:-/tmp}
.venv/bin/python packages/ltx-trainer/scripts/readout/glossing_map.py "$@"
