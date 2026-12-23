#!/bin/bash
#SBATCH --job-name=readout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/readout-%j.log
# Athena launcher for the readout scripts: sbatch scripts/readout_athena.sh <python script or -m module> [args...]
#   sbatch scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/extract_features.py --config ... --out-dir ...
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-}"
for d in "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "$PWD" "${SLURM_SUBMIT_DIR:-}"; do
  [[ -n "${REPO_ROOT}" || ! -f "${d}/packages/ltx-trainer/scripts/train.py" ]] || REPO_ROOT="${d}"
done
[[ -f "${REPO_ROOT}/packages/ltx-trainer/scripts/train.py" ]] || {
  echo "ERROR: no LTX-2.5 repo at LTX_ROOT='${LTX_ROOT:-}', cwd or submit dir — run from the repo or set LTX_ROOT." >&2; exit 1; }
cd "${REPO_ROOT}"
[[ $# -ge 1 ]] || { echo "ERROR: no command given — usage: $0 <script.py | -m module> [args...]" >&2; exit 1; }
mkdir -p logs

PYTHON="${REPO_ROOT}/.venv/bin/python"
[[ -x "${PYTHON}" ]] || { echo "ERROR: no venv python at ${PYTHON}" >&2; exit 1; }
export LTX_ROOT="${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/packages/ltx-trainer/src:${REPO_ROOT}/packages/ltx-core/src:${REPO_ROOT}/packages/ltx-pipelines/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/checkpoints/torchinductor_cache"
export TMPDIR="${TMPDIR:-$HOME/tmp}"
mkdir -p "${TMPDIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE=offline

echo "[$(date -Is)] host $(hostname) job ${SLURM_JOB_ID:-local} gpu ${CUDA_VISIBLE_DEVICES:-?} cmd: $*"
"${PYTHON}" -c "
from ltx_core.model.transformer.attention import attention_label, automatic_attention
print(f'[attention] unmasked backend: {attention_label(automatic_attention())}')
" || echo "WARNING: attention backend probe failed — continuing." >&2
exec "${PYTHON}" "$@"
