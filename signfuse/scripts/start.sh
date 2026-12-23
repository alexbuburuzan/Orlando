WORK_DIR_SIGNFUSE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # this file lives in <repo>/scripts
export WORK_DIR_SIGNFUSE
export PYTHONPATH="$WORK_DIR_SIGNFUSE/src${PYTHONPATH:+:$PYTHONPATH}"

CONDA_ENV_SIGNFUSE="${CONDA_ENV_SIGNFUSE:-vision}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV_SIGNFUSE"

cd "$WORK_DIR_SIGNFUSE"
