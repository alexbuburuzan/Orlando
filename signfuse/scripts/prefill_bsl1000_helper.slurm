#!/bin/bash
#SBATCH --job-name=prefill-bsl1000-helper
#SBATCH --account=vgg
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=outputs/slurm/prefill-bsl1000-helper-%j.log
# Runs the SHARDS list (I/N, finer than the main array) in sequence; cached clips are skipped, so
# sub-shards of a shard another job is still cutting only pick up its uncached tail.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-signfuse}"
V="../.venv/bin/python"
for s in ${SHARDS:?}; do
    echo "[helper] $(date -Is) shard $s"
    $V scripts/preview_preprocessing.py --config "${CONFIG:-configs/data/bsl1000_mix.yaml}" \
        --num-clips 200000 --shard "$s" ${SKIP_IDS:+--skip-ids "$SKIP_IDS"}
    echo "[helper] $(date -Is) shard $s exited $?"
done
