#!/bin/bash
#SBATCH --job-name=cf-refs-encode
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/encode/cf-refs-%A_%a.log

# Counterfactual reference store (VAE only): every pick of LIST, BOBSL from the f161 windows, YouTube-BSL and BSLDict
# from the 81f mixture, into data/latents/$OUTPUT_NAME/ref_latents.   sbatch scripts/encode_cf_refs_athena.sh
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
cd "${REPO_ROOT}"
mkdir -p logs/encode
export PYTHONPATH="${REPO_ROOT}/packages/ltx-trainer/src:${REPO_ROOT}/packages/ltx-core/src:${REPO_ROOT}/packages/ltx-pipelines/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_CACHE_DIR="${REPO_ROOT}/checkpoints/torchinductor_cache"

SIGNFUSE_REPO="${SIGNFUSE_REPO:-signfuse}"
LIST="${LIST:-outputs/counterfactual_refs/bsl1000_f161/embeddings/counterfactual_refs.json}"
OUTPUT_DIR="${OUTPUT_DIR:-data/latents}"
OUTPUT_NAME="${OUTPUT_NAME:-bsl1000_cfrefs_ltx25}"
CONFIGS="${CONFIGS:-bsl1000_mix_f161.yaml bsl1000_mix.yaml}"
C="${REPO_ROOT}/checkpoints/LTX-2.5"
[[ -f "${LIST}" ]] || { echo "ERROR: no reference list at ${LIST} (run select_refs.py first)" >&2; exit 1; }

for CONF in ${CONFIGS}; do
  .venv/bin/python packages/ltx-trainer/scripts/encode_signfuse.py \
      --data-config "${SIGNFUSE_REPO}/configs/data/${CONF}" \
      --signfuse-src "${SIGNFUSE_REPO}/src" \
      --split train \
      --model-path "${C}/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors" \
      --text-encoder-path "${C}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" \
      --video-vae-path "${C}/vae/ltx-2.5-video-vae-conv-bf16.safetensors" \
      --output-dir "${OUTPUT_DIR}" \
      --output-name "${OUTPUT_NAME}" \
      --references only \
      --reference-list "${LIST}" \
      --cutouts-only \
      --num-workers 4 \
      --num-shards "${SLURM_ARRAY_TASK_COUNT:-1}" \
      --shard-index "${SLURM_ARRAY_TASK_ID:-0}" \
      ${ENCODE_ARGS:-}
done
