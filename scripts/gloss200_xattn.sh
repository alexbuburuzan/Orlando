#!/bin/bash
#SBATCH --job-name=g200-xattn
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=12
#SBATCH --mem=110G
#SBATCH --time=14:00:00
#SBATCH --output=logs/readout-%j.log
# Cross-attention map probes on one gloss200 set (xattn_map_probe.py): where the video attends on the caption context.
#   SET=seen|unseen SIGMA=<input noise> COND=<AdaLN sigma, default SIGMA> ENC=25k|vanilla sbatch scripts/gloss200_xattn.sh
#   BLOCKS=20,22,...  ZS_BLOCKS=24,...  EPOCHS=25  NOCAND=1 skips the candidate scoring  LIMIT=<n>: smoke  TAG=<suffix>
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-}"
for d in "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "$PWD" "${SLURM_SUBMIT_DIR:-}"; do
  [[ -n "${REPO_ROOT}" || ! -f "${d}/packages/ltx-trainer/scripts/train.py" ]] || REPO_ROOT="${d}"
done
[[ -f "${REPO_ROOT}/packages/ltx-trainer/scripts/train.py" ]] || { echo "ERROR: no LTX-2.5 repo found" >&2; exit 1; }
cd "${REPO_ROOT}"
SET=${SET:?set SET=seen|unseen}
SIGMA=${SIGMA:?set SIGMA (input noise level)}
COND=${COND:-$SIGMA}
ENC=${ENC:-25k}
SPLIT=data/subsets/gloss200_$SET
LEAF=${LEAF:-data/latents/gloss200_bobsl_512x512_f81_ltx25}
R=${R:-outputs/ltx25_bsl1000_icl_r256_ffn_muon_eb64_lr2e-4_4xb200/run_20260920-125428}
LORA=$R/checkpoints/lora_weights_step_25000.safetensors
[[ -f $SPLIT/vocab.json ]] || { echo "ERROR: $SPLIT missing" >&2; exit 1; }
case $ENC in
  25k)     [[ -f $LORA ]] || { echo "ERROR: $LORA missing" >&2; exit 1; }; ENC_ARGS="--lora $LORA" ;;
  vanilla) ENC_ARGS="" ;;
  *) echo "ERROR: unknown ENC $ENC" >&2; exit 1 ;;
esac
OUT=outputs/readout/probes/gloss200_xattn_${SET}_${ENC}_s${SIGMA}_t${COND}${TAG:-}
CAND=""
[[ ${NOCAND:-0} == 1 ]] || CAND="--candidates"
SMOKE=""
if [[ -n ${LIMIT:-} ]]; then
  SMOKE="--limit-train $LIMIT --limit-val $((LIMIT / 2)) --epochs 2 --warmup-steps 2"; OUT=${OUT}_smoke
fi
mkdir -p logs
bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/xattn_map_probe.py \
  --config $R/training_config.yaml $ENC_ARGS --sigma "$SIGMA" --cond-sigma "$COND" \
  --blocks "${BLOCKS:-20,22,24,26,28,30,32,34,36,38,40}" --zs-blocks "${ZS_BLOCKS:-24,26,28,30,32,34}" \
  --epochs "${EPOCHS:-25}" $CAND \
  --vocab $SPLIT/vocab.json --meta-cache $SPLIT/gloss_meta.json --latent-root $LEAF \
  --train-list $SPLIT/train.txt --val-list $SPLIT/val.txt --seed "${SEED:-0}"${PAIRS:+ --pairs-csv $PAIRS} \
  $SMOKE --out-dir "$OUT"
