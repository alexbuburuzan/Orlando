#!/bin/bash
#SBATCH --job-name=g200-blocks
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=16:00:00
#SBATCH --output=logs/readout-%j.log
# Every DiT block and the text cross-attention taps probed at once on one gloss200 set (block_sweep_probe.py):
# per-block probes, all-block probes, and the zero-shot caption-key test.
#   SET=seen|unseen SIGMA=<input noise> COND=<AdaLN sigma, default SIGMA> ENC=25k|vanilla|cleandift sbatch scripts/gloss200_blocks.sh
#   TAPS=out,xq,xo  BLOCKS=0-47  PCA_OUT=512 PCA_TAP=256  EPOCHS=25  NOCAND=1 skips the candidate test
#   LIMIT=<n>: smoke run (n train / n/2 val clips, 2 epochs, PCA on n clips).  TAG=<suffix> on the output dir.
#   MIX_LR_MULT=50 MIX_INIT=28-34 add the *_fast / *_init block-mix variants.
#   BASE=distilled: the 8-step distilled transformer instead of the dev one the LoRA was trained on -> *_distilled.
#   SKIP=5-17: pruned DiT (identities, not read); MIX_UPTO=36,42 adds early-exit mixes over the read blocks <= u.
#   Encode checkpoints every CACHE_EVERY (400) clips in data/g200_cache/<out dir name>: a
#   preempted / requeued job resumes from them (block_sweep_probe.py --cache-dir / --no-cache).
#   PROBE_SEEDS=0,1,2: the probes trained once per seed on the same features (<out>/seed<k>/); DROP_CACHE=1 deletes
#   the checkpoints after the probes.
#   MIX_ONLY=1: train only the all-block mix_norm_fast (MIX_LR_MULT defaults to 50) and *_init if MIX_INIT is set;
#   no per-block, subset or attend probes. Use with TAPS=out NOCAND=1.
#   ENC=cleandift: the window CleanDIFT adapter on the 25k LoRA, SIGMA=0, COND defaults to its learned student sigma.
#   INPUT=raw: the window's raw source frames (no BiT, no matte; 4 latents) -> out dir *_inraw. With ENC=cleandift
#   WIN=outputs/readout/cleandift/bsl1000_25k_r64_win1500_raw2cut: the raw-to-cutout adapter.
#   ENC=vjepa21: V-JEPA 2.1 ViT-L/16 384 (VJEPA_MODEL=<hub entry>), all 24 blocks, same grid / PCA / probes; sbatch --mem=80G.
#   CAPTION=true|wrong|empty: the training caption with the clip's own / a random other gloss word, or "" (default generic).
#   GRID=16: every token (no grid4 pooling), PCA_OUT=1024 by default, features memmapped on the node's local NVMe
#   (STORE=<dir> overrides; ~1.3 TB for the 48 `out` blocks of a 6.6k-clip set, so TAPS=out), PCA fit on PCA_FIT=40
#   clips, micro-batch MICRO=8; out dir *_g16_pca1024.
#   RAM: ~90G features for a 6.6k-clip set at the default PCA widths, plus a ~25G buffer while the PCA is fit.
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-}"
for d in "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "$PWD" "${SLURM_SUBMIT_DIR:-}"; do
  [[ -n "${REPO_ROOT}" || ! -f "${d}/packages/ltx-trainer/scripts/train.py" ]] || REPO_ROOT="${d}"
done
[[ -f "${REPO_ROOT}/packages/ltx-trainer/scripts/train.py" ]] || { echo "ERROR: no LTX-2.5 repo found" >&2; exit 1; }
cd "${REPO_ROOT}"
SET=${SET:?set SET=seen|unseen}
ENC=${ENC:-25k}
[[ $ENC == vjepa21 ]] && SIGMA=${SIGMA:-0} && COND=${COND:-0} && BLOCKS=${BLOCKS:-0-23} && TAPS=${TAPS:-out} && NOCAND=1
SIGMA=${SIGMA:?set SIGMA (input noise level)}
[[ $ENC == cleandift ]] && COND=${COND:-auto} || COND=${COND:-$SIGMA}
COND_ARG="--cond-sigma $COND"; [[ $COND == auto ]] && COND_ARG=""
WIN=${WIN:-outputs/readout/cleandift/bsl1000_25k_r64_win1500}
SPLIT=data/subsets/gloss200_$SET
LEAF=${LEAF:-data/latents/gloss200_bobsl_512x512_f81_ltx25}
R=${R:-outputs/ltx25_bsl1000_icl_r256_ffn_muon_eb64_lr2e-4_4xb200/run_20260920-125428}
LORA=${LORA:-$R/checkpoints/lora_weights_step_25000.safetensors}  # LORA=outputs/readout/cleandift/zero_lora_r256.safetensors: base LTX (identity adapter)
[[ -f $SPLIT/vocab.json ]] || { echo "ERROR: $SPLIT missing" >&2; exit 1; }
case $ENC in
  25k)     [[ -f $LORA ]] || { echo "ERROR: $LORA missing" >&2; exit 1; }; ENC_ARGS="--lora $LORA" ;;
  vanilla) ENC_ARGS="" ;;
  cleandift) [[ -f $LORA && -f $WIN/clean_lora.safetensors ]] || { echo "ERROR: $LORA or $WIN missing" >&2; exit 1; }
             ENC_ARGS="--lora $LORA --extra-lora $WIN/clean_lora.safetensors" ;;
  vjepa21) ENC_ARGS="--backbone vjepa21 --vjepa21-model ${VJEPA_MODEL:-vjepa2_1_vit_large_384}" ;;
  *) echo "ERROR: unknown ENC $ENC" >&2; exit 1 ;;
esac
CAPTION=${CAPTION:-generic}
GRID=${GRID:-4}
STORE_ARG=""
if [[ $GRID != 4 ]]; then
  PCA_OUT=${PCA_OUT:-1024}; PCA_FIT=${PCA_FIT:-40}; MICRO=${MICRO:-8}; TAPS=${TAPS:-out}
  STORE=${STORE:-${TMPDIR:-/tmp}/g200_blocks_${SLURM_JOB_ID:-$$}}
  mkdir -p "$STORE"; trap 'rm -rf "$STORE"' EXIT
  NEED=$(( ($(wc -l < data/subsets/gloss200_$SET/train.txt) + $(wc -l < data/subsets/gloss200_$SET/val.txt)) \
          * 48 * 8 * GRID * GRID * ${PCA_OUT} * 2 / 1024 / 1024 / 1024 + 20 ))
  AVAIL=$(( $(df --output=avail -B1 "$STORE" | tail -1) / 1024 / 1024 / 1024 ))
  [[ -n ${LIMIT:-} || $AVAIL -ge $NEED ]] || { echo "ERROR: $STORE has ${AVAIL}G free, need ${NEED}G" >&2; exit 1; }
  echo "feature store $STORE (${AVAIL}G free, ~${NEED}G needed)"
  STORE_ARG="--store-dir $STORE"
fi
OUT=outputs/readout/probes/gloss200_blocks_${SET}_${ENC_NAME:-$ENC}_s${SIGMA}_t${COND}  # ENC_NAME=p1s25846: another LoRA (R=, LORA=)
[[ $ENC == vjepa21 ]] && OUT=outputs/readout/probes/gloss200_blocks_${SET}_${ENC}${VJEPA_MODEL:+_$VJEPA_MODEL}
[[ $GRID == 4 ]] || OUT=${OUT}_g${GRID}_pca${PCA_OUT}
INPUT=${INPUT:-cutout}
[[ $INPUT == cutout ]] || OUT=${OUT}_in${INPUT}
if [[ ${BASE:-dev} == distilled ]]; then  # the 8-step transformer eval.py samples with, under the same LoRA
  export READOUT_MODEL_PATH=checkpoints/LTX-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors
  OUT=${OUT}_distilled
fi
OUT=${OUT}${TAG:-}
[[ $CAPTION == generic ]] || OUT=${OUT}_cap${CAPTION}
CAND=""
[[ ${NOCAND:-0} == 1 ]] || CAND="--candidates"
MIXONLY=""
[[ ${MIX_ONLY:-0} == 1 ]] && { MIXONLY="--mix-only"; MIX_LR_MULT=${MIX_LR_MULT:-50}; }
SMOKE=""
if [[ -n ${LIMIT:-} ]]; then
  SMOKE="--limit-train $LIMIT --limit-val $((LIMIT / 2)) --epochs 2 --warmup-steps 2 --pca-fit-clips $LIMIT"; OUT=${OUT}_smoke
fi
mkdir -p logs
bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/block_sweep_probe.py \
  --config $R/training_config.yaml $ENC_ARGS --sigma "$SIGMA" $COND_ARG --input "$INPUT" \
  --blocks "${BLOCKS:-0-47}" --taps "${TAPS:-out,xq,xo}" --pca-out "${PCA_OUT:-512}" --pca-tap "${PCA_TAP:-256}" \
  --grid "$GRID" --pca-fit-clips "${PCA_FIT:-160}" --micro-batch "${MICRO:-16}" $STORE_ARG \
  --epochs "${EPOCHS:-25}" $CAND --mix-lr-mult "${MIX_LR_MULT:-1}" --mix-init "${MIX_INIT:-}" --caption-mode "$CAPTION" $MIXONLY \
  --vocab $SPLIT/vocab.json --meta-cache $SPLIT/gloss_meta.json --latent-root $LEAF \
  --train-list $SPLIT/train.txt --val-list $SPLIT/val.txt --seed "${SEED:-0}"${PAIRS:+ --pairs-csv $PAIRS} \
  ${SKIP:+--skip-blocks $SKIP} ${MIX_UPTO:+--mix-upto $MIX_UPTO} ${CACHE_EVERY:+--cache-every $CACHE_EVERY} ${PROBE_SEEDS:+--probe-seeds $PROBE_SEEDS} ${DROP_CACHE:+--drop-cache} $SMOKE --out-dir "$OUT"
