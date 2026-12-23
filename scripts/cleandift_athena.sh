#!/bin/bash
#SBATCH --job-name=cleandift
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=14:00:00
#SBATCH --output=logs/readout-%j.log
# CleanDIFT LoRA on the bsl1000-25k model (int8 base), then the student's clean-input feature cache on the hand subset.
#   sbatch scripts/cleandift_athena.sh          STEPS=4 SMOKE=1 for a pre-flight   (repo root, login node)
#   SKIP_TRAIN=1 LIST=<clip list> reuses the saved adapter and only extracts (default list: train_hand_cd + val_hand;
#   $OUT/lists/hand_all.txt = the full train_hand + val_hand).
#   The paper recipe (stratified teacher sigmas, cosine loss, sigma-conditioned projection heads, learned student
#   conditioning; see cleandift_lora.py); the student is extracted on clean latents with --cond-sigma auto.
set -euo pipefail
REPO_ROOT="${LTX_ROOT:-}"
for d in "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)" "$PWD" "${SLURM_SUBMIT_DIR:-}"; do
  [[ -n "${REPO_ROOT}" || ! -f "${d}/packages/ltx-trainer/scripts/train.py" ]] || REPO_ROOT="${d}"
done
[[ -f "${REPO_ROOT}/packages/ltx-trainer/scripts/train.py" ]] || { echo "ERROR: no LTX-2.5 repo found" >&2; exit 1; }
cd "${REPO_ROOT}"
SPLIT=${SPLIT:-data/subsets/hand_readout_v1}
R=${R:-outputs/ltx25_bsl1000_icl_r256_ffn_muon_eb64_lr2e-4_4xb200/run_20260920-125428}
LORA=$R/checkpoints/lora_weights_step_25000.safetensors
LEAF=data/latents/bsl1007_bit_1b-matte_promptv3_512x512_f81_ltx25
STEPS=${STEPS:-1500}
OUT=${OUT:-outputs/readout/cleandift/bsl1000_25k_r${RANK:-64}_paper${STEPS}${SMOKE:+_smoke}}
[[ -f $LORA && -f $SPLIT/cleandift_train.txt ]] || { echo "ERROR: LoRA or split missing" >&2; exit 1; }
TRAIN="packages/ltx-trainer/scripts/readout/cleandift_lora.py --config $R/training_config.yaml --lora $LORA --latent-root $LEAF \
  --train-list $SPLIT/cleandift_train.txt --heldout-list $SPLIT/cleandift_heldout.txt --blocks ${BLOCKS:-24,28,32,36} \
  --sigma-bins ${BINS:-3} --heads-depth ${HEADS_DEPTH:-3} --heads-expansion ${HEADS_EXP:-0.25} --student-sigma ${STUDENT_SIGMA:-0.26} \
  --rank ${RANK:-64} --alpha ${RANK:-64} --lr ${LR:-1e-4} --steps $STEPS --accum ${ACCUM:-2} --eval-every ${EVAL_EVERY:-250} \
  --save-every ${SAVE_EVERY:-250} --out-dir $OUT"
LISTS=$OUT/lists; mkdir -p $LISTS
cut -f1 $SPLIT/train_hand_cd.txt $SPLIT/val_hand.txt | sort -u > $LISTS/cd_all.txt
cut -f1 $SPLIT/train_hand.txt $SPLIT/val_hand.txt | sort -u > $LISTS/hand_all.txt
CDLIST=${LIST:-$LISTS/cd_all.txt}
if [[ -n ${SMOKE:-} ]]; then head -3 $LISTS/cd_all.txt > $LISTS/cd_smoke.txt; CDLIST=$LISTS/cd_smoke.txt; fi
EXTRACT="packages/ltx-trainer/scripts/readout/extract_features.py --config $R/training_config.yaml --lora $LORA --extra-lora $OUT/clean_lora.safetensors \
  --latent-root $LEAF --layers 28,32 --sigmas 0 --caption-cache outputs/readout/caption_generic.pt --no-keyframe --quantization int8-quanto \
  --skip-existing --num-workers 4 --clip-list $CDLIST --out-dir ${OUT}_feats_s0 --pool none --also-grid4 --cond-sigma auto"
if [[ ${1:-} == --dry-run ]]; then echo "DRY: $TRAIN"; echo "DRY: $EXTRACT"; exit 0; fi
if [[ ${SKIP_TRAIN:-0} != 1 ]]; then
  [[ ! -f $OUT/clean_lora.safetensors ]] || { echo "ERROR: $OUT already has an adapter (SKIP_TRAIN=1 or a new OUT)" >&2; exit 1; }
  bash scripts/readout_athena.sh $TRAIN
fi
[[ -f $OUT/clean_lora.safetensors ]] || { echo "ERROR: no adapter at $OUT" >&2; exit 1; }
bash scripts/readout_athena.sh $EXTRACT
echo CLEANDIFT_DONE
