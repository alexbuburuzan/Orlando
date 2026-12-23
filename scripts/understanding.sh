#!/bin/bash
# The paper's understanding results (Tab. 4, Appendix E) step by step; docs/understanding.md explains each one.
#   bash scripts/understanding.sh rescore                 CPU, 10 minutes: Tab. 4 and App. E from our saved outputs
#   bash scripts/understanding.sh cutouts [SET]           GPU: BOBSL windows -> signer cut-outs (SET: tab4_test, glossing_train_val, gloss200)
#   bash scripts/understanding.sh features <BACKBONE>     GPU: frozen features of the 3,200 test clips
#   bash scripts/understanding.sh score <BACKBONE>        GPU: released decoder on those features -> mAP, F1, hit rate
#   bash scripts/understanding.sh features-train <BACKBONE> ; bash scripts/understanding.sh train <BACKBONE>    retrain the decoder
#   bash scripts/understanding.sh probe <seen|unseen>     GPU: App. E sign classification, 4 probe seeds
# BACKBONE: orlando | full48 | base | vjepa21 | vae   | shubert (its features: scripts/shubert_glossing.sh)
# Split a GPU step over machines with SHARD=i NSHARDS=n; finished work is skipped, so a stopped step resumes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."; export LTX_ROOT=$PWD
STEP=${1:?step}; ARG=${2:-}
PY=.venv/bin/python; READ=packages/ltx-trainer/scripts/readout; W=${WEIGHTS:-checkpoints/orlando}
export SHARD=${SHARD:-0} NSHARDS=${NSHARDS:-1}
export PYTHONPATH=packages/ltx-trainer/src:packages/ltx-core/src:packages/ltx-pipelines/src:signfuse/src${PYTHONPATH:+:$PYTHONPATH}
export LORA=$W/readout/generator/orlando_readout_v1.0.safetensors CONFIG=$W/readout/generator/training_config.yaml

backbone() {  # sets RUN (folder of the outputs), DEC (folder of our decoder in the weights) and the feature settings of its row
  export SET=${SET:-data/subsets/glossing_v1} GRID=16 PCA_OUT=1024 INPUT_RES=384
  case "$ARG" in
    orlando) RUN=cdprune DEC=orlando; export BLOCKS=0-4,18-36 SKIP=5-17 EXTRA_LORA=$W/readout/cleandift/pruned/clean_lora.safetensors ;;
    full48)  RUN=full48 DEC=orlando_48_blocks;  export BLOCKS=0-47 ;;
    base)    RUN=full48_base DEC=ltx_48_blocks; export BLOCKS=0-47 BASE=1 ;;
    vjepa21) RUN=vjepa21 DEC=baseline_vjepa21; export BACKBONE=vjepa21; unset GRID PCA_OUT INPUT_RES ;;
    vae)     RUN=vae DEC=baseline_ltx_vae; export BACKBONE=vae; unset GRID PCA_OUT ;;
    shubert) RUN=shubert DEC=baseline_shubert; [[ $STEP != features* ]] || { echo "SHuBERT features: scripts/shubert_glossing.sh" >&2; exit 1; } ;;
    *) echo "BACKBONE: orlando | full48 | base | vjepa21 | vae | shubert" >&2; exit 1 ;;
  esac
  export STORE=outputs/readout/glossing/feats_native_$RUN
  mkdir -p "$STORE"
  if [[ -f $W/readout/decoders/$DEC/pca.pt && ! -f $STORE/pca.pt ]]; then cp "$W/readout/decoders/$DEC/pca.pt" "$STORE/"; fi
}

need_cutouts() {  # <splits> <gloss200 | all>: stop if a clip has no cut-out (the feature step would store a blank and mark it done)
  $PY - "$SET" "$1" "$2" <<'PYEOF'
import json, sys
from ltx_trainer.readout.sources import find_cutout
rows = [json.loads(l) for s in sys.argv[2].split(",") for l in open(f"{sys.argv[1]}/{s}.jsonl")]
paths = [r["path"] for r in rows if sys.argv[3] == "all" or "gloss200" in r]
missing = [p for p in paths if find_cutout(p) is None]
if missing:
    sys.exit(f"{len(missing)} of {len(paths)} clips have no cut-out (first: {missing[0]}): run `cutouts` until all are there")
print(f"{len(paths)} cut-outs found")
PYEOF
}

case "$STEP" in
  rescore)
    for run in vae vjepa21 shubert cdprune full48 full48_base; do
      [[ -f outputs/readout/native/$run/map_scores.npz ]] || continue
      echo "== $run"; $PY readout_eval/pooled_groups.py $run; $PY readout_eval/pr.py $run
      [[ ! -f outputs/readout/native/$run/free_states.pt ]] || $PY readout_eval/free_ret.py $run
    done
    $PY readout_eval/build_groups.py && $PY readout_eval/score_seeds.py outputs/readout/probes ;;
  cutouts)
    CSV=data/subsets/readout_windows/${ARG:-tab4_test}.csv
    WORK_DIR_SIGNFUSE=$PWD/signfuse PYTHONPATH= $PY signfuse/readout_v1/scripts/preview_preprocessing.py --num-clips 1000000 \
      --config signfuse/readout_v1/configs/data/readout_bobsl.yaml --shard "$SHARD/$NSHARDS" \
      "window.csv=$CSV" "spottings_csv=${CSV#data/}" ;;
  features) backbone; need_cutouts test gloss200; SPLITS=test SUBSET=gloss200 bash scripts/glossing_features.sh ;;
  features-train)
    backbone; need_cutouts train,val all
    if [[ -z ${BACKBONE:-} && ! -f $STORE/pca.pt ]]; then FIT=1 bash scripts/glossing_features.sh; fi
    SPLITS=train,val bash scripts/glossing_features.sh ;;
  train)
    backbone
    STORE=$STORE OUT=${OUT:-outputs/readout/native/${RUN}_retrained} bash scripts/native_readouts.sh ;;
  score)  # into <folder>_rerun, so our saved outputs stay as downloaded
    backbone; R=${RUN_DIR:-outputs/readout/native/${RUN}_rerun}
    if [[ ! -f $R/models.pt ]]; then
      mkdir -p "$R"; cp "$W/readout/decoders/$DEC/args.json" "outputs/readout/native/$RUN/predictions.jsonl" "$R/"
      cp "$W/readout/decoders/$DEC/decoder.pt" "$R/models.pt"
    fi
    $PY $READ/glossing_map.py "$R" --batch-size 4; $PY $READ/glossing_groups.py "$R"
    $PY $READ/glossing_native_retrieval.py "$R"; $PY $READ/glossing_free_states.py "$R"
    $PY readout_eval/pooled_groups.py "$R"; $PY readout_eval/pr.py "$R"; $PY readout_eval/free_ret.py "$R" ;;
  probe)
    SET=${ARG:?seen or unseen} R=$W/readout/generator ENC=25k SIGMA=0 COND=0.5 TAPS=out NOCAND=1 MIX_LR_MULT=50 MIX_INIT=28-34 \
      PROBE_SEEDS=${PROBE_SEEDS:-0,1,2,3} DROP_CACHE=1 TAG=${TAG:-_rerun_seeds4} bash scripts/gloss200_blocks.sh ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
