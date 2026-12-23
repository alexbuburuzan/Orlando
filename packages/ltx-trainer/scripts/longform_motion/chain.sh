#!/bin/bash
# Long-form smoothness chain on athena (login node): splice -> NLF + WiLoR tracks -> V-JEPA 2.1 windows -> scores.
# DEP=<jobid> waits for the single-sign renders; STEPS="splice track vjepa score" picks stages.
set -euo pipefail
LTX=$PWD; S=$LTX/packages/ltx-trainer/scripts/longform_motion
O=data/longform_motion; P=$LTX/outputs/length_probe/phase1_s25846
PYP=$LTX/packages/ltx-trainer/src:$LTX/packages/ltx-core/src:$LTX/packages/ltx-pipelines/src
LTXPY="cd $LTX && export PYTHONPATH=$PYP PYTHONUNBUFFERED=1 && .venv/bin/python"
VIS=python; TRACK=$HOME/tmp/crop_realism/track.py
REAL=data/crop_realism/tracks; FEATS=data/decoder_ft/eval_25k/feats
STEPS=${STEPS:-splice track vjepa score}; NT=${NT:-6}
GPU="--partition=low-prio-gpu --qos=normal --requeue --exclude=c2-g4-16,c2-g4-17,c2-g8-08 --gres=gpu:1 --cpus-per-task=8"
mkdir -p $O/logs $O/motion/win $O/vjepa
sb() { sbatch --parsable --output="$O/logs/%x-%A_%a.log" "$@"; }
# set name, long-form dir, single-sign dir, clip-name pattern
SETS=${SETS:-"win601:$P/win601:$O/single601:* e2e_g0:$P/t2g_e2e:$P/t2g_e2e_single:* e2e_g6:$P/t2g_e2e_gaps:$P/t2g_e2e_single:*_g6_*"}
MODES="cut xfade rife"
dep() { [[ -n "${1:-}" ]] && echo "-d afterok:$1" || true; }
last=${DEP:-}

if [[ " $STEPS " == *" splice "* ]]; then
  cmd=""
  for s in $SETS; do IFS=: read -r n seq one pat <<< "$s"
    cmd+="$LTXPY $S/splice.py --seq $seq --single $one --out $O/splice/$n --match '$pat' --modes $MODES && "; done
  last=$(sb -J lfm-splice $(dep "$last") $GPU --mem 48G -t 02:00:00 --wrap="${cmd}echo done")
  SPLICE_DONE=$last; echo "splice $last"
fi

if [[ " $STEPS " == *" track "* ]]; then
  tag=$(echo "$SETS" | tr ' ' '\n' | cut -d: -f1 | paste -sd_)
  lst="python3 $S/make_track_list.py '$SETS' '$MODES' $O $O/track_list_$tag.txt"
  last=$(sb -J lfm-track $(dep "$last") --array=0-$((NT - 1)) $GPU --mem 48G -t 04:00:00 \
    --wrap="$lst && nvidia-smi --query-gpu=name --format=csv,noheader && $VIS $TRACK --list $O/track_list_$tag.txt --out $O/tracks --shard \$SLURM_ARRAY_TASK_ID/$NT")
  echo "track $last"
fi

if [[ " $STEPS " == *" vjepa "* ]]; then
  cmd=""
  for s in $SETS; do IFS=: read -r n seq one pat <<< "$s"
    cmd+="$LTXPY $S/vjepa_windows.py extract --spec $seq/spec.json --videos $seq --match '$pat' --out $O/vjepa/windowed__$n.npz && "
    for m in $MODES; do
      cmd+="$LTXPY $S/vjepa_windows.py extract --spec $seq/spec.json --videos $O/splice/$n/$m --match '$pat' --out $O/vjepa/${m}__$n.npz && "
    done
  done
  vj=$(sb -J lfm-vjepa $(dep "${SPLICE_DONE:-$last}") $GPU --mem 48G -t 03:00:00 --wrap="${cmd}echo done")
  echo "vjepa $vj"
fi

if [[ " $STEPS " == *" score "* ]]; then
  cmd="$LTXPY $S/motion.py windows --tracks $REAL/realA --real data/subsets/glossing_v1/test.jsonl --arm real --out $O/motion/win/real__A.json && "
  cmd+="$LTXPY $S/motion.py windows --tracks $REAL/realB --real data/subsets/glossing_v1/test.jsonl --arm real --out $O/motion/win/real__B.json && "
  for s in $SETS; do IFS=: read -r n seq one pat <<< "$s"
    for m in windowed $MODES; do
      cmd+="$LTXPY $S/motion.py windows --tracks $O/tracks/$m/$n --spec $seq/spec.json --match '$pat' --arm $m --out $O/motion/win/${m}__$n.json && "
    done
    cmd+="$LTXPY $S/motion.py score --arms $O/motion/win/real__*.json $O/motion/win/*__$n.json --out $O/motion/score_$n.json > $O/motion/score_$n.log && "
    cmd+="$LTXPY $S/vjepa_windows.py score --ref $FEATS/real_A.npz --floor $FEATS/real_B.npz --arms $O/vjepa/*__$n.npz --out $O/vjepa/score_$n.json > $O/vjepa/score_$n.log && "
  done
  cmd+="$LTXPY $S/motion.py score --arms $O/motion/win/*.json --out $O/motion/score_all.json > $O/motion/score_all.log && "
  cmd+="$LTXPY $S/vjepa_windows.py score --ref $FEATS/real_A.npz --floor $FEATS/real_B.npz --arms $O/vjepa/*__*.npz --out $O/vjepa/score_all.json > $O/vjepa/score_all.log"
  deps=$last; [[ -n "${vj:-${VJ_DEP:-}}" ]] && deps="$deps:${vj:-$VJ_DEP}"
  sc=$(sb -J lfm-score $(dep "$deps") -p compute -c 8 --mem 32G -t 01:00:00 --wrap="$cmd")
  echo "score $sc"
fi
