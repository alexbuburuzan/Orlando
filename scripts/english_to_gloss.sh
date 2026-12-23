#!/bin/bash
# English -> timed glosses -> a spec for inference/orlando.py (Appendix A). It needs label files that are not in this
# release: docs/english_to_gloss.md lists them and where they go.
#   bash scripts/english_to_gloss.sh <bsl|asl> tables               once per language, CPU, about 5 minutes
#   bash scripts/english_to_gloss.sh <bsl|asl> sentences.txt OUT    one English sentence per line -> OUT/spec.json, OUT/clips/
#   bash scripts/english_to_gloss.sh <bsl|asl> test OUT             the test sentences of Tab. 1
# IMAGES="a.png b.png" sets the reference images. A finished step is skipped, so a stopped run resumes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ ${1:-} == bsl || ${1:-} == asl ]] && [[ ${2:-} == tables || -n ${3:-} ]] || { sed -n '2,8p' "$0"; exit 1; }
LANGUAGE=$1; IN=$2; PY=${PY:-.venv/bin/python}; T=scripts/t2g; D=${T2G_DATA:-data/t2g}/$LANGUAGE; TAB=$D/tables
read -ra IMAGES <<< "${IMAGES:-$(echo examples/signers/*.jpeg)}"

need() { for f in "$@"; do [[ -e $f ]] || { echo "missing: $f (docs/english_to_gloss.md)" >&2; exit 1; }; done; }
step() { local out=$1; shift; [[ -s $out ]] || { echo "== $out"; "$@"; }; }

if [[ $IN == tables ]]; then
  if [[ $LANGUAGE == bsl ]]; then
    need "$D"/{groups.json,subtitles.pkl,spottings.csv,windows.csv,cslr2}
    step "$TAB/signmatch_word_median.json" $PY $T/t2g_tables.py
    step "$TAB/group_usage.json" $PY $T/t2g_usage.py --out "$TAB/group_usage.json"
    step "$TAB/subcooc.json" $PY $T/t2g_subcooc.py --out "$TAB/subcooc.json"
  else
    need "$D"/{groups.json,captions,spottings.csv,spottings_dedup.csv,windows.csv,index/segment_frames.json}
    step "$TAB/durations.json" $PY $T/asl_tables.py
  fi
  exit
fi

mkdir -p "$3"; OUT=$(realpath "$3")
[[ $IN == test ]] || need "$IN"
if [[ $LANGUAGE == bsl ]]; then
  need "$D"/{dictionary.csv,dictionary_videos} "$TAB"/{signmatch_word_median,group_usage,subcooc}.json
  EVERY=(); FROM=(--sentences "$IN"); [[ $IN != test ]] || { EVERY=(--every-subtitle); FROM=(); }
  step "$OUT/outputs.jsonl" $PY $T/t2g_finetune.py --mode icl "${FROM[@]}" --out "$OUT"
  $PY $T/t2g_semantic.py --glosses "$OUT/outputs.jsonl" --update
  step "$OUT/picks/no_candidates_0of1.json" $PY $T/t2g_pick.py --mode test --glosses "$OUT/outputs.jsonl" --out "$OUT/picks"
  step "$OUT/schedule.jsonl" $PY $T/t2g_schedule.py "$OUT/outputs.jsonl" --picks "$OUT/picks" --out "$OUT/schedule.jsonl"
  step "$OUT/clips.json" $PY $T/t2g_clips.py "$OUT/schedule.jsonl" --out "$OUT" "${EVERY[@]}"
  SPOTS=$OUT/clip_windows.csv
else
  need "$D"/{dictionary.csv,dictionary_spans.json,dictionary_videos} "$TAB/durations.json"
  EVERY=(); [[ $IN != test ]] || { IN=$D/how2sign_test.json; need "$IN"; }
  step "$OUT/glosses.json" $PY $T/asl_translate.py "$IN" --out "$OUT/glosses.json"
  step "$OUT/schedule.jsonl" $PY $T/asl_choose.py "$OUT/glosses.json" --out "$OUT/schedule.jsonl"
  step "$OUT/clips.json" $PY $T/asl_clips.py "$OUT/schedule.jsonl" --out "$OUT"
  SPOTS=$OUT/clip_spottings.csv
fi

# in-context clips: cut the signer out of each window, then encode (docs/preprocessing.md)
export WORK_DIR_SIGNFUSE=$PWD/signfuse
CONFIG=signfuse/configs/data/english_to_gloss_$LANGUAGE.yaml
if (( $(wc -l < "$SPOTS") > 1 )); then
  need "$D/videos"
  [[ $LANGUAGE == bsl ]] || step "$OUT/clip_windows.csv" $PY signfuse/scripts/select_windows.py --data-config "$CONFIG" --all-units --max-spots 1 \
    --out "$OUT/clip_windows.csv" --override "spottings_csv=$SPOTS"
  $PY signfuse/scripts/preview_preprocessing.py --config "$CONFIG" --num-clips 1000000 --no-signmatch --no-alpha --out "$OUT/cutouts" \
    "window.csv=$OUT/clip_windows.csv" "spottings_csv=$SPOTS"
fi
$PY $T/t2g_encode_clips.py "$OUT" --language "$LANGUAGE" --cutouts "$OUT/cutouts" --out "$OUT/clips"
$PY $T/t2g_specs.py "$OUT/schedule.jsonl" --language "$LANGUAGE" --clips "$OUT/clips" --cond-image "${IMAGES[@]}" "${EVERY[@]}" --out "$OUT/spec.json"
echo "next: python inference/orlando.py long_form --spec $OUT/spec.json --ref-root $OUT/clips --out $OUT/videos -- --prompt-chunk 2"
