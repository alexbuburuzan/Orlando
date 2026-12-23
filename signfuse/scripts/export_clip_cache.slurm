#!/bin/bash
# Ship the bsl1000 training clips to the CIVO cluster (SELECTION=... STORE=clips_bsl1007 for the
# old line): lossless per-window shards for the two
# spottings corpora, plus the whole bsldict trees verbatim. Structure under $REMOTE_BASE mirrors
# the local data/ layout. Resumable — re-submit and finished shards/files are skipped.
#
#   sbatch scripts/export_clip_cache.slurm
#
# Needs passwordless ssh from the compute nodes to $REMOTE_BASE's host (key + known_hosts).
#SBATCH --job-name=clip-export
#SBATCH --partition=compute
#SBATCH --array=0-2
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=2-00:00:00
#SBATCH --output=outputs/slurm/clip-export-%A_%a.log

set -euo pipefail
cd "${WORK_DIR_SIGNFUSE:-signfuse}"
mkdir -p outputs/slurm

REMOTE_BASE="${REMOTE_BASE:-user@host:data}"   # `civo` is a ~/.ssh/config alias
STAGING="${STAGING:-data/clip_export}"
SELECTION="${SELECTION:-outputs/selections/bsl1000}"
STORE="${STORE:-clips_bsl1000}"                       # remote clip-store dir name under each corpus
PY="${PY:-../.venv/bin/python}"   # needs decord + numpy; ffmpeg from PATH
RSYNC=(rsync -a --partial -e "ssh -o BatchMode=yes")
HOST="${REMOTE_BASE%%:*}"; BASE="${REMOTE_BASE#*:}"; BASE="${BASE#\~/}"

case "${SLURM_ARRAY_TASK_ID:-0}" in
0)  "$PY" scripts/export_clip_cache.py \
        --windows "$SELECTION/windows_bobsl.csv" \
        --video-dir data/BOBSL/spatial_crop_videos-25fps-18crf \
        --remote "$HOST:$BASE/BOBSL/$STORE" \
        --staging "$STAGING/bobsl" --workers 14 ;;
1)  "$PY" scripts/export_clip_cache.py \
        --windows "$SELECTION/windows_youtube_bsl.csv" \
        --video-dir data/YouTube-SL/youtube-sl-videos \
        --remote "$HOST:$BASE/YouTube-BSL/$STORE" \
        --staging "$STAGING/youtube_bsl" --workers 14 ;;
2)  ssh -o BatchMode=yes "$HOST" "mkdir -p $BASE/bsl_dictionaries $BASE/BOBSL/signbank"
    "${RSYNC[@]}" "$(readlink -f data/bsl_dictionaries)/bsldict_cropped" \
        "$HOST:$BASE/bsl_dictionaries/"
    "${RSYNC[@]}" "$(readlink -f data/BOBSL)/signbank/videos" \
        "$HOST:$BASE/BOBSL/signbank/" ;;
esac
