#!/bin/bash
#SBATCH --job-name=prefill-bsl1000
#SBATCH --account=vgg
# One partition per submission (multi-partition jobs are rejected here); split the array across
# submissions with --partition/--array and keep SHARD_DENOM fixed so each takes its own slice.
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=150G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-9
#SBATCH --output=outputs/slurm/prefill-bsl1000-%A_%a.log

# Cutout prefill for the bsl1000 mixture, one GPU per array task; cached clips are skipped, so
# re-submit until the cache is full. the bsl1007 line used configs/data/bsl1007_mix.yaml.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-signfuse}" || exit 1
V="../.venv/bin/python"
CONFIG="${CONFIG:-configs/data/bsl1000_mix.yaml}"
CUTOUTS="${CUTOUTS:-data/cutouts}"
IO_WAIT_HOURS="${IO_WAIT_HOURS:-6}"
IO_POLL_SEC="${IO_POLL_SEC:-300}"
ATTEMPTS="${ATTEMPTS:-20}"

# A partial BeeGFS outage still answers metadata and new writes while reads of existing files
# hang, so the probe reads cached arrays as well as writing.
mapfile -t PROBES < <(timeout 120 bash -c "find -L '$CUTOUTS' -name '*.npy.zst' 2>/dev/null | head -3")

io_ok() {
  local tmp="$CUTOUTS/.io_probe.${SLURM_JOB_ID:-0}.${SLURM_ARRAY_TASK_ID:-0}" f
  timeout 30 bash -c "printf ok > '$tmp' && cat '$tmp' > /dev/null" || { rm -f "$tmp" 2>/dev/null; return 1; }
  rm -f "$tmp" 2>/dev/null
  [ "${#PROBES[@]}" -gt 0 ] || return 0
  for f in "${PROBES[@]}"; do
    timeout 30 dd if="$f" of=/dev/null bs=1M count=1 status=none 2>/dev/null && return 0
  done
  return 1
}

DEADLINE=$(( SECONDS + IO_WAIT_HOURS * 3600 ))
wait_for_io() {
  until io_ok; do
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
      echo "[prefill] $(date -Is) storage still unhealthy after ${IO_WAIT_HOURS}h — releasing the allocation"
      return 1
    fi
    echo "[prefill] $(date -Is) storage unhealthy, retrying in $((IO_POLL_SEC / 60)) min"
    sleep "$IO_POLL_SEC"
  done
  echo "[prefill] $(date -Is) storage healthy"
}

for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
  wait_for_io || exit 1
  echo "[prefill] $(date -Is) attempt ${attempt}/${ATTEMPTS}"
  $V scripts/preview_preprocessing.py --config "$CONFIG" \
      --num-clips 200000 --shard "${SLURM_ARRAY_TASK_ID}/${SHARD_DENOM:-10}"
  rc=$?
  [ "$rc" -eq 0 ] && exit 0
  echo "[prefill] $(date -Is) attempt ${attempt} exited ${rc}; re-checking storage"
done
echo "[prefill] $(date -Is) gave up after ${ATTEMPTS} attempts"
exit 1
