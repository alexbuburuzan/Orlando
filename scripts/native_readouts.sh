#!/bin/bash
#SBATCH --job-name=nat-readout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a6000|a40|l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/glossing/native-readout-%j.log
# Decoder + pose heads on one unpooled store (train_native_readouts.py); resumes from <out>/ckpt.pt after a requeue.
#   STORE=outputs/readout/glossing/feats_native_cdprune OUT=outputs/readout/native/cdprune sbatch scripts/native_readouts.sh
#   ARGS="--limit-train 256 --epochs 1 --limit-test 64 --partial" for a smoke run
set -euo pipefail
cd "${LTX_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [[ -n "${WAIT_STORE:-}" ]]; then  # shards written outside Slurm (dev1): wait until every done mask is full
  until .venv/bin/python -c "import glob,sys,numpy as n; d=sorted(glob.glob('${STORE}/generic/*.done.npy')); sys.exit(0 if len(d)==int('${WAIT_STORE}') and all(n.load(f).all() for f in d) else 1)"; do sleep 120; done
fi
exec bash scripts/readout_athena.sh packages/ltx-trainer/scripts/readout/train_native_readouts.py \
  --store "${STORE:?}" --out-dir "${OUT:?}" ${ARGS:-}
