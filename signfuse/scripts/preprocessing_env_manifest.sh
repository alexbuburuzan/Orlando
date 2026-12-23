#!/usr/bin/env bash
# Print everything the cutout pipeline's output depends on, so two clusters can be diffed line by line.
#   bash scripts/preprocessing_env_manifest.sh [--md5] > manifest_$(hostname).txt
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-../.venv/bin/python}"
SAP="checkpoints/envs/sapiens/bin/python"
rev() { (cd "$1" 2>/dev/null && printf "%s %s dirty=%s" "$(git rev-parse --short HEAD)" "$(git log -1 --format=%cs)" "$(git status --porcelain | wc -l)") || echo "MISSING"; }
echo "host $(hostname)  gpu $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "signfuse $(rev .)"
echo "sapiens2 $(rev "$(readlink -f preprocessing/sapiens2)")"
echo "rf-detr $(rev "$(readlink -f preprocessing/rf-detr)")"
echo "BiT $(rev "$(readlink -f slow_motion/BiT)")"
echo "--- pipeline venv: $PY"
"$PY" - <<'EOF'
import importlib.metadata as m, sys, torch
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
for p in ["numpy", "zstandard", "opencv-python", "av", "decord", "omegaconf", "termcolor", "iopath", "prettytable", "pyDeprecate", "supervision", "pillow", "torchvision"]:
    try: print(f"{p} {m.version(p)}")
    except m.PackageNotFoundError: print(f"{p} MISSING")
EOF
echo "--- sapiens env: $SAP"
"$SAP" - <<'EOF'
import importlib.metadata as m, sys, torch
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
for p in ["sapiens", "timm", "numpy", "safetensors", "transformers", "einops"]:
    try: print(f"{p} {m.version(p)}")
    except m.PackageNotFoundError: print(f"{p} MISSING")
EOF
echo "--- defaults"
PYTHONPATH=src "$PY" - <<'EOF'
from dataclasses import asdict
from signfuse.data.slowmo.bit import BiTConfig
from signfuse.preprocessing import segment, pipeline
print("BiTConfig", asdict(BiTConfig()))
print("MattingConfig", asdict(segment.MattingConfig()) if hasattr(segment, "MattingConfig") else "?")
print("BystanderConfig", asdict(segment.BystanderConfig()) if hasattr(segment, "BystanderConfig") else "?")
print("MIN_SIGNER_AREA", getattr(pipeline, "MIN_SIGNER_AREA", "?"))
EOF
echo "--- checkpoints (size bytes)"
for f in preprocessing/sapiens2/sapiens_models/sapiens2-matting-1b/sapiens2_1b_matting.safetensors preprocessing/sapiens2/sapiens_models/sapiens2-matting-1b/config.json \
         preprocessing/sapiens2/sapiens/dense/configs/matting/gss_p3m_metasim/sapiens2_1b_matting_gss_p3m_metasim-1024x768.py \
         checkpoints/RF-DETR/rf-detr-seg-large.pt slow_motion/BiT/checkpoints/bit++_rbi_adobe240_pretrain/latest.ckpt \
         slow_motion/BiT/checkpoints/bit++_rbi_adobe240_pretrain/cfg.yaml; do
    r=$(readlink -f "$f"); if [ -f "$r" ]; then printf "%s %s" "$f" "$(stat -c %s "$r")"; [ "${1:-}" = "--md5" ] && printf " %s" "$(md5sum "$r" | cut -d' ' -f1)"; echo; else echo "$f MISSING"; fi
done
