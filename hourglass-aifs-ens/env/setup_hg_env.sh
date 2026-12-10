#!/usr/bin/env bash
# HourGlass environment (HOURGLASS_PLAN.md section 4, Phase 0). Separate from the operational
# AIFS-ENS v2 stack (anemoi-inference 0.8.3 / anemoi-models 0.11.2): the Bris-HourGlass
# checkpoints only load with the Anemoi Core branch they were trained on.
#
#   bash setup_hg_env.sh [VENV] [cpu|cu124]       default /content/hgvenv cpu
#
# Pins: anemoi-core feature/ens_interp @ eb723fa (2026-12-10), HF met-no/Bris-HourGlass @ 5dac352.
set -eu
VENV=${1:-/content/hgvenv}; TORCH=${2:-cpu}
CORE=git+https://github.com/ecmwf/anemoi-core@eb723fa14232f977e89d828ccd11459f3dadd389
HF_REV=5dac3520883f89be3a06fc0ba2a6f1ee785c084b
CKPT_DIR=${HG_CKPT_DIR:-/content/hourglass}
uv venv -q --python 3.12 "$VENV"            # anemoi-training: python < 3.13
PY=$VENV/bin/python
uv pip install -q --python $PY torch --index-url https://download.pytorch.org/whl/$TORCH  # TORCH_IDX: cpu | cu124 | cu126
uv pip install -q --python $PY "anemoi-models @ $CORE#subdirectory=models" \
    "anemoi-graphs @ $CORE#subdirectory=graphs" "anemoi-training @ $CORE#subdirectory=training" \
    huggingface_hub xarray zarr netcdf4 earthkit-regrid==0.5.1 earthkit-meteo boto3
$PY - <<EOF
from huggingface_hub import hf_hub_download
import hashlib
for f in ("Bris-HourGlass_n320_inference.ckpt", "configs/Bris-HourGlass_n320.yaml"):
    p = hf_hub_download("met-no/Bris-HourGlass", f, revision="$HF_REV", local_dir="$CKPT_DIR")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    print(f, h)
EOF
$PY -c "import torch, anemoi.models, anemoi.training; print('torch', torch.__version__, 'anemoi-models', anemoi.models.__version__, 'anemoi-training', anemoi.training.__version__)"
echo "HG ENV OK"
