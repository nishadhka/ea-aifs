#!/usr/bin/env bash
# Join a weekly cycle's GPU queue from the local GPU box (RTX 5000 Ada, user ezra; env from
# fp16FahamuAIFSv2/LOCAL_GPU_RUN.md). The worker is the same one the Colab L4s run: it takes the
# next (year, member) with no DONE and no fresh CLAIM on source.coop, so it shares the work with
# any Colab runtime without a fixed split. Products land in hc-products/<MMDD>/ as on Colab.
#
#   bash local_gpu_worker.sh MMDD BUNDLE_DIR        e.g. bash local_gpu_worker.sh 1224 ~/hc_bundle
#
# BUNDLE_DIR holds aux/ (vpm_clim_1991_2020.npz, rmm_basis.npz, land_sea_mask_1pt5DEG.nc) and
# sc.env (source.coop write credentials, ~12 h; copy a fresh one over $HC_BASE/sc.env to renew --
# the worker rereads it on each upload).
# Log: $HC_BASE/worker_<MMDD>.log.  Stop: pkill -f "hc_gpu_worker.py --mmdd MMDD".
set -eu
MD=$1; BUN=$(cd "$2" && pwd)
export HC_BASE=${HC_BASE:-/tank/projects/hc_run}
PY=${HC_PY:-/tank/projects/micromamba/envs/aifs-gpu/bin/python}
export HC_PY=$PY HF_HOME=${HF_HOME:-/tank/projects/hf_cache} SC_CRED_FILE=$HC_BASE/sc.env
mkdir -p "$HC_BASE/aux" "$HC_BASE/states" "$HC_BASE/hc_out" "$HC_BASE/hc_work"
REPO=$HC_BASE/ea-aifs
if [ -d "$REPO/.git" ]; then git -C "$REPO" pull -q --ff-only
else git clone -q -b bc-fp16fav2 --depth 1 https://github.com/nishadhka/ea-aifs "$REPO"; fi
cp "$BUN"/aux/* "$HC_BASE/aux/"
install -m 600 "$BUN/sc.env" "$HC_BASE/sc.env"
grep -q AWS_ACCESS_KEY_ID "$HC_BASE/sc.env" || { echo "sc.env has no key"; exit 1; }
"$PY" -c "import boto3" 2>/dev/null || "$PY" -m pip install -q boto3
"$PY" - <<'EOF'
import torch; print("GPU", torch.cuda.get_device_name(0), "| free GB", round(torch.cuda.mem_get_info()[0] / 2**30, 1))
EOF
df -h "$HC_BASE" | tail -1
cd "$REPO/bc-fp16FahamuAIFSv2/colab"
nohup "$PY" -u hc_gpu_worker.py --mmdd "$MD" > "$HC_BASE/worker_$MD.log" 2>&1 < /dev/null &
echo "worker started, pid $!; log $HC_BASE/worker_$MD.log"
sleep 60; tail -5 "$HC_BASE/worker_$MD.log"
