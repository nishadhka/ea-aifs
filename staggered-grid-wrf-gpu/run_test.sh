#!/usr/bin/env bash
# East Africa ArWen test runbook. Run it step by step (copy-paste); it is not meant to be run end to end.
# Read PLAN.md first. Run from this folder (staggered-grid-wrf-gpu); the venv path is set by VENV.
set -euo pipefail
cd "$(dirname "$0")"
VENV=${VENV:-/tank/home/run-wrf-gpu/.venv-gpuwm}

## Step 0: environment (about 5 GiB on /tank) and geography (about 28 GiB, kept OFF /tank and /home)
python3 -m venv "$VENV"
. "$VENV/bin/activate"
python -m pip install 'gpuwm[all-cu12]==3.0.5'      # driver 580 = CUDA 13.0, so all-cu13 also works; pick one and keep it
export GPUWM_CASE_DATA_ROOT=/var/tmp/gpuwm           # the geography goes to $GPUWM_CASE_DATA_ROOT/WPS_GEOG
mkdir -p "$GPUWM_CASE_DATA_ROOT"
gpuwm fetch-tables
gpuwm fetch-geog --config ea12_10d.toml              # 2.6 GB download, about 26-28 GiB unpacked
gpuwm doctor

## Step 1: smoke test, 12 km, 6 h (about 15 min, about 3 GiB)
gpuwm check ea12_smoke6h.toml --wps-namelist ea12_smoke6h.namelist.wps --alloc   # measures the real card
gpuwm go ea12_smoke6h.toml --dry-run
gpuwm go ea12_smoke6h.toml --outdir runs/smoke --output-format netcdf,icechunk --products t2,qpf_6h
#   record wall s per simulated minute from runs/smoke/run-*/progress.json and scale PLAN.md section 5

## Step 2: 12 km, 10 days (about 7 h, about 33 GiB peak)
df -h /tank
nohup gpuwm go ea12_10d.toml --outdir runs/ea12_10d --output-format netcdf,icechunk \
      --keep-checkpoints 1 --products t2,qpf_6h > runs/ea12_10d.log 2>&1 &

## Step 3: 12 + 3 km Kenya nest, 24 h trial (measures the nest cost; about 3 h)
gpuwm go ea12_3km_kenya_24h.toml --outdir runs/kenya24h --output-format netcdf,icechunk --products t2,qpf_6h

## Step 4: 12 + 3 km Kenya nest, 10 days (about 27 h). /tank cannot hold two copies of the history:
## put the Icechunk store on /var/tmp and copy it back after the netCDF is deleted.
nohup gpuwm go ea12_3km_kenya_10d.toml --outdir runs/kenya10d --output-format netcdf,icechunk \
      --icechunk-store /var/tmp/gpuwm-stores/kenya10d --keep-checkpoints 1 --products none \
      > runs/kenya10d.log 2>&1 &

## Step 5: check a store, then free space (only after the store has its final-* tag)
python - <<'PY'
import glob, icechunk, xarray as xr
path = sorted(glob.glob("runs/ea12_10d/run-*/**/icechunk/d01", recursive=True))[-1]
repo = icechunk.Repository.open(icechunk.local_filesystem_storage(path))
print([t for t in repo.list_tags()])
ds = xr.open_zarr(repo.readonly_session("main").store, consolidated=False)
print(ds.sizes, list(ds.data_vars)[:20])
PY
# then: rm runs/ea12_10d/run-*/wrfout/wrfout_d0*   and the prepared/ folder beside the run
