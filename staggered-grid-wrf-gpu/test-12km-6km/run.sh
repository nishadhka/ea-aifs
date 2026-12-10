#!/usr/bin/env bash
# 12 km -> 6 km East Africa test run on this machine's RTX 5000 Ada (30 GiB). See README.md.
# Run step by step (copy-paste): it is a runbook, not meant to be run end to end.
#
#   CYCLE   IFS cycle to start from, YYYY-MM-DDTHH (pick one from the last few days; default below)
#   VENV    gpuwm virtual environment (default /tank/home/run-wrf-gpu/.venv-gpuwm)
#   WORK    where data/, prepared/ and the run folders go (default /var/tmp/ea12-6)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
CYCLE=${CYCLE:-2026-12-08T00}
VENV=${VENV:-/tank/home/run-wrf-gpu/.venv-gpuwm}
WORK=${WORK:-/var/tmp/ea12-6}

## Step 0 (once): GPU install and geography. The geography (2.6 GB download, about 26-28 GiB unpacked) goes to
## /var/tmp because /home has too little free space. Skip what is already done.
python3 -m venv "$VENV"
. "$VENV/bin/activate"
python -m pip install 'gpuwm[all-cu12]==3.0.5'   # or the local checkout: python -m pip install '/tank/home/run-wrf-gpu/arwen[all-cu12]'
export GPUWM_CASE_DATA_ROOT=/var/tmp/gpuwm        # WPS_GEOG lives under here
mkdir -p "$GPUWM_CASE_DATA_ROOT"
gpuwm doctor
gpuwm fetch-geog --config "$here/ea12-6_10d.toml" # covers all three configs (same grids)

## Step 1: copy the configs to WORK with the chosen cycle written into start_time and [fetch] cycle
mkdir -p "$WORK"
for name in ea12-6_smoke6h ea12-6_24h ea12-6_10d; do
  sed -e "s/^start_time = .*/start_time = ${CYCLE}:00:00/" \
      -e "s/^cycle = \".*\"/cycle = \"${CYCLE}\"/" \
      "$here/$name.toml" > "$WORK/$name.toml"
  cp "$here/$name.namelist.wps" "$WORK/"
done
cd "$WORK"

## Step 2: check on the real card (memory measured on the GPU, geography present, disk)
gpuwm check ea12-6_smoke6h.toml --alloc
gpuwm go ea12-6_smoke6h.toml --dry-run

## Step 3: 6 h smoke test (measured 2026-12-09: 27 min including preparation). Proves fetch -> prepare -> 12 km + 6 km nest -> history.
gpuwm go ea12-6_smoke6h.toml --outdir run-smoke6h --run-stamp off --products none --keep-checkpoints 1
#   look at: run-smoke6h/wrfout_d01_* and wrfout_d02_* (T2, RAINNC, U10/V10), the run log's ms/step per domain,
#   and nvidia-smi peak memory against the 25.95 GiB estimate.

## Step 4: 24 h (measured: 98 min; history 18 GiB, run folder 26 GiB, prepared inputs 14 GiB)
gpuwm go ea12-6_24h.toml --outdir run-24h --run-stamp off --products none --keep-checkpoints 1

## Step 5 (optional): the full 10-day forecast, about 16 h at the measured speed, about 77 GiB of output
## at 3-hourly history (WORK on /var/tmp has 407 GiB free).
gpuwm go ea12-6_10d.toml --outdir run-10d --run-stamp off --products none --keep-checkpoints 1

## Check inputs and outputs after any run (exit 1 on a problem): see ../INPUT-OUTPUT-VARIABLES.md
python "$here/../tools/check_wrf_io.py" inputs  run-24h/downloads
python "$here/../tools/check_wrf_io.py" outputs run-24h --config ea12-6_24h.toml --every 3

## Step 6: export AIFS-matched pressure-level fields from the 6 km nest (the same call run_segments.sh uses)
gpuwm ml-export run-24h --out "$WORK/ea12-6-24h-ml" --names era5 --grid native \
      --levels 1000,925,850,700,600,500,400,300,250,200,150,100,50 \
      --variables default,+vertical_velocity,+2m_dewpoint_temperature,+skin_temperature,+100m_u_component_of_wind,+100m_v_component_of_wind \
      --domains d01,d02 --config ea12-6_24h.toml
