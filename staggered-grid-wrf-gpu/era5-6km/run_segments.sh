#!/usr/bin/env bash
# Run ERA5-driven training segments one after another: forecast, GRIB2 export, clean-up.
# NOT YET RUN. Test it on the pilot first:  ./run_segments.sh reinit 2023-04-01 2023-04-15
#
# Usage: run_segments.sh DESIGN FIRST_KEEP_DATE LAST_KEEP_DATE
#   DESIGN is reinit | nudged6 | nudged7 (generate with make_segments.py first)
#   Dates are YYYY-MM-DD and select segments by their keep_from date (inclusive).
#
# Environment:
#   GPUWM_CASE_DATA_ROOT  where WPS_GEOG lives (e.g. /var/tmp/gpuwm)
#   WORK                  scratch for runs (default /var/tmp/ea6-work)
#   ARCHIVE               where the training Zarr and per-segment markers go (default /var/tmp/ea6-archive)
# After the last segment:  gpuwm ml-export --out "$ARCHIVE/ea6-aifs-ml" --finalize
set -euo pipefail
design=$1; first=$2; last=$3
here=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-/var/tmp/ea6-work}
ARCHIVE=${ARCHIVE:-/var/tmp/ea6-archive}
mkdir -p "$WORK" "$ARCHIVE"
log="$WORK/run_segments-$design.log"

tail -n +2 "$here/segments/$design/index.csv" | while IFS=, read -r seg start hours keep_from keep_to; do
  day=${keep_from%%T*}
  [[ "$day" < "$first" || "$day" > "$last" ]] && continue
  if [[ -e "$ARCHIVE/$seg/DONE" ]]; then echo "skip $seg (done)"; continue; fi
  echo "$(date -u +%FT%TZ) start $seg ($start, $hours h, keep $keep_from..$keep_to)" | tee -a "$log"

  segdir="$here/segments/$design/$seg"
  out="$WORK/$seg"
  # Run from a scratch copy so the data/ and prepared/ folders land in WORK, not in the repo folder.
  mkdir -p "$out"; cp "$segdir/config.toml" "$segdir/namelist.wps" "$out/"
  ( cd "$out" && gpuwm go config.toml --outdir run --run-stamp off --products none --keep-checkpoints 1 ) >> "$log" 2>&1

  # Input and output checks (logged; a failure is reported but does not stop the loop until the ERA5 branch is proven on the pilot)
  python "$here/../tools/check_wrf_io.py" inputs "$out" >> "$log" 2>&1 || echo "WARN $seg: input check failed (see $log)" | tee -a "$log"
  python "$here/../tools/check_wrf_io.py" outputs "$out/run" --config "$out/config.toml" --every 6 >> "$log" 2>&1 \
    || echo "WARN $seg: output check failed (see $log)" | tee -a "$log"

  # AIFS-matched training data: pressure levels 1000-50 hPa, ERA5 short names, earth-relative winds,
  # ERA5-style below-ground fill, appended into ONE Zarr dataset across all segments (kept window only).
  # Check on the pilot: --append across separate run folders, and the --start/--end time format.
  # The fields ml-export does not make (tcw, cloud cover, radiation, runoff, soil, snow) are a separate
  # extraction step: see AIFS-WRF-VARIABLES.md section 4.
  gpuwm ml-export "$out/run" --out "$ARCHIVE/ea6-aifs-ml" --append --names era5 --grid native \
        --levels 1000,925,850,700,600,500,400,300,250,200,150,100,50 \
        --variables default,+vertical_velocity,+2m_dewpoint_temperature,+skin_temperature,+100m_u_component_of_wind,+100m_v_component_of_wind \
        --start "${keep_from}:00:00" --end "${keep_to}:00:00" --config "$out/config.toml" >> "$log" 2>&1
  mkdir -p "$ARCHIVE/$seg"
  printf '%s,%s,%s,%s,%s\n' "$seg" "$start" "$hours" "$keep_from" "$keep_to" > "$ARCHIVE/$seg/keep-window.csv"

  touch "$ARCHIVE/$seg/DONE"
  # The extra fields (AIFS-WRF-VARIABLES.md section 4) are read from the native history, and that extraction
  # is not written yet, so the native run is KEPT by default (about 15 GiB per segment: fine for the pilot,
  # not for 548 segments). Set KEEP_NATIVE=0 once the extraction runs here.
  if [[ "${KEEP_NATIVE:-1}" == 0 ]]; then
    rm -rf "$out"          # native history, prepared inputs and ERA5 download for this segment
  else
    rm -rf "$out/data" "$out"/prepared*   # keep only the run folder (native history)
  fi
  df -h "$WORK" "$ARCHIVE" | tail -n +2 >> "$log"
done
