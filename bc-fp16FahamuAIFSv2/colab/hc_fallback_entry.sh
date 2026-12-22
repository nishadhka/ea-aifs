#!/usr/bin/env bash
# Fallback bcfp16FahamuAIFSv2 entry: correct this week's real-time members with LAST week's
# complete 20-year hindcast (the 21 Nov week-offset method, RUNBOOK_20261119), for when the
# same-date hindcast will not be ready before the upload window closes. Dry-run only; the
# submission is a separate, deliberate step.
#
#   bash hc_fallback_entry.sh MMDD YYYYMMDD HC_MMDD       e.g. bash hc_fallback_entry.sh 1210 20261210 1203
set -u
MD=$1; RT=$2; HMD=$3
BC=/content/ea-aifs/bc-fp16FahamuAIFSv2
OUTB=/content/bundle${MD}_fb${HMD}; RUN=/content/c${MD}_fb${HMD}; OUT=$RUN/${RT}_0000/aiwq_bc_hc
TB=/content/bc${HMD}                                       # last week's truth
say(){ echo "### $(date -u +%T) $*"; }
cd $BC/colab
say "restore $HMD truth and choices from source.coop"
python3 - <<EOF
import os; import sc_io
B = sc_io.BASE + "/hc-products/$HMD/"
for sub, dest in (("truth/era5_weekly/", "$TB/era5_weekly"), ("truth/truth_idx/", "$TB/truth_idx"),
                  ("bc_out_y20/", "$OUTB")):
    os.makedirs(dest, exist_ok=True); n = 0
    for k, _ in sc_io.ls(B + sub):
        if sub.startswith("bc_out") and not os.path.basename(k).startswith(("hc_choice_", "hc15_eval_")):
            continue
        sc_io.get(k, os.path.join(dest, os.path.basename(k))); n += 1
    print("restored", sub, n, flush=True)
EOF
say "bundle $HMD hindcast 2006-2025"
BC_CACHE=$TB python3 -u hc_bundle.py --mmdd $HMD --years 2006-2025 --out $OUTB --no-upload || { say "FAILED bundle $HMD"; exit 1; }
say "bundle $MD real-time"
BC_CACHE=/content/bc python3 -u hc_bundle.py --mmdd $MD --rt-year ${RT:0:4} --out $OUTB --no-upload || { say "FAILED bundle $MD"; exit 1; }
cd $BC
export BC_CACHE=$OUTB BC_RUN=$RUN BC_ENV=/root/.aiwq.env HC_LSM_1P5=/content/aux/land_sea_mask_1pt5DEG.nc HC_MJO_OBS_DIR=/content/aiwq_mjo
mkdir -p $OUT
say "tas/mslp/pr with the $HMD hindcast"; python3 -u hc_bc.py apply --date $RT --hindcast-md $HMD || { say "FAILED hc_bc apply"; exit 1; }
say "TS/MJO with the $HMD hindcast";     python3 -u hc_bc15.py apply --date $RT --hindcast-md $HMD || say "FAILED hc_bc15 apply"
say "MJO anchored raw";                  bash colab/hc_mjo_anchored.sh $RT $OUT || say "FAILED MJO anchor (MJO_ANCHOR=0 keeps the mapped MJO)"
python3 -c "
import glob, xarray as xr
ms = sorted(glob.glob('$OUTB/rt15/$RT/m*/ts_days.nc'))
ds = xr.concat([xr.open_dataset(f)[['storm_days']] for f in ms], 'member')
ds.to_netcdf('$OUT/ts_days_raw_${RT}_colab51.nc'); print('raw TS', dict(ds.sizes))"
python3 -c "import sys,os; sys.path.insert(0,'$BC/colab'); import sc_io
for p in sys.argv[1:]: sc_io.put(p, sc_io.BASE+'/hc-products/$MD/bc_out_fb$HMD/'+os.path.basename(p))" $OUT/* && say "saved bc_out_fb$HMD"
say "dry-run"
python3 -u colab/hc_submit.py --date $RT --model bcfp16FahamuAIFSv2 --dir $OUT --env-file /root/.aiwq.env --variables tas mslp pr MJO --dry-run
say "FALLBACK READY (dry-run only)"
