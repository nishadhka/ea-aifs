#!/usr/bin/env bash
# Raw fp16FahamuAIFSv2 entry from the 51 Colab real-time members (the "normal routine" entry),
# made as soon as those members are done -- before the 220 hindcast members, which feed the
# bias-corrected bcfp16FahamuAIFSv2 entry afterwards (hc_cycle_eval.sh).
#
#   bash hc_raw_entry.sh MMDD YYYYMMDD [--submit]      e.g. bash hc_raw_entry.sh 1210 20261210
#
# Waits for 51 real-time DONE markers; bundles the real-time members only; tas/mslp/pr raw
# quintiles (hc_bc.py apply --setting raw), raw MJO (hc_raw_mjo.py), raw TS counts against the
# official terciles; dry-run, and with --submit the real upload under fp16FahamuAIFSv2.
set -u
MD=$1; RT=$2; SUBMIT=${3:-}
MODEL=${RAW_MODEL:-fp16FahamuAIFSv2}
BC=/content/ea-aifs/bc-fp16FahamuAIFSv2
OUTB=/content/bundle${MD}_rt; RUN=/content/c${MD}_raw; OUT=$RUN/${RT}_0000/aiwq_bc_hc
say(){ echo "### $(date -u +%T) $*"; }
cd $BC/colab
until python3 -c "
import sys; import sc_io
d=[k for k,_ in sc_io.ls(sc_io.BASE+'/hc-products/$MD/${RT:0:4}/') if k.endswith('/DONE')]
sys.exit(0 if len(d)>=51 else 1)" 2>/dev/null; do sleep 120; done
say "real-time 51/51 done; bundle real-time members"
if [ ! -d $OUTB/rt15 ]; then
  BC_CACHE=/content/bc python3 -u hc_bundle.py --mmdd $MD --rt-year ${RT:0:4} --out $OUTB --no-upload || { say "FAILED bundle"; exit 1; }
fi
cd $BC
export BC_CACHE=$OUTB BC_RUN=$RUN BC_ENV=/root/.aiwq.env HC_LSM_1P5=/content/aux/land_sea_mask_1pt5DEG.nc
mkdir -p $OUT
say "tas/mslp/pr raw quintiles"; python3 -u hc_bc.py apply --date $RT --setting raw || { say "FAILED raw quintiles"; exit 1; }
say "MJO raw";                   python3 -u hc_raw_mjo.py --date $RT || { say "FAILED raw MJO"; exit 1; }
# MJO: remove the low-frequency background (this + previous two cycles' day-0 offsets vs the
# observed BoM RMM) and blend 0.25 toward climatology (mjo_anchor.py; MJO_ERROR_POSTMORTEM.md).
# MJO_ANCHOR=0 skips it; MJO_RMM="r1,r2" supplies the observed RMM if the feed lacks the init date.
# hc_fetch_inputs.py also brings the official TS terciles and IBTrACS for the TS step below.
python3 -u colab/hc_fetch_inputs.py --date $RT
if [ "${MJO_ANCHOR:-1}" = 1 ]; then
  say "MJO background"; python3 -u mjo_anchor.py --in $OUT/mjo_probs_${RT}_bchc.nc --date $RT --prev-dir /content/mjo_prev ${MJO_RMM:+--rmm $MJO_RMM} \
    || { say "FAILED MJO background (MJO_ANCHOR=0 to submit the raw index)"; exit 1; }
fi
python3 -c "
import glob, xarray as xr
ms = sorted(glob.glob('$OUTB/rt15/$RT/m*/ts_days.nc'))
ds = xr.concat([xr.open_dataset(f)[['storm_days']] for f in ms], 'member')
ds.to_netcdf('$OUT/ts_days_raw_${RT}_colab51.nc'); print('raw TS', dict(ds.sizes))"
python3 -c "import sys,os; sys.path.insert(0,'$BC/colab'); import sc_io
for p in sys.argv[1:]: sc_io.put(p, sc_io.BASE+'/hc-products/$MD/raw_out/'+os.path.basename(p))" $OUT/* && say "saved raw_out"
DRY=--dry-run; [ "$SUBMIT" = "--submit" ] && DRY=
say "${DRY:-SUBMIT} as $MODEL"
python3 -u colab/hc_submit.py --date $RT --model $MODEL --dir $OUT --env-file /root/.aiwq.env --variables tas mslp pr MJO $DRY
cd $BC/../fp16FahamuAIFSv2 && AIWQ_TEAM_NAME=$(sed -n "s/^AIWQ_TEAM_NAME=//p;s/^IWQ_TEAM_NAME=//p" /root/.aiwq.env | head -1) \
  AIWQ_MODEL_NAME_V2=$MODEL python3 -u submit_ts_mjo_cli.py --date $RT --variables TS \
  --ts-nc $OUT/ts_days_raw_${RT}_colab51.nc --tercile-dir /content/ts_terciles --env-file /root/.aiwq.env $DRY
say "RAW ENTRY DONE ${DRY:-(submitted)}"
