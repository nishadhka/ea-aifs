#!/usr/bin/env bash
# GPU test (HOURGLASS_PLAN.md Phase 1/3): for each member, AIFS-ENS v2 rollout to LEAD h keeping
# the full N320 state, then HourGlass windows FIRST..LEAD, East Africa hourly netCDF to source.coop.
#   bash hg_test_members.sh YYYYMMDD LEAD "1 2 3 ..."
set -u
D=$1; LEAD=$2; MEMBERS=$3; MD=${D:4:4}; Y=${D:0:4}
export ANEMOI_INFERENCE_NUM_CHUNKS=${ANEMOI_INFERENCE_NUM_CHUNKS:-32} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # L4 22 GB: encoder OOM at the default 1 chunk
H=/content/ea-aifs/hourglass-aifs-ens; C=/content/ea-aifs/bc-fp16FahamuAIFSv2/colab
say(){ echo "### $(date -u +%T) $*"; }
for m in $MEMBERS; do
  M=$(printf %03d $m); S=/content/hg_states/m$M; O=/content/hg_out/${D}_m${M}_hourly_ea.nc
  mkdir -p $S /content/hg_out /content/hg_pkl
  python3 -c "import sys; sys.path.insert(0,'$C'); import sc_io; sc_io.get(sc_io.BASE+'/hc-inputs-tmp/$MD/$Y/input_state_member_$M.pkl', '/content/hg_pkl/m$M.pkl')" || { say "m$M pkl FAILED"; continue; }
  t0=$(date +%s)
  /content/venv/bin/python -u $H/aifs_full_states.py --pkl /content/hg_pkl/m$M.pkl --lead $LEAD --out $S > /content/hg_out/aifs_m$M.log 2>&1 || { say "m$M AIFS FAILED"; tail -5 /content/hg_out/aifs_m$M.log; continue; }
  t1=$(date +%s)
  /content/hgvenv/bin/python -u $H/hg_driver.py --states $S --ckpt /content/hourglass/Bris-HourGlass_n320_inference.ckpt --member $m --out $O --first 6 --last $LEAD --dtype bf16 > /content/hg_out/hg_m$M.log 2>&1 || { say "m$M HG FAILED"; tail -5 /content/hg_out/hg_m$M.log; continue; }
  t2=$(date +%s)
  python3 -c "import sys,os; sys.path.insert(0,'$C'); import sc_io
for p in sys.argv[1:]: sc_io.put(p, sc_io.BASE+'/hourglass-test/$MD/'+os.path.basename(p))" $O ${O%.nc}_report.json && say "m$M DONE aifs $((t1-t0)) s, hourglass $((t2-t1)) s | $(grep -o '"s_per_window_mean": [0-9.]*\|"peak_vram_gb": [0-9.]*\|"anchor_max": {[^}]*}' ${O%.nc}_report.json | tr '\n' ' ')"
  rm -rf $S /content/hg_pkl/m$M.pkl
done
say "MEMBERS DONE"
