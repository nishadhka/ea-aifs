#!/usr/bin/env bash
# Replace the hindcast-mapped MJO in a bcfp16 output dir with the anchored raw MJO
# (mjo_anchor.py: background offset from this and the previous two cycles removed, blend 0.25). Mapped MJO scored worse
# (hindcast BSS -0.14 vs +0.23); the mapped file is kept as mjo_probs_<RT>_mapped.nc.
# Run from bc-fp16FahamuAIFSv2 with BC_CACHE / BC_RUN exported.   bash colab/hc_mjo_anchored.sh RT OUT
set -u
RT=$1; OUT=$2; F=$OUT/mjo_probs_${RT}_bchc.nc
[ "${MJO_ANCHOR:-1}" = 1 ] || { echo "MJO_ANCHOR=0: keeping mapped MJO"; exit 0; }
[ -f "$F" ] && mv "$F" "$OUT/mjo_probs_${RT}_mapped.nc"
python3 -u colab/hc_fetch_inputs.py --date $RT
python3 -u hc_raw_mjo.py --date $RT && python3 -u mjo_anchor.py --in "$F" --date $RT --prev-dir /content/mjo_prev ${MJO_RMM:+--rmm $MJO_RMM}
