"""Raw (uncorrected) MJO phase probabilities from the Colab real-time members, for the raw
fp16FahamuAIFSv2 entry: the same file layout hc_bc15.py apply writes, without the hindcast map.

    BC_CACHE=BUNDLE BC_RUN=RUN python hc_raw_mjo.py --date 20261210
"""
import argparse
import os

import numpy as np
import xarray as xr

import hc_bc15 as H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    a = ap.parse_args()
    rtm = [d for d in H.rt_members(a.date) if os.path.exists(f"{d}/mjo_probs.nc")]
    mjs = [xr.open_dataset(f"{d}/mjo_probs.nc") for d in rtm]
    X = np.stack([np.concatenate([m.vpm1.values for m in mjs]),
                  np.concatenate([m.vpm2.values for m in mjs])], -1)          # (n, 34, 2)
    ph, amp = H.phase_from_pcs(X[..., 0], X[..., 1])
    pp = np.stack([(ph == k).mean(0) for k in range(9)], 1)                  # (34, 9)
    md_ = mjs[0].copy()
    for v in [v for v in md_.data_vars if "member" in md_[v].dims]:
        md_ = md_.drop_vars(v)
    if "member" in md_.dims:                 # the 1-member template keeps a member dim / coord
        md_ = md_.drop_dims("member")
    if "member" in md_.coords:
        md_ = md_.drop_vars("member")
    md_["MJO_phase_probability"] = (("day", "MJO_phase"), pp)
    md_["vpm1"] = (("member", "day"), X[..., 0]); md_["vpm2"] = (("member", "day"), X[..., 1])
    md_["amplitude"] = (("member", "day"), amp); md_["phase"] = (("member", "day"), ph)
    md_.attrs.update(calibration="none (raw fp16FahamuAIFSv2 entry)", n_members=len(rtm))
    out = f"{H.RUN}/{a.date}_0000/aiwq_bc_hc"
    os.makedirs(out, exist_ok=True)
    f = f"{out}/mjo_probs_{a.date}_bchc.nc"
    md_.to_netcdf(f)
    print(f"raw MJO from {len(rtm)} members -> {f}")


if __name__ == "__main__":
    main()
