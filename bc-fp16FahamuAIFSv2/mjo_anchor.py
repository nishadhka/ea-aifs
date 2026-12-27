"""Remove the low-frequency (ENSO) background from the AIFS member MJO index, then blend toward
climatology. Post-processes a product file that carries member PCs (vpm1/vpm2, member x day),
e.g. hc_raw_mjo.py's mjo_probs_<date>_bchc.nc, and rewrites MJO_phase_probability.

The error this corrects (full account: fp16FahamuAIFSv2/ts-mjo/MJO_ERROR_POSTMORTEM.md)
  rmm_basis.npz was fitted to the official RMM on ERA5 band anomalies WITH the 120-day
  trailing mean removed (lowfreq_removed = True); vpm_index.py projects forecasts WITHOUT it
  (--lowfreq never passed). The slow background therefore projects into the PCs as a
  near-constant offset: hindcast yearly offsets correlate with OND ONI at -0.83 / +0.86, and in
  the 2026 El Nino (ONI +2.7) it was (-1.6..-2.4, +1.2..+2.6) on every cycle -> every member
  in phase 8/1, P(inactive) ~ 0, DJF week-1 MJO skill -0.52 (rank 47/51).

The correction (the projection is linear, so the background is an offset in PC space)
  own  = member-mean PC(day 0) - observed RMM(init)            this cycle's day-0 offset
  bg   = mean(own, day-0 offsets of the previous <= 2 weekly cycles)   background estimate
  PC'(L) = PC(L) - bg - exp(-L / TAU) * (own - bg)             TAU = 7 days
  P = (1 - w) * member fractions + w * MJO_CLIM                w = 0.25
  With no previous cycle given, bg = own: the single-day anchor of 2026-12-22 (w was 0.30).

Evidence (review_checks/mjo_method_check2.py, mjo_rt2026.py; BSS vs AI-WQ 20-yr climatology)
  hindcast 240 cases : raw +0.157 | single anchor +0.235 | smooth background + transient +0.266
  hindcast 1126 inits: single anchor +0.257 | mean of last 3 cycles +0.276
  2026, 14 cases     : raw -0.596 | single anchor +0.272 | 3-cycle mean + transient +0.307
  This is a stand-in for the proper 120-day removal (needs 120 days of analysed fields).

Observed RMM: BoM daily feed (Gottschalk10 OLR + ACCESS winds, ~2-day lag; RMM1 runs +0.1..+0.4
above AI-WQ's obs), or --rmm R1,R2 for the init date. AI-WQ's own obs arrive > 1 week late.

    python mjo_anchor.py --in F.nc --date 20261224 [--prev-dir DIR] [--out G.nc]
    DIR holds earlier cycles' mjo_probs_<YYYYMMDD>_bchc.nc (colab/hc_fetch_inputs.py); files
    7-21 days before --date are used.
"""
import argparse
import datetime as dt
import glob
import os
import urllib.request

import numpy as np
import xarray as xr

import hc_bc15 as H

BOM_RMM = "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt"
MJO_CLIM = np.array([0.37] + [0.63 / 8] * 8)       # observed category frequencies (inactive, 1-8)
TAU = 7.0


def bom_table():
    req = urllib.request.Request(BOM_RMM, headers={"User-Agent": "Mozilla/5.0 (aiwq-research)"})
    out = {}
    for ln in urllib.request.urlopen(req, timeout=60).read().decode().splitlines():
        p = ln.split()
        if len(p) >= 5 and p[0].isdigit() and abs(float(p[3])) < 900 and abs(float(p[4])) < 900:
            out[dt.date(int(p[0]), int(p[1]), int(p[2]))] = np.array([float(p[3]), float(p[4])])
    return out


def day0_offset(ds, obs_by_date):
    """(date, offset) of a product file: stored day0_offset, else member-mean raw PC - obs."""
    d = dt.date.fromisoformat(str(ds.day.values[0])[:10])
    if "day0_offset" in ds.attrs:
        return d, np.array([float(x) for x in ds.attrs["day0_offset"].split(",")])
    if "anchor_offset" in ds.attrs:                  # file already corrected, raw PCs gone
        return d, None
    if d not in obs_by_date:
        return d, None
    return d, np.array([ds.vpm1.values[:, 0].mean(), ds.vpm2.values[:, 0].mean()]) - obs_by_date[d]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", help="default: overwrite --in")
    ap.add_argument("--date", required=True, help="init YYYYMMDD (= day 0 of the file)")
    ap.add_argument("--rmm", help="observed RMM1,RMM2 at the init date (default: BoM feed)")
    ap.add_argument("--prev-dir", help="dir with earlier cycles' mjo_probs_<date>_bchc.nc")
    ap.add_argument("--tau", type=float, default=TAU, help="e-folding days of the own-day transient")
    ap.add_argument("--clim-weight", type=float, default=0.25)
    a = ap.parse_args()

    d0 = dt.datetime.strptime(a.date, "%Y%m%d").date()
    ds = xr.open_dataset(a.inp).load()
    if str(ds.day.values[0])[:10] != d0.isoformat():
        raise SystemExit(f"day 0 of {a.inp} is {str(ds.day.values[0])[:10]}, not {d0}")
    if "anchor_offset" in ds.attrs or "background_offset" in ds.attrs:
        raise SystemExit(f"{a.inp} is already corrected")
    obs_by_date = {} if a.rmm else bom_table()
    if a.rmm:
        obs_by_date[d0] = np.array([float(x) for x in a.rmm.split(",")])
    if d0 not in obs_by_date:
        raise SystemExit(f"BoM RMM has no row for {d0} yet (feed lags ~2 days); pass --rmm R1,R2")
    obs = obs_by_date[d0]
    X = np.stack([ds.vpm1.values, ds.vpm2.values], -1)                       # (member, day, 2)
    own = X[:, 0].mean(0) - obs
    used = [(d0, own)]
    if a.prev_dir:
        if a.rmm:                                    # previous dates still need the feed
            try:
                obs_by_date = {**bom_table(), d0: obs}
            except Exception as e:                   # noqa: BLE001
                print(f"  BoM feed unavailable ({e}); previous cycles without a stored offset are skipped")
        for f in sorted(glob.glob(os.path.join(a.prev_dir, "mjo_probs_*_bchc.nc"))):
            with xr.open_dataset(f) as p:
                d, off = day0_offset(p.load(), obs_by_date)
            if off is not None and 7 <= (d0 - d).days <= 21:
                used.append((d, off))
        used = sorted(used, reverse=True)[:3]
    bg = np.mean([o for _, o in used], 0)
    decay = np.exp(-np.arange(X.shape[1]) / a.tau)[None, :, None]            # (1, day, 1)
    X = X - bg - decay * (own - bg)
    ph, amp = H.phase_from_pcs(X[..., 0], X[..., 1])
    pp = np.stack([(ph == k).mean(0) for k in range(9)], 1)                  # (day, 9)
    pp = (1 - a.clim_weight) * pp + a.clim_weight * MJO_CLIM
    assert np.allclose(pp.sum(1), 1)
    ds["MJO_phase_probability"] = (("day", "MJO_phase"), pp)
    ds["vpm1"] = (("member", "day"), X[..., 0]); ds["vpm2"] = (("member", "day"), X[..., 1])
    ds["amplitude"] = (("member", "day"), amp); ds["phase"] = (("member", "day"), ph)
    f2 = lambda v: f"{v[0]:+.3f},{v[1]:+.3f}"
    ds.attrs.update(anchor_obs_rmm=f2(obs), day0_offset=f2(own), background_offset=f2(bg),
                    background_cycles=" ".join(f"{d:%Y%m%d}:{f2(o)}" for d, o in used),
                    transient_tau_days=a.tau, clim_weight=a.clim_weight,
                    basis_kind="regression onto official RMM (rmm_basis.npz), no rotation",
                    rmm_rotation="none needed: basis fitted to the official RMM",
                    lowfreq_removed="approximated in PC space by mjo_anchor.py (day-0 offsets vs observed RMM)",
                    anchor_note="mjo_anchor.py: PC - bg - exp(-L/tau)*(own - bg), then blended toward MJO_CLIM")
    out = a.out or a.inp
    tmp = out + ".tmp"                 # write beside, then replace: writing over the file
    ds.to_netcdf(tmp)                  # still open for reading failed with EACCES (27 Dec)
    ds.close()
    os.replace(tmp, out)
    print(f"corrected {X.shape[0]} members: obs RMM {obs.round(2)}; day-0 offset {own.round(2)}; background "
          f"{bg.round(2)} from {[f'{d:%m%d}' for d, _ in used]}; tau {a.tau} d; blend {a.clim_weight}; "
          f"P(inactive) at +7/14/21/28 d {pp[[7, 14, 21, 28], 0].round(2)} -> {out}")


if __name__ == "__main__":
    main()
