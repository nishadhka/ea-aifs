"""Anchor the AIFS member MJO index to the observed RMM at the initial time, then blend toward
climatology. Post-processes any product file that carries member PCs (vpm1/vpm2, member x day),
e.g. hc_raw_mjo.py's mjo_probs_<date>_bchc.nc, and rewrites MJO_phase_probability.

Why (2026-12-22, DJF week 1 MJO RPSS -0.52, rank 47/51):
  The VPM index is built without removing the preceding 120-day mean (lowfreq_removed = none),
  so a low-frequency (ENSO-like) background stays in the PCs as a near-constant offset. On day 0
  of the 2026 inits the member-mean minus observed RMM was (-2.0,+1.7) 12 Nov, (-1.5,+1.5) 19 Nov,
  (-1.3,+2.6) 26 Nov -- every member pushed to phase 8/1, P(inactive) ~0. The hindcast shows the
  same per-year offsets (largest in El Nino 2015: -1.6,+1.2), averaging ~0 over 20 years.
  Because the projection is linear, removing that background = subtracting the day-0 offset from
  every member and lead day.

Scored (ts-mjo/score_mjo_blend.py cases, BSS vs AI-WQ 20-yr reference, cross-validated by year):
  raw + blend 0.4 : +0.150      anchored (scale 1) + blend 0.3 : +0.234   (+7 d: 0.25 -> 0.47)
  2026 real-time inits (9 scoreable cases): raw -0.50, raw+blend 0.4 -0.15, anchored+0.3 +0.30.

Observed RMM at the init date: BoM daily feed (Gottschalk10 OLR+ACCESS winds, ~2-day lag), or
--rmm R1,R2 by hand.

    python mjo_anchor.py --in F.nc --date 20261224 [--out G.nc] [--scale 1] [--clim-weight 0.3]
"""
import argparse
import datetime as dt
import urllib.request

import numpy as np
import xarray as xr

import hc_bc15 as H

BOM_RMM = "https://www.bom.gov.au/clim_data/IDCKGEM000/rmm.74toRealtime.txt"
MJO_CLIM = np.array([0.37] + [0.63 / 8] * 8)       # observed category frequencies (inactive, 1-8)


def bom_rmm(date):
    req = urllib.request.Request(BOM_RMM, headers={"User-Agent": "Mozilla/5.0 (aiwq-research)"})
    txt = urllib.request.urlopen(req, timeout=60).read().decode()
    for ln in txt.splitlines():
        p = ln.split()
        if len(p) >= 5 and p[0].isdigit() and dt.date(int(p[0]), int(p[1]), int(p[2])) == date:
            r1, r2 = float(p[3]), float(p[4])
            if abs(r1) > 900 or abs(r2) > 900:
                raise SystemExit(f"BoM RMM missing value on {date}")
            return np.array([r1, r2])
    raise SystemExit(f"BoM RMM has no row for {date} yet (feed lags ~2 days); pass --rmm R1,R2")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", help="default: overwrite --in")
    ap.add_argument("--date", required=True, help="init YYYYMMDD (= day 0 of the file)")
    ap.add_argument("--rmm", help="observed RMM1,RMM2 at the init date (default: BoM feed)")
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of the day-0 offset removed")
    ap.add_argument("--clim-weight", type=float, default=0.3)
    a = ap.parse_args()

    d0 = dt.datetime.strptime(a.date, "%Y%m%d").date()
    ds = xr.open_dataset(a.inp).load()
    if str(ds.day.values[0])[:10] != d0.isoformat():
        raise SystemExit(f"day 0 of {a.inp} is {str(ds.day.values[0])[:10]}, not {d0}")
    if "anchor_offset" in ds.attrs:
        raise SystemExit(f"{a.inp} is already anchored")
    obs = np.array([float(x) for x in a.rmm.split(",")]) if a.rmm else bom_rmm(d0)
    X = np.stack([ds.vpm1.values, ds.vpm2.values], -1)                       # (member, day, 2)
    off = X[:, 0].mean(0) - obs
    X = X - a.scale * off
    ph, amp = H.phase_from_pcs(X[..., 0], X[..., 1])
    pp = np.stack([(ph == k).mean(0) for k in range(9)], 1)                  # (day, 9)
    pp = (1 - a.clim_weight) * pp + a.clim_weight * MJO_CLIM
    assert np.allclose(pp.sum(1), 1)
    ds["MJO_phase_probability"] = (("day", "MJO_phase"), pp)
    ds["vpm1"] = (("member", "day"), X[..., 0]); ds["vpm2"] = (("member", "day"), X[..., 1])
    ds["amplitude"] = (("member", "day"), amp); ds["phase"] = (("member", "day"), ph)
    ds.attrs.update(anchor_obs_rmm=f"{obs[0]:+.3f},{obs[1]:+.3f}",
                    anchor_offset=f"{off[0]:+.3f},{off[1]:+.3f}", anchor_scale=a.scale,
                    clim_weight=a.clim_weight, anchor_note="mjo_anchor.py: day-0 offset to observed "
                    "RMM removed from all members/days, then blended toward MJO_CLIM")
    out = a.out or a.inp
    ds.to_netcdf(out)
    print(f"anchored {len(X)} members: obs RMM {obs.round(2)}, offset {off.round(2)} x{a.scale}, "
          f"blend {a.clim_weight}; P(inactive) at +7/14/21/28 d {pp[[7, 14, 21, 28], 0].round(2)} -> {out}")


if __name__ == "__main__":
    main()
