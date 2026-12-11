#!/usr/bin/env python3
"""Regional rainfall and surface summary of a gpuwm/WRF run (wrfout files).
  rain_summary.py WRFOUT_DIR [--domain d02]
Prints daily domain-mean rain, 10-day regional means/maxima (land only), cumulus share, and T2/wind means."""
import argparse, glob, os
import numpy as np, netCDF4 as nc
REGIONS = {  # name: (lat0, lat1, lon0, lon1)
    "Kenya": (-4.7, 4.6, 33.9, 41.9), "Uganda": (-1.5, 4.2, 29.6, 35.0), "Rwanda-Burundi": (-4.5, -1.0, 28.9, 30.9),
    "Tanzania": (-11.7, -1.0, 29.3, 40.4), "Ethiopia": (3.4, 14.9, 33.0, 48.0), "Somalia": (-1.7, 11.9, 41.0, 51.4),
    "South Sudan": (3.5, 12.2, 24.1, 35.9), "Sudan": (8.7, 22.0, 21.8, 38.6), "Lake Victoria basin": (-3.0, 1.0, 31.0, 35.0),
    "N Mozambique-Malawi": (-17.0, -10.5, 33.0, 41.0), "E DRC": (-10.0, 5.0, 25.0, 30.0)}
ap = argparse.ArgumentParser(); ap.add_argument("wrfout"); ap.add_argument("--domain", default="d02"); a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.wrfout, f"wrfout_{a.domain}_*")))
f0, fl = nc.Dataset(files[0]), nc.Dataset(files[-1])
lat, lon, land = np.asarray(f0["XLAT"][0]), np.asarray(f0["XLONG"][0]), np.asarray(f0["LANDMASK"][0]) > 0.5
tot = lambda d: np.asarray(d["RAINNC"][0], "f8") + np.asarray(d["RAINC"][0], "f8")
print(f"{a.domain}: {len(files)} files {os.path.basename(files[0])[11:24]} .. {os.path.basename(files[-1])[11:24]}")
daily = [f for f in files if f.endswith("_00_00_00")]
prev = None
print("daily domain-mean rain (land, mm):", end=" ")
for f in daily:
    r = tot(nc.Dataset(f))
    if prev is not None: print(f"{(r - prev)[land].mean():.1f}", end=" ")
    prev = r
print()
r, rc = tot(fl), np.asarray(fl["RAINC"][0], "f8")
print(f"total: land mean {r[land].mean():.1f} mm, max {r.max():.0f} mm, cumulus share {100 * rc.sum() / max(r.sum(), 1e-9):.0f}%")
print(f"{'region':22s} {'mean mm':>8s} {'p95 mm':>7s} {'max mm':>7s} {'max at':>14s} {'%>1mm':>6s} {'cu%':>4s}")
for n, (a0, a1, o0, o1) in REGIONS.items():
    m = land & (lat >= a0) & (lat <= a1) & (lon >= o0) & (lon <= o1)
    if m.sum() == 0: continue
    v = r[m]; k = np.argmax(np.where(m, r, -1)); j, i = np.unravel_index(k, r.shape)
    print(f"{n:22s} {v.mean():8.1f} {np.percentile(v, 95):7.0f} {v.max():7.0f} {lat[j, i]:6.1f},{lon[j, i]:6.1f} {100 * (v > 1).mean():6.0f} {100 * rc[m].sum() / max(v.sum(), 1e-9):4.0f}")
t2 = np.mean([np.asarray(nc.Dataset(f)["T2"][0])[land].mean() for f in files[::2]]) - 273.15
ws = np.mean([np.hypot(np.asarray(nc.Dataset(f)["U10"][0]), np.asarray(nc.Dataset(f)["V10"][0]))[land].mean() for f in files[::2]])
print(f"land means over the run: T2 {t2:.1f} C, 10 m wind {ws:.1f} m/s")
