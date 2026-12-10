"""Sanity checks of one member's HourGlass output (Phase 1): diurnal cycle of 2t over East Africa,
hour-to-hour changes at the 6-hour boundaries vs inside the windows, and the HourGlass 6-hour
rain sum vs the AIFS 6-hour tp.   python hg_check.py OUT.nc STATES_DIR"""
import sys
import numpy as np, xarray as xr
ds = xr.open_dataset(sys.argv[1]); S = sys.argv[2]
lat, lon = ds.lat.values, ((ds.lon.values + 180) % 360) - 180
steps = ds.step.values
land = np.load(f"{S}/const.npz")["lsm"]
c = np.load(f"{S}/const.npz"); glat, glon = c["lat"], ((c["lon"] + 180) % 360) - 180
ea = (glat >= -12) & (glat <= 18) & (glon >= 22) & (glon <= 55)
lsm_ea = land[ea] > 0.5
t2 = ds["2t"].values - 273.15
print("2t over East African land, mean by UTC hour (init 00 UTC):")
for h in range(24):
    sel = (steps % 24) == h
    if sel.any(): print(f"  {h:02d} UTC  {t2[sel][:, lsm_ea].mean():6.2f} C")
d = np.abs(np.diff(t2, axis=0))[:, lsm_ea].mean(1)            # |dT| between consecutive hours
bd = np.array([(steps[i + 1] - 1) % 6 == 0 for i in range(len(steps) - 1)])   # hour 6->7 crossings
print(f"mean |d2t| per hour: inside windows {d[~bd].mean():.3f} K, across 6-h boundaries {d[bd].mean():.3f} K")
nb = np.where(~np.isnan(ds['tp'].values).any(1))[0]
for t in range(6, int(steps.max()), 6):
    k = (steps > t) & (steps <= t + 6)
    hg = ds["tp"].values[k].sum(0)
    ai = np.load(f"{S}/step_{t + 6:03d}.npz")["tp"][ea] if __import__('os').path.exists(f"{S}/step_{t + 6:03d}.npz") else None
    if ai is not None and t in (6, 30, 66):
        print(f"  tp {t}-{t+6} h: HourGlass sum {hg.mean()*1000:.3f} mm, AIFS {ai.mean()*1000:.3f} mm (EA mean); "
              f"max hourly {ds['tp'].values[k].max()*1000:.1f} mm/h")
print("tcc range", float(ds.tcc.min()), float(ds.tcc.max()), "| ssrd max (J/m2 per h)", float(ds.ssrd.max()))
