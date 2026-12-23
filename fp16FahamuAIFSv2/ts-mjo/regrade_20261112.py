"""Regrade the 20261112 Fahamu submissions with the 2026-12 MJO/TS changes, AI-WQ 3.37 scoring.

Usage: python regrade_20261112.py SCRATCH   (SCRATCH holds val1112/{sub,ref} from ECBox, mjo_rt/1112 member
mjo_probs.nc, mjo_obs26 MJO_obs_DAILY_*.nc, ts1112/m*.nc member ts_days.nc, ts_hc/ib/IBTrACS.ALL.v04r01.nc)."""
import sys, glob, datetime as dt, numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, "/home/ubuntu/nishadhka-work/ea-aifs/fp16FahamuAIFSv2/ts-mjo")
from mjo_index import phase_from_pcs
from ts_days import tercile_probs
import score_ts_calib as tc
from AI_WQ_package import forecast_evaluation as FE
S = sys.argv[1]; V = f"{S}/val1112"
MJO_CLIM = np.array([0.37] + [0.63 / 8] * 8)
# ---------- MJO
fs = sorted(glob.glob(f"{S}/mjo_rt/1112/**/*.nc", recursive=True))
X = np.stack([np.stack([xr.open_dataset(f).vpm1.values.ravel(), xr.open_dataset(f).vpm2.values.ravel()], 1) for f in fs])
off = X[:, 0].mean(0) - np.array([0.21536307, -2.2767835])          # BoM RMM 2026-11-12
Xa = X - off
ob = xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(S + "/mjo_obs26/*.nc"))], "time").to_dataframe()
ob.index = pd.to_datetime(ob.index).normalize()
def probs(Z, L):
    c, _ = phase_from_pcs(Z[:, L, 0], Z[:, L, 1]); return np.bincount(c, minlength=9) / len(c)
sub = {m: xr.open_dataarray(f"{V}/sub/MJO_20261112_p1_Fahamu_{m}.nc").squeeze() for m in ("fp16FahamuAIFSv2", "bcfp16FahamuAIFSv2")}
print(f"MJO ({len(fs)} members; day-0 offset {off.round(2)})   BSS vs official AI-WQ climatology")
print("  lag  valid  obs | submitted fp16 | submitted bc | new: anchored+blend0.3 (both entries)")
for L in (7, 14, 21, 28):
    d = pd.Timestamp("2026-11-12") + pd.Timedelta(days=L); o = ob.loc[d]; c = 0 if o.amplitude < 1 else int(o.phase)
    e = np.zeros(9); e[c] = 1
    cl = xr.open_dataarray(f"{V}/ref/MJO_20yrCLIM_DAILYprobs_{d:%Y%m%d}.nc").squeeze().values
    bss = lambda p: 1 - np.mean((p - e) ** 2) / np.mean((cl - e) ** 2)
    pn = 0.7 * probs(Xa, L) + 0.3 * MJO_CLIM
    w = {21: " <- leaderboard window 1", 28: " <- leaderboard window 2"}.get(L, "")
    print(f"  +{L:2d}  {d:%m-%d}  {c}  | {bss(sub['fp16FahamuAIFSv2'].sel(valid_time=d).values):+.3f} (P {sub['fp16FahamuAIFSv2'].sel(valid_time=d).values[c]:.2f}) | {bss(sub['bcfp16FahamuAIFSv2'].sel(valid_time=d).values):+.3f} | {bss(pn):+.3f} (P {pn[c]:.2f}){w}")
# ---------- TS
D = tc.daily_counts(f"{S}/ts_hc/ib/IBTrACS.ALL.v04r01.nc")
ts = xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(f"{S}/ts1112/m*.nc"))], "member").storm_days
RAWW = {"ATL": 0.0, "NWP": 0.5, "SWIO": 0.9, "SEIO": 0.3}   # raw+clim/b LOYO weights (score_ts_calib.py, DJF26)
print("\nTS RPSS (AI-WQ) per basin; leaderboard Basin-averaged = mean(SWIO, SEIO)")
for wk, v in ((0, "20261130"), (1, "20261207")):
    obs = xr.open_dataarray(f"{V}/ref/TSdays_obs_WEEKLYSUM_{v}.nc").squeeze()
    bnd = xr.open_dataarray(f"{V}/ref/TS_20yrCLIM_WEEKLYTSDAYS_terciles_{v}.nc").squeeze()
    op = FE.conditional_obs_probs(obs, bnd, TS_DJF26=True); rc = FE.calculate_RPS_TS(op.where(False, 1/3), op)
    subm = xr.open_dataarray(f"{V}/sub/TS_20261112_p{wk+1}_Fahamu_fp16FahamuAIFSv2.nc").squeeze()
    F = {"submitted": subm, "raw (new binning)": xr.zeros_like(op, dtype=float), "clim freq": xr.zeros_like(op, dtype=float), "raw+clim per basin": xr.zeros_like(op, dtype=float)}
    start = dt.date(int(v[:4]), int(v[4:6]), int(v[6:]))
    for b in op.basin.values:
        lo, hi = float(bnd.sel(basin=b)[0]), float(bnd.sel(basin=b)[1])
        pr, _ = tercile_probs(ts.isel(week=wk).sel(basin=b).values.ravel(), lo, hi)
        pc, _ = tercile_probs(tc.clim_samples(D, b, start), lo, hi)
        F["raw (new binning)"].loc[dict(basin=b)] = pr; F["clim freq"].loc[dict(basin=b)] = pc
        F["raw+clim per basin"].loc[dict(basin=b)] = RAWW[b] * pr + (1 - RAWW[b]) * pc
    print(f"  week {wk+1} (valid {v}; obs SWIO {float(obs.sel(basin='SWIO')):.0f}, SEIO {float(obs.sel(basin='SEIO')):.0f}; bounds SWIO {bnd.sel(basin='SWIO').values}, SEIO {bnd.sel(basin='SEIO').values})")
    for k, f in F.items():
        r = 1 - FE.calculate_RPS_TS(f.transpose(*op.dims), op) / rc
        s = {b: float(r.sel(basin=b)) for b in ("SWIO", "SEIO")}
        print(f"    {k:18s} SWIO {s['SWIO']:+.3f}  SEIO {s['SEIO']:+.3f}  avg {np.mean(list(s.values())):+.3f}   P(SWIO) {np.round(f.sel(basin='SWIO').values,2)}")
