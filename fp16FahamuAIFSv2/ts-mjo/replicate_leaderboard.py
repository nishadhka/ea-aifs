# Usage: python replicate_leaderboard.py DIR MJO_OBS_DIR
#   DIR/sub: our ECBox forecast_submissions/20261112/*_Fahamu_*.nc; DIR/ref: AI-WQ climatologies/observations
#   and land_sea_mask_1pt5DEG.nc (fetched with the ECBox token); MJO_OBS_DIR: MJO_obs_DAILY_<Monday>.nc files.
# Reproduced the DJF 2026 week-1 leaderboard exactly (tas/mslp/pr, TS per basin, MJO +21d=w1, +28d=w2).
"""Replicate AI-WQ leaderboard scores for our 20261112 submissions with AI_WQ_package functions."""
import sys, glob, io, contextlib, numpy as np, pandas as pd, xarray as xr
from AI_WQ_package import forecast_evaluation as FE
from AI_WQ_package.retrieve_evaluation_data import change_lat_long_coord_names as ren
D, OB = sys.argv[1], sys.argv[2]
q = lambda f: contextlib.redirect_stdout(io.StringIO())
lsm = xr.open_dataarray(f"{D}/ref/land_sea_mask_1pt5DEG.nc").squeeze().reset_coords("time", drop=True)
VAL = {"p1": "20261130", "p2": "20261207"}
def lat(da):
    try: return ren(da)
    except Exception: return da
def obs_of(f):
    ds = xr.open_dataset(f).squeeze()
    ds = ds.drop_dims("bnds", errors="ignore").drop_vars("time_bnds", errors="ignore")
    return lat(ds.to_array().squeeze())
res = {}
for m in ("fp16FahamuAIFSv2", "bcfp16FahamuAIFSv2"):
    for p, v in VAL.items():
        for var, kind in (("tas", "WEEKLYMEAN"), ("mslp", "WEEKLYMEAN"), ("pr", "WEEKLYSUM")):
            fc = lat(xr.open_dataarray(f"{D}/sub/{var}_20261112_{p}_Fahamu_{m}.nc").squeeze())
            ob = obs_of(f"{D}/ref/{var}_obs_{kind}_{v}.nc")
            cl = lat(xr.open_dataarray(f"{D}/ref/{var}_20yrCLIM_{kind}_quintiles_{v}.nc").squeeze())
            with q(None): r = float(FE.work_out_RPSS(fc, FE.conditional_obs_probs(ob, cl), var, lsm).compute())
            res[(m, p, var)] = r
        fc = xr.open_dataarray(f"{D}/sub/TS_20261112_{p}_Fahamu_{m}.nc").squeeze()
        ob = xr.open_dataarray(f"{D}/ref/TSdays_obs_WEEKLYSUM_{v}.nc").squeeze()
        cl = xr.open_dataarray(f"{D}/ref/TS_20yrCLIM_WEEKLYTSDAYS_terciles_{v}.nc").squeeze()
        with q(None):
            op = FE.conditional_obs_probs(ob, cl)
            rf = FE.calculate_RPS_TS(fc, op); rc = FE.calculate_RPS_TS(op.where(False, 1 / 3), op)
        for b in ("SWIO", "SEIO"):
            res[(m, p, "TS " + b)] = float(1 - rf.sel(basin=b) / rc.sel(basin=b))
        res[(m, p, "TS avg(SWIO,SEIO)")] = np.mean([res[(m, p, "TS SWIO")], res[(m, p, "TS SEIO")]])
        res[(m, p, "TS obs/bounds")] = " ".join(f"{b}:{float(ob.sel(basin=b)):.0f}[{float(cl.sel(basin=b)[0]):.0f},{float(cl.sel(basin=b)[1]):.0f}] P={np.round(fc.sel(basin=b).values,2).tolist()}" for b in ("SWIO", "SEIO"))
    # MJO: one file, 4 valid times
    fc = xr.open_dataarray(f"{D}/sub/MJO_20261112_p1_Fahamu_{m}.nc").squeeze()
    obs = xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(OB + "/*.nc"))], "time").to_dataframe()
    obs.index = pd.to_datetime(obs.index).normalize()
    for t in fc.valid_time.values:
        d = pd.Timestamp(t).normalize(); o = obs.loc[d]; c = 0 if o.amplitude < 1 else int(o.phase)
        e = np.zeros(9); e[c] = 1
        cl = xr.open_dataarray(f"{D}/ref/MJO_20yrCLIM_DAILYprobs_{d:%Y%m%d}.nc").squeeze().values
        p_ = fc.sel(valid_time=t).values
        res[(m, "MJO", f"{d:%m-%d} obs={c}")] = f"BSS {1 - np.mean((p_ - e)**2) / np.mean((cl - e)**2):+.3f}  P(obs)={p_[c]:.2f} clim={cl[c]:.2f}"
for k, v in res.items(): print(k, v if isinstance(v, str) else f"{v:+.3f}")
