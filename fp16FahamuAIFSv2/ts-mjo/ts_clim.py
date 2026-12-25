"""Observed tropical-storm-day climatology samples from IBTrACS, as AI-WQ builds them.

Light module (numpy + xarray only) shared by `submit_ts_mjo_cli.py` (run time) and
`score_ts_calib.py` (hindcast study).

AI-WQ (`AI_WQ_package.TS_processing`):
  count_nstormdays                    unique (storm, day) pairs with usa_wind >= 33.0454 kt whose
                                      position is inside the basin box, in a 7-day window
  compute_20yr_TStercile_climatology  1/3 and 2/3 percentiles of 100 such weekly counts: the 20
                                      preceding years x start-day offsets -4, -2, 0, +2, +4

`clim_samples` returns those 100 counts. Binning them with the same rule as the members gives
the climatological tercile frequencies. They are NOT 1/3 each: with bounds [0, 1] the "near"
bin is the frequency of storm-free weeks. Verified: obs and bounds rebuilt from these functions
equal AI-WQ's official files for 20261130 and 20261207 (score_ts_calib.py `--ref`).
"""
import datetime as dt

import numpy as np
import xarray as xr

BASINS = ["ATL", "NWP", "SWIO", "SEIO"]
BOX = {"ATL": ((0, 40), (-100, -20)), "NWP": ((0, 40), (100, 180)),
       "SWIO": ((-40, 0), (20, 90)), "SEIO": ((-40, 0), (90, 160))}
DAY0 = np.datetime64("1840-01-01", "D")
URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-"
       "ibtracs/v04r01/access/netcdf/IBTrACS.ALL.v04r01.nc")


def daily_counts(path):
    """{basin: int array indexed by days since 1840} of unique (storm, day) TS pairs."""
    ds = xr.open_dataset(path)[["time", "lat", "lon", "usa_wind"]]
    t = ds["time"].values.astype("datetime64[D]")             # floor to day (NaT stays NaT)
    lat = ds["lat"].values
    lon = ((ds["lon"].values + 180) % 360) - 180
    w = ds["usa_wind"].values
    sid = np.broadcast_to(np.arange(t.shape[0])[:, None], t.shape)
    ok = ~np.isnat(t) & np.isfinite(w) & (w >= 33.0454)
    out = {}
    for b, ((la0, la1), (lo0, lo1)) in BOX.items():
        m = ok & (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
        days = (t[m] - DAY0).astype(int)
        pairs = np.unique(np.stack([sid[m], days], 1), axis=0)
        out[b] = np.bincount(pairs[:, 1], minlength=80000)
    return out


def week_count(D, b, start):
    d = (np.datetime64(start, "D") - DAY0).astype(int)
    return int(D[b][d:d + 7].sum())


def shift_years(d, n):
    try:
        return d.replace(year=d.year + n)
    except ValueError:                    # 29 Feb
        return d.replace(year=d.year + n, day=28)


def clim_samples(D, b, start):
    """The 100 samples AI-WQ's compute_20yr_TStercile_climatology takes percentiles of."""
    return np.array([week_count(D, b, shift_years(start, yd) + dt.timedelta(days=dd))
                     for yd in range(-20, 0) for dd in (-4, -2, 0, 2, 4)], float)


def bounds_from_samples(cs):
    return float(np.nanpercentile(cs, 100 / 3)), float(np.nanpercentile(cs, 200 / 3))
