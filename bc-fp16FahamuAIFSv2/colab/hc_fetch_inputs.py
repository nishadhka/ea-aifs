"""Inputs the MJO and TS post-processing need at submission time, fetched onto the runtime.

    python3 hc_fetch_inputs.py --date 20261224 [--env-file /root/.aiwq.env]

  /content/mjo_prev/     raw MJO products of the cycles 7 and 14 days earlier (source.coop
                         hc-products/<MMDD>/raw_out/mjo_probs_<date>_bchc.nc) -> mjo_anchor.py
                         --prev-dir, for the multi-cycle background offset
  /content/ts_terciles/  the OFFICIAL TS tercile bounds for the two valid weeks, from ECBox
                         climatologies/<year>/ (replaces the ones Phase A computes itself from the
                         current IBTrACS: for 20270111 SEIO those gave 0/2, official 0/1)
  /content/ibtracs/      IBTrACS.ALL.v04r01.nc (NCEI) if absent -> climatology half of the TS
                         forecast (submit_ts_mjo_cli.py --ts-clim-weight)
Every item is best effort: a failure is printed and the others continue.
"""
import argparse
import datetime as dt
import os
import urllib.request

import sc_io

IB = "/content/ibtracs/IBTrACS.ALL.v04r01.nc"
IB_URL = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-"
          "ibtracs/v04r01/access/netcdf/IBTrACS.ALL.v04r01.nc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--env-file", default="/root/.aiwq.env")
    a = ap.parse_args()
    d0 = dt.datetime.strptime(a.date, "%Y%m%d").date()

    os.makedirs("/content/mjo_prev", exist_ok=True)
    for k in (7, 14):
        d = d0 - dt.timedelta(days=k)
        name = f"mjo_probs_{d:%Y%m%d}_bchc.nc"
        try:
            sc_io.get(f"{sc_io.BASE}/hc-products/{d:%m%d}/raw_out/{name}", f"/content/mjo_prev/{name}", tries=2)
            print("previous MJO", name)
        except Exception as e:                       # noqa: BLE001
            print(f"previous MJO {name}: not available ({type(e).__name__})")

    os.makedirs("/content/ts_terciles", exist_ok=True)
    try:
        for ln in open(a.env_file):
            if "=" in ln and not ln.strip().startswith("#"):
                k, v = ln.strip().split("=", 1); os.environ.setdefault(k, v)
        from sites.sdk.sites import Site, Authenticator
        cm = Site.from_space_and_name(space="ecbox", name="AI_Weather_Quest").get_content_manager(
            authenticator=Authenticator.from_token(token=os.environ["ecbox"]))
        for k in (18, 25):
            v = d0 + dt.timedelta(days=k)
            name = f"TS_20yrCLIM_WEEKLYTSDAYS_terciles_{v:%Y%m%d}.nc"
            try:
                b = cm.download(remote_path=f"climatologies/{v:%Y}/{name}")
                open(f"/content/ts_terciles/{name}", "wb").write(b)
                print("official terciles", name)
            except Exception as e:                   # noqa: BLE001
                print(f"official terciles {name}: not available ({type(e).__name__}); keeping any local file")
    except Exception as e:                           # noqa: BLE001
        print(f"ECBox not reachable ({type(e).__name__}: {e}); keeping local terciles")

    if not (os.path.exists(IB) and os.path.getsize(IB) > 10 << 20):
        os.makedirs(os.path.dirname(IB), exist_ok=True)
        try:
            urllib.request.urlretrieve(IB_URL, IB); print("IBTrACS downloaded")
        except Exception as e:                       # noqa: BLE001
            print(f"IBTrACS download failed ({e})")
    else:
        print("IBTrACS present")


if __name__ == "__main__":
    main()
