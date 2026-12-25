#!/usr/bin/env python3
"""Submit the TS-days and MJO-phase products to AI Weather Quest.

`shared/forecast_submission_cli.py` only knows `tas`/`mslp`/`pr`. TS and MJO have
different shapes, different valid-time conventions and, for TS, a basin mask that
depends on the forecast month, so they go through the package API directly:

    AI_WQ_create_empty_dataarray(variable, date, period, team, model, password)
    -> fill ->
    AI_WQ_forecast_submission(...)

TS  -- (3, 4) = [below, near, above] x [ATL, NWP, SWIO, SEIO], **per forecast
       period** (1 = days 18-24, 2 = days 25-31), so two submissions.
MJO -- (9, 4) = [inactive, phases 1-8] x four valid times at init +7/14/21/28
       days. NOT split by period: one submission covers all four lags.

Tercile bounds come from AI-WQ's own published climatology,
`TS_20yrCLIM_WEEKLYTSDAYS_terciles_<validdate>.nc` on the FTP under
`/climatologies/<year>/` -- not from a self-derived climatology. Using the
official bounds is the only way the probabilities mean what the scoring assumes.

Inactive basins
---------------
`check_fc_submission.check_data_characteristics` builds a month-dependent mask:
months 6-11 activate ATL and NWP only, months 12/1/2 activate SWIO and SEIO only,
and **only the active columns are required to sum to 1**. The official bounds for
an inactive basin are 0/0, which under the binning rule would send all probability
to "above" -- a confident forecast of an out-of-season basin. So inactive columns
are filled with a uniform 1/3 instead: unscored either way, and it asserts nothing.

*** THE MJO PRODUCT IS KNOWN TO BE MISCALIBRATED ***
`ts-mjo/MJO_METHOD.md` section 5: forecast amplitudes run ~2x observed and
P(inactive) is 0.01-0.07 against an observed 0.37, because an *observed*
climatology is removed from a *model* field, leaving the model's mean-state bias
in the anomaly. It will score poorly, and category 0 will be starved. This script
submits what it is given; it does not fix that.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os

import numpy as np
import xarray as xr

MJO_LAGS = (7, 14, 21, 28)
BASINS = ["ATL", "NWP", "SWIO", "SEIO"]


def load_env(path=".env"):
    for ln in open(path):
        if "=" in ln and not ln.strip().startswith("#"):
            k, v = ln.strip().split("=", 1)
            os.environ.setdefault(k, v)


def active_basins(month):
    """AI-WQ's own rule, mirrored from check_fc_submission."""
    return [j for j in range(4)
            if (month in (6, 7, 8, 9, 10, 11) and j <= 1)
            or (month in (12, 1, 2) and j >= 2)]


def ts_scheme(init):
    """AI-WQ 3.37 TS scheme: DJF26 transitional for inits 20261112-20270204, MAM27 after.
    Same as ts-mjo/ts_days.ts_scheme."""
    return "DJF26" if "20261112" <= str(init)[:8] <= "20270204" else "MAM27"


def tercile_probs(counts, lower, upper, scheme="DJF26"):
    """Each member's storm-day count binned exactly as AI-WQ 3.37 conditional_obs_probs bins
    the observation (copy of ts-mjo/ts_days.tercile_category; conformance-tested by
    ts-mjo/test_tercile_binning.py against the installed package):

        base  : below x < lower ; near lower <= x < upper ; above x >= upper
        both  : lower == upper and x == lower -> near   (equal bounds are scored since 3.37)
        MAM27 : x == 0 and lower == 0 -> near if upper <= 1 else below
    """
    x = np.asarray(counts, float)
    cat = np.where(x < lower, 0, np.where(x >= upper, 2, 1))
    if scheme == "MAM27":
        cat = np.where((x == 0) & (lower == 0), 1 if upper <= 1 else 0, cat)
    cat = np.where((lower == upper) & (x == lower), 1, cat)
    return np.bincount(cat.ravel().astype(int), minlength=3)[:3] / cat.size


IBTRACS_DEFAULT = "/content/ibtracs/IBTrACS.ALL.v04r01.nc"


def load_ibtracs(path):
    """Daily storm counts per basin (ts-mjo/ts_clim.daily_counts) for the climatology half."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ts-mjo"))
    import ts_clim
    return ts_clim, ts_clim.daily_counts(path)


def build_ts(ts_nc, tercile_dir, period, fill_rule="all", scheme="DJF26", clim=None, clim_weight=0.0):
    """-> (3,4) for one forecast period, plus a text summary.

    ``fill_rule`` decides which basin-weeks get a real forecast and which get
    uniform 1/3:

    ``all``     every basin (default since 2026-12-23): AI-WQ 3.37 scores every basin-week,
                equal bounds included, and the binning is exact, so nothing needs a fill.
    ``clim`` = (ts_clim module, daily counts) and ``clim_weight`` w: P = (1-w) P_members +
    w P_clim, where P_clim bins the 100 IBTrACS weekly counts behind the official bounds
    (ts_clim.clim_samples) with the same rule. Why: on the 2006-2025 hindcast the members
    under-forecast storms when few members have one (fraction 0.14 -> observed 0.28), and on
    the first 10 scored basin-weeks of DJF 2026 raw scored +0.18, 0.5/0.5 +0.27
    (MJO_TS_REVIEW_20261223.md section 11.2).

    ``month``   AI-WQ's submission-check activation table (ATL/NWP in months
                6-11, SWIO/SEIO in 12/1/2). What this script has always done.
    ``bounds``  every basin-week whose published terciles are non-degenerate
                (lower != upper). This is the condition the *scorer* uses:
                ``forecast_evaluation.calculate_RPS_TS`` applies no month mask
                at all, and masks only where ``conditional_obs_probs`` set NaN
                via its ``all_equal`` test on the bounds. So a basin-week with
                real bounds is scored whatever the month, and uniform 1/3
                there scores RPSS exactly 0 by construction.
    """
    ds = xr.open_dataset(ts_nc)
    counts = ds["storm_days"].values                    # (member, week, basin)
    weeks = [str(w) for w in ds["week"].values]
    wk = period - 1                                     # period 1 -> first week
    valid = weeks[wk]
    f = os.path.join(tercile_dir,
                     f"TS_20yrCLIM_WEEKLYTSDAYS_terciles_{valid.replace('-','')}.nc")
    if not os.path.exists(f):
        raise SystemExit(f"missing official terciles {f}")
    tb = xr.open_dataset(f)
    bounds = np.asarray(list(tb.data_vars.values())[0].values)   # (2, basin)
    order = [list(tb.basin.values).index(b) for b in BASINS]
    bounds = bounds[:, order]

    act = active_basins(dt.date.fromisoformat(valid).month)
    out = np.full((3, 4), 1.0 / 3.0)
    lines = []
    for j, b in enumerate(BASINS):
        lo, up = float(bounds[0, j]), float(bounds[1, j])
        c = counts[:, wk, j]
        if fill_rule == "all":
            forecast_it, why = True, ""
        elif fill_rule == "bounds":
            forecast_it = lo != up
            why = "degenerate bounds"
        else:
            forecast_it = j in act
            why = "inactive"
        if forecast_it:
            out[:, j] = tercile_probs(c, lo, up, scheme)
            tag = "" if j in act else "  [off-table but scoreable]"
            if clim is not None and clim_weight > 0:
                tcm, D = clim
                cs = tcm.clim_samples(D, b, dt.date.fromisoformat(valid))
                pc = tercile_probs(cs, lo, up, scheme)
                mine = tcm.bounds_from_samples(cs)
                tag += (f"  [members {out[0,j]:.2f},{out[1,j]:.2f},{out[2,j]:.2f} | clim "
                        f"{pc[0]:.2f},{pc[1]:.2f},{pc[2]:.2f} | w {clim_weight}]")
                if abs(mine[0] - lo) > 1e-6 or abs(mine[1] - up) > 1e-6:
                    tag += f"  !! IBTrACS bounds {mine[0]:.0f}/{mine[1]:.0f} differ from official"
                out[:, j] = (1 - clim_weight) * out[:, j] + clim_weight * pc
        else:
            tag = f"  [{why} -> uniform 1/3]"
        lines.append(f"    {b:5s} bounds {lo:4.0f}/{up:4.0f}  mean {c.mean():5.2f} days  "
                     f"P(below,near,above) = {out[0,j]:.2f},{out[1,j]:.2f},{out[2,j]:.2f}{tag}")
    return out, valid, act, lines


# Observed climatological frequencies of the 9 MJO categories (inactive, phases 1-8):
# P(inactive) ~0.37 (ts-mjo/MJO_METHOD.md section 5), the rest shared evenly over the phases.
MJO_CLIM = np.array([0.37] + [0.63 / 8] * 8)


def build_mjo(mjo_nc, clim_weight=0.0):
    """-> (9,4) at init +7/14/21/28 days. clim_weight w blends toward the observed category
    climatology: P = (1-w) P_model + w P_clim. The AIFS VPM MJO is over-confident (amplitude ~2x,
    P(inactive) ~0) and scored RPSS -0.52 in DJF week 1; a blend bounds that loss."""
    ds = xr.open_dataset(mjo_nc)
    P = ds["MJO_phase_probability"].values              # (day, 9)
    days = [str(d) for d in ds["day"].values]
    if max(MJO_LAGS) >= P.shape[0]:
        raise SystemExit(f"product has {P.shape[0]} days, needs > {max(MJO_LAGS)}")
    arr = P[list(MJO_LAGS), :].T
    if clim_weight:
        arr = (1 - clim_weight) * arr + clim_weight * MJO_CLIM[:, None]
    if not np.allclose(arr.sum(axis=0), 1.0, atol=1e-6):
        raise SystemExit(f"columns do not sum to 1: {arr.sum(axis=0)}")
    a = ds.attrs
    note = (f"background removed: {a.get('background_offset', a.get('anchor_offset'))} "
            f"(mjo_anchor.py), blend {a.get('clim_weight')}" if "anchor_offset" in a or "background_offset" in a
            else "!! RAW index: low-frequency background NOT removed -- run mjo_anchor.py first "
                 "(MJO_TS_REVIEW_20261223.md section 11.1)")
    return arr, [days[i][:10] for i in MJO_LAGS], note


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="init YYYYMMDD")
    ap.add_argument("--ts-nc")
    ap.add_argument("--tercile-dir")
    ap.add_argument("--mjo-nc")
    ap.add_argument("--mjo-clim-weight", type=float, default=0.0,
                    help="blend MJO probabilities toward the observed category climatology (0-1)")
    ap.add_argument("--variables", nargs="+", default=["TS", "MJO"],
                    choices=["TS", "MJO"])
    # default "all" since 2026-12-23: AI-WQ 3.37 scores every TS basin-week, equal bounds
    # included (12 Nov SWIO/SEIO [0,0] were scored; flat 1/3 there gave RPSS 0 vs median 0.55).
    ap.add_argument("--fill-rule", choices=("all", "month", "bounds"), default="all",
                    help="which basin-weeks get uniform 1/3: all = none (default); month = "
                         "AI-WQ's activation table; bounds = lower == upper")
    ap.add_argument("--ts-scheme", choices=("auto", "DJF26", "MAM27"), default="auto",
                    help="AI-WQ 3.37 tercile scheme; auto picks from --date")
    ap.add_argument("--ts-clim-weight", type=float, default=0.5,
                    help="weight of the IBTrACS climatological tercile frequency in the TS "
                         "forecast (default 0.5; 0 = members only)")
    ap.add_argument("--ibtracs", default=os.environ.get("HC_IBTRACS", IBTRACS_DEFAULT),
                    help="IBTrACS.ALL.v04r01.nc (needed when --ts-clim-weight > 0)")
    ap.add_argument("--dry-run", action="store_true",
                    help="build and validate the arrays, print them, submit nothing")
    ap.add_argument("--env-file", default=".env")
    args = ap.parse_args()

    load_env(args.env_file)
    team = os.environ["AIWQ_TEAM_NAME"]
    model = os.environ.get("AIWQ_MODEL_NAME_V2") or os.environ["AIWQ_MODEL_NAME_FP16"]
    # SUBMISSION goes via ECBox and needs the ecbox TOKEN. Retrieval goes over FTP
    # and needs AIWQ_PASSWORD. The package takes ONE `password` argument for both
    # (`ftp_or_ecbox_loading` uses it as the FTP password, then as a Branca token),
    # so passing the wrong one fails with `403 "Not a Branca token"` and
    # "Could not list files from location '/forecast_submissions'" -- an auth error
    # that reads like a path error. Same precedence as shared/forecast_submission_cli.py.
    pw = (os.environ.get("AIWQ_ECBOX_TOKEN") or os.environ.get("ecbox")
          or os.environ["AIWQ_PASSWORD"])
    ftp_pw = os.environ["AIWQ_PASSWORD"]
    from AI_WQ_package import forecast_submission as FS
    print(f"team={team}  model={model}  init={args.date}  "
          f"cred={'ecbox token' if pw != ftp_pw else 'AIWQ_PASSWORD (fallback)'}"
          + ("   [DRY RUN]" if args.dry_run else ""))

    jobs = []
    if "TS" in args.variables:
        if not (args.ts_nc and args.tercile_dir):
            raise SystemExit("TS needs --ts-nc and --tercile-dir")
        clim = None
        if args.ts_clim_weight > 0:
            if not os.path.exists(args.ibtracs):
                raise SystemExit(f"--ts-clim-weight {args.ts_clim_weight} needs IBTrACS at {args.ibtracs} "
                                 f"(curl -o it from NCEI, see ts-mjo/ts_clim.URL) or pass --ts-clim-weight 0")
            clim = load_ibtracs(args.ibtracs)
        for period in (1, 2):
            sch = ts_scheme(args.date) if args.ts_scheme == "auto" else args.ts_scheme
            arr, valid, act, lines = build_ts(args.ts_nc, args.tercile_dir, period, args.fill_rule, sch,
                                              clim, args.ts_clim_weight)
            print(f"\nTS period {period}  (days {18 if period==1 else 25}-"
                  f"{24 if period==1 else 31}, valid week {valid})")
            print("\n".join(lines))
            s = arr[:, act].sum(axis=0)
            print(f"    active columns {[BASINS[j] for j in act]} sum to {np.round(s,6)}")
            jobs.append(("TS", str(period), arr))
    if "MJO" in args.variables:
        if not args.mjo_nc:
            raise SystemExit("MJO needs --mjo-nc")
        arr, vd, note = build_mjo(args.mjo_nc, args.mjo_clim_weight)
        print(f"\nMJO  valid {', '.join(vd)}  (init +7/14/21/28)")
        print(f"    modal category per lag: {[int(np.argmax(arr[:,j])) for j in range(4)]}")
        print(f"    P(inactive):            {np.round(arr[0],3)}")
        print(f"    {note}")
        jobs.append(("MJO", "1", arr))

    if args.dry_run:
        print("\nDRY RUN: nothing submitted.")
        return

    ok = 0
    for var, period, arr in jobs:
        try:
            da = FS.AI_WQ_create_empty_dataarray(var, args.date, period, team, model, pw)
            da[:] = arr
            FS.AI_WQ_forecast_submission(da, var, args.date, period, team, model, pw)
            print(f"  submitted {var} period {period}")
            ok += 1
        except Exception as e:
            print(f"  FAILED {var} period {period}: {e}")
    print(f"\n{ok}/{len(jobs)} submitted")


if __name__ == "__main__":
    main()
