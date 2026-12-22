#!/usr/bin/env python
"""Choose the climatology-blend weight w for the AIFS-ENS MJO phase probabilities,
P = (1-w) P_model + w P_clim  (P_clim = submit_ts_mjo_cli.MJO_CLIM = [0.37] + [0.63/8]*8),
by scoring the fp16FahamuAIFSv2 hindcasts (11 members, inits 1112/1119/1126, 2006-2025)
against the AI-WQ observed MJO at init + 7/14/21/28 days.

Scoring replicates AI-WQ (AI_WQ_package 3.35):
  * obs one-hot, retrieve_evaluation_data.retrieve_daily_MJO_obs: category 0 if
    amplitude < 1 else `phase` (1-8)  -- from MJO_DAILY_<YYYY>.nc
  * score, forecast_evaluation.calculate_MJO_brier_score: mean over the 9 MJO_phase
    categories of (p - o)^2 -- a multi-category Brier score, unordered, NOT cumulative
  * reference, MJO_processing.compute_20yr_MJOprob_climatology at the valid date:
    category frequencies over the previous 20 years (year-20 .. year-1), days -4,-2,0,2,4
  * skill = 1 - sum(BS_fc) / sum(BS_ref), pooled over cases
A cumulative (ordered 0..8) RPSS is also printed for comparison only; AI-WQ does not use it.

Variants: raw = member fractions from vpm1/vpm2; map = hc_bc15.mjo_fit/mjo_apply per lead-day
bin, fitted leave-one-year-out (all three init dates of the held-out year excluded).

Usage (needs xarray+netCDF4; the AI-WQ venv has both):
  python score_mjo_blend.py --hc-dir <dir with MMDD/YYYY/mNNN/mjo_probs.nc> \
         --obs-dir /home/ubuntu/bc-aifs-1112/aiwq_mjo
"""
import argparse
import glob
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import xarray as xr
from dateutil.relativedelta import relativedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mjo_index import phase_from_pcs  # noqa: E402

LAGS = (7, 14, 21, 28)
MDS = ("1112", "1119", "1126")
YEARS = range(2006, 2026)
MJO_CLIM = np.array([0.37] + [0.63 / 8] * 8)
WS = np.round(np.arange(0, 1.0001, 0.1), 2)
MJO_BINS = [(1, 7), (8, 14), (15, 18), (19, 25), (26, 33)]   # as hc_bc15.py


def mjo_fit(Xm, Yo):                     # hc_bc15.mjo_fit
    A = np.c_[Xm, np.ones(len(Xm))]
    return np.linalg.lstsq(A, Yo, rcond=None)[0]


def probs(pcs):
    """(k, 2) member PCs -> (9,) member fractions."""
    c, _ = phase_from_pcs(pcs[:, 0], pcs[:, 1])
    return np.bincount(c, minlength=9) / len(c)


def load(hc_dir, obs_dir):
    o = xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(f"{obs_dir}/MJO_DAILY_*.nc"))], "time")
    o = o.load()
    t = o.time.to_index()
    cat = np.where(o.amplitude.values < 1.0, 0, o.phase.values.astype(int))
    obs = dict(zip(t, cat))
    rmm = dict(zip(t, np.c_[o.RMM1.values, o.RMM2.values]))
    phs = dict(zip(t, o.phase.values.astype(int)))     # what the AI-WQ climatology counts

    def clim(d):
        s = [phs.get(d + relativedelta(years=k) + timedelta(days=j))
             for k in range(-20, 0) for j in (-4, -2, 0, 2, 4)]
        s = np.array([x for x in s if x is not None])
        return np.bincount(s, minlength=9) / len(s), len(s)

    cases, nmem = [], []
    for md in MDS:
        for y in YEARS:
            fs = sorted(glob.glob(f"{hc_dir}/{md}/{y}/m*/mjo_probs.nc"))
            if not fs:
                print(f"  {md}/{y}: no members, skipped")
                continue
            X = []
            for f in fs:
                d = xr.open_dataset(f)
                X.append(np.stack([d.vpm1.values[0], d.vpm2.values[0]], 1))   # (34, 2)
                d0 = datetime.strptime(str(d.day.values[0])[:10], "%Y-%m-%d")
            X = np.stack(X)                                                    # (k, 34, 2)
            nmem.append(len(fs))
            assert d0 == datetime(y, int(md[:2]), int(md[2:]))
            for lag in LAGS:
                v = d0 + timedelta(days=lag)
                if v not in obs:
                    continue
                pr, n = clim(v)
                cases.append(dict(md=md, year=y, lag=lag, X=X, obs=obs[v], yo=rmm[v],
                                  Yfull=np.stack([rmm[d0 + timedelta(days=k)] for k in range(34)]),
                                  ref=pr, nref=n))
    return cases, nmem


def bs(p, o):
    e = np.zeros(9); e[o] = 1
    return np.mean((p - e) ** 2, -1)


def rps(p, o):
    e = np.zeros(9); e[o] = 1
    return np.sum((np.cumsum(p, -1) - np.cumsum(e)) ** 2, -1)


def skill(P, cases, idx, w, f=bs):
    num = sum(f((1 - w) * P[i] + w * MJO_CLIM, cases[i]["obs"]) for i in idx)
    den = sum(f(cases[i]["ref"], cases[i]["obs"]) for i in idx)
    return 1 - num / den


def table(name, P, cases, f=bs):
    lagidx = {L: [i for i, c in enumerate(cases) if c["lag"] == L] for L in LAGS}
    allidx = list(range(len(cases)))
    print(f"\n### {name}: skill vs AI-WQ 20-yr daily climatology ({f.__name__.upper()})")
    print("| w | " + " | ".join(f"+{L}d" for L in LAGS) + " | all |")
    print("|---|" + "---|" * (len(LAGS) + 1))
    best = {}
    for w in WS:
        row = [skill(P, cases, lagidx[L], w, f) for L in LAGS] + [skill(P, cases, allidx, w, f)]
        for k, v in zip(list(LAGS) + ["all"], row):
            if k not in best or v > best[k][1]:
                best[k] = (w, v)
        print(f"| {w:.1f} | " + " | ".join(f"{v:+.3f}" for v in row) + " |")
    fine = np.round(np.arange(0, 1.0001, 0.01), 2)
    for k in list(LAGS) + ["all"]:
        idx = allidx if k == "all" else lagidx[k]
        s = [skill(P, cases, idx, w, f) for w in fine]
        print(f"  best w {k}: grid {best[k][0]:.1f} ({best[k][1]:+.3f}); "
              f"0.01-grid {fine[int(np.argmax(s))]:.2f} ({max(s):+.3f})")
    return best


def loyo(name, P, cases, per_lag=False):
    """For each held-out year choose w on the other years, score the held-out year with it."""
    fine = np.round(np.arange(0, 1.0001, 0.05), 2)
    years = sorted({c["year"] for c in cases})
    groups = [list(LAGS)] if not per_lag else [[L] for L in LAGS]
    num = den = 0.0
    chosen = []
    for y in years:
        for g in groups:
            tr = [i for i, c in enumerate(cases) if c["year"] != y and c["lag"] in g]
            te = [i for i, c in enumerate(cases) if c["year"] == y and c["lag"] in g]
            w = fine[int(np.argmax([skill(P, cases, tr, w) for w in fine]))]
            chosen.append(w)
            num += sum(bs((1 - w) * P[i] + w * MJO_CLIM, cases[i]["obs"]) for i in te)
            den += sum(bs(cases[i]["ref"], cases[i]["obs"]) for i in te)
    ch = np.array(chosen)
    print(f"  LOYO {name} ({'per lag' if per_lag else 'one w for all lags'}): chosen w "
          f"median {np.median(ch):.2f}, range {ch.min():.2f}-{ch.max():.2f}; "
          f"cross-validated BSS {1 - num / den:+.3f}")


def mapped_probs(cases):
    """hc_bc15 linear map per lead-day bin, fitted on the other years (all members paired
    with their year's truth), applied to the held-out year's members."""
    P = np.zeros((len(cases), 9))
    years = sorted({c["year"] for c in cases})
    uniq = {(c["md"], c["year"]): c for c in cases}
    for y in years:
        tr = [c for k, c in uniq.items() if k[1] != y]
        coefs = {}
        for (a, b) in MJO_BINS:
            Xm = np.concatenate([c["X"][:, a:b + 1].reshape(-1, 2) for c in tr])
            Yo = np.concatenate([np.repeat(c["Yfull"][None, a:b + 1], len(c["X"]), 0).reshape(-1, 2)
                                 for c in tr])
            coefs[(a, b)] = mjo_fit(Xm, Yo)
        for i, c in enumerate(cases):
            if c["year"] != y:
                continue
            a, b = next(ab for ab in MJO_BINS if ab[0] <= c["lag"] <= ab[1])
            x = c["X"][:, c["lag"]]
            P[i] = probs(np.c_[x, np.ones(len(x))].dot(coefs[(a, b)]))
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hc-dir", required=True)
    ap.add_argument("--obs-dir", default="/home/ubuntu/bc-aifs-1112/aiwq_mjo")
    ap.add_argument("--no-map", action="store_true")
    a = ap.parse_args()
    cases, nmem = load(a.hc_dir, a.obs_dir)
    print(f"cases {len(cases)} (init dates x years x lags); members per init: "
          f"min {min(nmem)} max {max(nmem)}; reference sample sizes {sorted({c['nref'] for c in cases})}")
    Praw = np.array([probs(c["X"][:, c["lag"]]) for c in cases])
    ob = np.array([c["obs"] for c in cases])
    R = np.array([c["ref"] for c in cases])
    print(f"observed P(inactive) {np.mean(ob == 0):.3f}; 20-yr ref mean P(inactive) {R[:, 0].mean():.3f}; "
          f"raw model mean P(inactive) {Praw[:, 0].mean():.3f}")
    for L in LAGS:
        m = [c["lag"] == L for c in cases]
        amp_m = np.mean([np.hypot(*c["X"][:, L].T).mean() for c in cases if c["lag"] == L])
        amp_o = np.mean([np.hypot(*c["yo"]) for c in cases if c["lag"] == L])
        print(f"  +{L}d: obs P(inact) {np.mean(ob[m] == 0):.2f}  model P(inact) {Praw[m, 0].mean():.2f}  "
              f"amp model {amp_m:.2f} obs {amp_o:.2f}")
    # reference sanity: fixed MJO_CLIM vs the 20-yr daily climatology
    print(f"BS ref(20yr) {np.mean([bs(c['ref'], c['obs']) for c in cases]):.4f}; "
          f"BS fixed P_clim {np.mean([bs(MJO_CLIM, c['obs']) for c in cases]):.4f}")
    table("raw + blend", Praw, cases)
    table("raw + blend", Praw, cases, f=rps)
    loyo("raw", Praw, cases)
    loyo("raw", Praw, cases, per_lag=True)
    if not a.no_map:
        Pm = mapped_probs(cases)
        print(f"\nmapped mean P(inactive) {Pm[:, 0].mean():.3f}")
        table("mapped (LOYO hc_bc15 map) + blend", Pm, cases)
        loyo("mapped", Pm, cases)
        loyo("mapped", Pm, cases, per_lag=True)


if __name__ == "__main__":
    main()
