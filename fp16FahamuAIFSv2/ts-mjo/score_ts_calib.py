"""Score TS tercile calibrations on the fp16FahamuAIFSv2 hindcasts with AI-WQ's TS scoring.

Truth and bounds are rebuilt from IBTrACS exactly as AI_WQ_package.TS_processing does it
(count_nstormdays: unique (storm, day) pairs, usa_wind >= 33.0454 kt, position in the basin box;
bounds: nanpercentile 1/3, 2/3 of 100 samples = 20 preceding years x day offsets -4,-2,0,2,4),
but vectorised via a per-basin daily (storm, day) count series. Checked against the official
2026 files (--ref).

Methods (probabilities per basin-week, binned with AI-WQ 3.37 rules (SCHEME below), see ts_days.tercile_probs):
  raw      member binning against the bounds
  clim     climatological frequency: the 100 past samples behind the bounds, binned the same way
  scale    members x alpha (alpha = obs mean / model mean per basin, training years) then binning
  qm       probabilistic quantile mapping: each member is a uniform slice of the model-climate CDF
           (same init MMDD, week, basin, training years, all members), mapped through the
           observed-count quantile function of the same training years, then binned
  X+clim / X+unif   w*X + (1-w)*{clim, 1/3}; w chosen leave-one-year-out (grid 0..1 by 0.1)
Everything fitted is leave-one-year-out (the target year is dropped from every init).

  python score_ts_calib.py --ibtracs IBTrACS.ALL.v04r01.nc --members ts_hc/m --ref val1112/ref
"""
import argparse
import datetime as dt
import glob
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ts_days import tercile_probs as _tp, tercile_category  # noqa: E402
tercile_probs = lambda c, lo, hi: _tp(c, lo, hi, SCHEME)

BASINS = ["ATL", "NWP", "SWIO", "SEIO"]
BOX = {"ATL": ((0, 40), (-100, -20)), "NWP": ((0, 40), (100, 180)),
       "SWIO": ((-40, 0), (20, 90)), "SEIO": ((-40, 0), (90, 160))}
LEADS = (18, 25)                      # week 1 / week 2 start = init + 18 / + 25 days
DAY0 = np.datetime64("1840-01-01", "D")
WGRID = np.round(np.arange(0, 1.01, 0.1), 2)


# ------------------------------------------------------------------ IBTrACS -> daily counts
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


# ------------------------------------------------------------------ scoring (AI-WQ)
SCHEME = "DJF26"          # AI-WQ 3.37 transitional scheme (inits 20261112-20270204)


def obs_cat(x, lo, hi):
    return int(tercile_category(x, lo, hi, SCHEME))


def rps(p, c):
    o = np.zeros(3); o[c] = 1
    return float(np.sum((np.cumsum(p) - np.cumsum(o)) ** 2))


RPS_REF = [rps(np.full(3, 1 / 3), c) for c in range(3)]


# ------------------------------------------------------------------ calibrations
def qm_probs(x, model_clim, obs_clim, lo, hi, n=400):
    """Member x is the CDF slice [F(x-), F(x)] of the model climate; map it through the
    observed quantile function and bin."""
    mc = np.sort(model_clim)
    oc = np.sort(obs_clim)
    p = np.zeros(3)
    u = (np.arange(n) + 0.5) / n
    for v in x:
        f0 = np.searchsorted(mc, v, "left") / len(mc)
        f1 = np.searchsorted(mc, v, "right") / len(mc)
        if f1 <= f0:                                          # value never seen in the climate
            f0 = f1 = np.clip(f0, 0.5 / len(mc), 1 - 0.5 / len(mc))
            uu = np.array([f0])
        else:
            uu = f0 + u * (f1 - f0)
        q = oc[np.minimum((uu * len(oc)).astype(int), len(oc) - 1)]   # inverted CDF
        for val in q:
            p[obs_cat(val, lo, hi)] += 1.0 / len(q)
    return p / len(x)


# ------------------------------------------------------------------ data
def load_members(root):
    """{(md, year): (nmem, 2, 4) counts}"""
    M = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "*"))):
        md, y = d.split(os.sep)[-2:]
        fs = sorted(glob.glob(os.path.join(d, "m*.nc")))
        if not fs:
            continue
        arr = []
        for f in fs:
            with xr.open_dataset(f) as ds:
                arr.append(ds["storm_days"].sel(basin=BASINS).values[0])
        M[(md, int(y))] = np.asarray(arr, float)
    return M


def build_cases(M, D):
    """One case per (md, year, week, basin) with members, obs, bounds, clim samples."""
    cases = []
    for (md, y), mem in sorted(M.items()):
        init = dt.date(y, int(md[:2]), int(md[2:]))
        for wi, k in enumerate(LEADS):
            start = init + dt.timedelta(days=k)
            for bi, b in enumerate(BASINS):
                cs = clim_samples(D, b, start)
                lo, hi = np.nanpercentile(cs, 100 / 3), np.nanpercentile(cs, 200 / 3)
                cases.append(dict(md=md, year=y, week=wi, basin=b, bi=bi, start=start,
                                  mem=mem[:, wi, bi], obs=week_count(D, b, start),
                                  lo=lo, hi=hi, clim=cs))
    return cases


def base_probs(c, train):
    """Unblended forecasts for case c; `train` = same md/week/basin cases from other years."""
    lo, hi = c["lo"], c["hi"]
    P = {"unif": np.full(3, 1 / 3), "raw": tercile_probs(c["mem"], lo, hi)[0]}
    P["clim"] = tercile_probs(c["clim"], lo, hi)[0]
    if train:
        mm = np.concatenate([t["mem"] for t in train])
        oo = np.array([t["obs"] for t in train], float)
        a = oo.mean() / mm.mean() if mm.mean() > 0 else 1.0
        P["scale"] = tercile_probs(c["mem"] * a, lo, hi)[0]
        P["qm"] = qm_probs(c["mem"], mm, oo, lo, hi)
    else:
        P["scale"] = P["qm"] = P["clim"]
    return P


def attach_probs(cases, hold_out=True):
    for c in cases:
        train = [t for t in cases if t["md"] == c["md"] and t["week"] == c["week"]
                 and t["basin"] == c["basin"] and (t["year"] != c["year"] or not hold_out)]
        c["P"] = base_probs(c, train)
        c["cat"] = obs_cat(c["obs"], c["lo"], c["hi"])


BLENDS = [("raw", "clim"), ("raw", "unif"), ("qm", "clim"), ("qm", "unif"),
          ("scale", "clim"), ("raw", "qm")]


def blend_rps(cs, a, b, w):
    return sum(rps(w * c["P"][a] + (1 - w) * c["P"][b], c["cat"]) for c in cs)


def best_w(cs, a, b):
    return WGRID[int(np.argmin([blend_rps(cs, a, b, w) for w in WGRID]))]


def loyo_blends(cases, basins_fit=None):
    """w per blend fitted on all other years (basins_fit restricts the fitting cases)."""
    years = sorted({c["year"] for c in cases})
    ws = {}
    for a, b in BLENDS:
        name = f"{a}+{b}"
        ws[name] = {}
        for y in years:
            tr = [c for c in cases if c["year"] != y and (basins_fit is None or c["basin"] in basins_fit)]
            w = best_w(tr, a, b)
            ws[name][y] = w
            for c in cases:
                if c["year"] == y:
                    c["P"][name] = w * c["P"][a] + (1 - w) * c["P"][b]
    return ws


PB_BLENDS = [("raw", "clim"), ("scale", "clim"), ("qm", "clim")]


def loyo_blends_per_basin(cases):
    """Same as loyo_blends but one w per basin ('<a>+<b>/b')."""
    years = sorted({c["year"] for c in cases})
    ws = {}
    for a, b in PB_BLENDS:
        name = f"{a}+{b}/b"
        ws[name] = {}
        for bas in BASINS:
            for y in years:
                tr = [c for c in cases if c["year"] != y and c["basin"] == bas]
                w = best_w(tr, a, b)
                ws[name][(bas, y)] = w
                for c in cases:
                    if c["year"] == y and c["basin"] == bas:
                        c["P"][name] = w * c["P"][a] + (1 - w) * c["P"][b]
    return ws


def rpss_table(cases, methods, groups):
    rows = {}
    for m in methods:
        r = {}
        for g, sel in groups.items():
            cs = [c for c in cases if sel(c)]
            if not cs:
                r[g] = (np.nan, np.nan, 0); continue
            f = np.array([rps(c["P"][m], c["cat"]) for c in cs])
            ref = np.array([RPS_REF[c["cat"]] for c in cs])
            r[g] = (1 - f.sum() / ref.sum(), np.mean(1 - f / ref), len(cs))
        rows[m] = r
    return rows


def print_table(rows, groups, title):
    print(f"\n### {title}  (pooled RPSS = 1-sum RPS/sum RPS_unif; [mean per-case RPSS])")
    print("| method | " + " | ".join(groups) + " | SWIO+SEIO avg |")
    print("|---" * (len(groups) + 2) + "|")
    for m, r in rows.items():
        cells = [f"{r[g][0]:+.3f} [{r[g][1]:+.2f}]" for g in groups]
        avg = np.nanmean([r[g][0] for g in groups if g in ("SWIO", "SEIO")]) \
            if "SWIO" in groups else np.nan
        print(f"| {m} | " + " | ".join(cells) + f" | {avg:+.3f} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ibtracs", required=True)
    ap.add_argument("--members", required=True)
    ap.add_argument("--ref", help="dir with official 2026 TS_20yrCLIM_*/TSdays_obs_* files")
    ap.add_argument("--hc-mds", default="1112,1119,1126,1203,1210")
    a = ap.parse_args()

    D = daily_counts(a.ibtracs)

    # ---- sanity check against official 2026 truth / bounds
    if a.ref:
        for f in sorted(glob.glob(os.path.join(a.ref, "TSdays_obs_WEEKLYSUM_*.nc"))):
            s = f[-11:-3]
            st = dt.date(int(s[:4]), int(s[4:6]), int(s[6:]))
            off = xr.open_dataarray(f).sel(basin=BASINS).values.ravel()
            bf = xr.open_dataarray(os.path.join(a.ref, f"TS_20yrCLIM_WEEKLYTSDAYS_terciles_{s}.nc"))
            ob = bf.sel(basin=BASINS).values
            mine = [week_count(D, b, st) for b in BASINS]
            cs = [clim_samples(D, b, st) for b in BASINS]
            mb = np.array([[np.nanpercentile(x, 100 / 3) for x in cs], [np.nanpercentile(x, 200 / 3) for x in cs]])
            print(f"check {s}: obs official {off.tolist()} mine {mine}; bounds official "
                  f"{ob.tolist()} mine {mb.tolist()}")

    M = load_members(a.members)
    hc = {k: v for k, v in M.items() if k[1] <= 2025 and k[0] in a.hc_mds.split(",")}
    cases = build_cases(hc, D)
    attach_probs(cases)
    print(f"\n{len(cases)} hindcast basin-weeks; inits: " +
          ", ".join(f"{md}:{len({c['year'] for c in cases if c['md'] == md})}y"
                    for md in sorted({c['md'] for c in cases})))

    # ---- 1. undercount
    print("\n### Undercount (hindcasts, all inits pooled)")
    print("| basin | week | obs mean | model mean | obs P(0) | model P(0) member | "
          "P(any) hit: ens-majority / any-member | n | bounds [0,0] share |")
    print("|---|---|---|---|---|---|---|---|---|")
    for b in BASINS:
        for wi in (0, 1):
            cs = [c for c in cases if c["basin"] == b and c["week"] == wi]
            o = np.array([c["obs"] for c in cs]); mm = np.concatenate([c["mem"] for c in cs])
            pany = np.array([np.mean(c["mem"] > 0) for c in cs])
            hit_maj = np.mean((pany >= 0.5) == (o > 0))
            hit_any = np.mean((pany > 0) == (o > 0))
            z = np.mean([(c["lo"] == 0) & (c["hi"] == 0) for c in cs])
            print(f"| {b} | {wi + 1} | {o.mean():.2f} | {mm.mean():.2f} | {np.mean(o == 0):.2f} | "
                  f"{np.mean(mm == 0):.2f} | {hit_maj:.2f} / {hit_any:.2f} | {len(cs)} | {z:.2f} |")

    # ---- 2. scores
    ws = loyo_blends(cases)
    wsb = loyo_blends_per_basin(cases)
    methods = ["raw", "clim", "scale", "qm"] + [f"{x}+{y}" for x, y in BLENDS] + \
        [f"{x}+{y}/b" for x, y in PB_BLENDS]
    groups = {b: (lambda c, b=b: c["basin"] == b) for b in BASINS}
    print_table(rpss_table(cases, methods, groups), list(groups), "All hindcast inits, both weeks")
    for wi in (0, 1):
        g = {b: (lambda c, b=b, wi=wi: c["basin"] == b and c["week"] == wi) for b in BASINS}
        print_table(rpss_table(cases, methods, g), list(g), f"week {wi + 1}")
    g = {b: (lambda c, b=b: c["basin"] == b and c["md"] in ("1203", "1210")) for b in BASINS}
    print_table(rpss_table(cases, methods, g), list(g), "DJF-like inits only (1203, 1210)")
    print("\nLOYO weights (w on first component), median [min-max] over held-out years:")
    for k, v in ws.items():
        vv = np.array(list(v.values()))
        print(f"  {k}: {np.median(vv):.1f} [{vv.min():.1f}-{vv.max():.1f}]; all-years fit "
              f"{best_w(cases, *k.split('+'))}")
    for k, v in wsb.items():
        print(f"  {k}: " + ", ".join(
            f"{bas} {np.median([w for (bb, y), w in v.items() if bb == bas]):.1f}" for bas in BASINS))
    # year-block bootstrap of SWIO+SEIO-avg pooled RPSS differences vs raw
    rng = np.random.default_rng(0)
    years = sorted({c["year"] for c in cases})
    by = {y: [c for c in cases if c["year"] == y and c["basin"] in ("SWIO", "SEIO")] for y in years}

    def sh_avg(sample_years, m):
        out = []
        for bas in ("SWIO", "SEIO"):
            cs = [c for y in sample_years for c in by[y] if c["basin"] == bas]
            out.append(1 - sum(rps(c["P"][m], c["cat"]) for c in cs) / sum(RPS_REF[c["cat"]] for c in cs))
        return np.mean(out)
    print("\nSWIO+SEIO avg, difference vs raw, year-block bootstrap (1000): median [5-95%]")
    boots = [rng.choice(years, len(years)) for _ in range(1000)]
    for m in methods[1:]:
        d = np.array([sh_avg(s_, m) - sh_avg(s_, "raw") for s_ in boots])
        print(f"  {m:12s} {np.median(d):+.3f} [{np.percentile(d, 5):+.3f} {np.percentile(d, 95):+.3f}]")
    # southern basins only fit
    sh = [c for c in cases if c["basin"] in ("SWIO", "SEIO")]
    print("  SWIO+SEIO-only all-years fit: " +
          ", ".join(f"{x}+{y}={best_w(sh, x, y)}" for x, y in BLENDS))

    # ---- 3. 2026 real-time check
    if a.ref:
        print("\n### 2026 real-time vs official bounds/obs")
        full_w = {f"{x}+{y}": best_w(cases, x, y) for x, y in BLENDS}
        full_wb = {(f"{x}+{y}/b", bas): best_w([c for c in cases if c["basin"] == bas], x, y)
                   for x, y in PB_BLENDS for bas in BASINS}
        print("  full-sample weights: " + str(full_w) + " per-basin: " + str(full_wb))
        for md, wis in (("1112", (0, 1)), ("1119", (0,))):
            mem = M.get((md, 2026))
            if mem is None:
                continue
            init = dt.date(2026, int(md[:2]), int(md[2:]))
            for wi in wis:
                st = init + dt.timedelta(days=LEADS[wi]); s = st.strftime("%Y%m%d")
                obs = xr.open_dataarray(os.path.join(a.ref, f"TSdays_obs_WEEKLYSUM_{s}.nc")).sel(basin=BASINS).values.ravel()
                bnd = xr.open_dataarray(os.path.join(a.ref, f"TS_20yrCLIM_WEEKLYTSDAYS_terciles_{s}.nc")).sel(basin=BASINS).values
                res = {m: [] for m in methods}
                for bi, b in enumerate(BASINS):
                    c = dict(md=md, year=2026, week=wi, basin=b, mem=mem[:, wi, bi], obs=obs[bi],
                             lo=bnd[0, bi], hi=bnd[1, bi], clim=clim_samples(D, b, st))
                    train = [t for t in cases if t["md"] == md and t["week"] == wi and t["basin"] == b]
                    c["P"] = base_probs(c, train); c["cat"] = obs_cat(c["obs"], c["lo"], c["hi"])
                    for k, w in full_w.items():
                        x, y = k.split("+"); c["P"][k] = w * c["P"][x] + (1 - w) * c["P"][y]
                    for x, y in PB_BLENDS:
                        k = f"{x}+{y}/b"; w = full_wb[(k, b)]
                        c["P"][k] = w * c["P"][x] + (1 - w) * c["P"][y]
                    hcp0 = [np.mean(t["mem"] == 0) for t in train]
                    print(f"  {md} wk{wi + 1} {b}: 2026 member P(0) {np.mean(c['mem'] == 0):.2f}, mean "
                          f"{c['mem'].mean():.2f}; hindcast {md} same week: member P(0) per year "
                          f"median {np.median(hcp0):.2f} [min {np.min(hcp0):.2f} max {np.max(hcp0):.2f}], "
                          f"obs P(0) {np.mean([t['obs'] == 0 for t in train]):.2f}")
                    for m in methods:
                        res[m].append(1 - rps(c["P"][m], c["cat"]) / RPS_REF[c["cat"]])
                    print(f"  {md} wk{wi + 1} {s} {b}: obs {obs[bi]} bounds {bnd[:, bi].tolist()} "
                          f"P0(members) {np.mean(c['mem'] == 0):.2f} raw {np.round(c['P']['raw'], 2).tolist()} "
                          f"clim {np.round(c['P']['clim'], 2).tolist()} qm {np.round(c['P']['qm'], 2).tolist()}")
                print(f"  {md} wk{wi + 1} RPSS per basin ATL/NWP/SWIO/SEIO and SWIO+SEIO avg:")
                for m in methods:
                    r = res[m]
                    print(f"    {m:12s} " + " ".join(f"{v:+.3f}" for v in r) + f" | {np.mean(r[2:]):+.3f}")


if __name__ == "__main__":
    main()
