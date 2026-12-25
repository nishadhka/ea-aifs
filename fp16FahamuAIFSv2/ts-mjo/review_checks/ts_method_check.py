import sys, glob, datetime as dt, numpy as np, xarray as xr
sys.path.insert(0, "/home/ubuntu/nishadhka-work/ea-aifs/fp16FahamuAIFSv2/ts-mjo")
import score_ts_calib as tc
from ts_days import tercile_probs, tercile_category
S = sys.argv[1]
D = tc.daily_counts(f"{S}/ts_hc/ib/IBTrACS.ALL.v04r01.nc")
M = tc.load_members(f"{S}/ts_hc/m")
rps = lambda p, c: float(((np.cumsum(p) - np.cumsum(np.eye(3)[c])) ** 2).sum())
UN = np.full(3, 1 / 3)
# 1. hindcast reliability of P(>=1 storm day), SWIO+SEIO
print("1. Hindcast reliability, SWIO+SEIO: ensemble fraction with >=1 storm day vs observed frequency")
fr, ob = [], []
for (md, y), mem in M.items():
    if y == 2026: continue
    init = dt.date(y, int(md[:2]), int(md[2:]))
    for wi, k in enumerate(tc.LEADS):
        for b in ("SWIO", "SEIO"):
            fr.append((mem[:, wi, tc.BASINS.index(b)] > 0).mean()); ob.append(tc.week_count(D, b, init + dt.timedelta(days=k)) > 0)
fr, ob = np.array(fr), np.array(ob)
for lo, hi in ((0, .05), (.05, .25), (.25, .5), (.5, .75), (.75, 1.01)):
    m = (fr >= lo) & (fr < hi); print(f"   forecast {lo:.2f}-{min(hi,1):.2f}: n {m.sum():3d}  mean forecast {fr[m].mean():.2f}  observed {ob[m].mean():.2f}")
print(f"   overall forecast {fr.mean():.2f} observed {ob.mean():.2f}; corr {np.corrcoef(fr, ob)[0,1]:.2f}")
# 2. 2026 real-time vs hindcast vs obs
print("\n2. 2026 real-time (51 members): P(>=1 day) members | hindcast same init, 20-yr mean of member fraction | clim (100 samples) | official bounds | obs")
RAWW = {"SWIO": 0.9, "SEIO": 0.3}
sc = {k: [] for k in ("raw", "clim", "blend/b", "0.5/0.5")}
for md in ("1112", "1119", "1126", "1203", "1210", "1217"):
    mem = M[(md, 2026)]; init = dt.date(2026, int(md[:2]), int(md[2:]))
    for wi, k in enumerate(tc.LEADS):
        st = init + dt.timedelta(days=k); v = st.strftime("%Y%m%d")
        fb, fo = f"{S}/ref26/TS_20yrCLIM_WEEKLYTSDAYS_terciles_{v}.nc", f"{S}/ref26/TSdays_obs_WEEKLYSUM_{v}.nc"
        bnd = xr.open_dataarray(fb).squeeze() if glob.glob(fb) else None
        obs = xr.open_dataarray(fo).squeeze() if glob.glob(fo) else None
        for b in ("SWIO", "SEIO"):
            bi = tc.BASINS.index(b); c = mem[:, wi, bi]
            hc = np.mean([(M[(md, y)][:, wi, bi] > 0).mean() for y in range(2006, 2026) if (md, y) in M]) if any((md, y) in M for y in range(2006, 2026)) else np.nan
            cs = tc.clim_samples(D, b, st)
            line = f"   {md} wk{wi+1} {v} {b:4s}: {(c > 0).mean():.2f} (mean {c.mean():.2f} d) | {hc:.2f} | {(cs > 0).mean():.2f}"
            if bnd is not None:
                lo, hi = float(bnd.sel(basin=b)[0]), float(bnd.sel(basin=b)[1]); line += f" | [{lo:.0f},{hi:.0f}]"
                if obs is not None:
                    o = float(obs.sel(basin=b)); cat = int(tercile_category(o, lo, hi, "DJF26"))
                    pr, pc = tercile_probs(c, lo, hi)[0], tercile_probs(cs, lo, hi)[0]
                    P = {"raw": pr, "clim": pc, "blend/b": RAWW[b] * pr + (1 - RAWW[b]) * pc, "0.5/0.5": 0.5 * pr + 0.5 * pc}
                    for kk, p in P.items(): sc[kk].append(1 - rps(p, cat) / rps(UN, cat))
                    line += f" | obs {o:.0f} -> RPSS raw {sc['raw'][-1]:+.2f} clim {sc['clim'][-1]:+.2f}"
            print(line)
print(f"   mean RPSS over {len(sc['raw'])} scored basin-weeks (DJF26 rule): " + ", ".join(f"{k} {np.mean(v):+.3f}" for k, v in sc.items()))
# 3. MJO-conditioned climatology (no model): Thursday inits Nov-Feb 2001-2025
print("\n3. MJO-conditioned climatology, no model. Thursdays 1 Nov - 28 Feb, 2001-2025, weeks init+18 / init+25, DJF26 rule")
o = xr.concat([xr.open_dataset(f) for f in sorted(glob.glob("/home/ubuntu/bc-aifs-1112/aiwq_mjo/MJO_DAILY_*.nc"))], "time").load()
t = o.time.values.astype("datetime64[D]"); ph = np.where(o.amplitude.values < 1, 0, o.phase.values.astype(int)); PH = dict(zip(t, ph))
def near(p, q): return p != 0 and q != 0 and min((p - q) % 8, (q - p) % 8) <= 1
res = {b: {k: [] for k in ("clim", "mjo", "mjo+clim")} for b in ("SWIO", "SEIO")}; nact = 0; ncond = []
for y in range(2001, 2026):
    d = dt.date(y, 11, 1)
    while d.weekday() != 3: d += dt.timedelta(days=1)
    while d <= dt.date(y + 1, 2, 28):
        p0 = PH.get(np.datetime64(d))
        if p0 is not None and d + dt.timedelta(days=32) <= dt.date(2025, 12, 31):
            for k in tc.LEADS:
                st = d + dt.timedelta(days=k)
                for b in ("SWIO", "SEIO"):
                    cs = tc.clim_samples(D, b, st); lo, hi = np.percentile(cs, 100 / 3), np.percentile(cs, 200 / 3)
                    cat = int(tercile_category(tc.week_count(D, b, st), lo, hi, "DJF26"))
                    pc = tercile_probs(cs, lo, hi)[0]
                    # conditional sample: all prior years since 1992, +-21 days, init-time phase within +-1 of today's
                    cond = []
                    for yy in range(1992, st.year):
                        for dd in range(-21, 22, 3):
                            s2 = tc.shift_years(st, yy - st.year) + dt.timedelta(days=dd)
                            if s2 >= d: continue
                            q = PH.get(np.datetime64(s2 - dt.timedelta(days=k)))
                            if q is not None and (near(p0, q) if p0 else q == 0): cond.append(tc.week_count(D, b, s2))
                    pm = tercile_probs(np.array(cond, float), lo, hi)[0] if len(cond) >= 20 else pc
                    ncond.append(len(cond))
                    for kk, p in (("clim", pc), ("mjo", pm), ("mjo+clim", 0.5 * pm + 0.5 * pc)):
                        res[b][kk].append((rps(p, cat), rps(UN, cat)))
        d += dt.timedelta(days=7)
print(f"   conditional sample size median {np.median(ncond):.0f}")
for b in res:
    print(f"   {b}: n {len(res[b]['clim'])}  pooled RPSS " + "  ".join(f"{k} {1 - sum(a for a, _ in v) / sum(r for _, r in v):+.3f}" for k, v in res[b].items()))
