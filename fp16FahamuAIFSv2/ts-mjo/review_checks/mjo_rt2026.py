import sys, glob, numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, "/home/ubuntu/nishadhka-work/ea-aifs/fp16FahamuAIFSv2/ts-mjo")
import score_mjo_blend as sb
S = sys.argv[1]
ob = xr.concat([xr.open_dataset(f) for f in sorted(glob.glob(S + "/mjo_obs26/*.nc"))], "time").to_dataframe()
ob.index = pd.to_datetime(ob.index).normalize()
bom = {}
for ln in open(S + "/bom_rmm.txt"):
    p = ln.split()
    if len(p) >= 5 and p[0] == "2026": bom[pd.Timestamp(int(p[0]), int(p[1]), int(p[2]))] = np.array([float(p[3]), float(p[4])])
MDS = ["1112", "1119", "1126", "1203", "1210", "1217"]
X, off = {}, {}
for md in MDS:
    fs = sorted(glob.glob(f"{S}/mjo_rt/{md}/2026/m*/mjo_probs.nc"))
    X[md] = np.stack([np.stack([xr.open_dataset(f).vpm1.values.ravel(), xr.open_dataset(f).vpm2.values.ravel()], 1) for f in fs])
    d0 = pd.Timestamp(f"2026-{md[:2]}-{md[2:]}"); off[md] = X[md][:, 0].mean(0) - bom[d0]
    aiwq = ob.loc[d0, ["RMM1", "RMM2"]].values.astype(float) if d0 in ob.index else None
    print(f"{md}: {len(fs)} members; day-0 offset vs BoM {off[md].round(2)}" + (f"; BoM - AI-WQ obs at init {(bom[d0] - aiwq).round(2)}" if aiwq is not None else ""))
V = ["raw", "anchor x1, w0.30 (deployed)", "3-cycle mean + transient, w0.25"]
tot = {v: [] for v in V}; ref = []; rows = []
for k, md in enumerate(MDS):
    d0 = pd.Timestamp(f"2026-{md[:2]}-{md[2:]}"); bg = np.mean([off[m] for m in MDS[max(0, k - 2):k + 1]], 0)
    for L in sb.LAGS:
        v = d0 + pd.Timedelta(days=L)
        f = f"{S}/ref26/MJO_20yrCLIM_DAILYprobs_{v:%Y%m%d}.nc"
        if v not in ob.index or not glob.glob(f): continue
        o = ob.loc[v]; c = 0 if o.amplitude < 1 else int(o.phase); cl = xr.open_dataarray(f).squeeze().values
        ref.append(sb.bs(cl, c))
        P = [sb.probs(X[md][:, L]),
             0.7 * sb.probs(X[md][:, L] - off[md]) + 0.3 * sb.MJO_CLIM,
             0.75 * sb.probs(X[md][:, L] - bg - np.exp(-L / 7) * (off[md] - bg)) + 0.25 * sb.MJO_CLIM]
        for vn, p in zip(V, P): tot[vn].append(sb.bs(p, c))
        rows.append(f"  {md} +{L:2d}d {v:%m-%d} obs {c}: BSS " + "  ".join(f"{1 - sb.bs(p, c) / ref[-1]:+.2f} (P {p[c]:.2f})" for p in P))
print("\n".join(rows))
print(f"\n{len(ref)} cases, BSS vs official AI-WQ climatology (pooled):")
for vn in V: print(f"  {vn:34s} {1 - sum(tot[vn]) / sum(ref):+.3f}")
