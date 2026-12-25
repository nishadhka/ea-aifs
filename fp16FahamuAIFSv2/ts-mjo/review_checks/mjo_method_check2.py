"""Which background estimate is best? single day-0 anchor vs multi-cycle mean (proxy for the 120-day removal)."""
import sys, glob, numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, "/home/ubuntu/nishadhka-work/ea-aifs/fp16FahamuAIFSv2/ts-mjo")
import score_mjo_blend as sb
S = sys.argv[1]
cases, _ = sb.load(f"{S}/mjo_hc", "/home/ubuntu/bc-aifs-1112/aiwq_mjo")
off = {(c["md"], c["year"]): c["X"][:, 0].mean(0) - c["Yfull"][0] for c in cases}
MDS = ["1112", "1119", "1126"]
yearmean = {y: np.mean([off[(m, y)] for m in MDS], 0) for y in {c["year"] for c in cases}}
def causal(md, y, n):                       # mean of this and up to n-1 previous weekly cycles
    k = MDS.index(md); return np.mean([off[(m, y)] for m in MDS[max(0, k - n + 1):k + 1]], 0)
# LOYO drift by lead of anchored ens-mean
def drift(y_out, L, bgf):
    d = [c["X"][:, L].mean(0) - bgf(c) - c["Yfull"][L] for c in cases if c["year"] != y_out and c["lag"] == L]
    return np.mean(d, 0)
W = np.round(np.arange(0, 1.001, 0.05), 2)
def run(name, bgf, sub=None, tr=0.0, tau=None, dr=False, shrink=1.0):
    ii = [i for i, c in enumerate(cases) if sub is None or c["md"] in sub]
    P = {}
    for i in ii:
        c = cases[i]; bg = bgf(c); own = off[(c["md"], c["year"])]
        t = tr * (np.exp(-c["lag"] / tau) if tau else 1.0)
        x = c["X"][:, c["lag"]] - bg - t * (own - bg)
        if dr: x = x - drift(c["year"], c["lag"], bgf)
        x = shrink * x
        P[i] = sb.probs(x)
    def bss(w, jj): return 1 - sum(sb.bs((1 - w) * P[i] + w * sb.MJO_CLIM, cases[i]["obs"]) for i in jj) / sum(sb.bs(cases[i]["ref"], cases[i]["obs"]) for i in jj)
    s = [bss(w, ii) for w in W]; wb = W[int(np.argmax(s))]
    print(f"   {name:58s} w {wb:.2f} BSS {max(s):+.3f} [" + " ".join(f"{bss(wb, [i for i in ii if cases[i]['lag'] == L]):+.3f}" for L in sb.LAGS) + f"]  at w=0.30: {bss(0.3, ii):+.3f}")
own = lambda c: off[(c["md"], c["year"])]
ym = lambda c: yearmean[c["year"]]
print("All 240 cases (3 inits x 20 years x 4 lags)   best blend w, BSS all [+7 +14 +21 +28]")
run("single day-0 anchor x1 (deployed)", own)
run("single day-0 anchor x0.75", lambda c: 0.75 * own(c))
run("year-mean offset (proxy for 120-day removal)", ym)
run("year-mean + own transient x0.5", ym, tr=0.5)
run("year-mean + own transient decaying exp(-L/7)", ym, tr=1.0, tau=7)
run("year-mean + own transient decaying exp(-L/14)", ym, tr=1.0, tau=14)
run("single anchor x1 + LOYO lead drift removed", own, dr=True)
run("single anchor x1, PCs x0.9", own, shrink=0.9)
run("year-mean + transient exp(-L/7) + drift removed", ym, tr=1.0, tau=7, dr=True)
print("Init 1126 only (80 cases): causal multi-cycle means")
run("single day-0 anchor x1", own, sub=["1126"])
run("mean of last 3 cycles' day-0 offsets", lambda c: causal(c["md"], c["year"], 3), sub=["1126"])
run("mean of last 3 cycles + own transient exp(-L/7)", lambda c: causal(c["md"], c["year"], 3), sub=["1126"], tr=1.0, tau=7)
