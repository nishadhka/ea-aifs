"""Methodology checks for the MJO index/anchor on the hindcast (ERA5 inits 1112/1119/1126, 2006-2025)."""
import sys, numpy as np
sys.path.insert(0, "/home/ubuntu/nishadhka-work/ea-aifs/fp16FahamuAIFSv2/ts-mjo")
import score_mjo_blend as sb
S = sys.argv[1]
cases, _ = sb.load(f"{S}/mjo_hc", "/home/ubuntu/bc-aifs-1112/aiwq_mjo")
U = {(c["md"], c["year"]): c for c in cases}                  # one per (init, year)
keys = sorted(U)
E = np.stack([U[k]["X"].mean(0) for k in keys])               # (n, 34, 2) ensemble mean PCs
O = np.stack([U[k]["Yfull"] for k in keys])                   # (n, 34, 2) observed RMM
yrs = np.array([k[1] for k in keys])
off0 = E[:, 0] - O[:, 0]
# A. structure of the day-0 offset
oni = {}
for ln in open(f"{S}/oni.txt"):
    p = ln.split()
    if len(p) == 4 and p[0] == "OND": oni[int(p[1])] = float(p[3])
ym = np.array([off0[yrs == y].mean(0) for y in sorted(set(yrs))])
within = np.sqrt(np.mean([off0[yrs == y].var(0) for y in set(yrs)], 0))
print("A. day-0 offset (ens-mean PC - observed RMM), 60 cases")
print(f"   between-year sd {ym.std(0).round(2)}, within-year sd (3 inits, 2 weeks apart) {within.round(2)}")
o = np.array([oni[y] for y in sorted(set(yrs))])
print(f"   correlation of yearly offset with OND ONI: PC1 {np.corrcoef(o, ym[:,0])[0,1]:+.2f}, PC2 {np.corrcoef(o, ym[:,1])[0,1]:+.2f}; "
      f"slope per 1 ONI: PC1 {np.polyfit(o, ym[:,0], 1)[0]:+.2f}, PC2 {np.polyfit(o, ym[:,1], 1)[0]:+.2f}")
# B. increments: is the basis oriented/scaled like RMM in forecast mode?
print("B. increments ens-mean PC(L)-PC(0) regressed on RMM(L)-RMM(0)  [identity = perfect]")
for L in (3, 5, 7, 10):
    dP, dO = E[:, L] - E[:, 0], O[:, L] - O[:, 0]
    M = np.linalg.lstsq(dO, dP, rcond=None)[0].T
    r = [np.corrcoef(dP[:, j], dO[:, j])[0, 1] for j in (0, 1)]
    print(f"   L={L:2d}: matrix [[{M[0,0]:+.2f} {M[0,1]:+.2f}] [{M[1,0]:+.2f} {M[1,1]:+.2f}]]  r PC1 {r[0]:.2f} PC2 {r[1]:.2f}")
# C/D. persistence of the offset with lead; drift; amplitude; spread
print("C. by lead: slope of [ens-mean PC(L) - RMM(L)] on day-0 offset; mean drift after anchoring; RMSE ens-mean (raw / anchored); spread; amplitude member-mean anchored vs obs; P(inactive) anchored vs obs")
A_ = np.stack([U[k]["X"] - off0[i] for i, k in enumerate(keys)])     # (n, k, 34, 2) anchored members
for L in (0, 3, 7, 14, 21, 28):
    eL = E[:, L] - O[:, L]
    sl = [np.polyfit(off0[:, j], eL[:, j], 1)[0] for j in (0, 1)]
    ea = eL - off0
    rm_raw = np.sqrt((eL ** 2).sum(1).mean()); rm_a = np.sqrt((ea ** 2).sum(1).mean())
    spread = np.sqrt(A_[:, :, L].var(1, ddof=1).sum(1).mean())
    amp = np.hypot(A_[:, :, L, 0], A_[:, :, L, 1]); oamp = np.hypot(O[:, L, 0], O[:, L, 1])
    print(f"   L={L:2d}: slope {sl[0]:+.2f}/{sl[1]:+.2f}  drift {ea.mean(0).round(2)}  RMSE {rm_raw:.2f}/{rm_a:.2f}  spread {spread:.2f}  amp {amp.mean():.2f} vs {oamp.mean():.2f}  P(inact) {(amp<1).mean():.2f} vs {(oamp<1).mean():.2f}")
# E. variants scored (BSS vs AI-WQ 20-yr daily reference; in-sample weights on 0.05 grid, LOYO for the chosen)
print("E. BSS by variant (all 240 cases; +7/+14/+21/+28)")
idx = {L: [i for i, c in enumerate(cases) if c["lag"] == L] for L in sb.LAGS}
def P_of(scale, infl=1.0):
    P = np.zeros((len(cases), 9))
    for i, c in enumerate(cases):
        o_ = c["X"][:, 0].mean(0) - c["Yfull"][0]
        s = scale(c["lag"]) if callable(scale) else scale
        x = c["X"][:, c["lag"]] - s * o_
        if infl != 1.0: x = x.mean(0) + infl * (x - x.mean(0))
        P[i] = sb.probs(x)
    return P
def bss(P, w, ref=False, ii=None):
    ii = range(len(cases)) if ii is None else ii
    num = sum(sb.bs((1 - w) * P[i] + w * (cases[i]["ref"] if ref else sb.MJO_CLIM), cases[i]["obs"]) for i in ii)
    return 1 - num / sum(sb.bs(cases[i]["ref"], cases[i]["obs"]) for i in ii)
W = np.round(np.arange(0, 1.001, 0.05), 2)
for name, P in (("raw", P_of(0)), ("anchor x1", P_of(1)), ("anchor x0.75", P_of(.75)),
                ("anchor decays 1 -> 0.5 at day 28", P_of(lambda L: 1 - 0.5 * L / 28)),
                ("anchor x1, spread x1.3", P_of(1, 1.3)), ("anchor x1, spread x1.6", P_of(1, 1.6))):
    for ref in (False, True):
        s = [bss(P, w, ref) for w in W]; wb = W[int(np.argmax(s))]
        print(f"   {name:34s} blend->{'official daily clim' if ref else 'fixed clim        '}: best w {wb:.2f} BSS {max(s):+.3f}  [" + " ".join(f"{bss(P, wb, ref, idx[L]):+.3f}" for L in sb.LAGS) + "]")
