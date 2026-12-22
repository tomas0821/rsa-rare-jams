"""Final FSS with pooling of independent runs per L (random and ordered starts) and jackknife errors on every derived
number (crossings, exponents, rho_c). Reuses load/jack/crossing from fss_final.py.
Usage: fss_pool.py lo hi SC LMIN file1.npz file2.npz ...   (env NB = jackknife blocks per run, default 5)
       env DSC = uncertainty of s_c: exponents and rho_c are also computed at SC -+ DSC and the spread printed (default 0)
Errors: for each L the curves of independent runs are averaged; jackknife replicate k averages replicate k of each run;
the spread between independent runs is also reported, and the larger of the two errors is used."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import numpy as np, sys, re
os.environ.setdefault("NB", "5")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fss_final as F
NB = F.NB

lo, hi, SC, LMIN = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); files = sys.argv[5:]
grid = np.linspace(lo, hi, 801)
runs = {}
for fn in files:
    L, s, n, m = F.load(fn); full, err, reps = F.jack(s, n, m, L, grid); runs.setdefault(L, []).append((fn, full, err, reps))
Ls = sorted(runs); pooled = {}
for L in Ls:
    fulls = np.array([r[1] for r in runs[L]]); reps = np.array([r[3] for r in runs[L]])     # nrun x grid x 7, nrun x NB x grid x 7
    full = np.nanmean(fulls, 0); rep = np.nanmean(reps, 0)
    jerr = np.sqrt((NB - 1) / NB * ((rep - rep.mean(0)) ** 2).sum(0))
    serr = fulls.std(0, ddof=1) / np.sqrt(len(fulls)) if len(fulls) > 1 else np.zeros_like(full)
    pooled[L] = (full, rep, np.maximum(jerr, serr), len(fulls))
i0 = np.argmin(abs(grid - SC))
print(f"# pooled runs per L: {[(L, pooled[L][3]) for L in Ls]}; NB = {NB}")
for L in Ls:
    full, rep, err, k = pooled[L]
    print(f"L={L:4d} U(s_c)={full[i0,3]:.4f}({err[i0,3]*1e4:.0f}e-4) rho(s_c)={full[i0,0]:.5f}({err[i0,0]*1e5:.0f}e-5) "
          f"chi={full[i0,5]:.1f} |m|={full[i0,2]:.4f} NVar(rho)={full[i0,6]:.4f}({err[i0,6]*1e4:.0f}e-4)")
print("# Binder crossings L, 2L (and L, next) with jackknife errors")
pairs = [(a, b) for a in Ls for b in Ls if b == 2 * a]
for a, b in pairs:
    Fa, Ra = pooled[a][0], pooled[a][1]; Fb, Rb = pooled[b][0], pooled[b][1]
    sc, uc = F.crossing(grid, Fa[:, 3], Fb[:, 3])
    js = np.array([F.crossing(grid, Ra[k][:, 3], Rb[k][:, 3]) for k in range(NB)])
    es = np.sqrt((NB - 1) / NB * np.nansum((js - np.nanmean(js, 0)) ** 2, 0))
    # crossings of every pair of independent runs (a, b): half their range enters the error
    cc = np.array([F.crossing(grid, ra[1][:, 3], rb[1][:, 3]) for ra in runs[a] for rb in runs[b]])
    sp = (np.nanmax(cc, 0) - np.nanmin(cc, 0)) / 2 if len(cc) > 1 else np.zeros(2)
    et = np.maximum(es, sp)
    print(f"L={a},{b}: s_x = {sc:.5f}({et[0]*1e5:.0f}e-5)  U_x = {uc:.4f}({et[1]*1e4:.0f}e-4)   "
          f"[jackknife {es[0]*1e5:.0f}e-5; {len(cc)} run pairs, s_x {np.nanmin(cc[:,0]):.4f}..{np.nanmax(cc[:,0]):.4f}]")
sel = [L for L in Ls if L >= LMIN]; LL = np.array(sel, float)
def fits(get):
    y = np.array([get(pooled[L][0]) for L in sel]); p = np.polyfit(np.log(LL), np.log(np.abs(y)), 1)[0]
    pk = [np.polyfit(np.log(LL), np.log(np.abs([get(pooled[L][1][k]) for L in sel])), 1)[0] for k in range(NB)]
    return p, np.sqrt((NB - 1) / NB * np.sum((np.array(pk) - np.mean(pk)) ** 2))
dU = lambda A: np.gradient(A[:, 3], grid)[i0]
DSC = float(os.environ.get("DSC", "0"))
for name, gi, ex in (("gamma/nu", 5, 1.75), ("beta/nu", 2, -0.125), ("1/nu", -1, 1.0)):
    vals = []
    for sc_ in (SC, SC - DSC, SC + DSC):
        j = np.argmin(abs(grid - sc_))
        get = (lambda A, j=j: np.gradient(A[:, 3], grid)[j]) if gi < 0 else (lambda A, j=j, gi=gi: A[j, gi])
        vals.append(fits(get))
    p, e = vals[0]
    print(f"{name} (L >= {LMIN}, at s_c = {SC}): {p:+.4f}({e*1e4:.0f}e-4)   Ising {ex}" +
          (f"   [s_c -+ {DSC}: {vals[1][0]:+.4f}, {vals[2][0]:+.4f}]" if DSC else ""))
# rho_c: linear in 1/L with weights
r = np.array([pooled[L][0][i0, 0] for L in sel]); re_ = np.array([pooled[L][2][i0, 0] for L in sel])
for nm, x in (("1/L", 1 / LL), ("lnL/L", np.log(LL) / LL)):
    A = np.vstack([np.ones_like(x), x]).T; w = 1 / re_; p, *_ = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)
    cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None])); print(f"rho_c in {nm}: {p[0]:.5f}({np.sqrt(cov[0,0])*1e5:.0f}e-5)")
C = np.array([pooled[L][0][i0, 6] for L in Ls]); Ce = np.array([pooled[L][2][i0, 6] for L in Ls])
q, cv = np.polyfit(np.log(np.array(Ls, float)), C, 1, w=1 / Ce, cov=True)
print(f"N Var(rho) at s_c = a + b ln L: b = {q[0]:.4f}({np.sqrt(cv[0,0])*1e4:.0f}e-4), a = {q[1]:.4f}")
tag = os.environ.get("TAG", "pool")
np.savez(f"fss_final_{tag}.npz", grid=grid, Ls=np.array(Ls), full=np.array([pooled[L][0] for L in Ls]), err=np.array([pooled[L][2] for L in Ls]))
