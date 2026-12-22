"""Sparse-side coexistence point from the exact crystal branch and the integrated disordered branch.
psi_cr(s) = s/5 - ln5/5 + int_{-inf}^s (rho_cr - 1/5) ds'  (rho_cr from perfect-code starts; exponential tail below)
psi_dis(s) = -int_s^0 rho_dis ds'                          (rho_dis from random starts, disordered slots only)
Usage: sparse_analysis.py dis.npz[,dis2.npz] cr.npz  -> s_c^-, rho_+ and the two branches (sparse_branches.txt)"""
import numpy as np, sys, re
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
LN5 = np.log(5)

RHO_DIS_MIN = float(__import__("os").environ.get("RHO_DIS_MIN", "0.232"))   # polycrystals have low Q5 but rho < 0.22

def branch(fns, q5max=None, q5min=None, drop=1/3, rmin=None):
    S, R, E = [], [], []
    for fn in fns.split(","):
        d = np.load(fn); L = int(re.search(r"_L(\d+)_", fn).group(1)); N = L * L; a = int(drop * d["n"].shape[1])
        for r, s in enumerate(d["s"]):
            n = d["n"][r, a:] / N; q = d["qa"][r, a:] + d["qb"][r, a:]
            sel = np.ones(n.size, bool)
            if q5max is not None: sel &= q < q5max
            if q5min is not None: sel &= q > q5min
            if rmin is not None: sel &= n > rmin
            if sel.mean() < 0.9: continue           # slot not in the requested phase for most of the run
            x = n[sel]; nb = 10; b = x.size // nb
            bm = np.array([x[k * b:(k + 1) * b].mean() for k in range(nb)])
            S.append(s); R.append(x.mean()); E.append(bm.std(ddof=1) / np.sqrt(nb))
    o = np.argsort(S); S, R, E = np.array(S)[o], np.array(R)[o], np.array(E)[o]
    # pool duplicates (several files at the same s): inverse-variance mean
    us = np.unique(S.round(6)); Rm = []; Em = []
    for u in us:
        k = np.abs(S - u) < 1e-6; w = 1 / np.maximum(E[k], 1e-7) ** 2; Rm.append((w * R[k]).sum() / w.sum()); Em.append(w.sum() ** -0.5)
    return us, np.array(Rm), np.array(Em)

if __name__ == "__main__":
    sd, rd, ed = branch(sys.argv[1], q5max=0.5, rmin=RHO_DIS_MIN)
    sc_, rc, ec = branch(sys.argv[2], q5min=0.5)
    print("# disordered branch:", len(sd), "points", sd.min(), "..", sd.max())
    print("# crystal branch:", len(sc_), "points", sc_.min(), "..", sc_.max())
    for s, r, e in zip(sc_, rc, ec): print(f"  cr s={s:+.3f} rho-1/5={r-0.2:.6f}({e:.6f})")
    # crystal correction: integrate (rho_cr - 1/5) from -inf, exponential tail fitted to the 4 lowest points
    x = rc - 0.2; ok = x > 0
    if ok.sum() >= 2 and np.ptp(sc_[ok][:4]) > 0:
        p = np.polyfit(sc_[ok][:4], np.log(x[ok][:4]), 1); kap, A = p[0], np.exp(p[1])
        tail = A / kap * np.exp(kap * sc_[0]) if kap > 0 else 0.0
    else:
        kap, A, tail = np.nan, 0.0, 0.0; print("# crystal branch has no measurable excitations: correction set to zero")
    x = np.maximum(x, 0.0)
    cum = tail + np.r_[0, np.cumsum(0.5 * (x[1:] + x[:-1]) * np.diff(sc_))]
    fcr = PchipInterpolator(sc_, cum, extrapolate=False)
    print(f"# crystal tail: rho_cr - 1/5 ~ {A:.3g} exp({kap:.3f} s); tail integral below s={sc_[0]:.2f}: {tail:.2e}")
    fd = PchipInterpolator(sd, rd)
    if sd.max() < -1e-9: print("# warning: disordered branch does not reach s = 0")
    psi_dis = lambda s: -fd.integrate(s, 0.0)
    def ccr(s):   # cumulative crystal correction; linear beyond the measured range (flagged)
        if s <= sc_[-1]: return float(fcr(max(s, sc_[0])))
        return float(cum[-1] + x[-1] * (s - sc_[-1]))
    psi_cr = lambda s, corr=True: s / 5 - LN5 / 5 + (ccr(s) if corr else 0.0)
    lo, hi = sd.min(), -2.0
    print(f"# crystal branch measured up to s = {sc_[-1]:.3f}; beyond it the correction is extrapolated linearly")
    for corr in (False, True):
        g = lambda s: psi_dis(s) - psi_cr(s, corr)
        grid = np.linspace(lo, hi, 400); v = np.array([g(s) for s in grid]); i = np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        if i.size == 0: print("no crossing in", lo, hi, "corr", corr); continue
        s_c = brentq(g, grid[i[0]], grid[i[0] + 1])
        print(f"# crossing ({'with' if corr else 'without'} crystal excitations): s_c^- = {s_c:.4f}; rho_+ = {float(fd(s_c)):.4f}; "
              f"rho_cr = {0.2 + float(np.interp(s_c, sc_, x)):.4f}; psi = {psi_cr(s_c, corr):.5f}")
    # error from the disordered branch statistics: shift rho_dis by +-1 sigma uniformly
    for sgn in (-1, 1):
        fd2 = PchipInterpolator(sd, rd + sgn * ed); g = lambda s: -fd2.integrate(s, 0.0) - psi_cr(s, True)
        try: print(f"# rho_dis {'+' if sgn > 0 else '-'}1 sigma: s_c^- = {brentq(g, lo, hi):.4f}")
        except ValueError: pass
    np.savetxt("sparse_branches.txt", np.c_[sd, rd, ed, [psi_dis(s) for s in sd]], header="s rho_dis err psi_dis")
    np.savetxt("crystal_branch.txt", np.c_[sc_, rc, ec, [psi_cr(s, True) for s in sc_]], header="s rho_cr err psi_cr")
