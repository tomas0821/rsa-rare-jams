"""Phenomenological renormalisation from tm2.py scans: crossings of x_W = W/(2 pi xi_pi) for (W, W+2), the value of x at
the crossing (-> x_sigma = 1/8 for Ising), the density there, and 1/nu from the slopes: 1 + ln(dx'/dx)/ln((W+2)/W)."""
import numpy as np, re, glob, os
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
D = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "TM", "pr_W*.txt"))):
    W = int(re.search(r"pr_W(\d+)", f).group(1)); rows = []
    for line in open(f):
        m = re.match(r"mu=([-+\d.]+) p=([-\d.]+) rho=([-\d.na]+) xi_pi=([\d.naninf]+) W/\(2pi xi_pi\)=([\d.nan]+)", line)
        if m: rows.append([float(m.group(k)) for k in range(1, 6)])
    if len(rows) >= 3:
        D[W] = np.array(rows); D[W][:, 4] = W / (2 * np.pi * D[W][:, 3])   # recompute x from xi (the printed x is rounded)
Ws = sorted(D); print("# widths:", Ws)
res = []
for a, b in zip(Ws[:-1], Ws[1:]):
    A, B = D[a], D[b]; xa = CubicSpline(A[:, 0], A[:, 4]); xb = CubicSpline(B[:, 0], B[:, 4])
    fin = lambda M: CubicSpline(M[:, 0], M[:, 2]) if np.isfinite(M[:, 2]).all() else (lambda t: np.nan)
    ra, rb = fin(A), fin(B)
    lo, hi = max(A[0, 0], B[0, 0]), min(A[-1, 0], B[-1, 0])
    g = np.linspace(lo, hi, 2000); d = xa(g) - xb(g); i = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if i.size == 0: print(a, b, "no crossing"); continue
    mc = brentq(lambda t: xa(t) - xb(t), g[i[0]], g[i[0] + 1])
    # nu from slopes of xi/W = 1/(2 pi x): d(xi/W)/dmu ~ W^{1/nu}
    ya = lambda t: 1 / xa(t); yb = lambda t: 1 / xb(t); h = 1e-4
    sa = (ya(mc + h) - ya(mc - h)) / (2 * h); sb = (yb(mc + h) - yb(mc - h)) / (2 * h)
    inv_nu = np.log(sb / sa) / np.log(b / a)
    res.append((a, b, mc, float(xa(mc)), float(rb(mc)), inv_nu))
    print(f"W={a},{b}: mu_c={mc:.6f} lambda_c={np.exp(mc):.5f} x_sigma={float(xa(mc)):.5f} rho(W={b})={float(rb(mc)):.6f} 1/nu={inv_nu:.4f}")
