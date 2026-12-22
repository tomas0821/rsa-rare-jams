"""rho(s_c, L) from the reweighted FSS curves (fss_final_<tag>.npz) and its extrapolation in 1/L; also chi(s_c),
|m|(s_c) fits restricted to L >= LMIN. Usage: rho_c.py tag s_c [LMIN]"""
import numpy as np, sys
d = np.load(f"fss_final_{sys.argv[1]}.npz"); sc = float(sys.argv[2]); lmin = int(sys.argv[3]) if len(sys.argv) > 3 else 32
g = d["grid"]; Ls = d["Ls"]; F = d["full"]; E = d["err"]; i = np.argmin(abs(g - sc))
sel = Ls >= lmin; L = Ls[sel].astype(float)
r = F[sel, i, 0]; re_ = E[sel, i, 0]
for a, b, c in zip(L, r, re_): print(f"L={a:.0f} rho(s_c)={b:.5f}({c*1e5:.0f}e-5) U={F[Ls==a][0][i,3]:.4f}")
for name, x in (("1/L", 1 / L), ("ln L / L", np.log(L) / L)):
    A = np.vstack([np.ones_like(x), x]).T; w = 1 / re_
    p, *_ = np.linalg.lstsq(A * w[:, None], r * w, rcond=None)
    print(f"rho_c extrapolated in {name}: {p[0]:.5f}")
chi = F[sel, i, 5]; ma = F[sel, i, 2]; dU = np.array([np.gradient(F[k][:, 3], g)[i] for k in np.nonzero(sel)[0]])
for nm, y in (("gamma/nu", chi), ("beta/nu", ma), ("1/nu", np.abs(dU))):
    p = np.polyfit(np.log(L), np.log(y), 1); print(f"{nm} (L >= {lmin}): {p[0]:+.4f}")
