"""Rate function from the umbrella runs: WHAM per file, agreement between ordered and random starts, the exact anchor
ln P_L(1/5) = ln 10 - (N/5) ln 5, the value at rho = 1/2, and I_L at chosen densities. Joins a full-support file with a
sparse-interval file at the same L by matching ln P on the overlap. Usage: rate_analysis.py L file1.npz [file2.npz ...]"""
import numpy as np, sys, re
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from wham_fast import wham
L = int(sys.argv[1]); N = L * L; out = {}
for fn in sys.argv[2:]:
    d = np.load(fn); n = d["n"]; h = n.shape[1] // 4
    g, lnP, res = wham(n[:, h:], d["n0"], d["kap"], d["s"])
    # block error: WHAM on halves of the production part
    m = n.shape[1]; hh = (m - h) // 2
    g1, l1, _ = wham(n[:, h:h + hh], d["n0"], d["kap"], d["s"]); g2, l2, _ = wham(n[:, h + hh:], d["n0"], d["kap"], d["s"])
    out[fn] = (g, lnP, g1, l1, g2, l2)
    acc = d["swaps"] / (n.shape[1] * 0 + 1)
    print(f"{fn}: n {g[0]}..{g[-1]}, WHAM {res.nit} it; lnP(n=N/5)={lnP[g == N // 5][0] if (g == N // 5).any() else float('nan'):.3f}")
ex = np.log(10) - (N / 5) * np.log(5)
print(f"# exact ln P_L(1/5) = {ex:.4f}; I_L(1/5) = {-ex / N:.6f}")
for fn, (g, lnP, g1, l1, g2, l2) in out.items():
    if (g == N // 5).any():
        k = np.nonzero(g == N // 5)[0][0]
        a = l1[g1 == N // 5][0] if (g1 == N // 5).any() else np.nan; b = l2[g2 == N // 5][0] if (g2 == N // 5).any() else np.nan
        print(f"{fn}: lnP(1/5) = {lnP[k]:.3f} (halves {a:.3f}, {b:.3f}); minus exact {lnP[k] - ex:+.3f}; I_L diff {-(lnP[k] - ex) / N:+.2e}")
    if (g == N // 2).any():
        print(f"{fn}: lnP(1/2) = {lnP[g == N // 2][0]:.3f}; I_L(1/2) = {-lnP[g == N // 2][0] / N:.5f}")
fs = list(out)
for i in range(len(fs)):
    for j in range(i + 1, len(fs)):
        ga, la = out[fs[i]][:2]; gb, lb = out[fs[j]][:2]; com = np.intersect1d(ga, gb)
        if com.size < 5: continue
        da = la[np.isin(ga, com)]; db = lb[np.isin(gb, com)]; sh = np.mean(da - db); dd = da - db - sh
        print(f"{fs[i]} vs {fs[j]}: {com.size} common n, max |dlnP| {np.abs(dd).max():.3f} (rms {np.sqrt((dd**2).mean()):.3f}) after shift {sh:+.3f}")
