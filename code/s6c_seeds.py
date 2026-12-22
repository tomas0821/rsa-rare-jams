"""Per-class differences Delta f_d / f_d (RSA minus flat, flat interpolated linearly in rho to the RSA density) and
TV distance on the dense side at L = 100, for independent seeds k = 1..4 (files s6_{rsa,static}_L100_6000_checker{k}.txt),
each RSA seed paired with the flat run of the same seed. Prints mean and standard error over seeds at each tilt, and the
pooled ordered-phase averages."""
import numpy as np, os, sys
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "S6")
seeds = [k for k in (1, 2, 3, 4) if os.path.exists(os.path.join(D, f"s6_rsa_L100_6000_checker{k}.txt"))]
def pair(k):
    a = np.loadtxt(os.path.join(D, f"s6_rsa_L100_6000_checker{k}.txt"))
    b = np.loadtxt(os.path.join(D, f"s6_static_L100_6000_checker{k}.txt")); b = b[np.argsort(b[:, 1])]
    rows = []
    for r in a:
        rho = r[1]
        if rho < b[0, 1] or rho > b[-1, 1]: rows.append([r[0], rho] + [np.nan] * 6); continue
        st = np.array([np.interp(rho, b[:, 1], b[:, 2 + j]) for j in range(4)])
        rel = (r[2:6] - st) / st
        tv = 0.5 * np.abs(r[2:6] - st).sum() / (1 - rho)
        tv3 = 0.5 * np.abs(r[2:5] - st[:3]).sum() / max(st[:3].sum(), 1e-12)   # profile of sites with d < 4 only
        rows.append([r[0], rho, *rel, tv, r[7]])
    return np.array(rows)
P = np.array([pair(k) for k in seeds])          # seeds x tilts x 8
print(f"# seeds {seeds}; columns: s, rho, 100*df_d/f_d (d=1..4) mean(sem), TV mean(sem)")
n = len(seeds)
for i in range(P.shape[1]):
    m = np.nanmean(P[:, i], 0); e = np.nanstd(P[:, i], 0, ddof=1) / np.sqrt(n)
    print(f"s={m[0]:.2f} rho={m[1]:.4f}(" + f"{e[1]*1e4:.0f}e-4) " +
          " ".join(f"d{j+1}={100*m[2+j]:+.2f}({100*e[2+j]:.2f})" for j in range(4)) + f" TV={m[6]:.2e}({e[6]:.0e})")
for lo in (0.486, 0.49):
    sel = np.nanmean(P[:, :, 1], 0) >= lo
    per_seed = np.nanmean(P[:, sel, 2:6], 1)          # seed x d: average over ordered tilts
    m = per_seed.mean(0); e = per_seed.std(0, ddof=1) / np.sqrt(n)
    tvmax = np.nanmax(P[:, sel, 6])
    print(f"# rho >= {lo} ({sel.sum()} tilts): " + " ".join(f"d{j+1}={100*m[j]:+.2f}({100*e[j]:.2f})%" for j in range(4))
          + f"; max TV over seeds {tvmax:.1e}")
