"""Merged matched-density tables. L = 100: random-start rows (s6_*_L100_3000.txt) below s = 0.75 and mu = 1.70, and above
them the mean over the five checkerboard-start runs (s6_*_L100_6000_checker{0-4}.txt; seed 0 has fewer fields).
L = 60: the s6_*_L60_6000.txt scan plus the mean of the two fine-grid runs (s6_*_L60_6000_random{1,2}.txt).
Writes s6_{rsa,static}_L{60,100}_merged.txt."""
import numpy as np, glob, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "S6"); HEAD = "par rho f1 f2 f3 f4 g_diag m2 Q5"
def mean_runs(pat):
    a = np.vstack([np.loadtxt(f) for f in sorted(glob.glob(os.path.join(D, pat)))])
    return np.array([a[np.isclose(a[:, 0], p)].mean(0) for p in np.unique(np.round(a[:, 0], 6))])
for ens, cut in (("rsa", 0.75 - 1e-9), ("static", 1.70 - 1e-9)):
    old = np.loadtxt(os.path.join(D, f"s6_{ens}_L100_3000.txt"))
    out = np.vstack([old[old[:, 0] < cut], mean_runs(f"s6_{ens}_L100_6000_checker[0-9].txt")])
    np.savetxt(os.path.join(D, f"s6_{ens}_L100_merged.txt"), out[np.argsort(out[:, 0], kind="stable")], header=HEAD)
    out = np.vstack([np.loadtxt(os.path.join(D, f"s6_{ens}_L60_6000.txt")), mean_runs(f"s6_{ens}_L60_6000_random[12].txt")])
    np.savetxt(os.path.join(D, f"s6_{ens}_L60_merged.txt"), out[np.argsort(out[:, 0], kind="stable")], header=HEAD)
