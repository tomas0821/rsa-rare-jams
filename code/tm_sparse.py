"""Flat ensemble on strips that hold the perfect codes (W = 10, 15, 20): crossing of the disordered branch of the pressure,
extrapolated from mu >= -2.85 (linear and quadratic fits), with the crystal branch mu/5 + defects. The defect term
p - mu/5 is fitted as an exponential to the crystalline end of the scan. Also prints ln Lambda_0 / W at lambda = 1.
Usage: tm_sparse.py"""
import numpy as np, os, re, glob
from scipy.optimize import brentq
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "TM")
def scan(f):
    return np.array([[float(x) for x in re.match(r"mu=(\S+) p=(\S+)", l).groups()] for l in open(f) if l.startswith("mu=")])
for W in (10, 15, 20):
    a = scan(os.path.join(D, f"sp_W{W}.txt")); mu, y = a[:, 0], a[:, 1] - a[:, 0] / 5
    c = np.polyfit(mu[mu < -3.09], np.log(y[mu < -3.09]), 1); sel = mu > -2.851
    for deg in (1, 2):
        p = np.polyfit(mu[sel], y[sel], deg); f = lambda m: np.polyval(p, m) - np.exp(np.polyval(c, m))
        g = np.linspace(-3.2, -2.7, 501); v = f(g); i = np.where(np.diff(np.sign(v)) != 0)[0]
        if i.size:
            m = brentq(f, g[i[-1]], g[i[-1] + 1])
            print(f"W={W} degree {deg}: mu_c^- = {m:.4f}, disordered density {0.2 + np.polyval(np.polyder(p), m):.4f}, crystal density {0.2 + c[0] * np.exp(np.polyval(c, m)):.4f}")
for f in sorted(glob.glob(os.path.join(D, "p0_W*.txt"))): print(os.path.basename(f)[3:-4], "ln Lambda_0 / W = %.7f" % scan(f)[0, 1])
