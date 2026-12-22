"""Histogram WHAM solved as a convex minimisation (the MBAR/WHAM likelihood in the window free energies f),
with L-BFGS; returns ln P0(n) on the integer grid. Bias of window r: b_r(n) = s_r n - kap_r/2 (n - n0_r)^2.
Same fixed point as the self-consistent iteration, but converges in ~100 iterations for hundreds of windows."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

def wham(n, n0, kap, sv):
    R = n.shape[0]; lo = int(n.min()); grid = np.arange(lo, int(n.max()) + 1)
    H = np.array([np.bincount(np.asarray(n[r], np.int64) - lo, minlength=grid.size) for r in range(R)], float)
    Mi = H.sum(1); Ht = H.sum(0); keep = Ht > 0; grid = grid[keep]; Ht = Ht[keep]
    B = sv[:, None] * grid[None, :] - 0.5 * kap[:, None] * (grid[None, :] - n0[:, None]) ** 2
    lM = np.log(Mi); lHt = np.log(Ht)
    def obj(g):   # g = -f (window log-normalisers), g[0] fixed at 0
        gg = np.r_[0.0, g]; D = logsumexp(lM[:, None] + B + gg[:, None], axis=0)
        val = np.sum(Ht * D) - np.sum(Mi * gg)
        W = np.exp(lM[:, None] + B + gg[:, None] - D[None, :])   # R x G responsibilities
        grad = (W * Ht[None, :]).sum(1) - Mi
        return val, grad[1:]
    res = minimize(obj, np.zeros(R - 1), jac=True, method="L-BFGS-B", options=dict(maxiter=20000, gtol=1e-10, ftol=1e-15))
    gg = np.r_[0.0, res.x]; lnP = lHt - logsumexp(lM[:, None] + B + gg[:, None], axis=0)
    lnP -= logsumexp(lnP)
    return grid, lnP, res

if __name__ == "__main__":
    import sys
    d = np.load(sys.argv[1]); n = d["n"]; h = n.shape[1] // 4
    g, lnP, res = wham(n[:, h:], d["n0"], d["kap"], d["s"])
    N = int(round((d["n0"][-1] * 2) ** 1)) if False else None
    print(res.message, res.nit, g[0], g[-1], lnP[0])
