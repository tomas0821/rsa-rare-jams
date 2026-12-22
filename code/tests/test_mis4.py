"""Exact check of mis.rex (tilted priority Metropolis + replica exchange) on small tori:
exact P(n) of the random greedy MIS by DP over available-vertex sets, then P_s(n) ~ P(n) e^{s n}."""
import numpy as np, sys
from functools import lru_cache
from mis import rex, full
L = int(sys.argv[1]); N = L * L
nb_ = [[(p // L) * L + (p % L + 1) % L, (p // L) * L + (p % L - 1) % L, ((p // L + 1) % L) * L + p % L, ((p // L - 1) % L) * L + p % L] for p in range(N)]
closed = [ (1 << p) | sum(1 << q for q in set(nb_[p])) for p in range(N)]
@lru_cache(maxsize=None)
def dist(A):
    if A == 0: return (1.0,)
    vs = [p for p in range(N) if A >> p & 1]; acc = {}
    for v in vs:
        d = dist(A & ~closed[v])
        for k, pr in enumerate(d): acc[k + 1] = acc.get(k + 1, 0.0) + pr / len(vs)
    out = [0.0] * (max(acc) + 1)
    for k, pr in acc.items(): out[k] = pr
    return tuple(out)
P = np.array(dist((1 << N) - 1)); P0 = P.copy()
print(f"# exact random-greedy MIS on {L}x{L} torus: P(n) =", {k: round(v, 6) for k, v in enumerate(P) if v > 0})
svals = np.array([-3.0, -1.5, 0.0, 1.0, 2.0, 3.5]); R = svals.size
rng = np.random.default_rng(1); U = rng.random((R, N)); ACC = np.zeros((R, N), np.int8)
NN = np.zeros(R, np.int64); MM = np.zeros(R, np.int64)
for r in range(R): NN[r] = full(U[r], L, ACC[r])
ns = int(sys.argv[2]); on = np.zeros((R, ns + 2), np.int64); om = np.zeros((R, ns + 2), np.int64); sw = np.zeros(R, np.int64)
nm = rex(U, ACC, NN, MM, svals, L, ns, 1, 12345, on, om, sw)
print("swap acceptance per pair:", np.round(sw / (ns / 2), 3))
nmax = len(P)
for r, s in enumerate(svals):
    h = np.bincount(on[r, 1000:nm], minlength=nmax)[:nmax] / (nm - 1000)
    w = P0 * np.exp(s * np.arange(nmax)); w /= w.sum()
    keep = w > 1e-4
    print(f"s={s:+.1f}: <n> MC {np.sum(h*np.arange(nmax)):.4f} exact {np.sum(w*np.arange(nmax)):.4f}; max|dP| {np.abs(h-w).max():.4f}; ")
    print("     MC   ", np.round(h[keep], 4).tolist()); print("     exact", np.round(w[keep], 4).tolist())
print("# block errors (20 blocks) on P_MC(n) vs exact, in sigma")
for r, s in enumerate(svals):
    x = on[r, 1000:nm]; B = 20; bl = np.array_split(x, B)
    w = P0 * np.exp(s * np.arange(nmax)); w /= w.sum()
    hs = np.array([np.bincount(b, minlength=nmax)[:nmax] / b.size for b in bl])
    mu_ = hs.mean(0); se = hs.std(0, ddof=1) / np.sqrt(B)
    keep = w > 1e-3
    z = (mu_[keep] - w[keep]) / np.where(se[keep] > 0, se[keep], np.nan)
    print(f"s={s:+.1f}: z-scores {np.round(z, 2).tolist()}")
