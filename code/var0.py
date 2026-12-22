"""Direct sampling of RSA jams (greedy MIS of random priorities) on the L x L torus: mean density and N Var(rho) at s = 0.
Usage: var0.py L nsamp seed"""
import numpy as np, numba as nb, sys
@nb.njit(cache=True)
def jam(L, order):
    occ = np.zeros(L * L, np.int8); blk = np.zeros(L * L, np.int8); n = 0
    for p in order:
        if blk[p]: continue
        occ[p] = 1; n += 1; x = p % L; y = p // L
        blk[p] = 1; blk[y * L + (x + 1) % L] = 1; blk[y * L + (x - 1) % L] = 1
        blk[((y + 1) % L) * L + x] = 1; blk[((y - 1) % L) * L + x] = 1
    return n
L, M, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); N = L * L
ns = np.array([jam(L, rng.permutation(N)) for _ in range(M)], float); r = ns / N
nb_ = 20; bm = r[: M // nb_ * nb_].reshape(nb_, -1); bv = np.array([N * b.var(ddof=1) for b in bm])
print(f"L={L} samples={M}: rho = {r.mean():.7f}({r.std(ddof=1)/np.sqrt(M)*1e7:.0f}e-7)  N Var(rho) = {N*r.var(ddof=1):.5f}({bv.std(ddof=1)/np.sqrt(nb_):.5f})")
