"""Matched-density comparison of the RSA-weighted (tilted) and flat (maximal hard-core) ensembles of maximal
independent sets. Measures the domination profile f_d = fraction of sites that are empty with exactly d occupied
neighbours (d = 1..4), the NN-diagonal pair density g_diag, rho, m^2, Q5.
Usage: python s6_edwards.py rsa|static L nsweep par1,par2,...  (par = s for rsa, mu for static)"""
import numpy as np, numba as nb, sys, time
from mis import full, update
from mis5 import psis
from static_mis import window_sets, wmove

@nb.njit(cache=True)
def profile(acc, L, out):
    for d in range(5): out[d] = 0.0
    diag = 0.0; N = L * L
    for p in range(N):
        y = p // L; x = p % L
        if acc[p]:
            if acc[((y + 1) % L) * L + (x + 1) % L]: diag += 1
            if acc[((y + 1) % L) * L + (x - 1) % L]: diag += 1
        else:
            d = acc[y * L + (x + 1) % L] + acc[y * L + (x - 1) % L] + acc[((y + 1) % L) * L + x] + acc[((y - 1) % L) * L + x]
            out[d] += 1.0
    for d in range(5): out[d] /= N
    return diag / N

@nb.njit(cache=True, parallel=True)
def run_rsa(svals, L, nsweep, seed, res, cstart):
    R = svals.size; N = L * L
    for r in nb.prange(R):
        np.random.seed(seed + 101 * r)
        u = np.random.random(N)
        if cstart:                                   # priorities whose greedy jam is the even checkerboard
            for q in range(N):
                u[q] = 0.5 * u[q] if (q // L + q % L) % 2 == 0 else 0.5 + 0.5 * u[q]
        acc = np.zeros(N, np.int8); n = full(u, L, acc)
        hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8); prof = np.zeros(5); cnt = 0
        s = svals[r]
        for sw in range(nsweep):
            for t in range(N):
                p = np.random.randint(N); uo = u[p]
                dn, dm = update(p, np.random.random(), u, L, acc, hk, hi, inh)
                if s * dn >= 0 or np.random.random() < np.exp(s * dn): n += dn
                else: update(p, uo, u, L, acc, hk, hi, inh)
            if sw >= nsweep // 3 and sw % 5 == 0:
                g = profile(acc, L, prof); m = 0
                for q in range(N):
                    if acc[q]: m += 1 if ((q // L + q % L) % 2 == 0) else -1
                qa, qb = psis(acc, L)
                res[r, 0] += n / N; res[r, 1:5] += prof[1:5]; res[r, 5] += g; res[r, 6] += (2.0 * m / N) ** 2; res[r, 7] += qa + qb; cnt += 1
        res[r] /= cnt
    return 0

@nb.njit(cache=True, parallel=True)
def run_static(mus, L, nsweep, seed, ms, nbm, pc, res, init):
    R = mus.size; N = L * L
    for r in nb.prange(R):
        np.random.seed(seed + 101 * r)
        acc = init.copy(); lp = np.exp(mus[r] * np.arange(17.0)); wbuf = np.empty(ms.size, np.int64); prof = np.zeros(5); cnt = 0
        for sw in range(nsweep):
            for t in range(N // 4):
                wmove(acc, L, np.random.randint(L), np.random.randint(L), ms, nbm, pc, lp, wbuf)
            if sw >= nsweep // 3 and sw % 5 == 0:
                g = profile(acc, L, prof); m = 0; n = 0
                for q in range(N):
                    if acc[q]:
                        n += 1; m += 1 if ((q // L + q % L) % 2 == 0) else -1
                qa, qb = psis(acc, L)
                res[r, 0] += n / N; res[r, 1:5] += prof[1:5]; res[r, 5] += g; res[r, 6] += (2.0 * m / N) ** 2; res[r, 7] += qa + qb; cnt += 1
        res[r] /= cnt
    return 0

if __name__ == '__main__':
    ens = sys.argv[1]; L = int(sys.argv[2]); nsweep = int(sys.argv[3]); pars = np.array([float(x) for x in sys.argv[4].split(',')])
    import os
    start = os.environ.get("INIT", "random"); seed = 77 + int(os.environ.get("SEEDX", "0"))
    suf = "" if (start == "random" and seed == 77) else f"_{start}{seed - 77}"
    res = np.zeros((pars.size, 8)); t0 = time.time()
    if ens == 'rsa':
        run_rsa(pars, L, nsweep, seed, res, start == "checker")
    else:
        ms, nbm, pc = window_sets(); init = np.zeros(L * L, np.int8)
        if start == "checker":
            for q in range(L * L): init[q] = 1 if (q // L + q % L) % 2 == 0 else 0
        else:
            full(np.random.default_rng(1).random(L * L), L, init)
        run_static(pars, L, nsweep, seed, ms, nbm, pc, res, init)
    np.savetxt(f"s6_{ens}_L{L}_{nsweep}{suf}.txt", np.c_[pars, res], header="par rho f1 f2 f3 f4 g_diag m2 Q5")
    print(f"# {ens} L={L} t={time.time()-t0:.0f}s")
    for p, r in zip(pars, res):
        print(f"par={p:6.2f} rho={r[0]:.4f} f1..f4={r[1]:.4f} {r[2]:.4f} {r[3]:.4f} {r[4]:.4f} gdiag={r[5]:.4f} m2={r[6]:.4f} Q5={r[7]:.4f}")
