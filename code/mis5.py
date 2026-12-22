"""Tilted MIS-RSA with sparse-side observables: psi_a = (1/n) sum_occ exp(2 pi i (x+2y)/5), psi_b with (2x+y).
Perfect codes (density 1/5, 10 states) give |psi_a| = 1 or |psi_b| = 1. L must be a multiple of 10.
Usage: python mis5.py L nsweep s1,s2,... [random|code]  -> mis5_L{L}_{kind}_{nsweep}.npz (s, n, m, qa, qb)"""
import numpy as np, numba as nb, sys, time
from mis import full, update

@nb.njit(cache=True)
def psis(acc, L):
    ar = 0.0; ai = 0.0; br = 0.0; bi = 0.0; n = 0
    for p in range(L * L):
        if acc[p]:
            y = p // L; x = p % L; n += 1
            pa = 2 * np.pi * ((x + 2 * y) % 5) / 5.0; pb = 2 * np.pi * ((2 * x + y) % 5) / 5.0
            ar += np.cos(pa); ai += np.sin(pa); br += np.cos(pb); bi += np.sin(pb)
    return (ar * ar + ai * ai) / n / n, (br * br + bi * bi) / n / n

@nb.njit(cache=True, parallel=True)
def rex(U, ACC, NN, MM, svals, L, nsweep, every, seed, on, om, oa, ob, swaps):
    R = svals.size; N = L * L; nm = 0
    for sw in range(nsweep):
        for r in nb.prange(R):
            np.random.seed(seed + 1000003 * r + 7919 * sw)
            hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8)
            s = svals[r]
            for t in range(N):
                p = np.random.randint(N); uold = U[r, p]
                dn, dm = update(p, np.random.random(), U[r], L, ACC[r], hk, hi, inh)
                if s * dn >= 0 or np.random.random() < np.exp(s * dn):
                    NN[r] += dn; MM[r] += dm
                else:
                    update(p, uold, U[r], L, ACC[r], hk, hi, inh)
        np.random.seed(seed + 31 * sw)
        for a in range(sw % 2, R - 1, 2):
            b = a + 1; arg = (svals[a] - svals[b]) * (NN[b] - NN[a])
            if arg >= 0 or np.random.random() < np.exp(arg):
                t = U[a].copy(); U[a] = U[b]; U[b] = t
                t2 = ACC[a].copy(); ACC[a] = ACC[b]; ACC[b] = t2
                x = NN[a]; NN[a] = NN[b]; NN[b] = x
                x = MM[a]; MM[a] = MM[b]; MM[b] = x
                swaps[a] += 1
        if sw % every == 0 and nm < on.shape[1]:
            for r in nb.prange(R):
                on[r, nm] = NN[r]; om[r, nm] = MM[r]; qa, qb = psis(ACC[r], L); oa[r, nm] = qa; ob[r, nm] = qb
            nm += 1
    return nm

if __name__ == '__main__':
    L = int(sys.argv[1]); nsweep = int(sys.argv[2]); svals = np.array([float(x) for x in sys.argv[3].split(',')])
    kind = sys.argv[4] if len(sys.argv) > 4 else 'random'
    R = svals.size; N = L * L; rng = np.random.default_rng(11 + (5 if kind == 'code' else 0)); U = rng.random((R, N))
    if kind == 'code':   # single-variant perfect code x + 2y = 0 (mod 5) placed first
        U[:, ((np.arange(N) % L) + 2 * (np.arange(N) // L)) % 5 == 0] *= 1e-6
    ACC = np.zeros((R, N), np.int8); NN = np.zeros(R, np.int64); MM = np.zeros(R, np.int64)
    sg = np.array([1 if ((p // L + p % L) % 2 == 0) else -1 for p in range(N)])
    for r in range(R):
        NN[r] = full(U[r], L, ACC[r]); MM[r] = int((ACC[r] * sg).sum())
    import os; every = max(1, nsweep // int(os.environ.get("NSAMP", "500"))); M = nsweep // every + 2
    on = np.zeros((R, M), np.int64); om = np.zeros((R, M), np.int64); oa = np.zeros((R, M)); ob = np.zeros((R, M)); sw = np.zeros(R, np.int64)
    t0 = time.time(); nm = rex(U, ACC, NN, MM, svals, L, nsweep, every, 4242 + (3001 if kind == 'code' else 0), on, om, oa, ob, sw); dt = time.time() - t0
    np.savez(f"mis5_L{L}_{kind}_{nsweep}.npz", s=svals, n=on[:, :nm], m=om[:, :nm], qa=oa[:, :nm], qb=ob[:, :nm], swaps=sw, dt=dt)
    print(f"# MIS5 L={L} R={R} t={dt:.0f}s swaps/pair={np.round(sw/(nsweep/2),2).tolist()}")
    h = nm // 3
    for r in range(R):
        th = on[r, h:nm] / N; q = oa[r, h:nm] + ob[r, h:nm]; c = oa[r, h:nm] - ob[r, h:nm]
        print(f"s={svals[r]:6.2f} rho={th.mean():.4f}+-{th.std():.4f} <Q5>={q.mean():.4f} L^2<Q5>={L*L*q.mean():9.2f} <|chir|>={np.abs(c).mean():.3f} Binder5={1-(q**2).mean()/(2*q.mean()**2):.3f}", flush=True)
