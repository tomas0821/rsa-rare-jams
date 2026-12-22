"""Tilted RSA of monomers with nearest-neighbour exclusion on the L x L square torus
(= random greedy maximal independent set). Sublattice (checkerboard) order parameter m and its
Binder cumulant along the tilt s. Incremental update in priority order, as in ldrsa2.py.
"""
import numpy as np, numba as nb, sys, time
from ldrsa2 import hpush, hpop

@nb.njit(cache=True, inline='always')
def nbr(p, d, L):
    y = p // L; x = p % L
    if d == 0: return y * L + (x + 1) % L
    if d == 1: return y * L + (x - 1) % L
    if d == 2: return ((y + 1) % L) * L + x
    return ((y - 1) % L) * L + x

@nb.njit(cache=True)
def full(u, L, acc):
    order = np.argsort(u); acc[:] = 0; n = 0
    for i in range(u.size):
        p = order[i]; ok = True
        for d in range(4):
            if acc[nbr(p, d, L)]: ok = False; break
        if ok: acc[p] = 1; n += 1
    return n

@nb.njit(cache=True)
def update(p, unew, u, L, acc, hk, hi, inheap):
    uold = u[p]; u[p] = unew; umin = min(uold, unew)
    hn = 0
    inheap[p] = 1; hn = hpush(hk, hi, hn, u[p], p)
    for d in range(4):
        r = nbr(p, d, L)
        if inheap[r] == 0 and u[r] > umin:
            inheap[r] = 1; hn = hpush(hk, hi, hn, u[r], r)
    dn = 0; dm = 0
    while hn > 0:
        q, hn = hpop(hk, hi, hn); inheap[q] = 0
        ok = True
        for d in range(4):
            r = nbr(q, d, L)
            if acc[r] and u[r] < u[q]: ok = False; break
        new = 1 if ok else 0
        if new != acc[q]:
            acc[q] = new
            sgn = 1 if ((q // L + q % L) % 2 == 0) else -1
            if new: dn += 1; dm += sgn
            else: dn -= 1; dm -= sgn
            for d in range(4):
                r = nbr(q, d, L)
                if inheap[r] == 0 and u[r] > u[q]:
                    inheap[r] = 1; hn = hpush(hk, hi, hn, u[r], r)
    return dn, dm

@nb.njit(cache=True)
def selftest(L, nm, seed):
    np.random.seed(seed); N = L * L
    u = np.random.random(N); acc = np.zeros(N, np.int8); acc2 = np.zeros(N, np.int8)
    n = full(u, L, acc)
    hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8); bad = 0
    for m in range(nm):
        dn, dm = update(np.random.randint(N), np.random.random(), u, L, acc, hk, hi, inh); n += dn
        if m % 101 == 0:
            n2 = full(u, L, acc2)
            if n2 != n: bad += 1
            for i in range(N):
                if acc[i] != acc2[i]: bad += 1; break
    return bad

@nb.njit(cache=True, parallel=True)
def rex(U, ACC, NN, MM, svals, L, nsweep, every, seed, on, om, swaps):
    R = svals.size; N = L * L; nm = 0
    for sw in range(nsweep):
        for r in nb.prange(R):
            np.random.seed(seed + 1000003 * r + 7919 * sw)
            hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8)
            s = svals[r]
            for m in range(N):
                p = np.random.randint(N); uold = U[r, p]
                dn, dm = update(p, np.random.random(), U[r], L, ACC[r], hk, hi, inh)
                if s * dn >= 0 or np.random.random() < np.exp(s * dn):
                    NN[r] += dn; MM[r] += dm
                else:
                    update(p, uold, U[r], L, ACC[r], hk, hi, inh)
        np.random.seed(seed + 31 * sw)
        for a in range(sw % 2, R - 1, 2):
            b = a + 1
            arg = (svals[a] - svals[b]) * (NN[b] - NN[a])
            if arg >= 0 or np.random.random() < np.exp(arg):
                t = U[a].copy(); U[a] = U[b]; U[b] = t
                t2 = ACC[a].copy(); ACC[a] = ACC[b]; ACC[b] = t2
                x = NN[a]; NN[a] = NN[b]; NN[b] = x
                x = MM[a]; MM[a] = MM[b]; MM[b] = x
                swaps[a] += 1
        if sw % every == 0 and nm < on.shape[1]:
            for r in range(R):
                on[r, nm] = NN[r]; om[r, nm] = MM[r]
            nm += 1
    return nm

if __name__ == '__main__':
    if sys.argv[1] == 'test':
        for L in (8, 16, 32):
            print(f"selftest L={L}: mismatches={selftest(L, 30000, 5)}", flush=True)
        sys.exit()
    L = int(sys.argv[1]); nsweep = int(sys.argv[2]); kind = sys.argv[3]
    svals = np.array([float(x) for x in sys.argv[4].split(',')]); R = svals.size; N = L * L
    rng = np.random.default_rng(3 + (7 if kind == "checker" else 0) + int(__import__("os").environ.get("SEEDX", "0")))
    U = rng.random((R, N))
    if kind == 'checker':   # checkerboard placed first: theta = 1/2, m = +1
        for r in range(R):
            for p in range(N):
                if (p // L + p % L) % 2 == 0: U[r, p] *= 1e-6
    ACC = np.zeros((R, N), np.int8); NN = np.zeros(R, np.int64); MM = np.zeros(R, np.int64)
    for r in range(R):
        NN[r] = full(U[r], L, ACC[r])
        sg = np.array([1 if ((p // L + p % L) % 2 == 0) else -1 for p in range(N)])
        MM[r] = int((ACC[r] * sg).sum())
    import os; every = max(1, nsweep // int(os.environ.get("NSAMP", "500"))); M = nsweep // every + 2
    on = np.zeros((R, M), np.int64); om = np.zeros((R, M), np.int64); sw = np.zeros(R, np.int64)
    t0 = time.time(); nm = rex(U, ACC, NN, MM, svals, L, nsweep, every, 777 + (104729 if kind == "checker" else 0) + int(os.environ.get("SEEDX", "0")), on, om, sw); dt = time.time() - t0
    np.savez(f"mis_L{L}_{kind}_{nsweep}.npz", s=svals, n=on[:, :nm], m=om[:, :nm], swaps=sw, dt=dt)
    print(f"# MIS L={L} {kind} R={R} t={dt:.0f}s ({dt/nsweep/R*1e3:.2f} ms/replica-sweep) swaps/pair={np.round(sw/(nsweep/2),2).tolist()}")
    h = nm // 3
    for r in range(R):
        th = on[r, h:nm] / N; m = om[r, h:nm] / N * 2   # m normalised to 1 for the checkerboard
        m2 = (m ** 2).mean(); m4 = (m ** 4).mean()
        print(f"s={svals[r]:5.2f} rho={th.mean():.4f}+-{th.std():.4f} <|m|>={np.abs(m).mean():.3f} L^2<m^2>={L*L*m2:.2f} Binder={1-m4/(3*m2*m2):.3f}")
