"""Tilted RSA of straight k-mers: incremental greedy-jam update + replica exchange in s.

Placements p = o*L*L + y*L + x (o = 0 horizontal, 1 vertical) on an L x L torus, k-mers.
Jam = greedy (lexicographically first) maximal non-overlapping set in increasing priority u.
A single priority change is propagated through the affected cascade only (binary heap in
priority order), with site-owner bookkeeping, instead of recomputing the whole jam.
"""
import numpy as np, numba as nb, sys, time

@nb.njit(cache=True, inline='always')
def site(p, j, L, k):
    LL = L * L
    o = p // LL; r = p % LL; y = r // L; x = r % L
    if o == 0:
        return y * L + (x + j) % L
    return ((y + j) % L) * L + x

@nb.njit(cache=True)
def full_greedy(u, L, k, acc, owner):
    N = u.size
    order = np.argsort(u)
    owner[:] = -1
    acc[:] = 0
    n = 0
    for i in range(N):
        p = order[i]
        ok = True
        for j in range(k):
            if owner[site(p, j, L, k)] >= 0:
                ok = False; break
        if ok:
            for j in range(k):
                owner[site(p, j, L, k)] = p
            acc[p] = 1; n += 1
    return n

# ---- binary min-heap on (key, id) -------------------------------------------------
@nb.njit(cache=True)
def hpush(hk, hi, hn, key, idx):
    i = hn
    hk[i] = key; hi[i] = idx
    while i > 0:
        par = (i - 1) // 2
        if hk[par] <= hk[i]:
            break
        tk = hk[par]; hk[par] = hk[i]; hk[i] = tk
        ti = hi[par]; hi[par] = hi[i]; hi[i] = ti
        i = par
    return hn + 1

@nb.njit(cache=True)
def hpop(hk, hi, hn):
    idx = hi[0]
    hn -= 1
    hk[0] = hk[hn]; hi[0] = hi[hn]
    i = 0
    while True:
        l = 2 * i + 1; r = l + 1; m = i
        if l < hn and hk[l] < hk[m]: m = l
        if r < hn and hk[r] < hk[m]: m = r
        if m == i: break
        tk = hk[m]; hk[m] = hk[i]; hk[i] = tk
        ti = hi[m]; hi[m] = hi[i]; hi[i] = ti
        i = m
    return idx, hn

@nb.njit(cache=True)
def push_neighbours(q, umin, u, L, k, hk, hi, hn, inheap):
    LL = L * L
    for j in range(k):
        s = site(q, j, L, k)
        sy = s // L; sx = s % L
        for t in range(k):
            # horizontal placement starting t sites to the left of s
            r = 0 * LL + sy * L + (sx - t) % L
            if r != q and inheap[r] == 0 and u[r] > umin:
                inheap[r] = 1; hn = hpush(hk, hi, hn, u[r], r)
            r = 1 * LL + ((sy - t) % L) * L + sx
            if r != q and inheap[r] == 0 and u[r] > umin:
                inheap[r] = 1; hn = hpush(hk, hi, hn, u[r], r)
    return hn

@nb.njit(cache=True)
def update(p, unew, u, L, k, acc, owner, hk, hi, inheap):
    """Set u[p] = unew and repair the jam. Returns (dn, dnh, dnv, cascade size)."""
    LL = L * L
    uold = u[p]
    u[p] = unew
    umin = min(uold, unew)
    hn = 0
    inheap[p] = 1; hn = hpush(hk, hi, hn, u[p], p)
    hn = push_neighbours(p, umin, u, L, k, hk, hi, hn, inheap)
    dn = 0; dnh = 0; dnv = 0; casc = 0
    while hn > 0:
        q, hn = hpop(hk, hi, hn)
        inheap[q] = 0
        uq = u[q]
        ok = True
        for j in range(k):
            w = owner[site(q, j, L, k)]
            if w >= 0 and w != q and u[w] < uq:
                ok = False; break
        new = 1 if ok else 0
        if new != acc[q]:
            casc += 1
            o = q // LL
            if new == 1:
                for j in range(k):
                    owner[site(q, j, L, k)] = q
                dn += 1
                if o == 0: dnh += 1
                else: dnv += 1
            else:
                for j in range(k):
                    s = site(q, j, L, k)
                    if owner[s] == q:
                        owner[s] = -1
                dn -= 1
                if o == 0: dnh -= 1
                else: dnv -= 1
            acc[q] = new
            hn = push_neighbours(q, uq, u, L, k, hk, hi, hn, inheap)
    return dn, dnh, dnv, casc

@nb.njit(cache=True)
def stackfrac(acc, L, k):
    LL = L * L
    tot = 0; st = 0
    for p in range(2 * LL):
        if acc[p]:
            tot += 1
            o = p // LL; r = p % LL; y = r // L; x = r % L
            if o == 0:
                a = ((y + 1) % L) * L + x; b = ((y - 1) % L) * L + x
            else:
                a = LL + y * L + (x + 1) % L; b = LL + y * L + (x - 1) % L
            if acc[a] or acc[b]:
                st += 1
    return st / max(tot, 1)

@nb.njit(cache=True)
def selftest(L, k, nmoves, seed):
    np.random.seed(seed)
    N = 2 * L * L
    u = np.random.random(N)
    acc = np.zeros(N, np.int8); owner = np.empty(L * L, np.int64)
    n = full_greedy(u, L, k, acc, owner)
    hk = np.empty(N, np.float64); hi = np.empty(N, np.int64); inheap = np.zeros(N, np.int8)
    acc2 = np.zeros(N, np.int8); owner2 = np.empty(L * L, np.int64)
    bad = 0; csum = 0
    for m in range(nmoves):
        p = np.random.randint(N)
        dn, dnh, dnv, c = update(p, np.random.random(), u, L, k, acc, owner, hk, hi, inheap)
        n += dn; csum += c
        if m % 97 == 0:
            n2 = full_greedy(u, L, k, acc2, owner2)
            for i in range(N):
                if acc[i] != acc2[i]:
                    bad += 1; break
            if n2 != n:
                bad += 1
    return bad, csum / nmoves

@nb.njit(cache=True, parallel=True)
def rex_run(U, ACC, OWN, NH, NV, svals, L, k, nsweep, nmeas_every, seed, out_n, out_S, out_st, out_rep, swaps):
    """Replica exchange: replica r currently sits at temperature slot slot_of[r]; we keep
    configurations attached to slots (swap configurations). Returns per-slot time series."""
    R = svals.size
    N = U.shape[1]
    nm = 0
    for sw in range(nsweep):
        for r in nb.prange(R):
            np.random.seed(seed + 1000003 * r + 7919 * sw)
            hk = np.empty(N, np.float64); hi = np.empty(N, np.int64); inheap = np.zeros(N, np.int8)
            s = svals[r]
            for m in range(N):
                p = np.random.randint(N)
                uold = U[r, p]
                dn, dnh, dnv, c = update(p, np.random.random(), U[r], L, k, ACC[r], OWN[r], hk, hi, inheap)
                if s * dn >= 0 or np.random.random() < np.exp(s * dn):
                    NH[r] += dnh; NV[r] += dnv
                else:
                    update(p, uold, U[r], L, k, ACC[r], OWN[r], hk, hi, inheap)
        # replica exchange between neighbouring slots (alternate even/odd pairs)
        np.random.seed(seed + 31 * sw)
        start = sw % 2
        for a in range(start, R - 1, 2):
            b = a + 1
            na = NH[a] + NV[a]; nb_ = NH[b] + NV[b]
            arg = (svals[a] - svals[b]) * (nb_ - na)
            if arg >= 0 or np.random.random() < np.exp(arg):
                tmp = U[a].copy(); U[a] = U[b]; U[b] = tmp
                tmp2 = ACC[a].copy(); ACC[a] = ACC[b]; ACC[b] = tmp2
                tmp3 = OWN[a].copy(); OWN[a] = OWN[b]; OWN[b] = tmp3
                t = NH[a]; NH[a] = NH[b]; NH[b] = t
                t = NV[a]; NV[a] = NV[b]; NV[b] = t
                t = out_rep[a]; out_rep[a] = out_rep[b]; out_rep[b] = t
                swaps[a] += 1
        if sw % nmeas_every == 0 and nm < out_n.shape[1]:
            for r in range(R):
                out_n[r, nm] = NH[r] + NV[r]
                out_S[r, nm] = (NH[r] - NV[r]) / max(NH[r] + NV[r], 1)
                out_st[r, nm] = stackfrac(ACC[r], L, k)
            nm += 1
    return nm

def init_state(L, k, kind, rng):
    N = 2 * L * L; LL = L * L
    u = rng.random(N)
    if kind == 'aligned':      # all horizontal rods on x = 0 mod k, every row: theta = 1, S = 1, fully stacked
        for y in range(L):
            for x in range(0, L, k):
                u[0 * LL + y * L + x] = 1e-6 * rng.random()
    elif kind == 'basket':     # k x k blocks alternating H and V: theta = 1, S = 0
        for by in range(0, L, k):
            for bx in range(0, L, k):
                horiz = ((bx // k + by // k) % 2 == 0)
                for t in range(k):
                    if horiz:
                        u[0 * LL + (by + t) * L + bx] = 1e-6 * rng.random()
                    else:
                        u[1 * LL + by * L + bx + t] = 1e-6 * rng.random()
    return u

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'test':
        for (L, k) in [(16, 2), (16, 8), (32, 4), (32, 8)]:
            t0 = time.time(); bad, c = selftest(L, k, 20000, 3)
            print(f"selftest L={L} k={k}: mismatches={bad} mean cascade={c:.2f} t={time.time()-t0:.1f}s", flush=True)
    elif mode == 'rex':
        L = int(sys.argv[2]); k = int(sys.argv[3]); nsweep = int(sys.argv[4]); kind = sys.argv[5]
        svals = np.array([float(x) for x in sys.argv[6].split(',')])
        R = svals.size; N = 2 * L * L
        rng = np.random.default_rng(11)
        U = np.empty((R, N)); ACC = np.zeros((R, N), np.int8); OWN = np.empty((R, L * L), np.int64)
        NH = np.zeros(R, np.int64); NV = np.zeros(R, np.int64)
        for r in range(R):
            U[r] = init_state(L, k, kind, rng)
            full_greedy(U[r], L, k, ACC[r], OWN[r])
            LL = L * L
            NH[r] = ACC[r, :LL].sum(); NV[r] = ACC[r, LL:].sum()
        every = max(1, nsweep // 400)
        M = nsweep // every + 2
        on = np.zeros((R, M), np.int64); oS = np.zeros((R, M)); ost = np.zeros((R, M))
        orep = np.arange(R); swaps = np.zeros(R, np.int64)
        t0 = time.time()
        nm = rex_run(U, ACC, OWN, NH, NV, svals, L, k, nsweep, every, 12345 + (104729 if kind != "random" else 0), on, oS, ost, orep, swaps)
        dt = time.time() - t0
        tag = f"L{L}_k{k}_{kind}_{nsweep}"
        np.savez(f"rex_{tag}.npz", s=svals, n=on[:, :nm], S=oS[:, :nm], st=ost[:, :nm], swaps=swaps, nsweep=nsweep, dt=dt)
        print(f"# {tag} R={R} time={dt:.0f}s ({dt/nsweep/R*1e3:.1f} ms per replica-sweep) swap acc per pair={list(np.round(swaps/(nsweep/2),2))}", flush=True)
        h = nm // 2
        for r in range(R):
            th = k * on[r, h:nm] / (L * L)
            print(f"s={svals[r]:6.2f} theta={th.mean():.4f}+-{th.std():.4f} rmsS={np.sqrt((oS[r,h:nm]**2).mean()):.3f} stack={ost[r,h:nm].mean():.3f}  [first-half theta={k*on[r,1:h].mean()/(L*L):.4f} rmsS={np.sqrt((oS[r,1:h]**2).mean()):.3f} stack={ost[r,1:h].mean():.3f}]", flush=True)
