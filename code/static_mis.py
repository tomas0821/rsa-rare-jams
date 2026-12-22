"""Static maximal hard-core model: mu(I) ~ lambda^{|I|} on maximal independent sets of the L x L torus.
Block heat-bath on random 4x4 windows (exact conditional resampling over all MIS-compatible fillings),
replica exchange in mu = ln(lambda). Output format as mis.py (s = mu) so fss_final.py and fss_pool.py apply.
Usage: python static_mis.py L nsweep kind(random|checker) mu1,mu2,...
"""
import numpy as np, numba as nb, sys, time
from mis import full
from mis5 import psis

def window_sets():
    ms = []
    for m in range(1 << 16):
        ok = True
        for j in range(4):
            for i in range(4):
                b = j * 4 + i
                if m >> b & 1:
                    if i < 3 and m >> (b + 1) & 1: ok = False
                    if j < 3 and m >> (b + 4) & 1: ok = False
        if ok: ms.append(m)
    ms = np.array(ms, np.int64)
    nbm = np.zeros_like(ms); pc = np.zeros(ms.size, np.int64)
    for k, m in enumerate(ms):
        x = 0
        for j in range(4):
            for i in range(4):
                b = j * 4 + i
                if m >> b & 1:
                    if i > 0: x |= 1 << (b - 1)
                    if i < 3: x |= 1 << (b + 1)
                    if j > 0: x |= 1 << (b - 4)
                    if j < 3: x |= 1 << (b + 4)
        nbm[k] = x; pc[k] = bin(m).count('1')
    return ms, nbm, pc

@nb.njit(cache=True)
def wmove(acc, L, x0, y0, ms, nbm, pc, lam_pow, wbuf):
    F = 0; Rq = 0; n_old = 0; m_old = 0
    for j in range(4):
        for i in range(4):
            b = j * 4 + i; x = (x0 + i) % L; y = (y0 + j) % L
            if acc[y * L + x]:
                n_old += 1; m_old += 1 if (x + y) % 2 == 0 else -1
            # outside neighbours of this window site
            for d in range(4):
                if d == 0:
                    if i < 3: continue
                    ox = (x + 1) % L; oy = y
                elif d == 1:
                    if i > 0: continue
                    ox = (x - 1) % L; oy = y
                elif d == 2:
                    if j < 3: continue
                    ox = x; oy = (y + 1) % L
                else:
                    if j > 0: continue
                    ox = x; oy = (y - 1) % L
                o = oy * L + ox
                if acc[o]:
                    F |= 1 << b
                else:
                    # is o dominated by an occupied neighbour outside the window?
                    dom = False
                    for e in range(4):
                        if e == 0: qx = (ox + 1) % L; qy = oy
                        elif e == 1: qx = (ox - 1) % L; qy = oy
                        elif e == 2: qx = ox; qy = (oy + 1) % L
                        else: qx = ox; qy = (oy - 1) % L
                        if qx == x and qy == y: continue
                        if acc[qy * L + qx]: dom = True; break
                    if not dom: Rq |= 1 << b
    tot = 0.0; nv = 0
    for k in range(ms.size):
        mk = ms[k]
        if (mk & F) == 0 and (mk & Rq) == Rq and ((mk | F | nbm[k]) & 0xFFFF) == 0xFFFF:
            tot += lam_pow[pc[k]]; wbuf[nv] = k; nv += 1
    r = np.random.random() * tot; c = 0.0; kk = wbuf[nv - 1]
    for t in range(nv):
        c += lam_pow[pc[wbuf[t]]]
        if c >= r: kk = wbuf[t]; break
    mk = ms[kk]; n_new = 0; m_new = 0
    for j in range(4):
        for i in range(4):
            b = j * 4 + i; x = (x0 + i) % L; y = (y0 + j) % L
            v = (mk >> b) & 1; acc[y * L + x] = v
            if v: n_new += 1; m_new += 1 if (x + y) % 2 == 0 else -1
    return n_new - n_old, m_new - m_old

@nb.njit(cache=True)
def is_mis(acc, L):
    for p in range(L * L):
        y = p // L; x = p % L
        a = acc[y * L + (x + 1) % L]; b = acc[y * L + (x - 1) % L]; c = acc[((y + 1) % L) * L + x]; d = acc[((y - 1) % L) * L + x]
        if acc[p] and (a or b or c or d): return False
        if not acc[p] and not (a or b or c or d): return False
    return True

@nb.njit(cache=True, parallel=True)
def rex(ACC, NN, MM, mus, L, nsweep, every, seed, ms, nbm, pc, on, om, oa, ob, swaps):
    R = mus.size; N = L * L; nm = 0
    for sw in range(nsweep):
        for r in nb.prange(R):
            np.random.seed(seed + 1000003 * r + 7919 * sw)
            lp = np.exp(mus[r] * np.arange(17.0)); wbuf = np.empty(ms.size, np.int64)
            for t in range(N // 4):
                dn, dm = wmove(ACC[r], L, np.random.randint(L), np.random.randint(L), ms, nbm, pc, lp, wbuf)
                NN[r] += dn; MM[r] += dm
        np.random.seed(seed + 31 * sw)
        for a in range(sw % 2, R - 1, 2):
            b = a + 1; arg = (mus[a] - mus[b]) * (NN[b] - NN[a])
            if arg >= 0 or np.random.random() < np.exp(arg):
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
    L = int(sys.argv[1]); nsweep = int(sys.argv[2]); kind = sys.argv[3]
    mus = np.array([float(x) for x in sys.argv[4].split(',')]); R = mus.size; N = L * L
    ms, nbm, pc = window_sets()
    rng = np.random.default_rng(5); ACC = np.zeros((R, N), np.int8)
    sg = np.array([1 if ((p // L + p % L) % 2 == 0) else -1 for p in range(N)])
    for r in range(R):
        if kind == 'checker': ACC[r] = (sg > 0).astype(np.int8)
        elif kind == 'code': ACC[r] = (((np.arange(N) % L) + 2 * (np.arange(N) // L)) % 5 == 0).astype(np.int8)
        else: full(rng.random(N), L, ACC[r])
    NN = ACC.sum(1).astype(np.int64); MM = (ACC * sg).sum(1).astype(np.int64)
    import os; every = max(1, nsweep // int(os.environ.get("NSAMP", "500"))); M = nsweep // every + 2
    on = np.zeros((R, M), np.int64); om = np.zeros((R, M), np.int64); oa = np.zeros((R, M)); ob = np.zeros((R, M)); sw = np.zeros(R, np.int64)
    t0 = time.time(); nm = rex(ACC, NN, MM, mus, L, nsweep, every, 99 + {"random": 0, "checker": 104729, "code": 209459}[kind], ms, nbm, pc, on, om, oa, ob, sw); dt = time.time() - t0
    ok = all(is_mis(ACC[r], L) for r in range(R)) and all(ACC[r].sum() == NN[r] for r in range(R))
    np.savez(f"static_L{L}_{kind}_{nsweep}.npz", s=mus, n=on[:, :nm], m=om[:, :nm], qa=oa[:, :nm], qb=ob[:, :nm], swaps=sw, dt=dt)
    print(f"# STATIC L={L} {kind} R={R} t={dt:.0f}s windows={ms.size} final-MIS-check={ok} swaps/pair={np.round(sw/(nsweep/2),2).tolist()}")
    h = nm // 3
    for r in range(R):
        th = on[r, h:nm] / N; m = om[r, h:nm] / N * 2; m2 = (m ** 2).mean(); m4 = (m ** 4).mean()
        print(f"mu={mus[r]:6.2f} rho={th.mean():.4f}+-{th.std():.4f} <|m|>={np.abs(m).mean():.3f} L^2<m^2>={L*L*m2:9.2f} Binder={1-m4/(3*m2*m2):.3f} <Q5>={(oa[r,h:nm]+ob[r,h:nm]).mean():.4f}", flush=True)
