"""S0 benchmark: tilted priority-MCMC + WHAM on the 1D ring (k-mers) against the exact distribution
P_ring(N, M) = P_open(N-1, M-2b-1), b = k-1, from Krapivsky PRE 102, 062108 (2020) Eq. (81), in log space.
Usage: python bench1d.py M k nsweep   -> bench1d_M{M}_k{k}_{nsweep}.txt
"""
import numpy as np, numba as nb, sys, time
from scipy.special import logsumexp
from ldrsa2 import hpush, hpop

@nb.njit(cache=True)
def full(u, M, k, acc, owner):
    order = np.argsort(u); acc[:] = 0; owner[:] = -1; n = 0
    for i in range(M):
        p = order[i]; ok = True
        for j in range(k):
            if owner[(p + j) % M] >= 0: ok = False; break
        if ok:
            for j in range(k): owner[(p + j) % M] = p
            acc[p] = 1; n += 1
    return n

@nb.njit(cache=True)
def pushn(q, umin, u, M, k, hk, hi, hn, inh):
    for d in range(-(k - 1), k):
        if d == 0: continue
        r = (q + d) % M
        if inh[r] == 0 and u[r] > umin:
            inh[r] = 1; hn = hpush(hk, hi, hn, u[r], r)
    return hn

@nb.njit(cache=True)
def update(p, unew, u, M, k, acc, owner, hk, hi, inh):
    uold = u[p]; u[p] = unew; umin = min(uold, unew); hn = 0
    inh[p] = 1; hn = hpush(hk, hi, hn, u[p], p); hn = pushn(p, umin, u, M, k, hk, hi, hn, inh)
    dn = 0
    while hn > 0:
        q, hn = hpop(hk, hi, hn); inh[q] = 0; ok = True
        for j in range(k):
            w = owner[(q + j) % M]
            if w >= 0 and w != q and u[w] < u[q]: ok = False; break
        new = 1 if ok else 0
        if new != acc[q]:
            if new:
                for j in range(k): owner[(q + j) % M] = q
                dn += 1
            else:
                for j in range(k):
                    if owner[(q + j) % M] == q: owner[(q + j) % M] = -1
                dn -= 1
            acc[q] = new; hn = pushn(q, u[q], u, M, k, hk, hi, hn, inh)
    return dn

@nb.njit(cache=True, parallel=True)
def run(svals, M, k, nsweep, seed, out):
    R = svals.size
    for r in nb.prange(R):
        np.random.seed(seed + 13 * r)
        u = np.random.random(M); acc = np.zeros(M, np.int8); own = np.empty(M, np.int64)
        n = full(u, M, k, acc, own); hk = np.empty(M); hi = np.empty(M, np.int64); inh = np.zeros(M, np.int8)
        s = svals[r]; c = 0
        for sw in range(nsweep):
            for t in range(M):
                p = np.random.randint(M); uo = u[p]
                dn = update(p, np.random.random(), u, M, k, acc, own, hk, hi, inh)
                if s * dn >= 0 or np.random.random() < np.exp(s * dn): n += dn
                else: update(p, uo, u, M, k, acc, own, hk, hi, inh)
            if sw >= nsweep // 4:
                out[r, c] = n; c += 1
    return 0

def exact_ring(M, k):
    b = k - 1; Lmax = M - 2 * b - 1
    lnP = [np.array([0.0])]               # lnP[L][N] for open length L >= 0; L <= 0 -> delta_{N,0}
    def get(L):
        return lnP[L] if L >= 0 else np.array([0.0])
    for L in range(1, Lmax + 1):
        acc = None
        for kk in range(1, L + 1):
            a = get(kk - b - 1); c = get(L - kk - b)
            conv = np.full(a.size + c.size - 1, -np.inf)
            for i in range(a.size):
                conv[i:i + c.size] = np.logaddexp(conv[i:i + c.size], a[i] + c)
            conv = np.concatenate(([-np.inf], conv))      # N = i + j + 1
            if acc is None: acc = conv
            else:
                if conv.size > acc.size: acc = np.concatenate((acc, np.full(conv.size - acc.size, -np.inf)))
                acc[:conv.size] = np.logaddexp(acc[:conv.size], conv)
        lnP.append(acc - np.log(L))
    pr = lnP[Lmax]
    return np.concatenate(([-np.inf], pr))                # ring: N = 1 + N_open

if __name__ == '__main__':
    M = int(sys.argv[1]); k = int(sys.argv[2]); ns = int(sys.argv[3])
    t0 = time.time(); ex = exact_ring(M, k); print(f"# exact ring M={M} k={k}: {time.time()-t0:.1f}s, support N={np.where(np.isfinite(ex))[0][[0,-1]]}")
    svals = np.linspace(-3, 3, 25)
    out = np.zeros((svals.size, ns - ns // 4), np.int64)
    t0 = time.time(); run(svals, M, k, ns, 5, out); print(f"# MCMC {time.time()-t0:.0f}s")
    # WHAM
    allx = out.ravel().astype(float); R = svals.size; Mi = np.full(R, out.shape[1]); f = np.zeros(R)
    grid = np.arange(int(allx.min()), int(allx.max()) + 1); H = np.array([np.bincount(o - grid[0], minlength=grid.size) for o in out], float)
    num = np.log(np.maximum(H.sum(0), 1e-300))
    for it in range(20000):
        den = logsumexp(np.log(Mi)[:, None] + svals[:, None] * grid[None, :] - f[:, None], axis=0)
        lp = num - den; lp[H.sum(0) == 0] = -np.inf
        fn = logsumexp(lp[None, :] + svals[:, None] * grid[None, :], axis=1); fn -= fn[12]
        if np.max(np.abs(fn - f)) < 1e-10: break
        f = fn
    ok = np.isfinite(lp)
    # normalise both on the common sampled window
    e = ex[grid[ok]]; lpo = lp[ok]
    shift = logsumexp(e) - logsumexp(lpo)
    d = lpo + shift - e
    print(f"# sampled N {grid[ok][0]}..{grid[ok][-1]} of support; exact lnP range {e.min():.1f}..{e.max():.1f}")
    print(f"# max |lnP_MC - lnP_exact| = {np.abs(d).max():.3f}; rms = {np.sqrt((d**2).mean()):.3f} (over {ok.sum()} values of N)")
    for N, a, b in list(zip(grid[ok], lpo + shift, e))[::max(1, ok.sum() // 12)]:
        print(f"N={N:4d} lnP_MC={a:9.3f} lnP_exact={b:9.3f} diff={a-b:+.3f}")
    np.savetxt(f"bench1d_M{M}_k{k}_{ns}.txt", np.c_[grid[ok], lpo + shift, e], header="N lnP_MC lnP_exact")
