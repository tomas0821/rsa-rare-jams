"""Transfer matrix of the maximal hard-core model on a strip of circumference W (see tm_static.py), built with numpy and
diagonalised with ARPACK in momentum sectors of the one-column shift. Sector k=0 gives the pressure p = ln Lambda_0 / W;
sector k=pi (W even) holds the staggered (checkerboard) correlations, xi_pi = 1/ln(Lambda_0/|Lambda_pi|).
At an Ising critical point W/(2 pi xi_pi) -> x_sigma = 1/8.
Usage: tm2.py W mu1,mu2,...   -> mu p rho xi_pi W/(2 pi xi_pi) xi_0(second k=0 eigenvalue)"""
import numpy as np, sys, time
import scipy.sparse as sp
from scipy.sparse.linalg import eigs, LinearOperator

def build(W):
    full = (1 << W) - 1
    allr = np.arange(1 << W, dtype=np.int64)
    rot1 = lambda r: ((r << 1) | (r >> (W - 1))) & full
    rotm = lambda r: ((r >> 1) | (r << (W - 1))) & full
    R = allr[(allr & rot1(allr)) == 0]
    free = full & ~R & ~(rot1(R) | rotm(R))
    # states (c, U'): for every c, the set {free(c) & ~b : b & c == 0}
    st_c, st_u, base = [], [], {}
    for ci, c in enumerate(R):
        bs = R[(R & c) == 0]; us = np.unique(free[ci] & ~bs)
        base[int(c)] = (len(st_c), us); st_c.extend([c] * us.size); st_u.extend(us.tolist())
    st_c = np.array(st_c, np.int64); st_u = np.array(st_u, np.int64); ns = st_c.size
    pc = np.array([bin(int(c)).count("1") for c in R])
    src, dst, cnt = [], [], []
    order = np.argsort(st_c, kind="stable"); sc = st_c[order]
    bounds = np.searchsorted(sc, R); bounds = np.r_[bounds, ns]
    for bi, b in enumerate(R):
        ks = order[bounds[bi]:bounds[bi + 1]]          # states with row b
        if ks.size == 0: continue
        cmask = (R & b) == 0; cs = R[cmask]; cidx = np.nonzero(cmask)[0]
        # destination index of (c, free(c) & ~b)
        dl = np.empty(cs.size, np.int64)
        for j, (c, ci) in enumerate(zip(cs, cidx)):
            off, us = base[int(c)]; dl[j] = off + np.searchsorted(us, free[ci] & ~b)
        Us = st_u[ks]; ncs = ~cs
        for c0 in range(0, Us.size, 1024):              # chunked to bound memory at W = 20
            ok = (Us[c0:c0 + 1024, None] & ncs[None, :]) == 0          # U subset of c
            ii, jj = np.nonzero(ok); ii += c0
            src.append(ks[ii]); dst.append(dl[jj]); cnt.append(pc[cidx[jj]].astype(np.int8))
    src = np.concatenate(src); dst = np.concatenate(dst); cnt = np.concatenate(cnt)
    # one-column shift permutation of states
    key = st_c * (1 << W) + st_u; srt = np.argsort(key)
    k2 = rot1(st_c) * (1 << W) + rot1(st_u); perm = srt[np.searchsorted(key[srt], k2)]
    assert np.all(key[perm] == k2)
    return ns, src, dst, cnt, perm

def sector_op(ns, M, perm, W, k):
    ph = np.exp(-2j * np.pi * k / W) if k else 1.0
    def proj(v):
        out = np.zeros(ns, complex); w = v.astype(complex)
        for j in range(W):
            out += (ph ** j) * w; w = w[np.argsort(perm)] if False else w[inv]
        return out / W
    inv = np.argsort(perm)
    def mv(v):
        return proj(M @ proj(v))
    return LinearOperator((ns, ns), matvec=mv, dtype=complex)

def eig_sector(ns, M, perm, W, kk, nev=1):
    # power-free: ARPACK on the projected operator; kk = 0 or W//2
    inv = np.argsort(perm)
    phase = np.exp(2j * np.pi * kk / W)
    def proj(v):
        out = np.zeros(ns, complex); w = np.asarray(v, complex)
        for j in range(W):
            out += phase ** (-j) * w; w = w[perm]
        return out / W
    op = LinearOperator((ns, ns), matvec=lambda v: proj(M @ proj(v)), dtype=complex)
    rng = np.random.default_rng(1); v0 = proj(rng.random(ns))
    vals = eigs(op, k=nev, which="LM", v0=v0, tol=1e-12, maxiter=100000, return_eigenvectors=False)
    return vals[np.argsort(-np.abs(vals))]

if __name__ == "__main__":
    W = int(sys.argv[1]); mus = [float(x) for x in sys.argv[2].split(",")]
    t0 = time.time(); ns, src, dst, cnt, perm = build(W)
    print(f"# W={W}: {ns} states, {src.size} transitions, built in {time.time()-t0:.1f}s", flush=True)
    h = 1e-4
    for mu in mus:
        def lam0(m):
            M = sp.csr_matrix((np.exp(m * cnt), (dst, src)), shape=(ns, ns))
            return M, eig_sector(ns, M, perm, W, 0, nev=2)
        M, v0 = lam0(mu); L0 = abs(v0[0])
        p = np.log(L0) / W
        import os
        rho = (np.log(abs(lam0(mu + h)[1][0])) - np.log(abs(lam0(mu - h)[1][0]))) / (2 * h * W) if os.environ.get("RHO", "1") == "1" else np.nan
        xi0 = 1 / np.log(L0 / abs(v0[1]))
        if W % 2 == 0 and os.environ.get("PI", "1") == "1":
            vp = eig_sector(ns, M, perm, W, W // 2, nev=1); xip = 1 / np.log(L0 / abs(vp[0]))
        else:
            xip = np.nan
        print(f"mu={mu:+.5f} p={p:.10f} rho={rho:.7f} xi_pi={xip:.5f} W/(2pi xi_pi)={W/(2*np.pi*xip):.5f} xi_0={xi0:.5f}", flush=True)
