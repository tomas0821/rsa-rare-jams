"""Full rate function of the MIS-RSA jamming density by umbrella windows in n (+ optional tilt), replica exchange
between neighbouring windows, generalized WHAM. Bias b_r(n) = s_r n - kap_r/2 (n - n0_r)^2.
Usage: python umbrella.py L nsweep start(random|ordered) nwin kappa [nmin nmax]
  ordered: windows below the typical count start from a perfect code, above it from the checkerboard.
Output umb_L{L}_{start}_{nsweep}.npz: n0, kap, s, n, m, qa, qb series; and prints WHAM I_L(rho).
"""
import numpy as np, numba as nb, sys, time, os
from scipy.special import logsumexp
from mis import full, update
from mis5 import psis

@nb.njit(cache=True, parallel=True)
def rex(U, ACC, NN, MM, n0, kap, sv, L, nsweep, every, seed, on, om, oa, ob, swaps):
    R = n0.size; N = L * L; nm = 0
    for sw in range(nsweep):
        for r in nb.prange(R):
            np.random.seed(seed + 1000003 * r + 7919 * sw)
            hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8)
            for t in range(N):
                p = np.random.randint(N); uold = U[r, p]
                dn, dm = update(p, np.random.random(), U[r], L, ACC[r], hk, hi, inh)
                a = NN[r] - n0[r]; b = a + dn
                arg = sv[r] * dn - 0.5 * kap[r] * (b * b - a * a)
                if arg >= 0 or np.random.random() < np.exp(arg):
                    NN[r] += dn; MM[r] += dm
                else:
                    update(p, uold, U[r], L, ACC[r], hk, hi, inh)
        np.random.seed(seed + 31 * sw)
        for a in range(sw % 2, R - 1, 2):
            b = a + 1
            na = NN[a]; nb_ = NN[b]
            ba_a = sv[a] * na - 0.5 * kap[a] * (na - n0[a]) ** 2; bb_b = sv[b] * nb_ - 0.5 * kap[b] * (nb_ - n0[b]) ** 2
            ba_b = sv[a] * nb_ - 0.5 * kap[a] * (nb_ - n0[a]) ** 2; bb_a = sv[b] * na - 0.5 * kap[b] * (na - n0[b]) ** 2
            arg = ba_b + bb_a - ba_a - bb_b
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

def wham_general(n, n0, kap, sv, iters=50000):
    R = n.shape[0]; grid = np.arange(n.min(), n.max() + 1)
    H = np.array([np.bincount(n[r] - grid[0], minlength=grid.size) for r in range(R)], float); Mi = H.sum(1)
    B = sv[:, None] * grid[None, :] - 0.5 * kap[:, None] * (grid[None, :] - n0[:, None]) ** 2
    num = np.log(np.maximum(H.sum(0), 1e-300)); f = np.zeros(R)
    for it in range(iters):
        lnP = num - logsumexp(np.log(Mi)[:, None] + B - f[:, None], axis=0); lnP[H.sum(0) == 0] = -np.inf
        fn = logsumexp(lnP[None, :] + B, axis=1); fn -= fn[0]
        if np.max(np.abs(fn - f)) < 1e-9: break
        f = fn
    ok = np.isfinite(lnP); lnP = lnP - logsumexp(lnP[ok])
    return grid[ok], lnP[ok], it

if __name__ == '__main__':
    L = int(sys.argv[1]); nsweep = int(sys.argv[2]); start = sys.argv[3]; nwin = int(sys.argv[4]); kp = float(sys.argv[5])
    N = L * L
    nmin = float(sys.argv[6]) if len(sys.argv) > 6 else N / 5; nmax = float(sys.argv[7]) if len(sys.argv) > 7 else N / 2
    n0 = np.linspace(nmin, nmax, nwin); kap = np.full(nwin, kp); sv = np.zeros(nwin); R = nwin
    if os.environ.get("STABLE"):   # local tilt s_r = s(rho = n0/N) from a tilt scan, so each window centres on n0
        tb = np.loadtxt(os.environ["STABLE"]); rr, ii = np.unique(tb[:, 1], return_index=True)
        sv = np.interp(n0 / N, rr, tb[ii, 0])
    rng = np.random.default_rng(17); U = rng.random((R, N)); ntyp = 0.3641 * N
    xs = np.arange(N) % L; ys = np.arange(N) // L
    if start == 'ordered':
        for r in range(R):
            if n0[r] < ntyp: U[r, (xs + 2 * ys) % 5 == 0] *= 1e-6
            else: U[r, (xs + ys) % 2 == 0] *= 1e-6
    ACC = np.zeros((R, N), np.int8); NN = np.zeros(R, np.int64); MM = np.zeros(R, np.int64)
    sg = np.where((xs + ys) % 2 == 0, 1, -1)
    for r in range(R):
        NN[r] = full(U[r], L, ACC[r]); MM[r] = int((ACC[r] * sg).sum())
    every = max(1, nsweep // int(os.environ.get("NSAMP", "1000"))); M = nsweep // every + 2
    on = np.zeros((R, M), np.int64); om = np.zeros((R, M), np.int64); oa = np.zeros((R, M)); ob = np.zeros((R, M)); sw = np.zeros(R, np.int64)
    t0 = time.time(); nm = rex(U, ACC, NN, MM, n0, kap, sv, L, nsweep, every, 2468 + (start == 'ordered'), on, om, oa, ob, sw); dt = time.time() - t0
    tag = f"umb_L{L}_{start}_{nsweep}"
    np.savez(tag + ".npz", n0=n0, kap=kap, s=sv, n=on[:, :nm], m=om[:, :nm], qa=oa[:, :nm], qb=ob[:, :nm], swaps=sw, dt=dt)
    acc = sw / (nsweep / 2)
    print(f"# UMB L={L} {start} R={R} kappa={kp} t={dt:.0f}s swap acc min/median {acc[:-1].min():.2f}/{np.median(acc[:-1]):.2f}")
    h = nm // 4
    g, lnP, it = wham_general(on[:, h:nm], n0, kap, sv)
    I = -lnP / N; rho = g / N
    print(f"# WHAM iterations {it}; rho range {rho[0]:.4f}-{rho[-1]:.4f}; min lnP {lnP.min():.1f}; I(1/5)={I[0]:.5f} I(1/2)={I[-1]:.5f}")
    d2 = np.diff(I, 2); print(f"# negative second differences (non-convex points): {np.sum(d2 < -2e-5)} of {d2.size}")
    np.savetxt(tag + "_I.txt", np.c_[rho, I, lnP], header="rho I_L lnP")
    for j in range(0, g.size, max(1, g.size // 25)):
        print(f"{rho[j]:.4f} {I[j]:.5f}")
