"""Final FSS of a sublattice-ordering transition from replica-exchange runs (tilted RSA or static model).
Multi-histogram reweighting per L in the conjugate field (s or mu), jackknife over NB time blocks.
Usage: python fss_final.py s_lo s_hi file1.npz file2.npz ...  (L read from the file name; several files per L are pooled
by L only if passed with POOL=1)   -> prints crossings, exponents; saves fss_final_<tag>.npz"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): _os.environ.setdefault(_v, "1")
import numpy as np, sys, re, os
from scipy.special import logsumexp
NB = int(os.environ.get("NB", "10")); DISC = 1 / 3

def load(fn):
    f = np.load(fn); L = int(re.search(r'_L(\d+)_', fn).group(1)); n = f['n']; a = int(DISC * n.shape[1])
    return L, f['s'].astype(float), n[:, a:].astype(float), f['m'][:, a:].astype(float) * 2 / (L * L)

def weights(s, n):
    # WHAM on the integer histogram of n (the bias depends on n only); returns ln weight per sample
    R, M = n.shape; x = n.ravel().astype(np.int64); u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    uf = u.astype(float); f = np.zeros(R); lM = np.log(M)
    for it in range(100000):
        den = logsumexp(lM + s[:, None] * uf[None, :] - f[:, None], axis=0)      # per unique n
        lp = np.log(cnt) - den                                                   # ln P0(n) up to a constant
        fn = logsumexp(lp[None, :] + s[:, None] * uf[None, :], axis=1); fn -= fn[0]
        if np.max(np.abs(fn - f)) < 1e-8: break
        f = fn
    return -den[inv]

def obs(s, n, m, L, grid):
    lw = weights(s, n); x = n.ravel(); mm = m.ravel(); N = L * L; out = np.full((grid.size, 7), np.nan)
    for i, t in enumerate(grid):
        if t < s.min() - 1e-9 or t > s.max() + 1e-9: continue
        w = lw + t * x; w = np.exp(w - w.max()); w /= w.sum()
        m2 = w @ mm**2; m4 = w @ mm**4; ma = w @ np.abs(mm); r = w @ x / N; r2 = w @ (x / N) ** 2
        out[i] = (r, m2, ma, 1 - m4 / (3 * m2 * m2), N * (m2 - ma * ma), N * m2, N * (r2 - r * r))
    return out   # rho, m2, |m|, U, chi', chi, C_rho

def jack(s, n, m, L, grid):
    full = obs(s, n, m, L, grid); M = n.shape[1]; b = M // NB; reps = []
    for k in range(NB):
        keep = np.r_[0:k * b, (k + 1) * b:M]
        reps.append(obs(s, n[:, keep], m[:, keep], L, grid))
    reps = np.array(reps); err = np.sqrt((NB - 1) / NB * ((reps - reps.mean(0)) ** 2).sum(0))
    return full, err, reps

def crossing(g, Ua, Ub):
    d = Ua - Ub; idx = np.where(np.sign(d[:-1]) != np.sign(d[1:]))[0]
    if idx.size == 0: return np.nan, np.nan
    j = idx[np.argmin(np.abs(g[idx] - g.mean()))]; t = d[j] / (d[j] - d[j + 1])
    return g[j] + t * (g[1] - g[0]), Ua[j] + t * (Ua[j + 1] - Ua[j])

if __name__ == '__main__':
    lo, hi = float(sys.argv[1]), float(sys.argv[2]); files = sys.argv[3:]; grid = np.linspace(lo, hi, 801)
    res = {}
    for fn in files:
        L, s, n, m = load(fn); full, err, reps = jack(s, n, m, L, grid); res.setdefault(L, []).append((fn, full, err, reps))
        i = np.nanargmax(full[:, 4]); j = np.nanargmax(full[:, 6])
        print(f"{fn}: L={L} chi' max {full[i,4]:.1f} at {grid[i]:.4f}; C_rho max {full[j,6]:.4f} at {grid[j]:.4f} (rho {full[j,0]:.4f})")
    Ls = sorted(res); first = {L: res[L][0] for L in Ls}
    print("# Binder crossings (jackknife errors)")
    pairs = [(a, b) for a in Ls for b in Ls if b == 2 * a] or list(zip(Ls[:-1], Ls[1:]))
    for a, b in pairs:
        _, Fa, Ea, Ra = first[a]; _, Fb, Eb, Rb = first[b]
        sc, uc = crossing(grid, Fa[:, 3], Fb[:, 3])
        js = np.array([crossing(grid, Ra[k][:, 3], Rb[k][:, 3]) for k in range(NB)])
        es = np.sqrt((NB - 1) / NB * ((js - js.mean(0)) ** 2).sum(0))
        rc = np.interp(sc, grid, Fb[:, 0])
        print(f"L={a},{b}: s_x = {sc:.5f}({es[0]*1e5:.0f}e-5)  U_x = {uc:.4f}({es[1]*1e4:.0f}e-4)  rho(L={b}) = {rc:.4f}")
    sc = float(os.environ.get("SC", "nan"))
    if np.isfinite(sc):
        i = np.argmin(np.abs(grid - sc)); LL = np.array(Ls, float)
        chi = np.array([first[L][1][i, 5] for L in Ls]); mab = np.array([first[L][1][i, 2] for L in Ls])
        dU = np.array([np.gradient(first[L][1][:, 3], grid)[i] for L in Ls])
        for name, y, ex in (("gamma/nu (chi at s_c)", chi, 1.75), ("-beta/nu (|m| at s_c)", mab, -0.125), ("1/nu (dU/ds at s_c)", np.abs(dU), 1.0)):
            p = np.polyfit(np.log(LL), np.log(y), 1); p2 = np.polyfit(np.log(LL[-4:]), np.log(y[-4:]), 1)
            print(f"{name}: all L {p[0]:.3f}; largest 4 L {p2[0]:.3f}  (2D Ising {ex})")
        cmax = np.array([np.nanmax(first[L][1][:, 6]) for L in Ls])
        q = np.polyfit(np.log(LL), cmax, 1); print(f"C_rho peak vs ln L: slope {q[0]:.5f}, values {np.round(cmax,4).tolist()}")
        cp = np.array([np.nanmax(first[L][1][:, 4]) for L in Ls]); q2 = np.polyfit(np.log(LL[-4:]), np.log(cp[-4:]), 1)
        print(f"chi' peak gamma/nu (largest 4 L): {q2[0]:.3f}; chi' peak positions {[round(grid[np.nanargmax(first[L][1][:,4])],4) for L in Ls]}")
    tag = os.environ.get("TAG", "run")
    np.savez(f"fss_final_{tag}.npz", grid=grid, Ls=np.array(Ls), full=np.array([first[L][1] for L in Ls]), err=np.array([first[L][2] for L in Ls]))
