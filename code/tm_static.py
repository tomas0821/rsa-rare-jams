"""Row transfer matrix for the maximal hard-core model (maximal independent sets weighted by lambda^n) on an infinite
strip of circumference W (periodic across the strip). State after row b: (b, U), U = empty sites of row b that are not
dominated within the row or from the row above; they must be dominated by the next row. Transition (b, U) -> (c, U')
needs c & b = 0 and U subset of c; then U' = free(c) & ~b, weight lambda^|c|. Pressure p(mu) = ln Lambda / W.
Usage: tm_static.py W mu1,mu2,...  -> prints mu, p, rho (= dp/dmu by a central difference)"""
import numpy as np, numba as nb, sys

def rows(W):
    full = (1 << W) - 1; out = []
    for r in range(1 << W):
        rot = ((r << 1) | (r >> (W - 1))) & full
        if r & rot == 0: out.append(r)
    return np.array(out, np.int64)

def build(W):
    full = (1 << W) - 1; R = rows(W)
    rot = lambda r: (((r << 1) | (r >> (W - 1))) & full) | (((r >> 1) | (r << (W - 1))) & full)
    free = {int(r): full & ~int(r) & ~rot(int(r)) for r in R}
    # states: (c, U') reachable
    idx = {}; st = []
    for c in R:
        c = int(c)
        for b in R:
            b = int(b)
            if b & c: continue
            key = (c, free[c] & ~b)
            if key not in idx: idx[key] = len(st); st.append(key)
    # transitions: from (b, U) to (c, free(c) & ~b) if c & b == 0 and U subset of c
    src, dst, pc = [], [], []
    byrow = {}
    for k, (b, U) in enumerate(st): byrow.setdefault(b, []).append((k, U))
    for c in R:
        c = int(c)
        for b, lst in byrow.items():
            if b & c: continue
            t = idx[(c, free[c] & ~b)]
            for k, U in lst:
                if U & ~c == 0: src.append(k); dst.append(t); pc.append(bin(c).count("1"))
    return len(st), np.array(src), np.array(dst), np.array(pc)

@nb.njit(cache=True)
def power(ns, src, dst, pc, mu, iters, tol):
    v = np.ones(ns) / ns; w = np.exp(mu * pc.astype(np.float64)); lam = 0.0
    for it in range(iters):
        nv = np.zeros(ns)
        for e in range(src.size): nv[dst[e]] += w[e] * v[src[e]]
        s = nv.sum(); nv /= s
        if abs(s - lam) < tol * s and it > 50:
            lam = s; v = nv; break
        lam = s; v = nv
    return lam

if __name__ == "__main__":
    W = int(sys.argv[1]); mus = [float(x) for x in sys.argv[2].split(",")]
    ns, src, dst, pc = build(W); print(f"# W={W}: {ns} states, {src.size} transitions", flush=True)
    h = 1e-4
    for mu in mus:
        l0 = np.log(power(ns, src, dst, pc, mu, 200000, 1e-15)) / W
        lp = np.log(power(ns, src, dst, pc, mu + h, 200000, 1e-15)) / W
        lm = np.log(power(ns, src, dst, pc, mu - h, 200000, 1e-15)) / W
        print(f"mu={mu:+.4f} p={l0:.10f} rho={(lp - lm) / (2 * h):.6f}", flush=True)
