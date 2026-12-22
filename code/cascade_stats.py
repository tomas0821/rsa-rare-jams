"""Cost of the incremental greedy update: mean number of status changes per move and single-thread time per sweep."""
import numpy as np, numba as nb, time, sys
from mis import full, update
@nb.njit(cache=True)
def run(u, L, acc, nmoves, s, seed):
    np.random.seed(seed); N = L * L; hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8)
    ch = 0; acc_old = acc.copy(); tot = 0
    for m in range(nmoves):
        p = np.random.randint(N); uo = u[p]
        dn, dm = update(p, np.random.random(), u, L, acc, hk, hi, inh)
        if not (s * dn >= 0 or np.random.random() < np.exp(s * dn)):
            update(p, uo, u, L, acc, hk, hi, inh)
        if m % 7 == 0:
            c = 0
            for i in range(N):
                if acc[i] != acc_old[i]: c += 1; acc_old[i] = acc[i]
            ch += c; tot += 1
    return ch, tot
@nb.njit(cache=True)
def timing(u, L, acc, nsweep, s, seed):
    np.random.seed(seed); N = L * L; hk = np.empty(N); hi = np.empty(N, np.int64); inh = np.zeros(N, np.int8); n = 0
    for m in range(nsweep * N):
        p = np.random.randint(N); uo = u[p]
        dn, dm = update(p, np.random.random(), u, L, acc, hk, hi, inh)
        if not (s * dn >= 0 or np.random.random() < np.exp(s * dn)):
            update(p, uo, u, L, acc, hk, hi, inh)
        n += dn
    return n
L = int(sys.argv[1])
for s in (0.0, 0.83, -3.0):
    u = np.random.default_rng(1).random(L * L); acc = np.zeros(L * L, np.int8); full(u, L, acc)
    timing(u, L, acc, 50, s, 2)   # burn-in
    ch, tot = run(u, L, acc, 70000, s, 3)
    t0 = time.time(); timing(u, L, acc, 20, s, 4); dt = (time.time() - t0) / 20
    print(f"L={L} s={s:+.2f}: status changes per 7 moves {ch/tot:.3f} -> per move {ch/tot/7:.3f}; single-thread {dt*1e3:.2f} ms/sweep ({dt/L/L*1e9:.0f} ns/move)")
