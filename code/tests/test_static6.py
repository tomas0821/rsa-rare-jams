"""Exhaustive check of static_mis.wmove on the 6x6 torus: enumerate all maximal independent sets,
compare sampled state frequencies at several mu with exact lambda^n weights."""
import numpy as np, numba as nb, sys, itertools
from static_mis import window_sets, wmove, is_mis
L = 6; N = L * L
rows = [r for r in range(1 << L) if (r & ((r << 1) | (r >> (L - 1))) & ((1 << L) - 1)) == 0]
rot = lambda r, k: ((r << k) | (r >> (L - k))) & ((1 << L) - 1)
full = (1 << L) - 1
mis = []
def dfs(cur):
    if len(cur) == L:
        if cur[-1] & cur[0]: return
        for i in range(L):
            r = cur[i]; dom = r | rot(r, 1) | rot(r, L - 1) | cur[i - 1] | cur[(i + 1) % L]
            if dom != full: return
        mis.append(tuple(cur)); return
    for r in rows:
        if cur and (cur[-1] & r): continue
        dfs(cur + [r])
dfs([])
print(f"# MIS of the {L}x{L} torus: {len(mis)}")
def toacc(t):
    a = np.zeros(N, np.int8)
    for y, r in enumerate(t):
        for x in range(L):
            if r >> x & 1: a[y * L + x] = 1
    return a
key = lambda a: int(''.join(map(str, a.tolist())), 2)
idx = {}; nn = []
for i, t in enumerate(mis):
    a = toacc(t); assert is_mis(a, L); idx[key(a)] = i; nn.append(int(a.sum()))
nn = np.array(nn); print("# n range", nn.min(), nn.max(), "counts per n", {int(k): int((nn == k).sum()) for k in np.unique(nn)})
ms, nbm, pc = window_sets()

@nb.njit(cache=True)
def chain(acc, L, mu, nsweep, seed, ms, nbm, pc, out):
    np.random.seed(seed); lp = np.exp(mu * np.arange(17.0)); wbuf = np.empty(ms.size, np.int64)
    N = L * L
    for sw in range(nsweep):
        for t in range(N // 4):
            wmove(acc, L, np.random.randint(L), np.random.randint(L), ms, nbm, pc, lp, wbuf)
        k = 0
        for p in range(N): k = k * 2 + acc[p]
        out[sw] = k
    return 0

for mu in (0.0, 1.5, -2.0):
    acc = toacc(mis[0]).copy(); ns = 400000; out = np.zeros(ns, np.int64)
    chain(acc, L, mu, ns, 17, ms, nbm, pc, out)
    cnt = np.zeros(len(mis))
    bad = 0
    for k in out[1000:]:
        j = idx.get(int(k), -1)
        if j < 0: bad += 1
        else: cnt[j] += 1
    w = np.exp(mu * nn); p = w / w.sum(); T = cnt.sum()
    exp_ = p * T
    chi2 = ((cnt - exp_) ** 2 / exp_).sum()
    # P(n) comparison
    pn_mc = {int(k): cnt[nn == k].sum() / T for k in np.unique(nn)}
    pn_ex = {int(k): p[nn == k].sum() for k in np.unique(nn)}
    print(f"mu={mu:+.1f}: non-MIS states={bad}, states visited={int((cnt>0).sum())}/{len(mis)}, chi2={chi2:.1f} (dof {len(mis)-1}; samples correlated)")
    print("   P(n) MC  :", {k: round(v, 4) for k, v in pn_mc.items()})
    print("   P(n) exact:", {k: round(v, 4) for k, v in pn_ex.items()})
    # per-state ratio spread within each n class
    for k in np.unique(nn):
        sel = nn == k
        r = cnt[sel] / exp_[sel]
        print(f"   n={k}: {sel.sum()} states, MC/exact per state: min {r.min():.3f} max {r.max():.3f} mean {r.mean():.3f}")
