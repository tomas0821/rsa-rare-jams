"""Integrated autocorrelation time of m^2, |m| and n per replica slot (Sokal window, c = 6), N_eff, near s_c.
Usage: tau_slots.py file.npz [NSAMP]"""
import numpy as np, sys, re
def tau_int(x, c=6):
    x = np.asarray(x, float); x = x - x.mean(); n = x.size
    if x.var() == 0: return np.nan
    f = np.fft.rfft(x, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:n]; ac /= ac[0]; t = 0.5
    for W in range(1, n):
        t += ac[W]
        if W >= c * t: break
    return t
for fn in sys.argv[1:]:
    f = np.load(fn); L = int(re.search(r"_L(\d+)_", fn).group(1)); ns = int(re.search(r"_(\d+)\.npz", fn).group(1))
    n = f["n"]; m = f["m"] * 2.0 / (L * L); M = n.shape[1]; every = ns / M; a = M // 3
    print(f"{fn}: samples {M}, {every:.1f} sweeps apart")
    for r, s in enumerate(f["s"]):
        if r % 2: continue
        tm2 = tau_int(m[r, a:] ** 2) * every; tma = tau_int(np.abs(m[r, a:])) * every; tn = tau_int(n[r, a:]) * every
        print(f"  s={s:.4f} tau(m2)={tm2:7.0f} tau(|m|)={tma:7.0f} tau(n)={tn:6.0f} sweeps  N_eff(m2)={(M - a) * every / (2 * tm2):7.1f}")
