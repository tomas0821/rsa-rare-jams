"""Total-variation distance between the domination profiles of the two ensembles at matched density.
Usage: s6_tv.py s6_rsa_L*_merged.txt s6_static_L*_merged.txt out.txt"""
import numpy as np, sys
def tv(fa, fb):
    a = np.loadtxt(fa); b = np.loadtxt(fb); b = b[np.argsort(b[:, 0])]
    good = np.r_[True, np.diff(b[:, 1]) > 0]; b = b[good]
    out = []
    for row in a:
        rho = row[1]
        if rho < b[0, 1] or rho > b[-1, 1]: continue
        st = np.array([np.interp(rho, b[:, 1], b[:, 2 + k]) for k in range(6)])
        out.append([row[0], rho, *(row[2:6] - st[:4]), 0.5 * np.abs(row[2:6] - st[:4]).sum() / (1 - rho), row[3], st[1], row[2], st[0]])
    return np.array(out)
if __name__ == "__main__":
    o = tv(sys.argv[1], sys.argv[2])
    np.savetxt(sys.argv[3], o, header="s rho df1 df2 df3 df4 TV f2_rsa f2_flat f1_rsa f1_flat")
    for r in o: print(f"s={r[0]:+.2f} rho={r[1]:.4f} df1={r[2]:+.4f} df2={r[3]:+.4f} df3={r[4]:+.4f} df4={r[5]:+.4f} TV={r[6]:.4f}")
