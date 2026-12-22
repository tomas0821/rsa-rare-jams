"""Figures for the manuscript. Usage: python figures.py fig1 fig2 ... (or all). Reads data/S*/, writes
figures/figN_*.pdf. Palette: validated default categorical slots (blue, orange, aqua) for ensembles/starts;
one-hue blue ordinal ramp for system size L (ordered magnitude), with markers and a legend as secondary encoding."""
import os, sys, glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wham_fast import wham

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, "data"); OUT = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
RAMP = ["#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
MARK = ["o", "s", "^", "D", "v", "p", "h", "<", ">", "*"]
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.serif": ["STIX Two Text", "STIXGeneral",
                     "DejaVu Serif"], "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.linewidth": 0.6, "lines.linewidth": 1.2, "lines.markersize": 4,
                     "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
W1, W2 = 3.4, 6.7   # one-column-ish and full text width (inches)
LN5 = np.log(5.0)

def ramp(Ls):
    Ls = sorted(Ls); k = len(Ls); idx = np.linspace(0, len(RAMP) - 1, k).round().astype(int) if k > 1 else [len(RAMP) // 2]
    return {L: (RAMP[i], MARK[j % len(MARK)]) for j, (L, i) in enumerate(zip(Ls, idx))}

def plab(ax, t):
    ax.text(0.02, 0.97, t, transform=ax.transAxes, ha="left", va="top", fontsize=9, color=TEXT)

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=200); plt.close(fig)
    print("wrote", name)

# ---------------------------------------------------------------- fig 1: configurations
def local_code(a):
    """Perfect code each particle belongs to locally: 0-4 for {i+2j = c}, 5-9 for {2i+j = c} (mod 5), -1 for none.
    Criterion: at least 3 of the 4 nearest sites of the code occupied, and more than for the opposite handedness."""
    i, j = np.indices(a.shape)
    occ = lambda S: sum(np.roll(a, (-p, -q), (0, 1)) for p, q in S)
    nA, nB = occ([(1, 2), (2, -1), (-1, -2), (-2, 1)]), occ([(2, 1), (1, -2), (-2, -1), (-1, 2)])
    lab = np.full(a.shape, -1)
    A = (a == 1) & (nA >= 3) & (nA > nB); B = (a == 1) & (nB >= 3) & (nB > nA)
    lab[A] = ((i + 2 * j) % 5)[A]; lab[B] = 5 + ((2 * i + j) % 5)[B]
    return lab

def fig1():
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch
    f40 = os.path.join(BASE, "S7", "snap_L40.npz")
    if not os.path.exists(f40): print("fig1: no snapshots yet"); return
    d = np.load(f40); L = 40; s = d["s"]; acc = d["acc"]
    pick = [np.argmin(abs(s - x)) for x in (-3.9, 0.0, 0.83, 1.2)]
    lab = [r"(a) $s=%.1f$" % s[pick[0]], r"(b) $s=0$ (typical)", r"(c) $s=%.2f$" % s[pick[2]], r"(d) $s=%.1f$" % s[pick[3]]]
    grey = {1: "#f7f7f7", 2: "#dcdcdc", 3: "#c4c4c4", 4: "#ababab"}   # empty sites: number of occupied neighbours
    codes = ["#00a383", "#b05cc9", "#d9a400", "#d43d6a", "#7ab51d", "#7a5230", "#e58fb8", "#4b3f8f", "#8a8a2b", "#5fc7c7"]
    i, j = np.indices((L, L))
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3)); fig.subplots_adjust(bottom=0.2, wspace=0.08)
    for k, (ax, r, t) in enumerate(zip(axs, pick, lab)):
        a = acc[r].reshape(L, L).astype(int)
        dom = np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)
        img = np.zeros((L, L, 3)); img[a == 1] = to_rgb(TEXT)
        for n, c in grey.items(): img[(a == 0) & (dom == n)] = to_rgb(c)
        if k == 0:                                        # colours by local perfect code, most frequent first
            lc = local_code(a); v, cnt = np.unique(lc[lc >= 0], return_counts=True)
            for c, h in zip(v[np.argsort(-cnt, kind="stable")], codes): img[lc == c] = to_rgb(h)
        else:                                             # colours by sublattice, majority blue
            e = (i + j) % 2 == 0
            if a[e].sum() < a[~e].sum(): e = ~e
            img[(a == 1) & e] = to_rgb(BLUE); img[(a == 1) & ~e] = to_rgb(ORANGE)
        ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(GRID)
        ax.set_title(t + "\n" + r"$\rho=%.3f$" % a.mean(), fontsize=8, color=TEXT, pad=3)
    P = lambda c, l: Patch(facecolor=c, edgecolor=GRID, label=l)
    kw = dict(loc="lower center", handlelength=1.0, columnspacing=0.9, handletextpad=0.5, fontsize=7)
    fig.legend(handles=[P(BLUE, "majority sublattice"), P(ORANGE, "minority sublattice")] +
               [P(grey[n], r"empty, $d=%d$" % n) for n in range(1, 5)], ncol=6, bbox_to_anchor=(0.5, 0.115), **kw)
    fig.legend(handles=[P(TEXT, "(a): in no local code; other colours in (a): one per perfect code")],
               bbox_to_anchor=(0.5, 0.035), **kw)
    with plt.rc_context({"savefig.dpi": 600}):   # resolution of the lattice images inside the PDF
        save(fig, "fig1_snapshots")

# ---------------------------------------------------------------- fig 2: rate function
def rate_function(fnpz, drop=0.25):
    d = np.load(fnpz); n = d["n"]; h = int(n.shape[1] * drop); L = int(re.search(r"_L(\d+)_", fnpz).group(1))
    g, lnP, res = wham(n[:, h:], d["n0"], d["kap"], d["s"]); N = L * L
    return L, g / N, -lnP / N, lnP

def umb_files(L=None, sub=""):
    """Latest umbrella file per L (ordered starts) in S3/ (full support) or S3/sparse/ (coexistence interval)."""
    files = {}
    for f in sorted(glob.glob(os.path.join(BASE, "S3", sub, "umb_L*_ordered_*.npz"))):
        LL = int(re.search(r"_L(\d+)_", f).group(1)); ns = int(re.search(r"_(\d+)\.npz", f).group(1))
        if LL not in files or ns > files[LL][1]: files[LL] = (f, ns)
    return {k: v[0] for k, v in files.items()} if L is None else files.get(L, (None,))[0]

def ti_curve():
    """Rate function by thermodynamic integration of rho(s) (S6, L = 100): I = s rho - psi, psi(0) = 0."""
    from scipy.interpolate import CubicSpline
    d = np.loadtxt(os.path.join(BASE, "S6", "s6_rsa_L100_3000.txt")); o = np.argsort(d[:, 0]); s, r = d[o, 0], d[o, 1]
    cs = CubicSpline(s, r); ps = cs.antiderivative(); ss = np.linspace(s.min(), s.max(), 400)
    return cs(ss), ss * cs(ss) - (ps(ss) - ps(0.0)), float(cs(0.0, 1))

SCM = float(os.environ.get("SCM", "-3.357"))   # sparse coexistence tilt s_c^- (sparse_analysis.py)
RHOP = float(os.environ.get("RHOP", "0.2444")) # density of the disordered phase at coexistence (sparse_analysis.py on the L = 100 scan)

def fig2():
    files = umb_files()
    if not files: print("fig2: no umbrella data"); return
    cols = ramp(files.keys())
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    out = {}
    for L, f in sorted(files.items()):
        L, rho, I, lnP = rate_function(f); out[L] = (rho, I)
        c, mk = cols[L]
        axs[0].plot(rho, I, color=c, lw=1.2, label=r"$L=%d$" % L)
    rt, It, chi = ti_curve()
    axs[0].plot(rt, It, ls=(0, (1, 1.5)), color=TEXT, lw=1.0, label=r"integrated, $L=100$")
    rr = np.linspace(0.30, 0.43, 100)
    axs[0].plot(rr, (rr - 0.3641323) ** 2 / (2 * 0.0586), ls="--", color=TEXT2, lw=0.9, label="Gaussian")
    xs = np.array([0.2, RHOP]); axs[0].plot(xs, LN5 / 5 + SCM * (xs - 0.2), color=ORANGE, lw=0.9, ls="-.")
    axs[0].plot([0.2], [LN5 / 5], "*", color=ORANGE, ms=8, zorder=5, label=r"exact $I(1/5)=\ln 5/5$")
    axs[0].set_xlabel(r"jamming density $\rho$"); axs[0].set_ylabel(r"$I_L(\rho)$"); axs[0].set_xlim(0.195, 0.505)
    axs[0].set_ylim(-0.01, 0.345); axs[0].legend(loc="upper right"); plab(axs[0], "(a)"); axs[0].texts[-1].set_position((0.1, 0.97))
    # (b) coexistence region: L [I_L - affine hull], which tends to the cost of two interfaces per unit length
    for L in sorted(files):
        fs = umb_files(L, "sparse")
        if fs:
            _, rho, I, _ = rate_function(fs); r0, I0 = out[L]; com = np.intersect1d(rho.round(8), r0.round(8))
            if com.size: I = I - np.mean(I[np.isin(rho.round(8), com)] - I0[np.isin(r0.round(8), com)])
        else:
            rho, I = out[L]
        c, mk = cols[L]; sel = rho <= RHOP
        axs[1].plot(rho[sel], L * (I[sel] - LN5 / 5 - SCM * (rho[sel] - 0.2)), color=c, lw=1.2, label=r"$L=%d$" % L)
    axs[1].axhline(0, color=TEXT2, lw=0.6)
    axs[1].set_xlabel(r"$\rho$"); axs[1].set_ylabel(r"$L\,[I_L(\rho) - \ln 5/5 - s_c^-(\rho-1/5)]$")
    axs[1].legend(loc="upper right"); plab(axs[1], "(b)")
    fig.tight_layout(w_pad=1.0); save(fig, "fig2_rate_function")
    return out

def fig4():
    """Sparse side: (a) rho(s) from random and perfect-code starts, (b) the two branches of psi(s) - s/5."""
    S3 = os.path.join(BASE, "S3")
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.72, 2.3))
    styles = {"random": (BLUE, "o", "random"), "code": (ORANGE, "s", "perfect code")}
    for L, ls in ((40, ":"), (80, "-")):
        for k, (c, mk, lab) in styles.items():
            fs = sorted(glob.glob(os.path.join(S3, f"mis5_L{L}_{k}_*.npz")))
            if not fs: continue
            d = np.load(fs[-1]); a = d["n"].shape[1] // 3; r = d["n"][:, a:].mean(1) / L**2
            axs[0].plot(d["s"], r, ls=ls, marker=mk, color=c, ms=3, mec="white", mew=0.4, lw=0.9)
    axs[0].axvline(SCM, color=TEXT2, lw=0.6, ls=":")
    axs[0].set_xlabel(r"tilt $s$"); axs[0].set_ylabel(r"$\langle\rho\rangle_s$"); axs[0].set_ylim(0.197, 0.282)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, marker="o", ms=3, mec="white", lw=0.9, label="random start"),
          Line2D([], [], color=ORANGE, marker="s", ms=3, mec="white", lw=0.9, label="perfect-code start"),
          Line2D([], [], color=TEXT2, ls=":", lw=0.9, label=r"$L=40$"), Line2D([], [], color=TEXT2, ls="-", lw=0.9, label=r"$L=80$")]
    axs[0].legend(handles=hs, loc="upper left", fontsize=7, handlelength=1.8)
    plab(axs[0], "(a)"); axs[0].texts[-1].set_position((0.92, 0.12))
    fb, fc = os.path.join(S3, "sparse_branches.txt"), os.path.join(S3, "crystal_branch.txt")
    if os.path.exists(fb):
        b = np.loadtxt(fb); sel = b[:, 0] <= -2.5
        axs[1].plot(b[sel, 0], b[sel, 3] - b[sel, 0] / 5, color=BLUE, lw=1.2, label="disordered")
    if os.path.exists(fc):
        c_ = np.loadtxt(fc); ss = c_[:, 0]   # computed range only (s <= -3.15); no linear extension
        axs[1].plot(ss, c_[:, 3] - ss / 5, color=ORANGE, lw=1.2, label="perfect codes")
    axs[1].axvline(SCM, color=TEXT2, lw=0.6, ls=":"); axs[1].set_xlabel(r"tilt $s$"); axs[1].set_ylabel(r"$\psi(s) - s/5$")
    axs[1].legend(loc="upper left"); plab(axs[1], "(b)"); axs[1].texts[-1].set_position((0.92, 0.12))
    fig.tight_layout(w_pad=0.8); save(fig, "fig4_sparse")

# ---------------------------------------------------------------- fig 3: dense side FSS
def fig3(tag="S2_pool", sc=None, ens="RSA", fname="fig3_dense"):
    fn = os.path.join(BASE, "S2" if ens == "RSA" else "S4", f"fss_final_{tag}.npz")
    if not os.path.exists(fn): print("fig3: run fss_final first:", fn); return
    d = np.load(fn); g = d["grid"]; Ls = d["Ls"]; F = d["full"]; E = d["err"]; cols = ramp(Ls)
    sc = sc if sc is not None else float(os.environ.get("SC", "0.8294"))
    xl = r"$s$" if ens == "RSA" else r"$\mu=\ln\lambda$"
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
    for k, L in enumerate(Ls):
        c, mk = cols[L]; ok = np.isfinite(F[k][:, 3])
        axs[0].plot(g[ok], F[k][ok, 3], color=c, lw=1.0, label=r"$%d$" % L)
        x = (g[ok] - sc) * L; y = F[k][ok, 2] * L ** 0.125
        axs[1].plot(x, y, color=c, lw=0.8, marker=mk, ms=3.0, mec="white", mew=0.4, markevery=max(1, ok.sum() // 6))
    axs[0].axhline(0.61069, color=TEXT2, lw=0.6, ls=":"); axs[0].axvline(sc, color=TEXT2, lw=0.6, ls=":")
    if ens == "RSA": axs[0].set_xlim(0.80, 0.86); axs[1].set_xlim(-8, 8)
    axs[0].set_xlabel(xl); axs[0].set_ylabel(r"Binder cumulant $U$"); plab(axs[0], "(a)")
    axs[0].legend(title=r"$L$", ncol=2, loc="lower right", handlelength=1.2, columnspacing=0.8, title_fontsize=7.5)
    axs[1].set_xlabel(r"$(%s-%s_c)\,L$" % (("s", "s") if ens == "RSA" else (r"\mu", r"\mu"))); axs[1].set_ylabel(r"$\langle|m|\rangle L^{1/8}$")
    plab(axs[1], "(b)")
    i = np.argmin(abs(g - sc)); C = np.array([F[k][i, 6] for k in range(len(Ls))]); Ce = np.array([E[k][i, 6] for k in range(len(Ls))])
    for k, L in enumerate(Ls):
        c, mk = cols[L]; axs[2].errorbar(np.log(L), C[k], yerr=Ce[k], fmt=mk, color=c, ms=4.5, mfc=c, mec="white", mew=0.6, capsize=0)
    p = np.polyfit(np.log(Ls), C, 1, w=1 / Ce); xx = np.linspace(np.log(Ls[0]) - 0.1, np.log(Ls[-1]) + 0.1, 10)
    axs[2].plot(xx, np.polyval(p, xx), color=TEXT2, lw=0.8, ls="--")
    axs[2].set_xlabel(r"$\ln L$"); axs[2].set_ylabel(r"$N\,\mathrm{Var}(\rho)$ at $%s_c$" % ("s" if ens == "RSA" else r"\mu")); plab(axs[2], "(c)")
    fig.tight_layout(w_pad=0.8); save(fig, fname)
    print("C_rho(s_c) slope vs ln L: %.4f" % p[0])

# ---------------------------------------------------------------- fig 5: matched-density comparison with the flat ensemble
YELLOW = "#f2a600"
def fig5():
    fa = os.path.join(BASE, "S6", "tv_L100.txt"); fb = os.path.join(BASE, "S6", "tv_L60.txt")
    if not os.path.exists(fa): print("fig5: run s6_tv.py first"); return
    a = np.loadtxt(fa); b = np.loadtxt(fb)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    cs = [BLUE, ORANGE, AQUA, YELLOW]; mk = ["o", "s", "^", "D"]
    for d in range(4):
        axs[0].plot(a[:, 1], a[:, 2 + d], "-", color=cs[d], lw=1.0, marker=mk[d], ms=3.2, mec="white", mew=0.4,
                    label=r"$d=%d$" % (d + 1))
    axs[0].axhline(0, color=TEXT2, lw=0.6)
    axs[0].axvline(0.3641323, color=TEXT2, lw=0.6, ls=":"); axs[0].text(0.3671, -0.0083, r"$\rho^*$", fontsize=8, color=TEXT2); axs[0].set_ylim(-0.0088, 0.0138)
    axs[0].legend(loc="upper right", ncol=2, handlelength=1.6, columnspacing=1.0)
    axs[0].set_xlabel(r"$\rho$"); axs[0].set_ylabel(r"$\Delta f_d = f_d^{\,\mathrm{RSA}} - f_d^{\,\mathrm{flat}}$"); plab(axs[0], "(a)")
    axs[1].plot(a[:, 1], a[:, 6], "-o", color=BLUE, ms=3.2, mec="white", mew=0.4, lw=1.0, label=r"$L=100$")
    axs[1].plot(b[:, 1], b[:, 6], "-s", color=ORANGE, ms=3.0, mfc="none", mew=0.8, lw=0.7, label=r"$L=60$")
    axs[1].set_yscale("log"); axs[1].set_ylim(3e-5, 4e-2)
    axs[1].set_xlabel(r"$\rho$"); axs[1].set_ylabel("total-variation distance"); axs[1].legend(loc="lower center"); plab(axs[1], "(b)")
    fig.tight_layout(w_pad=1.0); save(fig, "fig5_edwards")

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    for k in ["fig1", "fig2", "fig3", "fig4", "fig5"]:
        if "all" in which or k in which: globals()[k]()
