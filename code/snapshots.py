"""Configurations for figure 1: run the tilted chain (mis5.rex) at a few s values from a random start and save the
final occupation arrays. Usage: snapshots.py L nsweep s1,s2,... -> snap_L{L}.npz (acc[R, N], s, n, qa, qb)"""
import numpy as np, sys
from mis5 import rex
from mis import full
L = int(sys.argv[1]); nsweep = int(sys.argv[2]); sv = np.array([float(x) for x in sys.argv[3].split(',')])
R = sv.size; N = L * L; U = np.random.default_rng(2027).random((R, N))
ACC = np.zeros((R, N), np.int8); NN = np.zeros(R, np.int64); MM = np.zeros(R, np.int64)
sg = np.array([1 if ((p // L + p % L) % 2 == 0) else -1 for p in range(N)])
for r in range(R):
    NN[r] = full(U[r], L, ACC[r]); MM[r] = int((ACC[r] * sg).sum())
M = 12; on = np.zeros((R, M), np.int64); om = np.zeros((R, M), np.int64); oa = np.zeros((R, M)); ob = np.zeros((R, M))
sw = np.zeros(R, np.int64)
rex(U, ACC, NN, MM, sv, L, nsweep, nsweep // 10, 9091, on, om, oa, ob, sw)
np.savez(f"snap_L{L}.npz", acc=ACC, s=sv, n=NN, m=MM)
for r in range(R): print(f"s={sv[r]:+.3f} rho={NN[r]/N:.4f} m={2*MM[r]/N:+.3f}")
