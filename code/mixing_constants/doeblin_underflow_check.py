"""Underflow check for the floating-point lower bound of doeblin_minorization.py (proposition on the mixing
constants, Doeblin and three-atom items).

doeblin_minorization.py computes u_n = P_up^n 1_{z_j} in binary64 with nonnegative entries and uses the factor
(1 - 8 n 2^-53), which needs every rounding to have relative error at most 2^-53, i.e. no underflow. This program
builds the same sparse matrix (entries Plo, the Arb lower endpoints of the exact Tauchen matrix rounded down) and the
same iteration for n = 1..NMAX, and checks at every step that pmin * umin >= 2^-1022 (the smallest normal binary64
number), where pmin is the smallest entry of Plo and umin the smallest positive entry of the previous iterate: every
nonzero product formed in the step is at least pmin * umin. Then no product, partial sum or result is subnormal or
flushed (all terms are nonnegative), in any summation order and with or without fused multiply-add.
Arguments: TABLE_NPZ NMAX (relative to code/data/mixing_constants/).

Run from the repository root:  python3 -I -B code/mixing_constants/doeblin_underflow_check.py hpol_g2_n6000_b0.96_0.96_d0.001.npz 550
Needs: numpy, scipy, python-flint.  Run time: under a minute.  Saved output: code/outputs/doeblin_underflow_check.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'mixing_constants'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/mixing_constants/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sys, numpy as np, scipy.sparse as sp
from fractions import Fraction as F
from flint import arb, ctx
ctx.prec = 120
T = np.load(sys.argv[1], allow_pickle=False); NMAX = int(sys.argv[2])
iu = T["iu"]; G = T["G"]; nE = 7; NG = len(G) - 1
def Phi(x): return (1 + (x/arb(2).sqrt()).erf())/2
rho_, sd_ = arb(9)/10, arb(2)/10; se = sd_*(1-rho_**2).sqrt(); ys = [-3*sd_ + k*sd_ for k in range(7)]
Plo = np.zeros((7, 7))
for i in range(7):
    c = [arb(0)] + [Phi((ys[j]-rho_*ys[i]+sd_/2)/se) for j in range(6)] + [arb(1)]
    for j in range(7): Plo[i, j] = np.nextafter(float((c[j+1]-c[j]).lower()), -1)
assert (Plo > 0).all()
nS = (NG+1)*nE; idx = lambda i, j: i*nE + j
rows, cols, vals = [], [], []
for i in range(NG+1):
    for j in range(nE):
        for k in range(nE):
            rows.append(idx(i, j)); cols.append(idx(iu[i, j], k)); vals.append(Plo[j, k])
M = sp.csr_matrix((vals, (rows, cols)), shape=(nS, nS))
assert M.nnz == len(vals), "duplicate (row, col) entries would be summed"
assert np.array_equal(np.sort(M.data), np.sort(np.array(vals)))
pmin = float(Plo.min()); TINY = 2.0**-1022
print(f"pmin = {pmin!r} (smallest Arb-lower Tauchen entry, rounded down); 2^-1022 = {TINY!r}")
U = np.zeros((nS, 3))
for j in range(3): U[idx(0, j), j] = 1.0
worst = None
for n in range(1, NMAX+1):
    umin = float(U[U > 0].min())
    lb = F(pmin) * F(umin)
    if worst is None or lb < worst[1]: worst = (n, lb, umin)
    if lb < F(TINY): print(f"step {n}: pmin*umin = {float(lb):.3e} < 2^-1022"); break
    U = M @ U
    pos = U[U > 0]; assert pos.min() >= TINY
    if n in (1, 2, 5, 10, 50, 100, 200, 300, 400, 495, 501, 550):
        print(f"n={n}: min positive u_(n-1) = {umin:.3e}, pmin*umin = {float(lb):.3e}; min positive u_n = {pos.min():.3e}")
print(f"worst step {worst[0]}: pmin*umin = {float(worst[1]):.3e} (umin = {worst[2]:.3e}); "
      f"all {NMAX} steps clear of the subnormal range: {worst[1] >= F(TINY)}; margin factor {float(worst[1]/F(TINY)):.3e}")
