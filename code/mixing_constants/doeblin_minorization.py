"""Doeblin minorization constants (proposition on the mixing constants, Doeblin and three-atom items).

P^n(x, {z_j}) >= P^up_{xbar}(Xbar_n = z_j) for every x = (a, e), a <= 150, xbar = (smallest grid point >= a, e)
(pathwise sandwich: the upper grid chain at a = 0 bounds the true chain at a = 0, same income).
u_n = P_up^n 1_{z_j} is computed in binary64 with P replaced by the Arb lower endpoints of the exact Tauchen matrix
(rounded down); all terms are nonnegative, so the computed value is >= exact (1 - 2^-53)^(7n) >= exact (1 - 8n 2^-53)
in any summation order. mu_D,n(j) := (1 - 8n 2^-53) min_s u_n(s). Doeblin: ||nu P^n - nu' P^n||_TV <=
(1 - mu_D)^floor(n/N). Three-atom minorization: P^N(x, .) >= sum_j mu_D,n(j) delta_{z_j}, total mass mu_D3.
Arguments: GAMMA NG DELTA NMAX; environment CERT_TABLE (asserts that the table equals the certified file).
Output: code/data/mixing_constants/eta_result_g<..>_n<..>_d<..>.json.

Run from the repository root:  python3 -I -B code/mixing_constants/doeblin_minorization.py 2 6000 0.001 550
Needs: numpy, scipy, python-flint.  Run time: under a minute.  Saved output: code/outputs/doeblin_minorization.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'mixing_constants'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/mixing_constants/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, json, scipy.sparse as sp
from flint import arb, ctx
ctx.prec = 120
GAM, NG, DELTA, NMAX = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
d = np.load(f"hpol_g{int(GAM)}_n{NG}_b0.96_0.96_d{DELTA}.npz"); iu = d["iu"]; G = d["G"]; nE = 7

import os, hashlib
# same table md5 as return_tail.py (iu + il + zero_up; no G)
def _table_md5(arrs):
    return hashlib.md5(arrs["iu"].astype("int64").tobytes() + arrs["il"].astype("int64").tobytes() + arrs["zero_up"].astype("uint8").tobytes()).hexdigest()
TABLE_MD5 = _table_md5(d)
CERT_TABLE = os.environ.get("CERT_TABLE")
if CERT_TABLE:
    CT_ = __import__("numpy").load(CERT_TABLE)
    for _k in ("G", "iu", "il", "zero_up"):
        assert __import__("numpy").array_equal(CT_[_k], d[_k]), f"table field {_k} differs from CERT_TABLE={CERT_TABLE}"
    assert _table_md5(CT_) == TABLE_MD5
    print(f"tables identical to certified {CERT_TABLE} (table md5 {TABLE_MD5})")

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
U = np.zeros((nS, 3)); 
for j in range(3): U[idx(0, j), j] = 1.0
best = {}; rec = []
for n in range(1, NMAX+1):
    U = M @ U
    # lower-bound argument = each output entry is a sum of <= 7 nonnegative products (<= 7 mults + 6 adds,
    # each with relative error <= u = 2^-53 in the normal range), so fl >= exact (1-u)^7 per step and >= exact (1-u)^(7n)
    # >= exact (1-7nu) after n steps; the 8th nu covers the final *fac. Valid only without underflow: asserted here.
    pos = U[U > 0]; assert pos.size == 0 or pos.min() >= 2.2250738585072014e-308, "subnormal entry: relative-error argument invalid"
    fac = 1 - 8*n*2.0**-53
    mins = U.min(axis=0)*fac
    e1 = mins[0]; e3 = mins.sum()
    if e1 > 0: rec.append((n, e1, e3))
    for key, val in (("z1", e1), ("Z123", e3)):
        if val > 0:
            g = -np.log1p(-val)/n
            if key not in best or g > best[key][2]: best[key] = (n, val, g)
for n in [100, 200, 300, 400, 500, 750, 1000, 1500, 2000]:
    r = [x for x in rec if x[0] == n]
    if r: print(f"n={n}: mu_D(z1) >= {r[0][1]:.4e}, mu_D3(Z123) >= {r[0][2]:.4e}")
for key, (n, val, g) in best.items():
    # store mu_D rounded DOWN to 6 significant digits; rate rho=(1-mu_D)^{1/N} rounded UP
    mud = float(f"{val*(1-1e-9):.6e}"); mud = mud if mud <= val else float(np.nextafter(mud, 0))
    rhoD = float((1-arb(mud)).log().__truediv__(n).exp().upper()) if False else float(((1-arb(mud))**(arb(1)/n)).upper())
    _pref = "" if abs(DELTA - 0.001) < 1e-15 else "[cond. on H-pol] "
    print(f"{_pref}best Doeblin for {key}: N={n}, mu_D >= {mud:.6e}, rho_D=(1-mu_D)^(1/N) <= {rhoD!r} (gap {1-rhoD:.3e})")
    best[key] = dict(N=n, mu_D=f"{mud:.6e}", rho_D_upper=repr(rhoD))
json.dump(dict(gamma=GAM, NG=NG, DELTA=DELTA, domain="[0,150] x E", best=best, table_md5=TABLE_MD5,
               table=[dict(n=n, mu_D_z1=f"{a:.6e}", mu_D_Z123=f"{b:.6e}") for (n, a, b) in rec if n % 100 == 0]),
          open(f"eta_result_g{int(GAM)}_n{NG}_d{DELTA}.json", "w", newline="\n"), indent=1)
