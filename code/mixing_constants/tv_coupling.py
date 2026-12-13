"""Total-variation coupling rate (proposition on the mixing constants, TV item): monotone sandwich and
common-uniform income coupling.

State (A, e, e'), {e, e'} unordered: both copies' assets <= G_A. Income: common-uniform (quantile) coupling of P.
Assets: A' = max(iu[A,e], iu[A,e']) (tables (U), (Z) and monotonicity in a). Coalesced iff A = 0 and e = e'.
P(T > n) = (Q^n 1)_s <= rho^n h_s/h_min if Q h <= rho h (checked in Arb), so
sup_B |P^n(x, B) - P^n(x', B)| <= M_V rho_TV^n for all x, x' with assets in [0, 150], and the same against mu.
Arguments: GAMMA NGRID DELTA BETA_LO BETA_HI [RES] (resolvent shift, default 1e-4); environment CERT_TABLE.
Output: code/data/mixing_constants/tv_result_g<..>_n<..>_b<..>_<..>_d<..>_res<RES>.json.

Run from the repository root:  python3 -I -B code/mixing_constants/tv_coupling.py 2 3000 0.001 0.96 0.96 0.001
           python3 -I -B code/mixing_constants/tv_coupling.py 2 3000 0.001 0.96 0.96 0.003
Needs: numpy, scipy, python-flint.  Run time: about 3 minutes each.  Saved outputs: code/outputs/tv_coupling_res0.001.txt, tv_coupling_res0.003.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'mixing_constants'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/mixing_constants/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, time, json, itertools
import scipy.sparse as sp
from flint import arb, ctx
ctx.prec = 120
GAM = float(sys.argv[1]); NG = int(sys.argv[2]); DELTA = float(sys.argv[3])
BLO = float(sys.argv[4]) if len(sys.argv) > 4 else .96; BHI = float(sys.argv[5]) if len(sys.argv) > 5 else BLO
t0 = time.time()
d = np.load(f"hpol_g{int(GAM)}_n{NG}_b{BLO}_{BHI}_d{DELTA}.npz"); G = d["G"]; iu = d["iu"]; P = d["P"]; nE = 7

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

assert float(d["DELTA"]) == DELTA
# exact Tauchen in arb (same as return_tail.py)
def Phi(x): return (1 + (x/arb(2).sqrt()).erf())/2
rho_, sd_ = arb(9)/10, arb(2)/10; se = sd_*(1-rho_**2).sqrt(); ys = [-3*sd_ + k*sd_ for k in range(7)]; dd = sd_
CUT = []  # CUT[i][k] = F_i(k) = P(next <= k | i), k=-1..6
for i in range(7):
    c = [arb(0)] + [Phi((ys[j]-rho_*ys[i]+dd/2)/se) for j in range(6)] + [arb(1)]
    CUT.append(c)
# joint move probabilities under common uniform: overlap of [F_e(k-1),F_e(k)) and [F_f(l-1),F_f(l))
JU = {}; JM = {}
for e in range(7):
    for f in range(e, 7):
        for k in range(7):
            for l in range(7):
                lo1, hi1, lo2, hi2 = CUT[e][k], CUT[e][k+1], CUT[f][l], CUT[f][l+1]
                # interval intersection entirely in arb (exact endpoints); keep every pair whose overlap could be > 0
                A1, A2, B1, B2 = arb(hi1.upper()), arb(hi2.upper()), arb(lo1.lower()), arb(lo2.lower())
                amin = A1 if A1 < A2 else A2; bmax = B1 if B1 > B2 else B2
                u = (amin - bmax).upper()
                mid = min(float(hi1.mid()), float(hi2.mid())) - max(float(lo1.mid()), float(lo2.mid()))
                if arb(u) > 0:
                    JU[(e, f, k, l)] = arb(u); JM[(e, f, k, l)] = max(mid, 0.0)
pairs = [(e, f) for e in range(7) for f in range(e, 7)]; pid = {p: n for n, p in enumerate(pairs)}; nP = len(pairs)
nS = (NG+1)*nP; idx = lambda i, p: i*nP + p
kill = lambda i, p: i == 0 and pairs[p][0] == pairs[p][1]
rows, cols, vals, arbrows = [], [], [], {}
for i in range(NG+1):
    for p, (e, f) in enumerate(pairs):
        if kill(i, p): continue
        s = idx(i, p); Ap = max(iu[i, e], iu[i, f])
        for (ee, ff, k, l), v in JM.items():
            if ee != e or ff != f: continue
            q = pid[(min(k, l), max(k, l))]
            if kill(Ap, q): continue
            rows.append(s); cols.append(idx(Ap, q)); vals.append(v)
Q = sp.csr_matrix((vals, (rows, cols)), shape=(nS, nS))
alive = np.array([not kill(i, p) for i in range(NG+1) for p in range(nP)])
print(f"gamma={GAM} NG={NG} states={nS} nnz={Q.nnz}  [{time.time()-t0:.0f}s]", flush=True)
h = np.ones(nS); h[~alive] = 0; lam = 0
for it in range(40000):
    h2 = Q @ h; lam2 = h2.max(); h2 /= lam2
    if it > 100 and abs(lam2-lam) < 1e-14 and np.abs(h2-h).max() < 1e-12: h = h2; break
    h = h2; lam = lam2
print(f"power iteration it={it}: rho(Q)~{lam2:.7f}, h_min={h[alive].min():.3e}, h_max={h.max():.3e} [{time.time()-t0:.0f}s]", flush=True)
# h may vanish on states that do not feed the slow class: use the resolvent vector x=(rho' I-Q)^{-1}1 > 0 instead,
# which satisfies Q x = rho' x - 1 < rho' x exactly (up to solve error), strictly positive on alive states.
import scipy.sparse.linalg as spl
RES = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-4
rp = lam2*(1+RES)
Qa = Q[alive][:, alive].tocsc()
xa = spl.spsolve(rp*sp.identity(Qa.shape[0], format='csc') - Qa, np.ones(Qa.shape[0]))
h = np.zeros(nS); h[alive] = xa/xa.max(); lam2 = rp
print(f"resolvent vector: rho'={rp:.7f}, h_min={h[alive].min():.3e} [{time.time()-t0:.0f}s]", flush=True)
assert h[alive].min() > 0
# rigorous check with arb, upper endpoints of joint probabilities
def check(rc):
    rA = arb(rc)
    for i in range(NG+1):
        for p, (e, f) in enumerate(pairs):
            if kill(i, p): continue
            s = idx(i, p); Ap = max(iu[i, e], iu[i, f]); acc = arb(0)
            for (ee, ff, k, l), v in JU.items():
                if ee != e or ff != f: continue
                q = pid[(min(k, l), max(k, l))]
                if kill(Ap, q): continue
                acc += v*arb(float(h[idx(Ap, q)]))
            if not (acc < rA*arb(float(h[s]))): return False
    return True
JUl = {}
for key, v in JU.items(): JUl.setdefault(key[:2], []).append((key[2], key[3], v))
JU2 = JUl
def check(rc):
    rA = arb(rc)
    for i in range(NG+1):
        for p, (e, f) in enumerate(pairs):
            if kill(i, p): continue
            s = idx(i, p); Ap = max(iu[i, e], iu[i, f]); acc = arb(0)
            for (k, l, v) in JU2[(e, f)]:
                q = pid[(min(k, l), max(k, l))]
                if kill(Ap, q): continue
                acc += v*arb(float(h[idx(Ap, q)]))
            if not (acc < rA*arb(float(h[s]))): return False
    return True
rho_c = None
for marg in [0.0, 1e-9, 1e-7, 1e-5]:
    rc = float(np.nextafter(lam2*(1+marg), 2))
    if check(rc): rho_c = rc; break
hmin = arb(float(h[alive].min())); MV = (arb(float(h.max()))/hmin).upper()
# M for starts in stationary support (assets <= 87.0) -- reported separately
i87 = np.searchsorted(G, 87.0); M87 = (arb(float(h[:(i87+1)*nP].max()))/hmin).upper()
print(f"[cert] rho_TV = {rho_c!r} (1-rho = {1-rho_c:.4e}); M_V (assets<=150) <= {MV}; M (assets<={G[i87]:.2f}) <= {M87}  [{time.time()-t0:.0f}s]")
json.dump(dict(gamma=GAM, NG=NG, DELTA=DELTA, beta_lo=BLO, beta_hi=BHI, rho_TV=repr(rho_c), M_V_150=str(MV), M_V_supp=str(M87), A_supp=float(G[i87]), rhoQ_num=lam2, table_md5=TABLE_MD5),
          open(f"tv_result_g{int(GAM)}_n{NG}_b{BLO}_{BHI}_d{DELTA}_res{RES}.json", "w", newline="\n"), indent=1)
