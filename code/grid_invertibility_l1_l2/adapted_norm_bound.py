"""Bound on ||Delta(DF)||_e1 and the Arb assembly of ||DF^{-1}||_1, ||DF^{-1}||_2 (Schur) and V(DF^{-1}) (theorem
on invertibility on l^1, l^2, l-infinity, and the corollary (H-DF_V)).

Notation. (S y)_t = y_{t-1}; P0 = e0 e0^T; Delta(A) := A - S A S^*, i.e. Delta(A)_{t,u} = A_{t,u} - A_{t-1,u-1} for
t, u >= 1 and Delta(A)_{t,u} = A_{t,u} on row 0 and column 0. ||A||_e1 := sum_{t,u} |A_{t,u}|.
V(A) := sup_t sum_s [ |A_{t-m,s-m}| + sum_{j<m} |Delta(A)_{t-j,s-j}| ], m = min(t, s).
(1) ||Delta(DF)||_e1 for DF_{t,u} = J_{t,u+1} + m delta_{tu}. Window part (t, u < 1000): every entry of Delta(DF)
    enclosed from DF_mid +- DF_rad. Outside the window, with J_{t,s} = J_{t-1,s-1} + F_{t,s} and the product
    majorant |F_{p,q}| <= f_p g_q (f_0 = 1) of the lemma on the tail: the total tail is
    <= 2 (G0 F_{>=T_c-1} + F0 G_{>=T_c+1}) = 2 epsbar, where epsbar := G0 F_{>=M} + F0 G_{>=M+2} (M = T_c - 1) is the
    certified majorant sum recorded as eps_a in W1J_rho_eps.json.
(2) Assembly (all in Arb): X := DF^{-1}; x_inf := ||X||_inf (closing test), x_1 := ||X||_1 (l1_closing.py).
      ||X||_2 <= sqrt(x_1 x_inf)                                  (Schur test)
      V(X) <= x_inf + x_1 + min(x_inf, x_1) + x_1 ||Delta(DF)||_e1 x_inf,
    since Delta(X) = X P0 - X Delta(DF) S X S^* = P0 X - S X S^* Delta(DF) X.

Run from the repository root:  python3 -I -B code/grid_invertibility_l1_l2/adapted_norm_bound.py l1_closing_N300.json deltaDF_V.json
(file arguments relative to code/data/grid_invertibility_l1_l2/)
Needs: numpy, python-flint, and W1J_DF.npz from the data archive.  Run time: under a minute.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('grid_invertibility',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility_l1_l2'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility_l1_l2/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, json, time, hashlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from flint import arb, ctx
ctx.prec = 80
HERE = os.path.dirname(os.path.abspath(__file__))
W1J = os.path.abspath(os.path.join(HERE, "..", "data", "grid_invertibility"))
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
t0 = time.time()
U = arb(2) ** -53
def gam(n): return n * U / (1 - n * U)
def fup(x): return float(x.upper())
up = lambda x: np.nextafter(x, np.inf)                 # one ulp outward after each correctly rounded op

f_df, f_re = os.path.join(W1J, "W1J_DF.npz"), os.path.join(W1J, "W1J_rho_eps.json")
z = np.load(f_df); Dm, Dr = z["DF_mid"], z["DF_rad"]; n = Dm.shape[0]
assert Dm.shape == (1000, 1000) and int(z["T_c"]) == 1000
re = json.load(open(f_re)); assert re["T_c"] == 1000 and re["M"] == 999
# ---- (1) window part ----
E = np.empty_like(Dm)
E[0, :] = up(np.abs(Dm[0, :]) + Dr[0, :])
E[1:, 0] = up(np.abs(Dm[1:, 0]) + Dr[1:, 0])
d = np.abs(Dm[1:, 1:] - Dm[:-1, :-1])                   # fl(|a-b|) ; true |a-b| <= up(fl)
E[1:, 1:] = up(up(up(d) + Dr[1:, 1:]) + Dr[:-1, :-1])
assert np.all(np.isfinite(E)) and np.all(E >= 0)
s_fl = float(np.sum(E, dtype=np.float64))               # any summation order: true <= fl/(1-gamma_n), n = 1e6
win = arb(s_fl) / (1 - gam(E.size))
row0 = arb(float(E[0].sum())) / (1 - gam(n)); col0 = arb(float(E[1:, 0].sum())) / (1 - gam(n))
interior = arb(float(E[1:, 1:].sum())) / (1 - gam(E[1:, 1:].size))
epsbar = arb(re["eps_a"])
tail = 2 * epsbar
dDF = win + tail
# ---- (2) assembly ----
J1 = json.load(open(sys.argv[1])); c1 = J1["l1_closing"]; inp = J1["l1_inputs"]; li = J1["linf_closing_rerun"]
assert J1["l1_closing"]["N"] == 300 and c1["PASS_1"] and li["PASS_inf"]
# recompute both closings from their recorded components, in arb (self-contained check of the arithmetic)
gTp = arb(inp["gamma_T_prime_upper"]); eps = arb(inp["eps_a"])
b_inf = gTp * (1 + gTp * arb(li["kappa_inf_upper"]) * arb(li["nu_inf_upper"]))
L_inf = b_inf * (arb(li["rho_inf_upper"]) + eps + arb(li["eta_inf_upper"]))
x_inf = b_inf / (1 - L_inf)
b_1 = gTp * (1 + gTp * arb(inp["kappa_1_upper"]) * arb(inp["nu_1_upper"]))
L_1 = b_1 * (arb(inp["rho_1_used"]) + eps + arb(inp["eta_1_upper"]))
x_1 = b_1 / (1 - L_1)
assert L_inf < arb(0.5) and L_1 < arb(0.5)
assert abs(fup(x_inf) - li["DFinv_inf_upper"]) < 1e-12 and abs(fup(x_1) - c1["DFinv_1_upper"]) < 1e-12
x_inf = arb(max(fup(x_inf), li["DFinv_inf_upper"])); x_1 = arb(max(fup(x_1), c1["DFinv_1_upper"]))
x_2 = (x_1 * x_inf).sqrt()
mn = x_inf if x_inf < x_1 else x_1
V = x_inf + x_1 + mn + x_1 * dDF * x_inf
c_Re = arb(li["Re_a_lower_true"])
doc = dict(
    label="CERTIFIED (outward-rounded; uses the fake-news lemma and the window and tail lemmas) fixed-cash-grid economy at P0",
    DeltaDF_e1=dict(window_upper=fup(win), row0_upper=fup(row0), col0_upper=fup(col0), interior_upper=fup(interior),
                    tail_upper=fup(tail), epsbar=re["eps_a"], total_upper=fup(dDF), window_float_sum=s_fl),
    closings_recomputed=dict(beta_inf_upper=fup(b_inf), lhs_inf_upper=fup(L_inf), beta_1_upper=fup(b_1), lhs_1_upper=fup(L_1)),
    DFinv_inf_upper=fup(x_inf), DFinv_1_upper=fup(x_1), DFinv_2_upper_schur=fup(x_2),
    V_DFinv_upper=fup(V), Re_a_lower=li["Re_a_lower_true"], Tinv_2_upper_from_Re_a=fup(1 / c_Re),
    input_md5={"W1J_DF.npz": md5(f_df), "W1J_rho_eps.json": md5(f_re), os.path.basename(sys.argv[1]): md5(sys.argv[1])},
    script_md5=md5(os.path.abspath(__file__)), secs=round(time.time() - t0, 2))
js = json.dumps(doc, indent=1); print(js); open(sys.argv[2], "w", newline="\n").write(js + "\n")
