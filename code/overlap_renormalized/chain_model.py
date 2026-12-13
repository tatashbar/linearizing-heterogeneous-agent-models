"""Builds the row-renormalized Tauchen-7 kernel (Arb), its stationary law, and the income levels
E = e^z normalized to mean one under that law (rounded to doubles, which define the model); quantifies the change
against the lumped (exact) Tauchen matrix and its income levels. Writes x3_model.json and the arrays
x3_model.npz in code/data/overlap_renormalized/ (overwriting the stored files).

Run from the repository root:  python3 -I -B code/overlap_renormalized/chain_model.py
Needs: numpy, python-flint.  Run time: a few seconds.  Saved output: code/outputs/chain_model.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, json, hashlib
from flint import arb, arb_mat, ctx
ctx.prec = 120
import renormalized_chain_core as X
from renormalized_chain_core import _Phi
PA, Plo, Pup = X.tauchen_arb_renorm()
# lumped exact P in arb, same as policy_core.tauchen_arb
PO, _, _ = X._hc.__dict__["tauchen_arb"]()
# renormalized_chain_core rebinds the name only in its own namespace; policy_core.tauchen_arb is the lumped kernel.
rho, sd = arb(9)/10, arb(2)/10; ys = [-3*sd + k*sd for k in range(7)]
# row sums exactly 1 (arb)
rs = [sum(PA[i][j] for j in range(7)) for i in range(7)]
assert all(r.contains(1) and float(r.rad()) < 1e-30 for r in rs)
# stationary law of renormalized P: solve pi (P - I) = 0, sum pi = 1
M = arb_mat(8, 7)  # unknown pi (7), equations 7 (columns of P - I) + normalisation
A = arb_mat(7, 7)
for j in range(7):
    for i in range(7):
        A[j, i] = PA[i][j] - (1 if i == j else 0)
for i in range(7): A[6, i] = arb(1)
rhs = arb_mat(7, 1); rhs[6, 0] = arb(1)
pi = A.solve(rhs)
pis = [pi[i, 0] for i in range(7)]
assert all(p > 0 for p in pis) and abs(float(sum(pis).mid()) - 1) < 1e-25
# check stationarity
for j in range(7):
    assert abs(float((sum(pis[i]*PA[i][j] for i in range(7)) - pis[j]).mid())) < 1e-25
ez = [(ys[k]).exp() for k in range(7)]
mean_ez = sum(pis[k]*ez[k] for k in range(7))
E_ren_arb = [ez[k]/mean_ez for k in range(7)]
E_ren = np.array([float(x.mid()) for x in E_ren_arb])          # THE MODEL (doubles)
E_raw = np.array([float(x.mid()) for x in ez])
# lumped model
d = np.load("../overlap_tauchen/pol_g2_b0.96000.npz"); E_old = d["E"]; P_old_float = d["P"]
PO_mid = np.array([[float(PO[i][j].mid()) for j in range(7)] for i in range(7)])
PR_mid = np.array([[float(PA[i][j].mid()) for j in range(7)] for i in range(7)])
dP = PR_mid - PO_mid
rowL1 = np.abs(dP).sum(axis=1)
pi_old = np.linalg.matrix_power(PO_mid, 2000)[0]
rep = dict(
  convention="bridge theorem (Section 9), n = 7: row-renormalized Tauchen(7): T_n(z_i,{z_j}) = P(q_n(Y_{z_i})=z_j | Y_{z_i} in I_h), I_h=[-0.7,0.7]; "
             "rho=.9, STATIONARY sd .2 (innovation s=.2*sqrt(.19)=.08718), m=3, zbar=.6, h=.2; no endpoint lumping. Income e = e^z as in the bridge theorem.",
  income_choice=("PRIMARY: e_j = e^{z_j} / sum_k pi_ren(k) e^{z_k}, pi_ren = stationary law of the renormalized kernel (mean 1), rounded to doubles = the model. "
                 "This is the 'mean-1' rule of the calibration of Section 6 applied to this chain. The bridge theorem writes e = e^z without the mean-1 factor; the "
                 "factor is a pure rescaling of w, but the fixed asset points of the overlap check are NOT scale-invariant, so the raw-e^z variant is reported separately if run."),
  E_ren=[repr(float(x)) for x in E_ren], E_raw_ez=[repr(float(x)) for x in E_raw], E_old=[repr(float(x)) for x in E_old],
  max_abs_dE_vs_old=float(np.abs(E_ren-E_old).max()), rel_dE=(E_ren/E_old-1).tolist(),
  max_row_L1_dP=float(rowL1.max()), row_L1_dP=rowL1.tolist(), max_abs_dP=float(np.abs(dP).max()),
  max_abs_dP_by_entry=np.abs(dP).max(axis=0).tolist(),
  tail_mass_removed_per_row=[float((1 - (_Phi((arb(7)/10-rho*ys[i])/(sd*(1-rho**2).sqrt())) - _Phi((-arb(7)/10-rho*ys[i])/(sd*(1-rho**2).sqrt())))).mid()) for i in range(7)],
  pi_ren=[float(p.mid()) for p in pis], pi_old=pi_old.tolist(), max_abs_dpi=float(np.abs(np.array([float(p.mid()) for p in pis]) - pi_old).max()),
  mean_E_ren_under_pi_ren=float(sum(pis[k]*arb(float(E_ren[k])) for k in range(7)).mid()),
  min_entry_renorm=float(PR_mid.min()), float_vs_arb_note="P enters the certificates only through arb enclosures; floats are used only for the EGM centre.",
  Plo_Pup_width_max=float((Pup-Plo).max()),
  difference_is_float_level=False)
json.dump(rep, open("x3_model.json", "w", newline="\n"), indent=1)
np.savez("x3_model.npz", E=E_ren, E_raw=E_raw, P=PR_mid, P_old=PO_mid, R=.99/.96, beta=.96)
for k in ["max_row_L1_dP", "max_abs_dP", "max_abs_dE_vs_old", "max_abs_dpi", "mean_E_ren_under_pi_ren", "min_entry_renorm"]: print(k, rep[k])
print("row L1 dP", np.round(rowL1, 5)); print("tail mass removed", np.round(rep["tail_mass_removed_per_row"], 5))
print("E_ren", E_ren); print("E_old", E_old)
