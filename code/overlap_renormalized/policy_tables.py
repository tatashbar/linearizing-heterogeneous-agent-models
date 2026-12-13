"""From a passed policy enclosure of the row-renormalized chain: certified enclosure of the true policy on a grid,
certified kink intervals, slope bounds, and the check of the policy tables (U), (Z), (L), (I) of the given table files.
Same program as mixing_constants/policy_tables.py with the kernel of renormalized_chain_core.py.
Arguments (relative to code/data/overlap_renormalized/): ENCLOSURE_JSON OUT_JSON TABLE_NPZ [TABLE_NPZ ...].
All bounds: binary64 interval arithmetic with outward widening, or Arb.

Run from the repository root:  python3 -I -B code/overlap_renormalized/policy_tables.py rig/rig_g2_b0.96000_s0.001_M170_L100_H0_MS1e+300_Ccenter_st0123456_x3ren.json rig/tables_x3_g2_b0.96_s1e-3.json hpol_x3_g2_n6000_b0.96_0.96_d0.001.npz
Needs: numpy, python-flint.  Run time: a few seconds.  Saved output: code/outputs/policy_tables_renormalized.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, json, time
from flint import arb
from renormalized_chain_core import *   # row-renormalized tauchen_arb
t0 = time.time()
RJ = json.load(open(sys.argv[1])); assert RJ["super_pass"] and RJ["sub_pass"] and RJ["states"] == list(range(7))
d = np.load(RJ["center"]); MN, CN, E, R, beta = d["m"], d["c"], d["E"], float(d["R"]), float(d["beta"]); g = int(RJ["gamma"])
sw = Sandwich(MN, CN, RJ["S"], RJ["M1"], RJ["L"], RJ["kappa"], RJ["H"], RJ["MS"])
PA, Plo, Pup = tauchen_arb(); nE = 7
A = lambda x: arb(float(x))
# ---- certified kink: (a_j constrained) <=> u'(m) >= beta R sum_k P_jk u'(c*(w e_k)) <=> m <= m0_j
clo_w = [float(sw.clo_lo(np.array([E[k]]), k)[0]) for k in range(nE)]
chi_w = [float(sw.chi_hi(np.array([E[k]]), k)[0]) for k in range(nE)]
m0 = []; ast = []
for j in range(nE):
    s_hi = sum(PA[j][k]*A(clo_w[k])**(-g) for k in range(nE)); s_lo = sum(PA[j][k]*A(chi_w[k])**(-g) for k in range(nE))
    m0lo = (A(beta)*A(R)*s_hi)**(-1/arb(g)); m0hi = (A(beta)*A(R)*s_lo)**(-1/arb(g))
    lo = arb(m0lo.lower()); hi = arb(m0hi.upper()); m0.append((lo, hi))
    ast.append(((lo - A(E[j]))/A(R), (hi - A(E[j]))/A(R)))
kink = [dict(e=j+1, m0=[str(m0[j][0].lower()), str(m0[j][1].upper())], a_star=[str(ast[j][0].lower()), str(ast[j][1].upper())],
             width=float((ast[j][1]-ast[j][0]).upper())) for j in range(nE)]
for k in kink: print("kink", k)
def enclose(Gr):
    """certified [g_lo, g_hi] at the asset points Gr for every state, and constrained flags."""
    glo = np.zeros((len(Gr), nE)); ghi = np.zeros((len(Gr), nE)); cons = np.zeros((len(Gr), nE), bool)
    for j in range(nE):
        mlo = D(D(R*Gr) + E[j]); mhi = U(U(R*Gr) + E[j])
        ghi[:, j] = U(mhi - sw.clo_lo(mlo, j)); glo[:, j] = np.maximum(D(mlo - sw.chi_hi(mhi, j)), 0.0)
        m0lo = float(D(float(m0[j][0].lower())))
        cons[:, j] = mhi <= m0lo                    # certified: g = 0 exactly
        ghi[cons[:, j], j] = 0.0
    return glo, ghi, cons
report = dict(rig=sys.argv[1], sandwich=RJ, kink=kink, tables={})
for tf in sys.argv[3:]:
    T = np.load(tf); G = T["G"]; iu, il, Z = T["iu"], T["il"], T["zero_up"]
    assert float(T["beta_lo"]) == beta == float(T["beta_hi"]) and np.allclose(T["E"], E, rtol=0, atol=0) and float(T["R"]) == R
    glo, ghi, cons = enclose(G)
    vZ = int((Z & ~cons).sum())
    vU = int(((~Z) & (ghi > G[iu])).sum())
    vL = int((glo < G[il]).sum())
    inv = float(ghi[-1].max())
    slackU = float(np.min(np.where(~Z, G[iu]-ghi, np.inf))); slackL = float(np.min(glo - G[il]))
    rep = dict(delta=float(T["DELTA"]), NG=len(G)-1, AMAX=float(G[-1]), violations=dict(Z=vZ, U=vU, L=vL), invariance_max_g_at_AMAX=inv,
               invariance_ok=bool(inv < G[-1]), min_slack_U=slackU, min_slack_L=slackL, ALL_OK=bool(vZ == 0 and vU == 0 and vL == 0 and inv < G[-1]))
    if vZ: rep["Z_fail_examples"] = [(float(G[i]), int(j)+1) for i, j in zip(*np.where(Z & ~cons))][:10]
    report["tables"][tf] = rep
    print(tf, rep, f"[{time.time()-t0:.0f}s]")
json.dump(report, open(sys.argv[2], "w", newline="\n"), indent=1)
