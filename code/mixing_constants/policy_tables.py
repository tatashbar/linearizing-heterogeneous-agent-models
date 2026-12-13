"""Policy tables (hypothesis (H-pol)) and certified kink intervals on an interval of discount factors (proposition
on the mixing constants; Method paragraph of Section 6). Checks the stored policy tables (computed at beta = 0.96 in
floating point) against a policy enclosure from mixing_constants/policy_enclosure.py that holds for EVERY real beta in
its interval [lo, hi] (for the proposition: [0.9599999999999999, 0.9600000000000001], which contains the binary64
number 0.96 and the real number 24/25). The certified kink bound uses beta = hi for the lower end of m0 and beta = lo
for the upper end, so 'constrained' is certified for every beta in the interval. If ALL_OK, the tables (U), (Z), (L)
and invariance hold for the true policy at every beta in [lo, hi]; return_tail.py, tv_coupling.py and
doeblin_minorization.py use beta only through these tables (and the exact Tauchen matrix), so their delta = 1e-3
numbers hold for every beta in [lo, hi].
Arguments (relative to code/data/mixing_constants/): ENCLOSURE_JSON OUT_JSON TABLE_NPZ [TABLE_NPZ ...].
All bounds: binary64 interval arithmetic with outward widening, or Arb; strings in the output are decimal
representations of doubles or Arb endpoints.

Run from the repository root:  python3 -I -B code/mixing_constants/policy_tables.py rig/rigbint_lumped_g2_b0.9599999999999999_0.9600000000000001_s0.001_M170_L100_H0_MS1e+300_Cpol_g2_st0123456.json rig/tables_bint_g2_s1e-3.json hpol_g2_n6000_b0.96_0.96_d0.001.npz hpol_g2_n3000_b0.96_0.96_d0.001.npz
Needs: numpy, python-flint.  Run time: a few seconds.  Saved output: code/outputs/policy_tables.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'mixing_constants'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/mixing_constants/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, json, time
from flint import arb
from policy_core import *
t0 = time.time()
RJ = json.load(open(sys.argv[1])); assert RJ["super_pass"] and RJ["sub_pass"] and RJ["states"] == list(range(7)) and RJ["kernel"] == "lumped"
BLO, BHI = float(RJ["beta_interval"][0]), float(RJ["beta_interval"][1])
d = np.load(RJ["center"]); MN, CN, E, R = d["m"], d["c"], d["E"], float(d["R"]); g = int(RJ["gamma"])
sw = Sandwich(MN, CN, RJ["S"], RJ["M1"], RJ["L"], RJ["kappa"], RJ["H"], RJ["MS"])
PA, Plo, Pup = tauchen_arb(); nE = 7
A = lambda x: arb(float(x))
clo_w = [float(sw.clo_lo(np.array([E[k]]), k)[0]) for k in range(nE)]
chi_w = [float(sw.chi_hi(np.array([E[k]]), k)[0]) for k in range(nE)]
m0 = []; ast = []
for j in range(nE):
    s_hi = sum(PA[j][k]*A(clo_w[k])**(-g) for k in range(nE)); s_lo = sum(PA[j][k]*A(chi_w[k])**(-g) for k in range(nE))
    m0lo = (A(BHI)*A(R)*s_hi)**(-1/arb(g)); m0hi = (A(BLO)*A(R)*s_lo)**(-1/arb(g))
    lo = arb(m0lo.lower()); hi = arb(m0hi.upper()); m0.append((lo, hi))
    ast.append(((lo - A(E[j]))/A(R), (hi - A(E[j]))/A(R)))
kink = [dict(e=j+1, a_star=[str(ast[j][0].lower()), str(ast[j][1].upper())]) for j in range(nE)]
def enclose(Gr):
    glo = np.zeros((len(Gr), nE)); ghi = np.zeros((len(Gr), nE)); cons = np.zeros((len(Gr), nE), bool)
    for j in range(nE):
        mlo = D(D(R*Gr) + E[j]); mhi = U(U(R*Gr) + E[j])
        ghi[:, j] = U(mhi - sw.clo_lo(mlo, j)); glo[:, j] = np.maximum(D(mlo - sw.chi_hi(mhi, j)), 0.0)
        m0lo = float(D(float(m0[j][0].lower())))
        cons[:, j] = mhi <= m0lo
        ghi[cons[:, j], j] = 0.0
    return glo, ghi, cons
report = dict(rig=sys.argv[1], beta_interval=RJ["beta_interval"], kink=kink, tables={})
for tf in sys.argv[3:]:
    T = np.load(tf); G = T["G"]; iu, il, Z = T["iu"], T["il"], T["zero_up"]
    assert float(T["beta_lo"]) == 0.96 == float(T["beta_hi"]) and np.array_equal(T["E"], E) and float(T["R"]) == R
    glo, ghi, cons = enclose(G)
    vZ = int((Z & ~cons).sum()); vU = int(((~Z) & (ghi > G[iu])).sum()); vL = int((glo < G[il]).sum())
    inv = float(ghi[-1].max())
    slackU = float(np.min(np.where(~Z, G[iu]-ghi, np.inf))); slackL = float(np.min(glo - G[il]))
    rep = dict(delta=float(T["DELTA"]), NG=len(G)-1, AMAX=float(G[-1]), violations=dict(Z=vZ, U=vU, L=vL), invariance_max_g_at_AMAX=inv,
               invariance_ok=bool(inv < G[-1]), min_slack_U=slackU, min_slack_L=slackL, ALL_OK=bool(vZ == 0 and vU == 0 and vL == 0 and inv < G[-1]))
    report["tables"][tf] = rep
    print(tf, rep, f"[{time.time()-t0:.0f}s]")
json.dump(report, open(sys.argv[2], "w", newline="\n"), indent=1)
