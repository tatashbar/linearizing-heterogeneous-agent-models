"""Evaluation points and thresholds of the overlap check for the row-renormalized Tauchen-7 chain (normalized
income levels), written to code/data/overlap_renormalized/oc_points_x3.json (or to the file named as argument).
Same logic as overlap_tauchen/overlap_thresholds.py (delta = 0.1, K = 60): thresholds g_EGM -/+ delta rounded outward
to doubles; centres center_x3_g<gamma>_b<beta>_ren.npz. Prints the table of the proposition (pass-rule gap, s_lo,
max_e l_e, min_e u_e for the seven windows).

Run from the repository root:  python3 -I -B code/overlap_renormalized/overlap_thresholds.py
Needs: numpy, mpmath.  Run time: a few seconds.  Saved output: code/outputs/overlap_thresholds_renormalized.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, json, math, hashlib, sys, os
from mpmath import iv, mpf, mp
iv.prec = 150; mp.prec = 150
LO = lambda x: mpf(x.a); HI = lambda x: mpf(x.b)
DELTA, K, b, w = 0.1, 60, 0.0, 1.0
def fdown(v):
    f = float(v); return f if mpf(f) <= v else math.nextafter(f, -math.inf)
def fup(v):
    f = float(v); return f if mpf(f) >= v else math.nextafter(f, +math.inf)
def center_path(GAM, bt):
    return f"center_x3_g{int(GAM)}_b{bt:.5f}_ren.npz"
def loader(GAM):
    cache = {}
    def gE(bt, a, j):
        if bt not in cache: cache[bt] = np.load(center_path(GAM, bt))
        Z = cache[bt]; Ri = iv.mpf(float(Z['R'])); mN, cN = Z['m'][j], Z['c'][j]
        m = Ri*iv.mpf(a) + w*iv.mpf(float(Z['E'][j]))
        lo_f, hi_f = float(LO(m)), float(HI(m))
        k1 = max(np.searchsorted(mN, lo_f, side='right')-1, 0); k2 = min(np.searchsorted(mN, hi_f, side='right')-1, len(mN)-2)
        vals = []
        for k in range(max(k1-1, 0), min(k2+1, len(mN)-2)+1):
            mk, mk1 = iv.mpf(float(mN[k])), iv.mpf(float(mN[k+1])); ck, ck1 = iv.mpf(float(cN[k])), iv.mpf(float(cN[k+1]))
            lo = max(LO(m), LO(mk)); hi = min(HI(m), HI(mk1))
            if lo > hi: continue
            mm = iv.mpf([lo, hi]); vals.append(mm - (ck + (ck1-ck)*(mm-mk)/(mk1-mk)))
        return iv.mpf([min(LO(v) for v in vals), max(HI(v) for v in vals)])
    return gE, cache
windows = [(2, .96, .96), (2, .9599, .9601), (2, .95, .965), (2, .93, .969),
           (5, .96, .96), (5, .9599, .9601), (5, .95, .965)]
out = {"README": (
 "Evaluation points of the overlap check (one-sided bounds on the true savings policy g(a,e;beta)) "
 "for the row-renormalized Tauchen-7 household block (the n = 7 chain of the bridge theorem), with income convention (i): "
 "E_j = fl(e^{z_j}/m), m = sum_k pi_ren(k) e^{z_k}, pi_ren the exact stationary law of the renormalized kernel. "
 "Each requirement is a one-sided bound on g at an exact double asset 'a' and income state 'e' (1-based, e1 lowest), "
 "at beta = beta_lo or beta_hi of the window. Thresholds are g_EGM -/+ delta with delta = 0.1, rounded outward to doubles. "
 "g_EGM_enclosure is the rigorous interval of the EGM interpolant of the corresponding centre "
 "center_x3_g{gamma}_b{beta:.5f}_ren.npz. "
 "Use: (A) at beta_hi, upper bounds g(0,e;beta_hi) <= l_e for e2..e7 (g(0,e1) = 0 exactly, lemma on the lowest income state); by monotonicity in beta "
 "(g nondecreasing in beta) these bound the lower interval ends for all beta in the window. "
 "(B) at beta_lo, the chain x_0 = 0, g(x_k,e7;beta_lo) >= x_{k+1}, k = 0..K-1, shows the atom orbit e1->e7->e7... "
 "reaches at least s_lo = x_K, so s_lo <= sbar(beta) for all beta in the window. "
 "(C) at beta_lo, lower bounds g(s_lo,e;beta_lo) >= u_e for e1..e7 bound the upper interval ends for all beta in the window. "
 "PASS RULE (re-checked from the rounded numbers): max_e l_e < min_e u_e (all 7 policy intervals overlap pairwise strictly; overlap criterion) "
 "and u_1 > 0 (e1 kink inside the support). The pass-rule gap is min_u - max_l. "
 "Windows are nested in places: [.93,.969] (gamma 2) implies the three smaller gamma-2 windows."),
 "calibration": {
   "spec": "Row-renormalized Tauchen-7 (bridge theorem, n = 7): T_n(z_i,{z_j}) = P(q_n(Y_{z_i})=z_j | Y_{z_i} in I_h), I_h=[-0.7,0.7]; rho=0.9, stationary sd=0.2, m=3, zbar=0.6, h=0.2. R fixed at 0.99/0.96 (IEEE doubles).",
   "R": 1.03125, "beta_R_at_.96": 0.99, "w": 1.0, "b": 0.0,
   "income": "E_j = fl(e^{z_j}/m) with m the exact mean of e^z under the renormalized chain's exact stationary law. The double vector E has mean 1+6.4e-18 under that law, not exactly 1.",
   "e_levels": None, "gammas": [2, 5], "beta_line": "R fixed at .99/.96, beta varies",
   "EGM": "3001-point power-2.5 grid, tol 1e-11; amax 300 (gamma=2, except amax 3000 at beta=0.969) and amax 1500 (gamma=5). Centres: center_x3_g{gamma}_b{beta:.5f}_ren.npz."},
 "delta_required": DELTA, "K_top_state_steps": K, "windows": []}
for GAM, BLO, BHI in windows:
    gE, cache = loader(GAM); d = iv.mpf(DELTA)
    reqs = []; xs = [0.0]
    for k in range(K):
        x = xs[-1]; enc = gE(BLO, x, 6); thr = max(fdown(LO(enc - d)), b); xs.append(thr)
        reqs.append({"part": "B", "beta": BLO, "e": 7, "a": repr(x), "quantity": "g(a,e7;beta_lo)", "bound": "lower", "threshold": repr(xs[-1]),
                     "needed_enclosure": f"g >= {xs[-1]!r}", "g_EGM_enclosure": [repr(fdown(LO(enc))), repr(fup(HI(enc)))]})
    s_lo = xs[-1]
    l = [0.0]; u = []
    for j in range(1, 7):
        enc = gE(BHI, 0.0, j); thr = fup(HI(enc + d)); l.append(thr)
        reqs.append({"part": "A", "beta": BHI, "e": j+1, "a": "0.0", "quantity": "g(0,e;beta_hi)", "bound": "upper", "threshold": repr(thr),
                     "needed_enclosure": f"g <= {thr!r}", "g_EGM_enclosure": [repr(fdown(LO(enc))), repr(fup(HI(enc)))]})
    for j in range(7):
        enc = gE(BLO, s_lo, j); thr = fdown(LO(enc - d)); u.append(thr)
        reqs.append({"part": "C", "beta": BLO, "e": j+1, "a": repr(s_lo), "quantity": "g(s_lo,e;beta_lo)", "bound": "lower", "threshold": repr(thr),
                     "needed_enclosure": f"g >= {thr!r}", "g_EGM_enclosure": [repr(fdown(LO(enc))), repr(fup(HI(enc)))]})
    ok = max(l) < min(u) and u[0] > 0 and s_lo > 0
    if out["calibration"]["e_levels"] is None:
        out["calibration"]["e_levels"] = [repr(float(v)) for v in cache[BLO]['E']]
    out["windows"].append({"gamma": GAM, "beta_lo": BLO, "beta_hi": BHI, "s_lo": repr(s_lo), "max_l": repr(max(l)), "min_u": repr(min(u)),
        "pass_rule_gap": max(min(u) - max(l), 0), "pass_rule_holds_with_these_thresholds": ok, "n_requirements": len(reqs),
        "npz_files": [center_path(GAM, BLO), center_path(GAM, BHI)], "requirements": reqs})
    print(GAM, BLO, BHI, "s_lo", round(s_lo, 4), "max_l", round(max(l), 5), "min_u", round(min(u), 4),
          "gap", round(min(u)-max(l), 4), "pass", ok, "nreq", len(reqs), flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "oc_points_x3.json", "w", newline="\n"), indent=1)
