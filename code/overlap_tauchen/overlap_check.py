"""Overlap check for the lumped Tauchen-7 chain (proposition on overlap at a standard Tauchen calibration): the
one-sided requirements of one window, checked for the true policy at every real discount factor of the window.

Each policy enclosure comes from mixing_constants/policy_enclosure.py and holds for EVERY real beta in its interval
[lo, hi], where lo is the binary64 number below and hi the binary64 number above the stored endpoint beta (the
program asserts this). A requirement stated at the stored lower endpoint beta_lo (a lower bound, supersolution side)
therefore holds at the smallest beta of the beta_lo interval, and one stated at beta_hi (an upper bound, subsolution
side) at the largest beta of the beta_hi interval. With the monotonicity in beta used by the proof (Appendix A), the
window certified is [lo of the beta_lo interval, hi of the beta_hi interval], a closed interval of binary64 numbers
that contains the real interval between the stated decimals.

Interval arithmetic: binary64 with outward widening (round to nearest, each result moved one ulp outward, via
mixing_constants/policy_core.py), exact Decimal comparison of the binary64 inputs. A lower requirement (g >= threshold)
uses c* <= c_hi (needs the supersolution side of the enclosure); an upper requirement (g <= threshold) uses
c* >= c_lo (needs the subsolution side). The requirements are read from code/data/overlap_tauchen/oc_points.json
(environment OCP to change it); the result is written to code/data/overlap_tauchen/rig/ocbint_lumped_window<W>.json.

Run from the repository root:  python3 -I -B code/overlap_tauchen/overlap_check.py WINDOW ENCLOSURE_JSON [ENCLOSURE_JSON ...]
(the enclosure files are given relative to code/data/overlap_tauchen/, e.g. ../mixing_constants/rig/rigbint_...json;
code/README.md lists the files of each window.)
Needs: numpy, python-flint.  Run time: a few seconds per window.  Saved outputs: code/outputs/overlap_check_window<W>.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_tauchen'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_tauchen/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, json, hashlib, os, math
from decimal import Decimal
from fractions import Fraction
if os.environ.get("KERNEL") == "ren":
    sys.path.insert(0, os.path.join(_HERE, "..", "overlap_renormalized")); from renormalized_chain_core import *
else:
    from policy_core import *
widx = int(sys.argv[1]); SJ = {}
OCP = os.environ.get("OCP", "oc_points.json")
raw = open(OCP, "rb").read(); MD5 = hashlib.md5(raw).hexdigest()
OC = json.loads(raw); W = OC["windows"][widx]
for f in sys.argv[2:]:
    J = json.load(open(f)); assert J["states"] == list(range(7)); bc = float(J["beta_centre"])
    assert J["beta_interval"] == [repr(math.nextafter(bc, -1)), repr(math.nextafter(bc, 2))]
    assert J["kernel"] == os.environ.get("KERNEL", "lumped")
    SJ[bc] = (J, f)
def build(J):
    d = np.load(J["center"]); return d["E"], float(d["R"]), Sandwich(d["m"], d["c"], J["S"], J["M1"], J["L"], J["kappa"], J["H"], J["MS"])
cache = {b: build(J) for b, (J, f) in SJ.items()}
def dbl_bracket(sdec):
    x = float(sdec); X = Decimal(sdec)
    lo = x if Decimal(x) <= X else float(D(x)); hi = x if Decimal(x) >= X else float(U(x)); return lo, hi
out = []; ok_all = True; worst = np.inf
for rq in W["requirements"]:
    beta = rq["beta"]; J, f = SJ[beta]; E, R, sw = cache[beta]
    e = rq["e"] - 1; alo, ahi = dbl_bracket(str(rq["a"]))
    assert Decimal(repr(float(E[e]))) == Decimal(OC["calibration"]["e_levels"][e])
    mlo = float(D(D(R*alo) + E[e])); mhi = float(U(U(R*ahi) + E[e]))
    thr = Decimal(str(rq["threshold"]))
    if rq["bound"] == "lower":
        assert J["super_pass"]; b = float(np.maximum(D(mlo - sw.chi_hi(np.array([mhi]), e)[0]), 0.0)); ok = Decimal(b) >= thr; slack = float(Decimal(b) - thr)
    else:
        assert J["sub_pass"]; b = float(U(mhi - sw.clo_lo(np.array([mlo]), e)[0])); ok = Decimal(b) <= thr; slack = float(thr - Decimal(b))
    ok_all &= bool(ok); worst = min(worst, slack)
    out.append(dict(rq, certified_bound=repr(b), slack=f"{slack:.6f}", ok=bool(ok)))
Jlo = SJ[W["beta_lo"]][0]; Jhi = SJ[W["beta_hi"]][0]
blo, bhi = Jlo["beta_interval"][0], Jhi["beta_interval"][1]
rel = lambda s, t: ("<" if Fraction(float(s)) < Fraction(t) else ">=")
print(f"window {widx}: gamma={W['gamma']} stored [{W['beta_lo']},{W['beta_hi']}] -> certified [{blo}, {bhi}] (exact doubles; lo {rel(blo, str(W['beta_lo']))} real {W['beta_lo']}, hi {'>' if Fraction(float(bhi)) > Fraction(str(W['beta_hi'])) else '<='} real {W['beta_hi']}) n={len(out)} PASS={ok_all} worst slack={worst:.6f}")
os.makedirs("rig", exist_ok=True)
json.dump(dict(window=widx, kernel=os.environ.get("KERNEL", "lumped"), oc_points=os.path.basename(OCP), oc_points_md5=MD5, gamma=W["gamma"], stored_beta_lo=W["beta_lo"], stored_beta_hi=W["beta_hi"],
               certified_beta_interval=[blo, bhi], PASS=bool(ok_all), worst_slack=f"{worst:.6f}", sandwich_files=[os.path.basename(f) for (J, f) in SJ.values()], results=out),
          open(f"rig/ocbint_{os.environ.get('KERNEL','lumped')}_window{widx}.json", "w", newline="\n"), indent=1)
