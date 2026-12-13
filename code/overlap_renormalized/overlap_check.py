"""Overlap check for the row-renormalized Tauchen-7 chain (proposition on overlap on seven windows): the one-sided
requirements of one window, checked for the true policy at every real discount factor of the window. Same program as
overlap_tauchen/overlap_check.py (see its description), with the kernel of renormalized_chain_core.py selected by
default (KERNEL=ren) and the requirements of code/data/overlap_renormalized/oc_points_x3.json (environment OCP).
The enclosures come from overlap_renormalized/policy_enclosure.py; the result is written to
code/data/overlap_renormalized/rig/ocbint_ren_window<W>.json. overlap_renormalized/run_overlap_checks.py runs all
seven windows.

Run from the repository root:  python3 -I -B code/overlap_renormalized/overlap_check.py WINDOW ENCLOSURE_JSON [ENCLOSURE_JSON ...]
Needs: numpy, python-flint.  Run time: a few seconds per window.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, json, hashlib, os, math
from decimal import Decimal
from fractions import Fraction
os.environ.setdefault("KERNEL", "ren")   # row-renormalized chain unless KERNEL says otherwise
if os.environ.get("KERNEL") == "ren":
    sys.path.insert(0, os.path.join(_HERE, "..", "overlap_renormalized")); from renormalized_chain_core import *
else:
    from policy_core import *
widx = int(sys.argv[1]); SJ = {}
OCP = os.environ.get("OCP", "oc_points_x3.json")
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
