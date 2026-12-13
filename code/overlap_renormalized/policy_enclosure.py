"""Policy enclosure (sandwich certificate) on an interval of discount factors for the row-renormalized chain. Same
program as mixing_constants/policy_enclosure.py (see its description), with the kernel of
overlap_renormalized/renormalized_chain_core.py selected by default (KERNEL=ren): cell test of K_beta c_hi <= c_hi
and K_beta c_lo >= c_lo for EVERY real beta in the closed interval [BETA_LO, BETA_HI] of binary64 numbers
(supersolution side with the lower bound of BETA_LO R, subsolution side and kappa with BETA_HI; R = 33/32 exact).

Interval arithmetic: binary64 with outward widening (round to nearest, each result moved one ulp outward), Arb for
the transition probabilities and the analytic conditions.
Arguments: GAM BETA_LO BETA_HI S HSPEC M1 L KAP_FRAC H MS; environment CENTER (centre npz, relative to
code/data/overlap_renormalized/), OUTDIR (default rig), STATES, TAG.
The result is written to code/data/overlap_renormalized/<OUTDIR>/rigbint_ren_g<..>_b<BETA_LO>_<BETA_HI>_..._Ccenter_st0123456.json.
overlap_renormalized/run_policy_enclosures.py runs the twelve enclosures used by the proposition.

Run from the repository root:
  CENTER=center_x3_g2_b0.96000_ren.npz python3 -I -B code/overlap_renormalized/policy_enclosure.py 2 0.9599999999999999 0.9600000000000001 0.001 400:5e-4 170 100 0.999 0 1e300
Needs: numpy, python-flint.  Run time: 1 to 4 minutes per enclosure.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, os, json, time
from flint import arb
os.environ.setdefault("KERNEL", "ren")   # row-renormalized chain unless KERNEL says otherwise
if os.environ.get("KERNEL") == "ren":
    sys.path.insert(0, os.path.join(_HERE, "..", "overlap_renormalized")); from renormalized_chain_core import *
else:
    from policy_core import *
t0 = time.time()
GAM, BLO, BHI, S = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); HSPEC = sys.argv[5]
assert repr(BLO) == sys.argv[2] and repr(BHI) == sys.argv[3] and BLO <= BHI
M1 = float(sys.argv[6]); L = float(sys.argv[7]); KF = float(sys.argv[8]); HH = float(sys.argv[9]); MS = float(sys.argv[10])
CENTER = os.environ["CENTER"]
d = np.load(CENTER); MN, CN, E, R, beta = d["m"], d["c"], d["E"], float(d["R"]), float(d["beta"])
assert float(d["gam"]) == GAM
beta_centre = beta
g = int(GAM); assert g == GAM; nE = 7; w = 1.0
PA, Plo, Pup = tauchen_arb()
assert R == 33/32
aB, aR, aG = arb(BHI), arb(R), arb(GAM)
kmax = 1 - (aB*aR)**(1/aG)/aR
KAP = float(np.floor(float(kmax.lower())*KF*1e7)/1e7); assert arb(KAP) <= kmax
e1 = arb(float(E[0]))
if HH > 0:
    assert arb(HH) <= e1/(aR-1) and arb(HH) <= (e1/2)*(1-arb(KAP))/arb(KAP), "H too large"
sw = Sandwich(MN, CN, S, M1, L, KAP, HH, MS)
bR_lo, bR_hi = D(BLO*R), U(BHI*R)
cmax = float(CN.max())
MTOP = max(M1 + L, U(cmax)/KAP + 1.0)
while True:
    okt = all(float(sw.chi_lo(np.array([MTOP]), i)[0]) >= MTOP for i in range(nE)) and \
          all(float(U(sw.chat_bounds(np.array([min(MTOP, MS)]), i)[1][0] - S)) <= float(D(KAP*D(MTOP+HH))) for i in range(nE))   # clamp (chat <= cmax, MTOP >= cmax/kappa+1), not monotonicity
    if okt: break
    MTOP += 10.0
    assert MTOP < 1e5
assert MTOP >= M1 + L
# sub-tail holds because chat is clamped (chat <= cmax) and MTOP >= cmax/kappa + 1
# (so kappa(m+H) >= cmax + kappa > chatL - S for m >= MTOP). Equivalently chatL is constant
# beyond min(MS, MN[-1]), which must itself be <= MTOP.
for _i in range(nE):
    assert MN[_i][-1] <= MTOP or MS <= MTOP, "clamp point min(MS, MN[-1]) must be <= MTOP"
STATES = [int(x) for x in os.environ.get("STATES", "0,1,2,3,4,5,6").split(",")]
pieces = [(float(a), float(b)) for a, b in (p.split(":") for p in HSPEC.split(","))]
res = {}; allsup = allsub = True
for i in STATES:
    mlo = float(D(E[i] - E[0]/2))
    grid = [np.array([mlo])]; x = mlo
    for k, (xe, h) in enumerate(pieces):
        xe = MTOP if k == len(pieces)-1 else min(xe, MTOP)
        if xe <= x: continue
        n = int(np.ceil((xe - x)/h)); gg = x + h*np.arange(1, n+1); gg[-1] = xe; grid.append(gg); x = xe
    G = np.concatenate(grid); assert np.all(np.diff(G) > 0) and G[-1] == MTOP
    ml, mr = G[:-1], G[1:]
    # ---- super ----
    T = D(D(sw.chat_bounds(ml, i)[0] + S) + sw.ramp_lo(ml))   # c_hi(m) >= min(m, T) on the cell; Kc <= m covers the min
    ok1 = T >= mr
    rhs = np.zeros_like(ml)
    for k in range(nE):
        mp = U(U(R*np.maximum(U(mr - T), 0.0)) + E[k])
        rhs = D(rhs + D(Plo[i, k]*up_lo(sw.chi_hi(mp, k), g)))
    rhs = D(bR_lo*rhs)
    Tpos = np.maximum(T, 1e-300)
    ok_hi = ok1 | ((T > 0) & (up_hi(Tpos, g) <= rhs))
    # ---- sub ----
    Tp = sw.clo_hi(mr, i)
    auto = Tp <= D(KAP*D(ml + HH))
    rhs2 = np.zeros_like(ml)
    for k in range(nE):
        mp = D(D(R*np.maximum(D(ml - Tp), 0.0)) + E[k])
        rhs2 = U(rhs2 + U(Pup[i, k]*up_hi(sw.clo_lo(mp, k), g)))
    rhs2 = U(bR_hi*rhs2)
    ok_lo = auto | ((Tp <= ml) & (Tp > 0) & (up_lo(np.maximum(Tp, 1e-300), g) >= rhs2))
    n1, n2 = int((~ok_hi).sum()), int((~ok_lo).sum())
    allsup &= n1 == 0; allsub &= n2 == 0
    # relative margins of the Euler cell tests (inf on the automatic branches)
    msup = np.where(ok1, np.inf, D(rhs / up_hi(Tpos, g)) - 1.0)
    msub = np.where(auto, np.inf, D(up_lo(np.maximum(Tp, 1e-300), g) / rhs2) - 1.0)
    res[i] = dict(cells=int(len(ml)), m_lo=mlo, super_fail=n1, sub_fail=n2,
                  super_fail_first=ml[~ok_hi][:3].tolist(), sub_fail_first=ml[~ok_lo][:3].tolist(),
                  min_rel_margin_super=float(np.min(msup)), min_rel_margin_sub=float(np.min(msub)))
    print(f"state {i+1}: cells={len(ml)} [{mlo:.4f},{MTOP:.1f}] super fails={n1} {np.round(ml[~ok_hi][:3],4)} sub fails={n2} {np.round(ml[~ok_lo][:3],4)} [{time.time()-t0:.0f}s]", flush=True)
min_super = min(res[i]["min_rel_margin_super"] for i in STATES)
min_sub = min(res[i]["min_rel_margin_sub"] for i in STATES)
out = dict(beta_interval=[repr(BLO), repr(BHI)], beta_centre=beta_centre, kernel=os.environ.get("KERNEL","lumped"), rigor="outward rounding (nextafter per op) + arb Tauchen; see mixing_constants/policy_core.py", center=CENTER, gamma=GAM, R=R, S=S, HSPEC=HSPEC,
           M1=M1, L=L, MS=MS, kappa=KAP, H=HH, MTOP=MTOP, states=STATES, super_pass=bool(allsup), sub_pass=bool(allsub), per_state=res,
           min_rel_margin_super=min_super, min_rel_margin_sub=min_sub,
           rounding_note="min relative Euler-test margins (automatic branches excluded). Accumulated rounding ~1e-13. Platform IEEE-754 conformance assumed (rounding model of Section 6).")
tag = os.environ.get("TAG", "")
OD = os.environ.get("OUTDIR", "rig"); os.makedirs(OD, exist_ok=True)
fn = f"{OD}/rigbint_{os.environ.get('KERNEL','lumped')}_g{g}_b{BLO!r}_{BHI!r}_s{S:g}_M{M1:g}_L{L:g}_H{HH:g}_MS{MS:g}_C{os.path.basename(CENTER)[:6]}_st{''.join(map(str,STATES))}{tag}.json"
json.dump(out, open(fn, "w", newline="\n"), indent=1)
print(f"gamma={GAM} beta in [{BLO!r},{BHI!r}] s={S} kappa={KAP} H={HH} MTOP={MTOP}: SUPER {allsup} SUB {allsub} -> {fn} [{time.time()-t0:.0f}s]")
