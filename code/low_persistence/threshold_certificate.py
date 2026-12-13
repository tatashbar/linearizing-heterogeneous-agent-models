"""Ball-arithmetic check (python-flint Arb) of the criterion of the lemma "low persistence implies (T)" at the
calibration, at one value of rho or on an interval [rho_lo, rho_hi] (the ball covers the whole interval).
Supersolution form: if F(Cbar) <= Cbar then C^n <= Cbar for all n (F nondecreasing, C^0 = 0), so Lip_z c <= Cbar and the
margin bound holds with (Cbar, k(Cbar)) (k and r are nondecreasing in C). With b = 0, CRRA homogeneity allows
scale = 1 (positivity of the margin is scale-invariant; e-unit margins are ratios).
Certified: (i) F(Cbar) < Cbar; (ii) min over z in [-zbar, zbar] of w e(z) - k(Cbar)(w E_z e + Cbar) > 0, by covering Z
with NC cells and evaluating the margin on each cell as a ball. Cbar is chosen in floating point (least fixed point
at the upper end, then a bump) and then certified in Arb. The last word of the output line is
"CERTIFIED (T)" or "NOT certified".
low_persistence/threshold_cover.py runs the cover of [0, 0.168] by 84 intervals.

Run from the repository root:  python3 -I -B code/low_persistence/threshold_certificate.py RHO [NC]
           python3 -I -B code/low_persistence/threshold_certificate.py RHO_LO NC RHO_HI
Needs: numpy, python-flint.  Run time: about a second per call.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sys
from flint import arb, ctx
ctx.prec = 80
rlo = arb(sys.argv[1]); NC = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
rhi = arb(sys.argv[3]) if len(sys.argv) > 3 else rlo
rho = arb(((rlo+rhi)/2).mid(), ((rhi-rlo)/2).upper()) if len(sys.argv) > 3 else rlo   # ball covering [rlo, rhi]
beta = arb(96)/100; R = arb(99)/96; g = arb(2); w = arb(1); zb = arb(6)/10; sig = arb(2)/10
p = (g+1)/g
s = sig*(1-rho**2).sqrt()
Phi = lambda x: (1 + (x/arb(2).sqrt()).erf())/2
def Eze(z):  # E_z exp(z') under the truncated normal, z may be a ball
    mu = rho*z; Z = Phi((zb-mu)/s) - Phi((-zb-mu)/s)
    return (mu + s*s/2).exp()*(Phi((zb-mu-s*s)/s) - Phi((-zb-mu-s*s)/s))/Z
elo, ehi = (-zb).exp(), zb.exp(); clo = elo
def Q(r):   # closed form of max_{1<=x<=r} [1 + (r^p-1)(x-1)/(r-1)]/x^p ; interior critical point x* = p(s-1)/(s(p-1))
    sl = (r**p - 1)/(r - 1); a = 1 - sl
    xs = p*(sl - 1)/(sl*(p - 1))
    assert xs > 1 and xs < r, "critical point not certified interior"
    return (a + sl*xs)/xs**p
bR = (beta*R)**(-1/g)
Ebar = Eze(zb)   # sup_z E_z e (E_z e nondecreasing in z: FOSD, Lemma rho_T step 1)
def F(C):
    r = ((clo + w*(ehi-elo) + 2*zb*C)/clo)**g
    return rho*bR*Q(r)*(w*Ebar + C), rho*bR*Q(r)
# Cbar is chosen heuristically (float least fixed point at rhi, then a bump) and then certified: F(Cbar)<Cbar in arb. (pad 1e-12 on z-cell radii, covering arb(mid,rad) rounding of ~1e-24.)
Cf = 0.0
rho_ball = rho; rho = rhi; s = sig*(1-rho**2).sqrt(); Ebar = Eze(zb)
for _ in range(5000):
    Cn = float(F(arb(Cf))[0].mid())
    if Cn > 1e3: print(f"rho={sys.argv[1]}: no fixed point (float)"); sys.exit(1)
    if abs(Cn-Cf) < 1e-14: break
    Cf = Cn
rho = rho_ball; s = sig*(1-rho**2).sqrt(); Ebar = Eze(zb)
ok = False
for bump in [1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
    Cbar = arb(Cf)*(1+arb(bump)) + arb(bump)
    FC, k = F(Cbar)
    if FC < Cbar: ok = True; break
if not ok: print(f"rho={sys.argv[1]}: F(Cbar) < Cbar NOT certified"); sys.exit(1)
h = 2*zb/NC; worst = None; worst_e = None
for i in range(NC):
    zc = -zb + h*(i + arb(1)/2); zball = arb(zc.mid(), (h/2).upper())
    zball = arb(zball.mid(), zball.rad() + 1e-12)
    ez = zball.exp()
    m = w*ez - k*(w*Eze(zball) + Cbar)          # z-unit numerator (times 1/R gives s_T^(z))
    me = m/(R*ez)                                # e-units: divide by R e'(z) = R e(z)
    lo = m.lower(); loe = me.lower()
    worst = lo if worst is None or lo < worst else worst
    worst_e = loe if worst_e is None or loe < worst_e else worst_e
print(f"rho in [{sys.argv[1]},{sys.argv[3] if len(sys.argv)>3 else sys.argv[1]}] NC={NC}: Cbar={Cbar.mid().str(8)} F(Cbar)<Cbar certified (bump {bump}); k={k.str(6)}; "
      f"certified lower bound min_z margin numerator = {worst.str(6)}; s_T^(e) >= {worst_e.str(6)} (scale-free); "
      f"s_T^(z) >= {(worst/R).lower().str(6)} at scale 1 -> {'CERTIFIED (T)' if worst > 0 else 'NOT certified'}")
