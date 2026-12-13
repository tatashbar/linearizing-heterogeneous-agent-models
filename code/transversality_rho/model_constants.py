"""Model constants and Arb primitives of the (T) certificates at rho = 0.92, ..., 0.97: the same as
transversality/model_constants.py, except that rho is read from the environment variable RHO = "p/q" (default 9/10).
Model: beta = 24/25, R = 33/32 exactly (beta R = 99/100); gamma = 2; b = 0; w = 1; tau = 0;
  z' | z ~ N(rho z, s^2) truncated to [-zbar, zbar], renormalized per z; stationary s.d. sigma = 1/5,
  s = sigma sqrt(1 - rho^2); zbar = 3 sigma = 3/5 exactly; e(z) = exp(z)/SCALE, SCALE = 1.0194678658818161.
Not a stand-alone program.
"""
import numpy as np
from flint import arb, arb_series, ctx
ctx.prec = 128
# ---- exact model (arb) ----
BETA_A, R_A = arb(24)/25, arb(33)/32
GAM = 2
import os as _os
RHO_STR = _os.environ.get("RHO", "9/10"); _p, _q = (int(x) for x in RHO_STR.split("/"))
assert 0 < _p < _q
RHO_A, SIG_A = arb(_p)/_q, arb(1)/5
S_A = arb(_q*_q-_p*_p).sqrt()/(5*_q)   # s = (1/5) sqrt(1-rho^2); = sqrt(19)/50 at rho = 9/10
ZBAR_A = arb(3)/5
SCALE_F = 1.0194678658818161
SCALE_A = arb(SCALE_F)          # exact conversion of the stated binary64 constant
# ---- float mirrors (centre only) ----
BETA, R, RHO, SIG, ZBAR, W, B = 0.96, 1.03125, _p/_q, 0.2, 0.6, 1.0, 0.0
S = float(S_A.mid())
def e_of(z): return np.exp(z) / SCALE_F
# ---- arb transition primitives ----
SQ2 = arb(2).sqrt()
def Phi_s(x):   # x an arb_series
    return ((x / SQ2).erf() + 1) / 2
def cellP_series(z0, z1, z2, n=3):
    """Taylor coefficients in t of P(z0+t; [z1,z2]) = (Phi((z2-rho z)/s)-Phi((z1-rho z)/s))/Z(z), length n.
    coeffs[j] = (d/dz)^j P / j!  (arb enclosures)."""
    t = arb_series([arb(z0), 1], n)
    num = Phi_s((arb(z2) - RHO_A*t)/S_A) - Phi_s((arb(z1) - RHO_A*t)/S_A)
    den = Phi_s((ZBAR_A - RHO_A*t)/S_A) - Phi_s((-ZBAR_A - RHO_A*t)/S_A)
    q = num * den.inv()
    c = list(q.coeffs()) + [arb(0)]*n
    return c[:n]
# ---- outward rounding (the pattern of mixing_constants/policy_core.py) ----
INF = np.inf
U = lambda x: np.nextafter(x, INF)
D = lambda x: np.nextafter(x, -INF)
