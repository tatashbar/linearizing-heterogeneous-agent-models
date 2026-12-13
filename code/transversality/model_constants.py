"""Model constants and Arb primitives of the (T) certificate at rho = 0.9 (Section 9).
Model: the continuous-density AR(1) economy of Section 9:
  beta = 24/25, R = 33/32 exactly (beta R = 99/100); gamma = 2; b = 0; w = 1; tau = 0.
  z = log-income state, AR(1): z' | z ~ N(rho z, s^2) truncated to [-zbar, zbar], renormalized per z.
  rho = 9/10; stationary s.d. sigma = 1/5; s = sigma sqrt(1 - rho^2) = sqrt(19)/50.
  zbar = 3 sigma = 3/5 exactly.
  e(z) = exp(z)/SCALE, SCALE = 1.0194678658818161 (a binary64 number: the mean of the quadrature chain of
  ar1_constants/markov_continuous.py; the e-unit margin does not depend on SCALE).
Doubles are used only for the (non-rigorous) centre; rigorous quantities are enclosed in Arb from these rationals.
Not a stand-alone program.
"""
import numpy as np
from flint import arb, arb_series, ctx
ctx.prec = 128
# ---- exact model (arb) ----
BETA_A, R_A = arb(24)/25, arb(33)/32
GAM = 2
RHO_A, SIG_A = arb(9)/10, arb(1)/5
S_A = arb(19).sqrt()/50
ZBAR_A = arb(3)/5
SCALE_F = 1.0194678658818161
SCALE_A = arb(SCALE_F)          # exact conversion of the stated binary64 constant
# ---- float mirrors (centre only) ----
BETA, R, RHO, SIG, ZBAR, W, B = 0.96, 1.03125, 0.9, 0.2, 0.6, 1.0, 0.0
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
