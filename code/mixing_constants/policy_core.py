"""Interval core of the policy enclosures (sandwich lemma of Section 6), shared by the overlap checks, the mixing
constants and the grid economy.

Arithmetic: every floating-point operation is a single binary64 operation (+, -, *, /) in round-to-nearest whose
result is moved one ulp outward with np.nextafter, so each returned bound is a bound of the exact real value under the
rounding model of Section 6 (|fl(x op y) - x op y| <= ulp/2 for every finite result, subnormals included; no
flush-to-zero; each ufunc call is one correctly rounded operation, no fused multiply-add). No libm transcendental is
used: u'(c) = c^-gamma is formed by repeated multiplication (integer gamma) and one division. P = exact Tauchen
probabilities enclosed in Arb (120 bits).
Model (cash on hand):  m = R a + w e,  a' = m - c >= 0,  m' = R a' + w e';  beta, R and E are binary64 numbers whose
exact values define the model.
Functions (exact real definitions; the code returns enclosures):
  chat(m,i)  = clamped piecewise-linear interpolant of the double EGM nodes (MN[i], CN[i])  (np.interp convention)
  chatL(m,i) = chat(min(m, MS), i)
  c_hi(m,i)  = min(m, chat(m,i) + S + max(0, m - M1)^2 / (2 L))
  c_lo(m,i)  = max(kappa (m + H), chatL(m,i) - S)
Not a stand-alone program.
"""
import numpy as np
from flint import arb, ctx
ctx.prec = 120
INF = np.inf
U = lambda x: np.nextafter(x, INF)
D = lambda x: np.nextafter(x, -INF)

def tauchen_arb():
    def Phi(x): return (1 + (x/arb(2).sqrt()).erf())/2
    rho_, sd_ = arb(9)/10, arb(2)/10; se = sd_*(1-rho_**2).sqrt(); ys = [-3*sd_ + k*sd_ for k in range(7)]
    PA = [[None]*7 for _ in range(7)]
    for i in range(7):
        cc = [arb(0)] + [Phi((ys[j]-rho_*ys[i]+sd_/2)/se) for j in range(6)] + [arb(1)]
        for j in range(7): PA[i][j] = cc[j+1]-cc[j]
    Plo = np.array([[D(float(PA[i][j].lower())) for j in range(7)] for i in range(7)])
    Pup = np.array([[U(float(PA[i][j].upper())) for j in range(7)] for i in range(7)])
    Plo = np.maximum(Plo, 0.0)
    return PA, Plo, Pup

def powi_lo(x, g):   # lower bound of x^g for x >= 0 (x a lower bound), integer g >= 1
    r = x.copy() if isinstance(x, np.ndarray) else x
    for _ in range(g-1): r = D(r*x)
    return np.maximum(r, 0.0)
def powi_hi(x, g):
    r = x.copy() if isinstance(x, np.ndarray) else x
    for _ in range(g-1): r = U(r*x)
    return r
def up_lo(c_hi_, g):  # lower bound of u'(c)=c^-g given c <= c_hi_
    return D(1.0/powi_hi(c_hi_, g))
def up_hi(c_lo_, g):  # upper bound of u'(c) given c >= c_lo_ > 0
    return U(1.0/powi_lo(c_lo_, g))

class Sandwich:
    def __init__(s, MN, CN, S, M1, L, KAP, H=0.0, MS=1e300):
        s.MN, s.CN, s.S, s.M1, s.L, s.KAP, s.H, s.MS = MN, CN, float(S), float(M1), float(L), float(KAP), float(H), float(MS)
        for i in range(MN.shape[0]):
            assert np.all(np.diff(MN[i]) > 0) and np.all(np.diff(CN[i]) >= 0), "nodes not monotone"
            assert np.all(CN[i] <= MN[i]) and np.all(CN[i] >= 0), "chat <= m fails at a node"
            assert MN[i][0] == 0.0
    def chat_bounds(s, m, i):
        """[lo, hi] enclosing the exact interpolant at the doubles m (m >= 0)."""
        MN, CN = s.MN[i], s.CN[i]; n = len(MN)
        j = np.clip(np.searchsorted(MN, m, side='right') - 1, 0, n-2)
        x0, x1, c0, c1 = MN[j], MN[j+1], CN[j], CN[j+1]
        t_lo = np.maximum(D(m - x0), 0.0); t_hi = U(m - x0)
        dx_lo, dx_hi = D(x1 - x0), U(x1 - x0)
        dc_lo, dc_hi = np.maximum(D(c1 - c0), 0.0), U(c1 - c0)
        lo = D(c0 + D(D(dc_lo*t_lo)/dx_hi)); hi = U(c0 + U(U(dc_hi*t_hi)/dx_lo))
        lo = np.maximum(lo, c0); hi = np.minimum(hi, c1)          # exact value lies in [c0, c1] (monotone segment)
        beyond = m >= MN[-1]
        lo = np.where(beyond, CN[-1], lo); hi = np.where(beyond, CN[-1], hi)
        return lo, hi
    def ramp_lo(s, m):
        r = np.maximum(D(m - s.M1), 0.0); return D(D(r*r)/U(2*s.L))
    def ramp_hi(s, m):
        r = np.maximum(U(m - s.M1), 0.0); return U(U(r*r)/D(2*s.L))
    def chi_hi(s, m, i):      # upper bound of c_hi(m)
        return np.minimum(m, U(U(s.chat_bounds(m, i)[1] + s.S) + s.ramp_hi(m)))
    def chi_lo(s, m, i):      # lower bound of c_hi(m)
        return np.minimum(m, D(D(s.chat_bounds(m, i)[0] + s.S) + s.ramp_lo(m)))
    def clo_lo(s, m, i):      # lower bound of c_lo(m)
        mm = np.minimum(m, s.MS)
        return np.maximum(D(s.KAP*D(m + s.H)), D(s.chat_bounds(mm, i)[0] - s.S))
    def clo_hi(s, m, i):      # upper bound of c_lo(m)
        mm = np.minimum(m, s.MS)
        return np.maximum(U(s.KAP*U(m + s.H)), U(s.chat_bounds(mm, i)[1] - s.S))
