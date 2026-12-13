"""Row-renormalized Tauchen-7 chain (the n = 7 member of the sequence of the bridge theorem) for the policy
enclosures. The interval core of mixing_constants/policy_core.py is imported unchanged; only tauchen_arb is replaced by
the row-renormalized kernel  T_n(z_i, {z_j}) = P(q_n(Y_{z_i}) = z_j | Y_{z_i} in I_h),
I_h = [-zbar - h/2, zbar + h/2], Y_z = rho z + s eps, rho = 0.9, stationary s.d. 0.2, s = 0.2 sqrt(1 - rho^2),
m = 3, zbar = 0.6, h = 0.2, n = 7. Entries are Arb enclosures of the exact ratio (denominator Phi(top) - Phi(bottom)
of the row); Plo and Pup are rounded outward to doubles. Not a stand-alone program.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mixing_constants"))
from policy_core import *
import policy_core as _hc
from flint import arb, ctx
ctx.prec = 120

def _Phi(x): return (1 + (x/arb(2).sqrt()).erf())/2

def tauchen_arb_renorm():
    rho, sd = arb(9)/10, arb(2)/10
    s = sd*(1-rho**2).sqrt(); ys = [-3*sd + k*sd for k in range(7)]; h = sd
    PA = [[None]*7 for _ in range(7)]
    for i in range(7):
        mu = rho*ys[i]
        bnd = [_Phi((ys[0]-h/2-mu)/s)] + [_Phi((ys[j]+h/2-mu)/s) for j in range(7)]   # 8 boundaries: -0.7, -0.5, ..., +0.7
        den = bnd[7] - bnd[0]
        for j in range(7): PA[i][j] = (bnd[j+1]-bnd[j])/den
    Plo = np.array([[D(float(PA[i][j].lower())) for j in range(7)] for i in range(7)])
    Pup = np.array([[U(float(PA[i][j].upper())) for j in range(7)] for i in range(7)])
    return PA, np.maximum(Plo, 0.0), Pup
tauchen_arb = tauchen_arb_renorm
