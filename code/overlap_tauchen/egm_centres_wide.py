"""Floating-point EGM policy of the lumped Tauchen-7 economy on a wider asset grid (upper end AMAXE, default 3000),
used as the centre of the policy enclosure at gamma = 2, beta = 0.969. Writes center_g<gamma>_b<beta>_A<amax>.npz in
code/data/overlap_tauchen/ (this overwrites the stored centre of the same name).

Run from the repository root:  python3 -I -B code/overlap_tauchen/egm_centres_wide.py 2 0.969
Needs: numpy, scipy.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_tauchen'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_tauchen/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, time
from scipy.stats import norm
def tauchen(n, rho, sd, m=3.0):
    se = sd*np.sqrt(1-rho**2); y = np.linspace(-m*sd, m*sd, n); d = y[1]-y[0]; P = np.zeros((n, n))
    for i in range(n):
        P[i, 0] = norm.cdf((y[0]-rho*y[i]+d/2)/se); P[i, -1] = 1-norm.cdf((y[-1]-rho*y[i]-d/2)/se)
        for j in range(1, n-1): P[i, j] = norm.cdf((y[j]-rho*y[i]+d/2)/se)-norm.cdf((y[j]-rho*y[i]-d/2)/se)
    e = np.exp(y); pi = np.linalg.matrix_power(P, 500)[0]; e = e/(pi@e); return e, P, pi
E, P, piE = tauchen(7, .9, .2); nE = len(E)
GAM = float(sys.argv[1]); beta = float(sys.argv[2])
R = .99/.96; w = 1.0; b = 0.0          # R fixed at 0.99/0.96 (beta-line)
import os; amax = float(os.environ.get("AMAXE", "3000")); A = b + amax*np.linspace(0, 1, 3001)**2.5
up = lambda c: c**(-GAM); upi = lambda u: u**(-1/GAM)
def step(pol, Rn):
    cn = np.array([np.interp(Rn*A + w*E[j], *pol[j]) for j in range(nE)]); out = []
    for i in range(nE):
        c = upi(beta*Rn*(P[i] @ up(cn))); m = A + c
        out.append((np.concatenate([[b], m]), np.concatenate([[0.0], c])))
    return out
t0 = time.time()
pol = [(np.array([b, b+1e4]), np.array([0., 1e4]))]*nE
for it in range(200000):
    new = step(pol, R); d = max(np.max(np.abs(new[i][1]-np.interp(new[i][0], *pol[i]))) for i in range(nE)); pol = new
    if d < 1e-11: break
    if time.time()-t0 > 280: print("TIMEOUT-GUARD at it", it, "d", d); break
np.savez(f"center_g{GAM:g}_b{beta:.5f}_A{amax:g}.npz", m=np.array([p[0] for p in pol]), c=np.array([p[1] for p in pol]), E=E, P=P, R=R, beta=beta, gam=GAM, it=it, d=d)
print(f"gam={GAM} beta={beta} R={R!r} it={it} d={d:.2e} t={time.time()-t0:.0f}s  minP={P.min():.3e}  kinks a*={(np.array([p[0][1] for p in pol])-w*E)/R}")
