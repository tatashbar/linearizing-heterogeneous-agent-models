"""Floating-point EGM centres for the other (gamma, beta) of the seven windows on the row-renormalized chain
(normalized income levels). Writes center_x3_g<gamma>_b<beta>_ren.npz in code/data/overlap_renormalized/
(overwrites the stored centres).

Run from the repository root:  python3 -I -B code/overlap_renormalized/egm_centres.py
Needs: numpy.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, os, time, sys
d0 = np.load("x3_model.npz"); P = d0["P"]; E = d0["E"]; nE = 7
R = .99/.96; w = 1.0; b0 = 0.0
# (gamma, beta, amax)
jobs = [
    (2, 0.9599, 300.0), (2, 0.9601, 300.0), (2, 0.95, 300.0), (2, 0.965, 300.0),
    (2, 0.93, 300.0), (2, 0.969, 3000.0),
    (5, 0.96, 1500.0), (5, 0.9599, 1500.0), (5, 0.9601, 1500.0), (5, 0.95, 1500.0), (5, 0.965, 1500.0),
]
t_all = time.time()
for GAM, beta, amax in jobs:
    A = b0 + amax*np.linspace(0, 1, 3001)**2.5
    up = lambda c, G=GAM: c**(-G); upi = lambda u, G=GAM: u**(-1/G)
    t0 = time.time(); pol = [(np.array([b0, b0+1e4]), np.array([0., 1e4]))]*nE
    for it in range(200000):
        cn = np.array([np.interp(R*A + w*E[j], *pol[j]) for j in range(nE)]); new = []
        for i in range(nE):
            c = upi(beta*R*(P[i] @ up(cn))); m = A + c
            new.append((np.concatenate([[b0], m]), np.concatenate([[0.0], c])))
        dd = max(np.max(np.abs(new[i][1]-np.interp(new[i][0], *pol[i]))) for i in range(nE)); pol = new
        if dd < 1e-11: break
        if time.time()-t0 > 200: print("TIMEOUT-GUARD", GAM, beta, it, dd); break
    fn = f"center_x3_g{int(GAM)}_b{beta:.5f}_ren.npz"
    np.savez(fn, m=np.array([p[0] for p in pol]), c=np.array([p[1] for p in pol]), E=E, P=P, R=R, beta=beta, gam=GAM, it=it, d=dd, amax=amax)
    kinks = (np.array([p[0][1] for p in pol])-w*E)/R
    print(f"{fn}: it={it} d={dd:.2e} t={time.time()-t0:.0f}s amax={amax:g} cmax={np.array([p[1] for p in pol]).max():.2f} kinks={np.round(kinks,5)}")
    sys.stdout.flush()
print(f"ALL centres done in {time.time()-t_all:.0f}s")
