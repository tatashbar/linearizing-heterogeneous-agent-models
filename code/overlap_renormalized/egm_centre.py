"""Floating-point EGM centre for the row-renormalized chain at gamma = 2, beta = 0.96 (grid
A = 300 linspace(0,1,3001)^2.5, tolerance 1e-11, R = 0.99/0.96, w = 1, b = 0); P and E from x3_model.npz.
VARIANT=ren (default) uses the normalized income levels, VARIANT=raw the levels e^z. A centre is only a reference
interpolant: the enclosure encloses the true policy for the exact kernel whatever the centre. Writes
center_x3_g2_b0.96000_<variant>.npz in code/data/overlap_renormalized/ (overwrites the stored centre).

Run from the repository root:  python3 -I -B code/overlap_renormalized/egm_centre.py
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
import numpy as np, sys, os, time
VAR = os.environ.get("VARIANT", "ren")
d0 = np.load("x3_model.npz"); P = d0["P"]; E = d0["E"] if VAR == "ren" else d0["E_raw"]; nE = 7
GAM = 2.0; beta = .96; R = .99/.96; w = 1.0; b = 0.0
A = b + 300.0*np.linspace(0, 1, 3001)**2.5
up = lambda c: c**(-GAM); upi = lambda u: u**(-1/GAM)
t0 = time.time(); pol = [(np.array([b, b+1e4]), np.array([0., 1e4]))]*nE
for it in range(200000):
    cn = np.array([np.interp(R*A + w*E[j], *pol[j]) for j in range(nE)]); new = []
    for i in range(nE):
        c = upi(beta*R*(P[i] @ up(cn))); m = A + c
        new.append((np.concatenate([[b], m]), np.concatenate([[0.0], c])))
    dd = max(np.max(np.abs(new[i][1]-np.interp(new[i][0], *pol[i]))) for i in range(nE)); pol = new
    if dd < 1e-11: break
    if time.time()-t0 > 250: print("TIMEOUT-GUARD", it, dd); break
fn = f"center_x3_g2_b0.96000_{VAR}.npz"
np.savez(fn, m=np.array([p[0] for p in pol]), c=np.array([p[1] for p in pol]), E=E, P=P, R=R, beta=beta, gam=GAM, it=it, d=dd)
print(f"{fn}: it={it} d={dd:.2e} t={time.time()-t0:.0f}s kinks a*={(np.array([p[0][1] for p in pol])-w*E)/R}")
