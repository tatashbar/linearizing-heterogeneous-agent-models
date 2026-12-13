"""Floating-point test (not a certificate; Hypothesis AM, item (AM5)): finite differences of the node map K(v; R)
and of the state policy at v*, compared with the certified bounds theta_U, kappa_R and w(x).

Run from the repository root:  python3 -I -B code/grid_block_path/float_check.py
Needs: numpy.  Run time: a few seconds.  Saved output: code/outputs/float_check.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_block_path'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_block_path/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '1'
import numpy as np, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from box_tools import *
T = np.load(os.path.join(W1J, 'w1j_tight_P0.npz')); v = 0.5*T['vlo'] + 0.5*T['vhi']
C = json.load(open(os.path.join(_DATA, 'hk_constants_E1e-9.json')))
def K(v, R):
    return np.array([croot_float(v, i, X, R)**-2.0 for i in range(nE)])
h = 1e-7
dKR = np.abs(K(v, R_ss + h) - K(v, R_ss - h))/(2*h)
print('max |dK/dR| (FD) =', dKR.max(), ' certified kappa_R =', C['kappa_R'])
dv = np.random.default_rng(0).choice([-1.0, 1.0], size=v.shape)*1e-7
print('||K(v+dv)-K(v)||/||dv|| (FD, random sign) =', np.abs(K(v + dv, R_ss) - K(v, R_ss)).max()/1e-7, ' certified theta_U =', C['theta_U'])
i = 6; m = R_ss*Ag + E[i]
g0 = m - croot_float(v, i, m); m2 = (R_ss + h)*Ag + E[i]; g1 = m2 - croot_float(v, i, m2)
print('max |dg/dR_c| (FD, i=6) =', (np.abs(g1 - g0)/h).max(), ' certified Gam_c_max = 115.78')
