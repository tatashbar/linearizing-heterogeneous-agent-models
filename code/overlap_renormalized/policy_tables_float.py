"""Floating-point policy tables (U), (Z), (L) for the row-renormalized centre at gamma = 2, beta = 0.96
(NG = 6000, AMAX = 150, DELTA = 1e-3), same construction as mixing_constants/return_tail.py. Only the tables
(iu, il, zero_up) are built; whether the true policy satisfies them is checked by
overlap_renormalized/policy_tables.py. The mixing constants are not computed for this chain.

Run from the repository root:  python3 -I -B code/overlap_renormalized/policy_tables_float.py
Needs: numpy.  Run time: a few seconds.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, hashlib, os
CEN = os.environ.get("CENTER", "center_x3_g2_b0.96000_ren.npz"); OUT = os.environ.get("TABLE_OUT", "hpol_x3_g2_n6000_b0.96_0.96_d0.001.npz")
d = np.load(CEN); pol_m, pol_c, E, R, P = d["m"], d["c"], d["E"], float(d["R"]), d["P"]; nE = 7; w = 1.0; NG = 6000; AMAX = 150.0; DELTA = 1e-3; BL = .96
g = lambda a, j: R*a + w*E[j] - np.interp(R*a + w*E[j], pol_m[j], pol_c[j])
astar = np.array([(pol_m[j][1]-w*E[j])/R for j in range(nE)])
G = AMAX*np.linspace(0, 1, NG+1)**3
gnum = np.array([g(G, j) for j in range(nE)]).T; gnum = np.where(gnum < 1e-13, 0.0, gnum)
zero_up = np.array([[G[i] <= astar[j]-DELTA for j in range(nE)] for i in range(NG+1)])
iu = np.searchsorted(G, gnum + DELTA, side='left'); iu = np.where(zero_up, 0, iu); assert iu.max() <= NG
il = np.clip(np.searchsorted(G, gnum - DELTA, side='right') - 1, 0, NG)
np.savez_compressed(OUT, G=G, iu=iu, il=il, zero_up=zero_up, astar_hi=astar, astar_lo=astar, E=E, P=P, DELTA=DELTA, beta_lo=BL, beta_hi=BL, R=R)
print(OUT, hashlib.md5(iu.astype(np.int64).tobytes()+il.astype(np.int64).tobytes()+zero_up.astype(np.uint8).tobytes()).hexdigest(), "max g(AMAX)+DELTA", gnum[-1].max()+DELTA)
