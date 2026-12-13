"""Floating-point (non-rigorous) kink-aligned EGM centre for the continuous AR(1) economy at RHO (environment),
as transversality/centre_egm.py, with warm starts (WARMB) and the output name OUT.
Example (rho = 0.97): RHO=97/100 POW=3 NEXT=400 AEXT=10000 WARMB=runs/centre_r97.npz TOL=1e-11 OUT=runs/centre_r97f.npz
with arguments 801 3600 2400 60 265 (paths relative to code/data/transversality_rho/; the stored centres are in the
data archive). A regenerated centre differs in the last bits and certifies equally if it passes the exact checks.

Run from the repository root:  python3 -I -B code/transversality_rho/centre_egm.py NZ NA NQ AMAX MAXSEC
Needs: numpy, scipy.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'transversality_rho'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/transversality_rho/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sys, time, numpy as np
from scipy.special import erf
import model_constants as TM
t0 = time.time()
NZ, NA, NQ, AMAX, MAXSEC = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
WARM = sys.argv[6] if len(sys.argv) > 6 else None
beta, R, w, b, rho, s, zb = TM.BETA, TM.R, TM.W, TM.B, TM.RHO, TM.S, TM.ZBAR
import os
POW = float(os.environ.get("POW", 2)); ZN = np.linspace(-zb, zb, NZ); AG = b + AMAX*np.linspace(0, 1, NA)**POW
NEXT = int(os.environ.get("NEXT", 0)); AEXT = float(os.environ.get("AEXT", 3000.0))
if NEXT > 0:   # geometric extension of the a'-grid beyond AMAX (domain up to M_top without linear extrapolation)
    AG = np.concatenate([AG, AMAX*(AEXT/AMAX)**(np.arange(1, NEXT+1)/NEXT)]); NA = len(AG)
Phi = lambda x: 0.5*(1+erf(x/np.sqrt(2)))
def cellprobs(zfrom, edges):
    F = Phi((edges[None, :] - rho*zfrom[:, None])/s); P = np.diff(F, axis=1)
    return P / (Phi((zb-rho*zfrom)/s) - Phi((-zb-rho*zfrom)/s))[:, None]
QE = np.linspace(-zb, zb, NQ+1); ZQ = 0.5*(QE[1:]+QE[:-1]); EQ = TM.e_of(ZQ)
P = cellprobs(ZN, QE); P /= P.sum(1, keepdims=True)
jq = np.clip(np.searchsorted(ZN, ZQ)-1, 0, NZ-2); tq = (ZQ-ZN[jq])/(ZN[jq+1]-ZN[jq])
def cons_on(Mz, Cz, m):
    c = np.interp(m, Mz, Cz); sl = (Cz[-1]-Cz[-2])/(Mz[-1]-Mz[-2])
    c = np.where(m > Mz[-1], Cz[-1]+sl*(m-Mz[-1]), c)
    return np.where(m <= Mz[0], m-b, c)
WARMB = os.environ.get("WARMB"); TOL = float(os.environ.get("TOL", "1e-12"))
if WARMB:
    dW = np.load(WARMB); ZW = dW["ZN"]
    if np.array_equal(dW["AG"], AG) and np.array_equal(ZW, ZN): C = dW["C"].copy()
    else:
        AW, CW = dW["AG"], dW["C"]; sl = (CW[:, -1]-CW[:, -2])/(AW[-1]-AW[-2])
        Ca = np.array([np.where(AG <= AW[-1], np.interp(AG, AW, CW[j]), CW[j, -1] + sl[j]*(AG-AW[-1])) for j in range(len(ZW))])
        C = np.array([np.interp(ZN, ZW, Ca[:, k]) for k in range(len(AG))]).T if not np.array_equal(ZW, ZN) else Ca
elif WARM:   # warm start: MN, CN with a prepended (0,0) point; ZN401 nodes
    d = np.load(WARM); ZW, MW, CW = d["ZN"], d["MN"][:, 1:], d["CN"][:, 1:]
    Cw = np.array([np.interp(AG, MW[j]-CW[j], CW[j]) for j in range(len(ZW))])
    C = np.array([np.interp(ZN, ZW, Cw[:, k]) for k in range(NA)]).T
else:
    C = np.tile(0.5*(AG+1), (NZ, 1))
hist = []; it = 0
while True:
    M = AG[None, :] + C
    Mq = (1-tq)[:, None]*M[jq] + tq[:, None]*M[jq+1]; Cq = (1-tq)[:, None]*C[jq] + tq[:, None]*C[jq+1]
    Uq = np.empty((NQ, NA))
    for q in range(NQ): Uq[q] = cons_on(Mq[q], Cq[q], R*AG + w*EQ[q])**-2.0
    Cn = (beta*R*(P @ Uq))**-0.5
    err = np.max(np.abs(Cn-C)); C = Cn; it += 1
    if it % 25 == 0: hist.append((it, err))
    if err < TOL or time.time()-t0 > MAXSEC: break
M = AG[None, :] + C
out = f"centre NZ={NZ} NA={NA} NQ={NQ} AMAX={AMAX}: it={it} last sup|dC|={err:.2e} wall {time.time()-t0:.1f}s; history " + \
      " ".join(f"{i}:{e:.1e}" for i, e in hist[::max(1, len(hist)//12)])
astar = (M[:, 0] - w*TM.e_of(ZN))/R
out += f"\n a*(z) nodes: min {astar.min():.5f} max {astar.max():.5f}; max diff {np.diff(astar).max():+.2e} (negative = decreasing)"
print(out); open(f"centre_nz{NZ}_na{NA}_p{POW:g}_out.txt", "w", newline="\n").write(out+"\n")
np.savez(os.environ.get("OUT", f"centre_nz{NZ}_na{NA}_p{POW:g}.npz" if POW != 2 else f"centre_nz{NZ}_na{NA}.npz"), ZN=ZN, AG=AG, M=M, C=C, NQ=NQ, it=it, err=err, SCALE=TM.SCALE_F)
