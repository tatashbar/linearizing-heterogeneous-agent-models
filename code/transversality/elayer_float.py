"""Floating-point (non-rigorous) sizing of the e-layer of the (T) certificate with a xi-ball of radius eps around a
centre: the floating-point (T) margins quoted in the text (0.075 in e-units and 0.0524 in z-units at rho = 0.9).
At a' = b = 0 the next cash is m' = w e(z'), so H(z) = bR int xi(w e(z'), z') p(z, z') dz',
dH/dz = bR int xi(w e(z'), z') d_z p(z, z') dz'; c* = H^(-1/2); a*(z) = (c* - w e(z))/R (b = 0);
da*/dz = (dH/dz / u''(c*) - w e(z))/R, u''(c) = -2 c^-3; da*/de = (da*/dz)/e(z). For ||xi - xi_hat|| <= eps:
H in H0 +- bR eps; dH/dz in dH0 +- bR eps A1, A1 = int |d_z p|; pointwise on a fine z grid.
Arguments: centre.npz NREF NZG ETA (centre relative to code/data/transversality/; the centre of the quoted run,
centre_nz401_na2400_p3.npz, is in the data archive).

Run from the repository root:  python3 -I -B code/transversality/elayer_float.py centre_nz401_na2400_p3.npz 6000 2401 1e9
Needs: numpy, scipy.  Saved output: code/data/transversality/centre_nz401_na2400_p3_elayer.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'transversality'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/transversality/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sys, time, numpy as np
from scipy.special import erf
import model_constants as TM
t0 = time.time()
d = np.load(sys.argv[1]); ZN, MC, CC = d["ZN"], d["M"], d["C"]; NZ = len(ZN)
NREF, NZG, ETA = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
beta, R, w, b, rho, s, zb = TM.BETA, TM.R, TM.W, TM.B, TM.RHO, TM.S, TM.ZBAR; bR = beta*R
def curves(z):
    j = np.clip(np.searchsorted(ZN, z)-1, 0, NZ-2); t = (z-ZN[j])/(ZN[j+1]-ZN[j])
    return (1-t)[:, None]*MC[j]+t[:, None]*MC[j+1], (1-t)[:, None]*CC[j]+t[:, None]*CC[j+1]
def cons_on(Mz, Cz, m):
    c = np.interp(m, Mz, Cz); return np.where(m <= Mz[0], m-b, c)
QE = np.linspace(-zb, zb, NREF+1); ZR = 0.5*(QE[1:]+QE[:-1]); MR, CR = curves(ZR)
g = np.array([cons_on(MR[q], CR[q], np.array([w*TM.e_of(ZR[q])]))[0] for q in range(NREF)])**-2.0   # xi_hat(w e(z'), z')
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi); Phi = lambda x: 0.5*(1+erf(x/np.sqrt(2)))
zg = np.linspace(-zb, zb, NZG); u = (QE[None, :]-rho*zg[:, None])/s
F = Phi(u); dF = -rho/s*phi(u)                         # d/dz Phi((edge - rho z)/s)
Zn = F[:, -1]-F[:, 0]; dZn = dF[:, -1]-dF[:, 0]
P = np.diff(F, axis=1)/Zn[:, None]; dP = np.diff(dF, axis=1)/Zn[:, None] - P*(dZn/Zn)[:, None]
H0 = bR*(P @ g); dH0 = bR*(dP @ g); A1 = np.abs(dP).sum(1); ez = w*TM.e_of(zg)
def layer(eps):
    Hlo, Hhi = H0-bR*eps, H0+bR*eps
    clo, chi = Hhi**-0.5, Hlo**-0.5
    ahi = (chi-ez)/R
    dlo, dhi = dH0-bR*eps*A1, dH0+bR*eps*A1
    # 1/u''(c) = -c^3/2 in [-chi^3/2, -clo^3/2];  product interval
    k1, k2 = -chi**3/2, -clo**3/2
    pr = np.stack([dlo*k1, dlo*k2, dhi*k1, dhi*k2]); plo, phi_ = pr.min(0), pr.max(0)
    slo, shi = (plo-ez)/R, (phi_-ez)/R
    dist = np.where(slo > 0, slo, np.where(shi < 0, -shi, 0.0))/(ez/w)   # e-units: d/de = (1/e) d/dz
    rel = ahi >= b-ETA
    i = np.argmin(np.where(rel, dist, np.inf)); dz_ = dist*(ez/w); iz = np.argmin(np.where(rel, dz_, np.inf))
    return dist[rel].min(), zg[i], rel.sum(), zg[rel].min(), zg[rel].max(), dz_[rel].min(), zg[iz]
out = [f"elayer_float {sys.argv[1]} NREF={NREF} NZG={NZG} eta={ETA}"]
m0 = layer(0.0)
a0 = ((H0**-0.5)-ez)/R
out.append(f" eps=0: float margin min|da*/de| = {m0[0]:.5f} (e-units) at z={m0[1]:+.4f}; min|da*/dz| = {m0[5]:.5f} (z-units) at z={m0[6]:+.4f}; relevant z in [{m0[3]:+.4f},{m0[4]:+.4f}] ({m0[2]} pts); a*(z) crosses b near z={zg[np.argmin(np.abs(a0))]:+.4f}")
out.append(f" A1 = int|d_z p| : max {A1.max():.3f}; c* range on relevant set [{(H0**-0.5)[a0>=b-ETA].min():.4f},{(H0**-0.5)[a0>=b-ETA].max():.4f}]")
c_next = g**-0.5; out.append(f" c(w e(z'),z') range over z' in [-zbar,zbar]: [{c_next.min():.4f},{c_next.max():.4f}]  (max c' for the c->xi conversion)")
for eps in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2]:
    r = layer(eps); out.append(f" eps={eps:.0e}: lower bound min|da*/de| = {r[0]:.5f} at z={r[1]:+.4f}; min|da*/dz| = {r[5]:.5f} at z={r[6]:+.4f} (relevant pts {r[2]})")
def bis(target):
    lo, hi = 0.0, 0.1
    for _ in range(60):
        mid = 0.5*(lo+hi); (lo, hi) = (mid, hi) if layer(mid)[0] >= target else (lo, mid)
    return lo
e0, eh = bis(1e-12), bis(0.0375); e3 = bis(0.03)
out.append(f" eps_0 (bound hits 0) = {e0:.3e};  eps_half (e-bound = .0375 = s_T/2) = {eh:.3e}; eps_.03 (e-bound = .03) = {e3:.3e}")
out.append(f" => residual targets r* = eps/100 (Lemma Co, factor 1/(1-bR)=100): r*_0 = {e0/100:.2e}, r*_half = {eh/100:.2e}, r*_.03 = {e3/100:.2e} (xi-units)")
out.append(f" wall {time.time()-t0:.1f}s")
print("\n".join(out)); open(sys.argv[1].replace(".npz", "_elayer.txt"), "w", newline="\n").write("\n".join(out)+"\n")
