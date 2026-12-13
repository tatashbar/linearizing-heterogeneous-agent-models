"""Kernel enclosures for all z-cells of the (T) certificate at rho = 0.9 (Lemma T7): Arb, converted to
outward-rounded binary64 mid/rad.
Columns: 0 = left sliver [-3/5, E_0], 1..NSUB = z'-subcells, NSUB+1 = right sliver [E_NSUB, 3/5].
Per z-cell (centre zc = binary64 midpoint, half-width hz): P_k(zc), M1_k(zc), PZ_k = hull_z P_k, dPZ_k = hull_z d_zP_k,
W1_k >= int_k |d_z p| (sup over the z-cell).
Arguments: NS HZDIV r0 r1 OUT (rows [r0, r1); file names relative to code/data/transversality/).
The kernel arrays are large (0.2 to 0.7 GB) and are not stored; this program regenerates them.

Run from the repository root:  python3 -I -B code/transversality/kernel_enclosure.py 4 4 0 1600 j4k_NS4_HZ4.npz
Needs: numpy, python-flint.  Run time: about 1 minute.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'transversality'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/transversality/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import sys, time, numpy as np
from flint import arb, arb_series, ctx
ctx.prec = 80
import model_constants as TM
t00 = time.time()
NS, HZDIV, r0, r1, OUT = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
d = np.load("../transversality_centre_rho090.npz"); ZN = d["ZN"]; NZ = len(ZN)
rho, s, zbar = TM.RHO_A, TM.S_A, TM.ZBAR_A
SQ2, SQ2PI = arb(2).sqrt(), (2*arb.pi()).sqrt()
A = lambda x: arb(float(x))
def Phi(x): return ((x/SQ2).erf()+1)/2
def phi(x): return (-(x*x)/2).exp()/SQ2PI
def fhi(x): return float(np.nextafter(float(x.upper()), np.inf))
def MR(x):
    m = float(x.mid()); return m, fhi(abs(x - arb(m)))
E = []; JE = []
for j in range(NZ-1):
    h = ZN[j+1]-ZN[j]
    for i in range(NS): E.append(ZN[j] + i*(h/NS)); JE.append(j)
E.append(ZN[-1]); E = np.array(E); NSUB = len(E)-1; ZC = 0.5*(E[1:]+E[:-1])
ZCELLS = []
for j in range(NZ-1):
    h = ZN[j+1]-ZN[j]; pts = [ZN[j] + q*(h/HZDIV) for q in range(HZDIV)] + [ZN[j+1]]
    for q in range(HZDIV): ZCELLS.append((j, pts[q], pts[q+1]))
edges = [-zbar] + [A(x) for x in E] + [zbar]
widths = [edges[k+1]-edges[k] for k in range(len(edges)-1)]
hulls = [arb((edges[k]+edges[k+1])/2, ((edges[k+1]-edges[k])/2).upper()*(1+2**-50)) for k in range(len(edges)-1)]
nr = r1 - r0; ncol = NSUB+2
keys = ["Pm", "Pr", "M1m", "M1r", "PZm", "PZr", "dPm", "dPr", "W1"]
O = {k: np.zeros((nr, ncol)) for k in keys}
zc_a, hz_a, za_a, zb_a, j_a = [], [], [], [], []
for r in range(r0, r1):
    j, za, zb = ZCELLS[r]; zc = 0.5*(za+zb); hz = max(A(zc)-A(za), A(zb)-A(zc)); hzu = fhi(hz)
    zcA = A(zc); Zb = arb(zcA.mid(), hzu*(1+2**-50) + abs(zcA.mid()) * 0)  # ball [zc-hz, zc+hz]
    t = arb_series([zcA, 1], 2)
    Fs = [Phi((x - rho*t)/s) for x in edges]
    den = Fs[-1] - Fs[0]; dinv = den.inv(); Zp = den.coeffs()[0]; mu = rho*zcA
    tb = arb_series([Zb, 1], 3); Zs = Phi((zbar - rho*tb)/s) - Phi((-zbar - rho*tb)/s); Zsi = Zs.inv()
    Fc = [f.coeffs()[0] for f in Fs]; phc = [phi((x-mu)/s) for x in edges]
    i = r - r0
    for k in range(ncol):
        q = (Fs[k+1]-Fs[k])*dinv; c = list(q.coeffs())+[arb(0)]*2
        P, dP = c[0], c[1]
        if 1 <= k <= NSUB:
            zk = A(ZC[k-1]); M1 = ((mu-zk)*(Fc[k+1]-Fc[k]) - s*(phc[k+1]-phc[k]))/Zp
        else: M1 = arb(0)
        u = (hulls[k] - rho*tb)/s; pser = (-(u*u)/2).exp()*Zsi/(s*SQ2PI); cc = list(pser.coeffs())+[arb(0)]*3
        d2P = widths[k]*2*cc[2]; W1 = widths[k]*abs(cc[1])
        PZ = P + dP*arb(0, hzu) + d2P*arb(0, hzu*hzu*(1+2**-50))/2
        dPZ = dP + d2P*arb(0, hzu)
        O["Pm"][i, k], O["Pr"][i, k] = MR(P); O["M1m"][i, k], O["M1r"][i, k] = MR(M1)
        O["PZm"][i, k], O["PZr"][i, k] = MR(PZ); O["dPm"][i, k], O["dPr"][i, k] = MR(dPZ); O["W1"][i, k] = fhi(W1)
    zc_a.append(zc); hz_a.append(hzu); za_a.append(za); zb_a.append(zb); j_a.append(j)
    if r == r0: print(f"first z-cell {time.time()-t00:.2f}s", flush=True)
np.savez(OUT, **O, zc=np.array(zc_a), hz=np.array(hz_a), za=np.array(za_a), zb=np.array(zb_a), j=np.array(j_a), r0=r0, r1=r1, NS=NS, HZDIV=HZDIV)
print(f"kernel z-cells [{r0},{r1}) NS={NS} HZDIV={HZDIV}: wall {time.time()-t00:.1f}s; max|sum Pm-1| {np.abs(O['Pm'].sum(1)-1).max():.2e}, max|sum dPm| {np.abs(O['dPm'].sum(1)).max():.2e}, max Pr {O['Pr'].max():.1e}")
