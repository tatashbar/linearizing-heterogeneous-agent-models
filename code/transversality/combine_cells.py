"""Combines the kernel z-cells and the sweep outputs into the cell bound of Lemma T6:
D2(Q) in rc + [d_lam D2](Q)[-1/2, 1/2] + [d_z D2](Q)[-hz, hz];  rc = C(lam_c, z_c)^-2 - Hc,
d_lam D2 = -2 C^-3 C_lam - Ha a_lam,  d_z D2 = -2 C^-3 C_z - Ha a_z - Hz  (a_lam in dAG +- 2 delta, a_z in +-2 delta/h);
also the exact checks of the stored centre (Lemma T8') and the H-tail checks. Writes <prefix>.json and
<prefix>_sup.npz (the global residual of the proposition on the global residual).
Arguments: kernel.npz out_prefix sweep1.npz [sweep2.npz ...] (relative to code/data/transversality/).

Run from the repository root:  python3 -I -B code/transversality/combine_cells.py j4k_NS4_HZ4.npz j4c_NS4_HZ4 j4s_A.npz j4s_B.npz
Needs: numpy, python-flint, and the centre from the data archive.  Run time: about 5 seconds.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'transversality'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/transversality/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, json, time, numpy as np
from flint import arb, ctx
ctx.prec = 80
from certificate_tools import *
t00 = time.time()
K = np.load(sys.argv[1]); PRE = sys.argv[2]; SW = [np.load(f) for f in sys.argv[3:]]
d = np.load("../transversality_centre_rho090.npz"); ZN, AG, MC, CC = d["ZN"], d["AG"], d["M"], d["C"]; NZ, NA = MC.shape
H = {k: np.concatenate([s[k] for s in SW], axis=1) for k in ["Hcl", "Hch", "Hal", "Hah", "Hzl", "Hzh"]}
I0 = int(SW[0]["i0"]); I1 = int(SW[-1]["i1"]); assert I0 == 0
for a, b in zip(SW[:-1], SW[1:]): assert int(a["i1"]) == int(b["i0"])
DELTA = float(SW[0]["DELTA"]); NC = I1
A = lambda x: arb(float(x))
def flo(x): return float(np.nextafter(float(x.lower()), -INF))
def fhi(x): return float(np.nextafter(float(x.upper()), INF))
def tint(z, j):
    t = (A(z)-A(ZN[j]))/(A(ZN[j+1])-A(ZN[j])); return max(flo(t), 0.0), min(fhi(t), 1.0)
ii = np.arange(NC)
dAG = (D(AG[ii+1]-AG[ii]), U(AG[ii+1]-AG[ii])); alQ = (D(dAG[0]-2*DELTA), U(dAG[1]+2*DELTA))
hn = (D(ZN[1:]-ZN[:-1]), U(ZN[1:]-ZN[:-1]))
NZC = len(K["zc"]); SUP = np.zeros((NZC, NC)); RC = np.zeros((NZC, NC)); LT = np.zeros((NZC, NC)); ZT = np.zeros((NZC, NC))
for r in range(NZC):
    j = int(K["j"][r]); za, zb, zc, hz = K["za"][r], K["zb"][r], K["zc"][r], K["hz"][r]
    ta, tb, tc = tint(za, j), tint(zb, j), tint(zc, j)
    def Crow(t, k): 
        c0 = CC[j, k]; dd = (D(CC[j+1, k]-c0), U(CC[j+1, k]-c0)); p = mul((t[0], t[1]), dd); return D(c0+p[0]), U(c0+p[1])
    def dCrow(t):
        d0 = (D(CC[j, ii+1]-CC[j, ii]), U(CC[j, ii+1]-CC[j, ii])); d1 = (D(CC[j+1, ii+1]-CC[j+1, ii]), U(CC[j+1, ii+1]-CC[j+1, ii]))
        return add(d0, mul((t[0], t[1]), sub(d1, d0)))
    cc = scal(0.5, add(Crow(tc, ii), Crow(tc, ii+1)))
    cQ = hull(hull(Crow(ta, ii), Crow(tb, ii)), hull(Crow(ta, ii+1), Crow(tb, ii+1)))
    clQ = hull(dCrow(ta), dCrow(tb))
    inv = (D(1.0/hn[1][j]), U(1.0/hn[0][j]))
    cz = lambda k: mul((D(CC[j+1, k]-CC[j, k]), U(CC[j+1, k]-CC[j, k])), inv)
    czQ = hull(cz(ii), cz(ii+1)); azQ = (-U(2*DELTA*inv[1]), U(2*DELTA*inv[1]))
    Hc = (H["Hcl"][r], H["Hch"][r]); Ha = (H["Hal"][r], H["Hah"][r]); Hz = (H["Hzl"][r], H["Hzh"][r])
    c3 = scal(2.0, inv_pow(cQ, 3))
    rc = sub(inv_pow(cc, 2), Hc)
    dl = neg(add(mul(c3, clQ), mul(Ha, alQ)))
    dz = neg(add(add(mul(c3, czQ), mul(Ha, azQ)), Hz))
    lt = U(0.5*absup(dl)); zt = U(hz*absup(dz))
    SUP[r] = U(U(absup(rc) + lt) + zt); RC[r] = absup(rc); LT[r] = lt; ZT[r] = zt
# ---- Lemma T8' H-tail on the stored centre ----
kap = 7/200
ratio_ok = bool(np.all(D(200.0*CC) >= U(7.0*MC))); minratio = float((CC/MC).min())   # C >= (7/200) M, directed
sig = (CC[:, -1]-CC[:, -2])/(MC[:, -1]-MC[:, -2]); sig_lo, sig_hi = float(D(sig.min())), float(U(sig.max()))
Mlast = float(MC[:, -1].min())
kapA = arb(7)/200; tail = (kapA*A(Mlast))**-2
r_cells = float(U(SUP.max())); rbar = max(r_cells, fhi(tail))
w = np.unravel_index(np.argmax(SUP), SUP.shape)
res = dict(NZC=NZC, NC=NC, ncells=int(NZC*NC), H2=bool(SW[0]["H2"]), H3=bool(SW[0]["H3"]), DELTA=DELTA, sup_cells=r_cells,
           worst=dict(r=int(w[0]), i=int(w[1]), z=[float(K["za"][w[0]]), float(K["zb"][w[0]])], a=[float(AG[w[1]]), float(AG[w[1]+1])],
                      rc=float(RC[w]), lam=float(LT[w]), zt=float(ZT[w])),
           max_rc=float(RC.max()), max_lam=float(LT.max()), max_z=float(ZT.max()),
           n_above_rstar=int((SUP > 1.28e-4).sum()), Htail_ratio_ok=ratio_ok, min_C_over_M=minratio, sigma=[sig_lo, sig_hi],
           Mlast_min=Mlast, sigma_ge_kappa=bool(sig_lo >= kap and sig_hi <= 1.0), tail_bound=fhi(tail), rbar=rbar, max_straddle_point=int(max(s["nstr"].max() for s in SW)),
           max_straddle_range=int(max(s["nstrA"].max() for s in SW)), wall=time.time()-t00)
# where are the worst cells (top 8)
fl = np.argsort(SUP, axis=None)[::-1][:8]
res["top"] = [dict(z=float(K["zc"][r]), a=float(AG[i]), i=int(i), sup=float(SUP[r, i])) for r, i in zip(*np.unravel_index(fl, SUP.shape))]
amax = [float(AG[i]) for i in range(NC)]
res["sup_by_a"] = {lab: float(SUP[:, (AG[:NC] >= lo) & (AG[:NC] < hi)].max()) for lab, lo, hi in
                   [("a<.01", 0, .01), (".01-.1", .01, .1), (".1-1", .1, 1), ("1-60", 1, 60.01), ("60-3000", 60.01, 4000)]
                   if ((AG[:NC] >= lo) & (AG[:NC] < hi)).any()}
np.savez(PRE + "_sup.npz", SUP=SUP.astype(np.float32))
json.dump(res, open(PRE + ".json", "w", newline="\n"), indent=1); print(json.dumps(res, indent=1))
