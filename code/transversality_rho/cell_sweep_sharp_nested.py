"""Cell sweep at RHO and CENTRE with the sharpened e-layer of Lemma T10(e) for nested z-cell partitions (used at
rho = 0.96 and 0.97): as transversality_rho/cell_sweep_sharp.py.
Arguments: kernel.npz i0 i1 out.npz (relative to code/data/transversality_rho/).

Run from the repository root:  RHO=96/100 CENTRE=runs/centre_r96.npz J6=1 SHARP=1 EPS=0.008958 J6OUT=runs/j6s_r96.json python3 -I -B code/transversality_rho/cell_sweep_sharp_nested.py runs/k96h.npz 0 0 x
Needs: numpy, python-flint, and the centre from the data archive.  Run time: a few seconds.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'transversality_rho'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/transversality_rho/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import sys, time, numpy as np
from flint import arb, ctx
ctx.prec = 80
import model_constants as TM
from certificate_tools import *
t00 = time.time()
KF, i0, i1, OUT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
K = np.load(KF); NS = int(K["NS"])
d = np.load(os.environ["CENTRE"]); ZN, AG, MC, CC = d["ZN"], d["AG"], d["M"], d["C"]; NZ, NA = MC.shape
R = 1.03125; BR = 0.99   # exact doubles? R = 33/32 is exact in binary64; beta*R = 99/100 is NOT -> enclosed below
assert R == 33/32
BRlo, BRhi = float(np.nextafter(0.99, -INF)), float(np.nextafter(0.99, INF))   # 99/100 lies strictly inside
A = lambda x: arb(float(x)); SC = TM.SCALE_A
def flo(x): return float(np.nextafter(float(x.lower()), -INF))
def fhi(x): return float(np.nextafter(float(x.upper()), INF))
# ---- H1-H3 exact checks, delta ----
H2 = bool(np.all(np.diff(MC, axis=1) > 0) and np.all(np.diff(CC, axis=1) > 0)); H3 = bool(np.all(CC <= MC) and np.all(CC[:, 0] == MC[:, 0]))
dl_, dh_ = D(D(MC-CC) - AG[None, :]), U(U(MC-CC) - AG[None, :]); DELTA = float(U(np.maximum(np.abs(dl_), np.abs(dh_)).max()))
assert np.all(AG[1:] > AG[:-1]) and AG[0] == 0.0
# ---- subcells ----
E = []; JE = []
for j in range(NZ-1):
    h = ZN[j+1]-ZN[j]
    for i in range(NS): E.append(ZN[j] + i*(h/NS)); JE.append(j)
E.append(ZN[-1]); E = np.array(E); JE = np.array(JE); NSUB = len(E)-1; ZC = 0.5*(E[1:]+E[:-1])
JEE = np.append(JE, NZ-2)
def tint(z, j):
    t = (A(z)-A(ZN[j]))/(A(ZN[j+1])-A(ZN[j])); return max(flo(t), 0.0), min(fhi(t), 1.0)
tE = np.array([tint(E[k], JEE[k]) for k in range(NSUB+1)]); tC = np.array([tint(ZC[k], JE[k]) for k in range(NSUB)])
eE = np.array([(flo(A(x).exp()/SC), fhi(A(x).exp()/SC)) for x in E]); eC = np.array([(flo(A(x).exp()/SC), fhi(A(x).exp()/SC)) for x in ZC])
def rows(arr, jj, tt):   # interval rows arr(z, k) = arr[j] + t (arr[j+1]-arr[j]), increasing in k not assumed
    a0, a1 = arr[jj], arr[jj+1]; dd = (D(a1-a0), U(a1-a0)); t = (tt[:, 0:1], tt[:, 1:2])
    p = mul(t, dd); return D(a0 + p[0]), U(a0 + p[1])
def slopes(Mr, Cr):
    dC = (np.maximum(D(Cr[0][:, 1:] - Cr[1][:, :-1]), 0.0), U(Cr[1][:, 1:] - Cr[0][:, :-1]))
    dM = (D(Mr[0][:, 1:] - Mr[1][:, :-1]), U(Mr[1][:, 1:] - Mr[0][:, :-1]))
    assert np.all(dM[0] > 0), "knot spacing below rounding"
    return D(dC[0]/dM[1]), U(dC[1]/dM[0])
ME = rows(MC, JEE, tE); CE = rows(CC, JEE, tE); SE = slopes(ME, CE)
MCr = rows(MC, JE, tC); CCr = rows(CC, JE, tC); SCr = slopes(MCr, CCr)
MX = np.maximum(ME[1][:-1], ME[1][1:]); MN = np.minimum(ME[0][:-1], ME[0][1:])
CLm = np.minimum(CE[0][:-1], CE[0][1:]); CHM = np.maximum(CE[1][:-1], CE[1][1:])
SL = np.minimum(SE[0][:-1], SE[0][1:]); SH = np.maximum(SE[1][:-1], SE[1][1:])
M0e = (ME[0][:, 0], ME[1][:, 0]); del ME, CE, SE
hn = (D(ZN[1:]-ZN[:-1]), U(ZN[1:]-ZN[:-1]))
def zq(arr):
    num = (D(arr[1:]-arr[:-1]), U(arr[1:]-arr[:-1])); den = (hn[0][:, None], hn[1][:, None])
    return mul(num, (D(1.0/den[1]), U(1.0/den[0])))
CZ = zq(CC); MZ = zq(MC)
DEC = U(MZ[1][JE, 0] - eE[:-1, 0]) < 0          # g(.;a) certified decreasing on the subcell
SR = np.arange(NSUB)
def classify(al, ah):
    """0 constrained, 1 unconstrained, 2 straddle, for a in [al,ah] (scalars), all subcells."""
    mlo = D(D(R*al) + eE[:-1, 0]); mhi = U(U(R*ah) + eE[1:, 1])
    g1lo = D(M0e[0][1:] - U(U(R*ah) + eE[1:, 1])); g0hi = U(M0e[1][:-1] - D(D(R*al) + eE[:-1, 0]))
    cons = np.where(DEC, g1lo >= 0, mhi <= MN[:, 0]); unc = np.where(DEC, g0hi <= 0, mlo >= MX[:, 0])
    return np.where(cons, 0, np.where(unc, 1, 2)), mlo, mhi
def box(cls, mlo, mhi):
    kl = np.where(cls == 1, np.maximum(bs_le(MX, SR, mlo), 0), 0)
    kh = bs_ge(MN, SR, mhi); assert np.all((kh < NA) | (cls == 0)), "tail reached in box"
    kh = np.minimum(np.maximum(kh, kl+1), NA-1); kh = np.where(cls == 0, 1, kh)
    clo = CLm[SR, kl]; chi = np.minimum(CHM[SR, kh], mhi)
    clo = np.where(cls == 2, np.minimum(clo, mlo), clo)
    Sl, Sh = rng_minmax(SL, SH, SR, kl, kh-1)
    Sh = np.where(cls == 2, np.maximum(Sh, 1.0), Sh)
    czl, czh = rng_minmax(CZ[0], CZ[1], JE, kl, kh); mzl, mzh = rng_minmax(MZ[0], MZ[1], JE, kl, kh)
    czm = sub((czl, czh), mul((Sl, Sh), (mzl, mzh)))
    czm = (np.where(cls == 2, np.minimum(czm[0], 0), czm[0]), np.where(cls == 2, np.maximum(czm[1], 0), czm[1]))
    c0 = cls == 0
    return ((np.where(c0, mlo, clo), np.where(c0, mhi, chi)), (np.where(c0, 1.0, Sl), np.where(c0, 1.0, Sh)),
            (np.where(c0, 0.0, czm[0]), np.where(c0, 0.0, czm[1])))
def cpoint(xlo, xhi):   # c^(x, ZC_k) for x in [xlo,xhi], all subcells (monotone hull)
    k = bs_le(MCr[1], SR, xlo); assert np.all(k < NA-1), "tail in cpoint"
    kk = np.maximum(k, 0)
    l1 = D(CCr[0][SR, kk] + D(SCr[0][SR, kk]*np.maximum(D(xlo - MCr[1][SR, kk]), 0.0)))
    lo = np.where(k < 0, np.minimum(xlo, CCr[0][:, 0]), np.minimum(l1, CCr[0][SR, kk+1]))
    k2 = bs_ge(MCr[0], SR, xhi); assert np.all(k2 < NA), "tail in cpoint"
    kk = np.maximum(k2, 1)
    u1 = U(CCr[1][SR, kk] - D(SCr[0][SR, kk-1]*np.maximum(D(MCr[0][SR, kk] - xhi), 0.0)))
    hi = np.where(k2 == 0, xhi, np.maximum(u1, CCr[1][SR, kk-1])); hi = np.minimum(hi, xhi)
    return lo, hi
DMAX = U(np.maximum(ZC - E[:-1], E[1:] - ZC))
EH = (eE[:-1, 0], eE[1:, 1])
XIB = (0.0, 4.0); DXIB = (-16.0, 0.0)   # sliver bounds (H1: c^ >= w e(-3/5) > .538)
def subdata(acl, ach, al, ah):
    """vectors (length NSUB+2, slivers at both ends) for the point a in [acl,ach] and the range a in [al,ah]."""
    cls, mlo, mhi = classify(acl, ach)
    xl = D(D(R*acl) + eC[:, 0]); xh = U(U(R*ach) + eC[:, 1])
    c = cpoint(xl, xh); f = inv_pow(c, 2)
    ch, Sh, czm = box(cls, mlo, mhi)
    fp = scal(2.0, mul(inv_pow(ch, 3), add(mul(Sh, EH), czm))); fp = neg(fp)
    fpm, fpr = midrad(fp)
    clsA, mloA, mhiA = classify(al, ah)
    chA, ShA, _ = box(clsA, mloA, mhiA)
    xi = inv_pow(chA, 2); dxi = neg(scal(2.0, mul(inv_pow(chA, 3), ShA)))
    pad = lambda v, s0: np.concatenate([[s0], v, [s0]])
    fm, fr = midrad(f); xim, xir = midrad(xi)
    return dict(fm=pad(fm, 2.0), fr=pad(fr, 2.0), fpm=pad(fpm, 0.0), fprd=pad(U(fpr*DMAX), 0.0),
                xim=pad(xim, 2.0), xir=pad(xir, 2.0), dxl=pad(dxi[0], DXIB[0]), dxh=pad(dxi[1], DXIB[1]),
                nstr=int((cls == 2).sum()), nstrA=int((clsA == 2).sum()))
# ---- kernel ----
Pm, Pr, M1m, M1r, PZm, PZr, dPm, dPr, W1 = (K[k] for k in ["Pm", "Pr", "M1m", "M1r", "PZm", "PZr", "dPm", "dPr", "W1"])
NZC = Pm.shape[0]; zcs = K["zc"]
ncol = NSUB+2; ZCOL = np.concatenate([[-0.6], ZC, [0.6]])
KSTAR = np.argmin(np.abs(ZCOL[None, :] - TM.RHO*zcs[:, None]), axis=1)
gH = gam(ncol+2)
zero = np.zeros(ncol)
if os.environ.get("J6"):
    # ---- certified e-layer at a = b = 0 (Lemma T10): eps-ball around xi^ with eps = 100 rbar ----
    EPS = float(os.environ["EPS"]); epsU = U(BRhi*EPS)
    v = subdata(0.0, 0.0, 0.0, 0.0)
    h1 = mv(Pm, Pr, v["fm"], v["fr"]); h2 = mv(M1m, M1r, v["fpm"], zero); h3 = mv(Pm, Pr, v["fprd"], zero)
    u3 = U(np.maximum(np.abs(h3[0]), np.abs(h3[1]))); Hc = mul(add(add(h1, h2), (-u3, u3)), (BRlo, BRhi))
    xic = v["xim"][KSTAR]; Dk = v["xim"][None, :] - xic[:, None]; aD = np.abs(Dk)
    s1 = (Dk*dPm).sum(1); s2 = (aD*dPr).sum(1); s3 = (aD*np.abs(dPm)).sum(1); s4 = W1 @ v["xir"]
    rad = U(U(U(s2 + s4 + U(3*gH*(s3 + s2 + s4))) * (1+2*gH)) + 1e-290); Hz = mul(fromMR(s1, rad), (BRlo, BRhi))
    hz = K["hz"]; W1s = U(W1.sum(1)*(1+2*gH))
    HZ = add(Hc, mul(Hz, (-hz, hz)))                      # H_xi^(0,z) over the z-cell
    Hs = (D(HZ[0]-epsU), U(HZ[1]+epsU)); assert np.all(Hs[0] > 0)
    ez = U(epsU*W1s)
    nfree = ncol
    if os.environ.get("SHARP") == "1":
        # Lemma 10(e): xi_ss = xi^ = u'(w e(z')) on boundary points where both bind; error only from the other z'-columns
        RAT = len(K["za"]) // NSUB; assert RAT*NSUB == len(K["za"])
        assert np.array_equal(K["za"][::RAT], E[:-1]) and np.array_equal(K["zb"][RAT-1::RAT], E[1:])
        cls0, _, _ = classify(0.0, 0.0)
        uwe_lo = inv_pow((eE[:-1, 0], eE[1:, 1]), 2)[0]          # inf over subcell of u'(w e(z')) = (w e(z'))^-2, w = 1
        PZu = U(PZm + PZr)
        for it in range(3):
            con = (cls0 == 0) & (uwe_lo >= Hs[1].reshape(-1, RAT).max(1))   # column k+1 <-> z-cells k*RAT..k*RAT+RAT-1 (nested partition)
            nc = np.concatenate([[1.0], (~con).astype(float), [1.0]]); nfree = int(nc.sum())
            mass = np.minimum(U(U(PZu @ nc)*(1+2*gH)), 1.0)
            epsH = U(U(BRhi*EPS)*mass)
            Hs = (D(HZ[0]-epsH), U(HZ[1]+epsH)); assert np.all(Hs[0] > 0)
            ez = U(epsU*U(U(W1 @ nc)*(1+2*gH)))
        ez = U(ez*(1+2**-40))
    Hzs = (D(Hz[0]-ez), U(Hz[1]+ez))     # d_z H_xi_ss(0,z) over the z-cell
    sq = (D(np.sqrt(Hs[0])), U(np.sqrt(Hs[1]))); h32 = mul(Hs, sq)
    dc = neg(scal(0.5, mul(Hzs, (D(1.0/h32[1]), U(1.0/h32[0])))))   # dc*/dz = -H_z/(2 H^{3/2})
    eza = np.array([flo(A(x).exp()/SC) for x in K["za"]]); ezb = np.array([fhi(A(x).exp()/SC) for x in K["zb"]])
    ae = (D(dc[0]/np.where(dc[0] >= 0, ezb, eza)), U(dc[1]/np.where(dc[1] >= 0, eza, ezb)))   # (dc*/dz)/e, e>0
    sl_e = (D(D(ae[0]-1.0)/R), U(U(ae[1]-1.0)/R))          # d a*/dz / e  =  ((dc*/dz)/e - w)/R
    sl_z = (D(D(dc[0]-ezb)/R), U(U(dc[1]-eza)/R))           # d a*/dz
    neg_ok = bool(np.all(sl_e[1] < 0)); sT = float(D(np.min(-sl_e[1]))); sZ = float(D(np.min(-sl_z[1])))
    ie = int(np.argmin(-sl_e[1])); iz = int(np.argmin(-sl_z[1]))
    fe = float(np.min(-0.5*(sl_e[0]+sl_e[1])))
    import json
    res = dict(EPS=EPS, all_negative=neg_ok, s_T_e=sT, at_e=[float(K["za"][ie]), float(K["zb"][ie])], min_abs_slope_z=sZ,
               at_z=[float(K["za"][iz]), float(K["zb"][iz])], s_T_times_e_mzbar=float(D(sT*0.53833)), max_width_sl_e=float((sl_e[1]-sl_e[0]).max()),
               mid_min_e=fe, n_free_columns=nfree, max_eps_term_Hz=float(np.max(ez)), H0_range=[float(Hs[0].min()), float(Hs[1].max())], nstr0=v["nstr"])
    json.dump(res, open(os.environ.get("J6OUT", "j6_elayer.json"), "w", newline="\n"), indent=1); print(json.dumps(res, indent=1)); sys.exit(0)
n_ac = i1 - i0
OUTA = {k: np.zeros((NZC, n_ac)) for k in ["Hcl", "Hch", "Hal", "Hah", "Hzl", "Hzh"]}
nstr = np.zeros(n_ac, int); nstrA = np.zeros(n_ac, int)
tl = time.time()
for ii, i in enumerate(range(i0, i1)):
    sl, sh = D(AG[i] + AG[i+1]), U(AG[i] + AG[i+1])
    acl, ach = D(0.5*sl - DELTA), U(0.5*sh + DELTA)
    al, ah = D(AG[i] - DELTA), U(AG[i+1] + DELTA)
    if i == 0: al = 0.0   # a >= b = 0 on D, and a(0,z) = 0 exactly (C0 = M0)
    v = subdata(max(acl, 0.0), ach, max(al, 0.0), ah); nstr[ii], nstrA[ii] = v["nstr"], v["nstrA"]
    # Hc = bR [ P f + M1 fpm + P_up * fpr*dmax ]
    h1 = mv(Pm, Pr, v["fm"], v["fr"]); h2 = mv(M1m, M1r, v["fpm"], zero); h3 = mv(Pm, Pr, v["fprd"], zero)
    u3 = U(np.maximum(np.abs(h3[0]), np.abs(h3[1]))); h3 = (-u3, u3)
    Hc = add(add(h1, h2), h3); Hc = mul(Hc, (BRlo, BRhi))
    # Ha = bR R [PZ dxi]
    dm, dr = midrad((v["dxl"], v["dxh"])); Ha = mv(PZm, PZr, dm, dr); Ha = mul(mul(Ha, (BRlo, BRhi)), (R, R))
    # Hz = bR [ sum_k (xim_k - xic_r) dPZ_k  +- sum_k xir_k W1_k ],  xic_r = xim at the subcell nearest rho*zc_r
    xic = v["xim"][KSTAR]
    Dk = v["xim"][None, :] - xic[:, None]; aD = np.abs(Dk)
    s1 = (Dk*dPm).sum(1); s2 = (aD*dPr).sum(1); s3 = (aD*np.abs(dPm)).sum(1)
    s4 = W1 @ v["xir"]
    rad = U(U(U(s2 + s4 + U(3*gH*(s3 + s2 + s4))) * (1+2*gH)) + 1e-290)
    Hz = mul(fromMR(s1, rad), (BRlo, BRhi))
    for nm, x in (("Hc", Hc), ("Ha", Ha), ("Hz", Hz)):
        OUTA[nm+"l"][:, ii], OUTA[nm+"h"][:, ii] = x
    if ii == 0: print(f"setup {tl-t00:.1f}s; first a-cell {time.time()-tl:.2f}s; NSUB={NSUB} NZC={NZC} DELTA={DELTA:.2e} H2={H2} H3={H3}", flush=True)
np.savez(OUT, **OUTA, nstr=nstr, nstrA=nstrA, i0=i0, i1=i1, DELTA=DELTA, H2=H2, H3=H3)
print(f"sweep a-cells [{i0},{i1}): wall {time.time()-t00:.1f}s ({(time.time()-tl)/n_ac*1e3:.1f} ms/a-cell); max straddling subcells point {nstr.max()} range {nstrA.max()}")
