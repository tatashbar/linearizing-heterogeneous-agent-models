"""Constants of the AR(1) theorem evaluated with the formulas of the text: C_1, r_0, r_theta (Appendix A) and c_*
(Lemma on the box; Step 9 of the proof of the bridge theorem), by interval arithmetic (mpmath.iv), with the same
formulas as bridge_constants/cstar_bound.py, at the AR(1) calibration with the normalization m fixed:
(a) m = S = 1.0194678658818161 (the scale of the (T) certificates), (b) m in [1.00, 1.04], each with radius 1e-4 in
(A4), and (c) m = S with radius 1e-12 in (A4). The value r_theta = min{delta_0, min(r_0,1)/(C_1+1)} bounds the radius
delta_0 of the AR(1) theorem.

Run from the repository root:  python3 -I -B code/ar1_constants/text_constants.py
Needs: numpy, mpmath.  Saved output: code/outputs/text_constants.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import math, io, contextlib, numpy as np
from mpmath import iv, mpf
iv.dps = 30
def hi(x): return iv.mpf(x.b)
def lo(x): return iv.mpf(x.a)
def text_consts(M_LO, M_HI, d0s='1e-4'):
    beta=iv.mpf('0.96'); R=iv.mpf('0.99')/iv.mpf('0.96'); w=iv.mpf(1); g=iv.mpf(2)
    d0=iv.mpf(d0s); m=iv.mpf([M_LO,M_HI])
    elo=iv.exp(iv.mpf('-0.6'))/m; ehi=iv.exp(iv.mpf('0.6'))/m
    elo_w=lo(elo); ehi_w=hi(ehi)
    Rmax=R+d0; Rmin=R-d0; wmax=w+d0; wmin=w-d0
    theta=beta*Rmax; Amin=Rmin*(beta*Rmin)**(-1/g); kU=1-1/Amin; lamU=Rmax*(1-kU)
    clo=wmin*elo_w; SU=wmax*ehi_w-clo; abarU=SU/(1-lamU)+1; Cm=abarU+ehi_w; chi=Rmax*abarU+wmax*ehi_w
    r0=clo/(2*Rmax); upp=g*(clo/2)**(-g-1); L1=upp*Rmax; up_half=(clo/2)**(-g)
    L=max(hi(beta*up_half),hi((beta*Rmax*L1+upp)*Cm))
    M=L*(1+1/theta)*chi**(g+1)/g+Cm; Minf=M/(1-theta); C1=Minf/(1-lamU)
    Lc=Rmax+lamU+Minf+Cm; Cl=Rmax+Cm
    clo_ss=w*elo_w; Yhi=w*ehi_w; cstar_max=(beta*R)**(-1/g)*Yhi
    smin=1/(1+beta*R**2*(cstar_max/clo_ss)**(g+1)); c0flat=R*smin; kTheta=g*cstar_max**(-g-1)
    LTheta=upp*Cl+beta*clo**(-g)+beta*Rmax*upp*Lc
    cs1=(C1+1)/c0flat; cs2=(C1+2)*LTheta/(R*kTheta)
    rtheta=min(lo(d0), lo(min(lo(r0),iv.mpf(1))/(C1+1)))
    return dict(theta=theta,lamU=lamU,r0=r0,C1=C1,cs1=cs1,cs2=cs2,cstar=max(hi(cs1),hi(cs2)),rtheta=rtheta,
                check=(hi(2*Cm*d0)<lo(r0), hi(theta)<1, hi(lamU)<1))
S = mpf('1.0194678658818161')
res = {}
for lab,(a,b_),d0s in [('m = S (point)',(S,S),'1e-4'),('m in [1.00,1.04]',(mpf('1.00'),mpf('1.04')),'1e-4'),('m = S (point), delta_0(A4)=1e-12',(S,S),'1e-12')]:
    r = text_consts(a,b_,d0s); res[lab]=r
    print('==', lab, ' (delta_0 in (A4) =', d0s, ')')
    for k in ['theta','lamU','r0','C1','cs1','cs2']: print('  %-8s'%k, iv.nstr(r[k],8))
    print('  c_* (text, Lemma Hbox) upper bound:', iv.nstr(r['cstar'],6))
    print('  r_theta = min{delta0, min(r0,1)/(C1+1)} (lower end):', iv.nstr(r['rtheta'],6))
    print('  checks 2*Cm*d0<=r0, theta<1, lamU<1:', r['check'])
