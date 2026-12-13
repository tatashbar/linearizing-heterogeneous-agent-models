"""Floating-point evaluation (numerical) of the explicit constants of the lemma "low persistence implies (T)"
(monotone-in-z route): the threshold rho_T of the criterion (about 0.1688) and the margin s_T at rho = 0.15, in z- and
e-units.

Run from the repository root:  python3 -I -B code/low_persistence/threshold_float.py
Needs: numpy, scipy.  Run time: about 1 minute.  Saved output: code/outputs/threshold_float.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
from scipy.stats import norm
be,R,g,w,b,zb,sig,SC=.96,.99/.96,2.0,1.0,0.0,.6,.2,1.0194678658818161
p=(g+1)/g
e=lambda z: np.exp(z)/SC
elo,ehi=e(-zb),e(zb); clo=R*b+w*elo-b
zz=np.linspace(-zb,zb,601); zq=np.linspace(-zb,zb,6001)
def Ez_e(z,rho):   # E_z e(z') under the truncated normal (closed form)
    s=sig*np.sqrt(1-rho**2); mu=rho*z; Z=norm.cdf((zb-mu)/s)-norm.cdf((-zb-mu)/s)
    # E[exp(z')] for truncated normal: exp(mu+s^2/2)*[Phi((zb-mu-s^2)/s)-Phi((-zb-mu-s^2)/s)]/Z
    return np.exp(mu+s*s/2)*(norm.cdf((zb-mu-s*s)/s)-norm.cdf((-zb-mu-s*s)/s))/Z/SC
xs=np.linspace(1,1,1)
def Q(r):          # sup over laws on [alpha, r*alpha] of E g^p/(E g)^p  (chord bound, maximised over the mean)
    x=np.linspace(1,r,200001); return np.max((1+(r**p-1)*(x-1)/(r-1))/x**p) if r>1 else 1.0
def run(rho):
    Ebar=Ez_e(zb,rho)              # sup_z E_z e' (E_z e' increasing in z by FOSD)
    C=0.0
    for it in range(2000):         # C^{n+1} = F(C^n) from C^0 = 0 (monotone; converges to the least fixed point or diverges)
        r=((clo+w*(ehi-elo)+2*zb*C)/clo)**g
        k=rho*(be*R)**(-1/g)*Q(r)
        Cn=k*(w*Ebar+C)
        if Cn>1e3: return None
        if abs(Cn-C)<1e-12: break
        C=Cn
    r=((clo+w*(ehi-elo)+2*zb*C)/clo)**g; k=rho*(be*R)**(-1/g)*Q(r)
    cps=k*(w*Ez_e(zz,rho)+C)                 # bound on c*'(z)
    marg=w*e(zz)-cps                          # w e'(z) - bound   (e' = e)
    return C,Q(r),k,marg.min(),zz[marg.argmin()],(marg/R).min(),(marg/(R*e(zz))).min()
for rho in [0.05,0.1,0.15,0.2,0.22,0.25,0.3]:
    o=run(rho)
    if o is None: print(f"rho={rho}: C recursion diverges"); continue
    C,Qr,k,m,zm,sz,se=o
    print(f"rho={rho:.3f}: Cbar={C:.4f} Q={Qr:.4f} kappa={k:.4f} min[w e - c*'bound]={m:+.4f} at z={zm:+.3f} s_T z-units={sz:+.4f} e-units={se:+.4f}")
lo,hi=0.0,0.5
for _ in range(30):
    mid=(lo+hi)/2; o=run(mid)
    if o is not None and o[3]>0: lo=mid
    else: hi=mid
print(f"rho_T (sharpened lemma, float) = {lo:.4f}")
