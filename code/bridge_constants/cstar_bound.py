"""The constant c_* of the rate proposition for the row-renormalized Tauchen(n) chains of the bridge theorem,
uniform over m in [M_LO, M_HI] (part (B4)). Interval arithmetic (mpmath.iv) for the constant formulas; m_inf is located
in floating point (row-renormalized Tauchen with n = 2001, power iteration), and the bound is taken over an interval
of m containing it.

Run from the repository root:  python3 -I -B code/bridge_constants/cstar_bound.py
Needs: numpy, mpmath.  Run time: a few seconds.  Saved output: code/outputs/cstar_bound.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, math
from mpmath import iv, mpf
iv.dps=30
# --- floating-point location of m_inf (row-renormalized Tauchen, n=2001, power iteration) ---
rho,sd,zb=0.9,0.2,0.6; s=sd*math.sqrt(1-rho**2); n=2001; z=np.linspace(-zb,zb,n); h=z[1]-z[0]
from math import erf
Phi=np.vectorize(lambda x:0.5*(1+erf(x/math.sqrt(2))))
up=Phi((z[None,:]+h/2-rho*z[:,None])/s); lo=Phi((z[None,:]-h/2-rho*z[:,None])/s)
P=up-lo; P/=P.sum(1,keepdims=True)
pi=np.ones(n)/n
for _ in range(3000): pi=pi@P
m_float=float(pi@np.exp(z)); print('m_n (n=2001, float) =',m_float)
M_LO,M_HI=mpf('1.00'),mpf('1.04')
# --- calibration ---
beta=iv.mpf('0.96'); R=iv.mpf('0.99')/iv.mpf('0.96'); w=iv.mpf(1); g=iv.mpf(2); b=0
d0=iv.mpf('1e-4')
m=iv.mpf([M_LO,M_HI])
elo=iv.exp(iv.mpf('-0.6'))/m; ehi=iv.exp(iv.mpf('0.6'))/m
def hi(x): return iv.mpf(x.b)
def lo(x): return iv.mpf(x.a)
# conservative: c_lo smallest (m=M_HI), e_hi largest (m=M_LO)
elo_w=lo(elo); ehi_w=hi(ehi)
Rmax=R+d0; Rmin=R-d0; wmax=w+d0; wmin=w-d0
theta=beta*Rmax
Amin=Rmin*(beta*Rmin)**(-1/g)
kU=1-1/Amin; lamU=Rmax*(1-kU)
clo=wmin*elo_w            # b=0: Y=(R-1)b+we
SU=wmax*ehi_w-clo
abarU=SU/(1-lamU)+1
Cm=abarU+ehi_w
chi=Rmax*abarU+wmax*ehi_w
r0=clo/(2*Rmax)
upp=g*(clo/2)**(-g-1)     # |u''|max
L1=upp*Rmax
up_half=(clo/2)**(-g)     # u'(c_lo/2)
L=max(hi(beta*up_half),hi((beta*Rmax*L1+upp)*Cm))
M=L*(1+1/theta)*chi**(g+1)/g+Cm
Minf=M/(1-theta); C1=Minf/(1-lamU)
Lc=Rmax+lamU+Minf+Cm; Cl=Rmax+Cm
# steady-state quantities
clo_ss=w*elo_w; Yhi=w*ehi_w
cstar_max=(beta*R)**(-1/g)*Yhi
smin=1/(1+beta*R**2*(cstar_max/clo_ss)**(g+1))
c0flat=R*smin
kTheta=g*cstar_max**(-g-1)
LTheta=upp*Cl+beta*clo**(-g)+beta*Rmax*upp*Lc
cs1=(C1+1)/c0flat; cs2=(C1+2)*LTheta/(R*kTheta)
for k,v in [('theta',theta),('lamU',lamU),('clo',clo),('abarU',abarU),('Cm',Cm),('chi',chi),('r0',r0),('L',L),('M',M),('Minf',Minf),('C1',C1),('smin',smin),('kTheta',kTheta),('LTheta',LTheta),('cs1',cs1),('cs2',cs2)]:
    print(k, iv.nstr(v,8))
print('check 2*Cm*d0<=r0:', hi(2*Cm*d0)<lo(r0), ' theta<1:',hi(theta)<1,' lamU<1:',hi(lamU)<1)
print('c_* upper bound:', iv.nstr(max(hi(cs1),hi(cs2)),6))
