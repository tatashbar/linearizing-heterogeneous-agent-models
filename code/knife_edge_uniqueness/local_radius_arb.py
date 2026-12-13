"""Ball-arithmetic evaluation of the local-uniqueness constant quoted in the remark on local results at the knife
edge (theta = 0.7, sup-ball 1e-4, shock box 5e-5). It checks ARITHMETIC ONLY: given the formulas of the local
argument, which the text states without proof (Hardy-weight lemma, difference lemma, decay and uniqueness steps), the
five rational inputs that the program takes as given (s = 19/7, a1 = 66785/12348, rho = 5/14, c0 = 361/63,
c1 = 4465/882) and the two maps phi and om that it defines, the box suprema, the box invariance, the decay condition
and the final combination are evaluated in 120-bit Arb ball arithmetic (python-flint), with exact rational
derivatives from sympy. It prints a rigorous lower bound for eps_0 (about 5.3739e-7) under those givens; the lemmas
behind the formulas are not proved and are not checked here. The radius rbar is a fixed rational input.

Run from the repository root:  python3 -I -B code/knife_edge_uniqueness/local_radius_arb.py
Needs: sympy, python-flint.  Saved output: code/outputs/local_radius_arb.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sympy as sp
from sympy.printing.pycode import PythonCodePrinter
from flint import arb, ctx
ctx.prec=120
be=sp.Rational(9,10); yH=sp.Rational(3,2); yL=sp.Rational(1,2); Bs=sp.Rational(9,38); Rb=1/be
r0,r1,xm,x0,xp,zm,z0,zp=sp.symbols('r0 r1 xm x0 xp zm z0 zp')
cH=(Rb+r0)*(xm-Bs)+yH-Bs+2*z0+x0
phi=(Bs+yL-xp)/(be*cH-Bs+2*z0+x0)-Rb
cL=(Rb+r0)*(Bs-2*zm-xm)+Bs+yL-x0
cH1=(Rb+r1)*(x0-Bs)+yH-Bs+2*zp+xp
om=1/cL-be*(Rb+r1)/cH1
Vp=[r0,xm,x0,xp,z0]; Vo=[r0,r1,xm,x0,xp,zm,zp]
ss={v:0 for v in Vo+[z0]}
assert sp.simplify(phi.subs(ss))==0 and sp.simplify(om.subs(ss))==0
hb={v:sp.nsimplify(sp.diff(om,v).subs(ss)) for v in Vo}
class P(PythonCodePrinter):
    def _print_Rational(self,e): return "(arb(%d)/arb(%d))"%(e.p,e.q)
    def _print_Integer(self,e): return "arb(%d)"%e.p
def L(expr,vars): return sp.lambdify(vars,expr,modules=[{'arb':arb}],printer=P)
def sup(expr,vars,box):
    v=L(expr,vars)(*[box[s] for s in vars]); return arb(abs(v).upper())
def U(*a):
    r=a[0]
    for b in a[1:]: r=r.union(b)
    return r
# kappa_H(theta) of the Hardy-weight lemma, as a ball
s_=arb(19)/7; a1=arb(66785)/12348; rho=arb(5)/14; c0=arb(361)/63; c1=arb(4465)/882
A=s_*(1+rho)*(1+rho**2)+a1*(1-rho); Bq=2*s_*rho*(1+rho)
p=((A+Bq).sqrt()+(A-Bq).sqrt())/2; q=((A+Bq).sqrt()-(A-Bq).sqrt())/2
kap=(2*(1+rho)).sqrt()
h=lambda z:(1+z)*(p-q*z)/(kap*(1-rho*z))
h0=h(arb(0)); hr=h(rho); Uc=c1/(2*rho*hr); u1=(s_/2)/h0+Uc*rho
nu=u1**2+Uc**2*rho**4/(1-rho**2); m0=c0-nu
oinv=kap*(1+rho)/(p+q)
def kappaH(th):
    mx=U(arb(2),2*nu/m0)
    return 1/(1/m0+th/(1-th)**2*oinv**2*mx)
th=arb(7)/10; dx=arb(1)/10**4; dz=dx/2
# rbar: fixed-point iteration, done in balls; the final rbar is rounded to a rational and fixed
rbar=arb(34)*(arb(68)*dx/10+arb(68)*dz/10)/6
def consts(rbar):
    box={r0:arb(0,rbar),r1:arb(0,rbar),xm:arb(0,dx),x0:arb(0,dx),xp:arb(0,dx),zm:arb(0,dz),z0:arb(0,dz),zp:arb(0,dz)}
    G={v:sup(sp.diff(phi,v),Vp,box) for v in Vp}
    Hp={v:sum((sup(sp.diff(phi,v,w),Vp,box) for w in Vp),arb(0)) for v in Vp}
    Om={v:sup(sp.diff(om,v),Vo,box) for v in Vo}
    Ho={v:sum((sup(sp.diff(om,v,w),Vo,box) for w in Vo),arb(0)) for v in Vo}
    den=[L(e,Vo+[z0])(*[box[s] for s in Vo+[z0]]) for e in (cH,cL,cH1,be*cH-Bs+2*z0+x0)]
    return G,Hp,Om,Ho,den
for _ in range(3):
    G,Hp,Om,Ho,den=consts(rbar)
    need=(G[xm]+G[x0]+G[xp])*dx+G[z0]*dz
    rbar=arb((arb(102)/100*need/(1-G[r0])).upper())
rbar=arb(int((rbar*10**9).upper().floor().unique_fmpz())+1)/10**9
print("rbar (fixed rational) =",rbar.str(12))
G,Hp,Om,Ho,den=consts(rbar)
print("denominators on box: lower bounds", [d.lower().str(6) for d in den], "all > 0:", all(d>0 for d in den))
ga=G[r0]; Gm,G0,Gp=G[xm],G[x0],G[xp]; Lz=G[z0]
inv=(ga*rbar+(Gm+G0+Gp)*dx+Lz*dz)<=rbar
eb=U(rbar,dx,dz)
k0=abs(arb(hb[r0].p)/hb[r0].q); k1=abs(arb(hb[r1].p)/hb[r1].q)
Gpsi=Gm/th**2+G0/th+Gp; Hpsi=Hp[xm]/th**2+Hp[x0]/th+Hp[xp]
Cinf=(Ho[r0]+Ho[r1])*Gpsi/(1-ga/th)+Ho[xm]/th+Ho[x0]+Ho[xp]+(k0+k1)*(Hp[r0]*Gpsi/(th*(1-ga/th))+Hpsi)/(1-rho/th)
decay_ok=(eb*Cinf<c0) and (ga<th)
Rh=Lz/(th-ga); Qh=Om[r0]*Rh+Om[r1]*th*Rh+Om[zm]/th+Om[zp]*th
Ax=Qh/(c0-eb*Cinf); Ar=(Ax*(Gm/th+G0+Gp*th)+Lz)/(th-ga); Ah=U(Ar,Ax,arb(1))/th
s=th.sqrt()
Gw=Gm*s+G0+Gp/s; Pw=s*Gw/(1-ga*s)
F=Hp[r0]*Pw+Hp[xm]*s+Hp[x0]+Hp[xp]/s
CE=Ho[r0]*Pw+Ho[r1]*Pw/s+Ho[xm]*s+Ho[x0]+Ho[xp]/s+(k0/s+k1)*F/(1-rho/s)
kH=kappaH(th)
print("gamma =",ga.str(8)," box invariance:",inv," eb*Cinf =",(eb*Cinf).str(8),"< c0 =",c0.str(8),":",decay_ok)
print("kappa_H(0.7) in",kH.str(10)," Ahat in",Ah.str(10)," C_E in",CE.str(10))
ratio=kH/(Ah*CE)
eps0_lo=ratio.lower() if (inv and decay_ok) else arb(0)
eps0_lo=eps0_lo if eps0_lo<dz else dz
print("eps0 = min(dz, kappa_H/(Ahat*C_E)): ball for the ratio",ratio.str(10))
print("RIGOROUS LOWER BOUND eps0 >=",arb(eps0_lo).str(10))
print("5.37e-7 <= eps0:", arb("5.37e-7")<=arb(eps0_lo))
