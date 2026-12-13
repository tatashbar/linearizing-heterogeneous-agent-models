"""Exact derivation of the closed forms of the laboratory (theorem on the error constant on the constructed
branch, and its corollary with the laboratory values).

Sympy, rational arithmetic, no floating point. The closed forms (B*, the rate rho(B), the linear branch at B*, the
constants g_1, g_2, kappa_c, Lambda, c, the thresholds of condition (D)) are derived from the model equations
(budget, Euler equations, market clearing) and compared with the formulas stated in the text; each identity
prints 0. One line prints a floating-point comparison with the solver of laboratory/branch_float_check.py.

Run from the repository root:  python3 -I -B code/laboratory/exact_constants.py
Needs: sympy.  Run time: under a minute.  Saved output: code/outputs/exact_constants.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sympy as sp
b,yH,yL,B,eps=sp.symbols('beta y_H y_L B epsilon',positive=True)
LAB={b:sp.Rational(9,10),yH:sp.Rational(3,2),yL:sp.Rational(1,2)}
def S(e): return sp.factor(sp.simplify(e))
# ---- primitives
w   = lambda R,Rp,BB=B: yH-R*BB+(yL+BB)/Rp                            # H two-period wealth
sH  = lambda R,Rp,BB=B: (b*yH-b*R*BB+(1+b)*BB-(yL+BB)/Rp)/(1+b)       # H saving at a=0, next L constrained
k   = lambda R,Rp,BB=B: sH(R,Rp,BB)/2
Bs  = (yH-yL)/(2*(1+1/b)); cbar=(yH+yL)/2
print("B* =",S(Bs),"| lab:",Bs.subs(LAB))
# ---- steady state f(R;B)=0  (beta R (y_H-(1+R)B) = y_L+(1+R)B)
R=sp.symbols('R',positive=True)
f=b*R*(yH-(1+R)*B)-(yL+(1+R)*B)
print("check f(1/b;B*)=0:",S(f.subs({R:1/b,B:Bs})), "| s_H(Rss,Rss)=2B at ss:",S((sH(R,R)-2*B).subs(B,sp.solve(f,B)[0])))
rstar=1+yL/Bs
# ---- rate: rho(B)=1-beta R_ss(B); dR_ss/dB at B* via IFT, exact; second order too
dRdB=-sp.diff(f,B)/sp.diff(f,R); d2=None
Rss1=S(dRdB.subs({R:1/b,B:Bs}))
c_rate=S(b*Rss1)          # rho ~ c (B*-B)
# second derivative of R_ss(B) at B*
F_R,F_B=sp.diff(f,R),sp.diff(f,B)
F_RR,F_RB,F_BB=sp.diff(f,R,2),sp.diff(f,R,B),sp.diff(f,B,2)
Rpp=-(F_RR*Rss1**2+2*F_RB*Rss1+F_BB)/F_R
Rss2=S(Rpp.subs({R:1/b,B:Bs}))
c2=S(-b*Rss2/2)           # rho = c (B*-B) + c2 (B*-B)^2 + ...   (rho(B)=1-b R(B), B*-B=:h, R(B*-h)=1/b - R' h + R''h^2/2)
print("c (rho ~ c(B*-B)) =",c_rate,"| lab:",c_rate.subs(LAB)," | text formula 2(1+1/b)/(B*(r*-1/b)):",S(2*(1+1/b)/(Bs*(rstar-1/b))-c_rate))
print("c2 =",c2,"| lab:",c2.subs(LAB))
# ---- at B*: linear C-branch
at={B:Bs}
Rb=1/b
ap = S(sp.diff(k(Rb,R),R).subs(R,Rb)*2)       # a' := d s_H/dR' = (y_L+B)/((1+b)R^2)
bp = S(-sp.diff(k(R,Rb),R).subs(R,Rb)*2)      # b' := -d s_H/dR = bB/(1+b)
rhoW=S((bp/ap).subs(at))
print("a' =",S(ap.subs(at)),"| b' =",S(bp.subs(at)),"| rho_W =",rhoW,"| lab:",[S(v.subs(at).subs(LAB)) for v in (ap,bp,rhoW)])
# C path: k(R0,R1)=B-eps, k(Rt,Rt+1)=B -> dR1 = -1/(dk/dR') = -2/a', dR_{t+1}=rho_W dR_t
Dp1=S((-2/ap).subs(at)); Dp=lambda t: Dp1*rhoW**(t-1)
# margins M_t = w(R_{t+2},R_{t+3}) - b^2 R_{t+1} R_{t+2} w(R_t,R_{t+1}), R_0=1/b, W_{-1}=W_ss
e=sp.symbols('e')
Rp=lambda t: Rb + (0 if t<=0 else e*Dp(t))      # first-order C path
def Mlin(t):
    Wt = w(Rb,Rb) if t==-1 else w(Rp(t),Rp(t+1))
    Mt = w(Rp(t+2),Rp(t+3)) - b**2*Rp(t+1)*Rp(t+2)*Wt
    return S(sp.diff(Mt.subs(at),e).subs(e,0))
dM={t:Mlin(t) for t in (-1,0,1,2,3)}
wstar=S(w(Rb,Rb).subs(at))
print("w* =",wstar,"| lab:",wstar.subs(LAB))
for t in dM: print(f"dM*_{t} =",dM[t],"| lab:",dM[t].subs(LAB))
# ---- U0 system at B*, implicit differentiation
x,R1,R2=sp.symbols('x R1 R2')
tau=lambda RR: (RR-1)*B
U1=(sH(Rb,R1)+x)/2+eps-B
phiH1=b*(R1*x+yH-tau(R1))/(1+b)-(yL-tau(R2))/((1+b)*R2)
U2=phiH1/2-B
c0=2*B*Rb+yL-tau(Rb)-x; c1=(R1*x+w(R1,R2))/(1+b)
U3=c1-b*R1*c0
Fv=sp.Matrix([U1,U2,U3]).subs(at); vars_=[x,R1,R2]; pt={x:0,R1:Rb,R2:Rb,eps:0}
print("U0 residual at base:",[S(v.subs(pt)) for v in Fv])
J=Fv.jacobian(vars_).subs(pt); Je=Fv.diff(eps).subs(pt)
sol=-(J.LUsolve(Je)); dx,Dm1,Dm2=[S(v) for v in sol]
print("det J =",S(J.det()),"| dx/deps =",dx,"| D-_1 =",Dm1,"| D-_2 =",Dm2)
gap1=S(Dm1-Dp(1)); gap2=S(Dm2-Dp(2))
print("D-_1-D+_1 =",gap1,"| D-_2-D+_2 =",gap2)
L={kk:S(v.subs(LAB)) for kk,v in dict(Dp1=Dp(1),Dp2=Dp(2),Dm1=Dm1,Dm2=Dm2,gap1=gap1,gap2=gap2,dx=dx).items()}
print("lab:",L)
# t*: |gap_t| for t>=2 is rho_W^{t-2}|gap2| <= |gap2|; compare gap1 vs |gap2|
cmp=S(gap1-sp.Abs(gap2).subs(LAB)) if False else None
print("lab gap1 - |gap2| =",S(L['gap1']-abs(L['gap2'])))
# general sign of gap1 - gap2 (both >0?)
print("gap1 - gap2 (general) =",S(gap1-gap2))
Delta=L['gap1']; kap=S((2*wstar/dM[-1]).subs(LAB)); Lam=S(Delta/(4*kap))
print("Delta* =",Delta,"=",sp.N(Delta,20),"| kappa_c =",kap,"=",sp.N(kap,20),"| Delta*/(4 kappa_c) =",Lam,"=",sp.N(Lam,20))
print("general kappa_c =",S(2*wstar/dM[-1]),"\n general Lambda (if t*=1) =",S(gap1*dM[-1]/(8*wstar)))
print("lab: Lambda/c (coefficient of 1/(B*-B)) =",S(Lam/c_rate.subs(LAB)),"=",sp.N(Lam/c_rate.subs(LAB),15))
# (D): check the closed forms stated in the text and the identity
r_=sp.symbols('r',positive=True)
p0=4*b*(1+b)**2*r_**2+4*b**2*(1+b)*r_+(b**3-2*b-2)
p1=8*(1+b)**3*r_**3+4*(1+b)**2*(3*b+2)*r_**2+2*(1+b)*(3*b**2+4*b-2)*r_+(b**3+2*b**2-2*b-2)
print("identity b p1 - (2(1+b)r+b+2)p0 - 4(1+b)(1+r) =",sp.expand(b*p1-(2*(1+b)*r_+b+2)*p0-4*(1+b)*(1+r_)))
d_=yH-yL
D0=S((dM[-1]-dM[0]).subs(yH,yL+d_)); 
num0=S(D0*b*(b*(yH-yL)+2*b*yL+2*yL)**2/(2*(1+b)))
print("(dM-1 - dM0)*b*(..)^2/(2(1+b)) - d^2 p0(yL/d) =",S(num0-((yH-yL)**2*p0.subs(r_,yL/(yH-yL)))))
D1=S(dM[-1]-dM[1]); num1=S(D1*b*(b*(yH-yL)+2*b*yL+2*yL)**3/(2*(1+b)**2))
print("(dM-1 - dM1)*b*(..)^3/(2(1+b)^2) - d^3 p1(yL/d) =",S(num1-((yH-yL)**3*p1.subs(r_,yL/(yH-yL)))))
print("lab r=1/2: p0 =",p0.subs({b:sp.Rational(9,10),r_:sp.Rational(1,2)}),"; y0(beta) =",S((sp.sqrt(2*b*(1+b))-b**2)/(2*b*(1+b))).subs(LAB))
# compare with the closed forms printed in the text
kx=b*(Bs+b*cbar)/(1+b)
chk=dict(Dm1=S(Dm1-(-2/(ap.subs(at)+kx))), Dm2=S(Dm2-2*(2*b*yL+yH+yL)/(b**2*(yH+yL)*(b*yH+b*yL+2*yL))),
 gap1=S(gap1-2*kx/(ap.subs(at)*(ap.subs(at)+kx))), dx=S(dx-kx*Dm1),
 Q=S((dM[1]/Dp1) - (-(1+rhoW)*b*(yH-yL)**2/(b*yH+b*yL+2*yL))) ,
 dMm1=S(dM[-1]-(2/ap.subs(at))*((Bs+b*wstar)+b**2*(yL+Bs)*rhoW)), detJ=None)
print("differences vs the formulas of the text (0 = agree):",chk)

# ---- structural identities
Y=yH+yL
print("IDENTITY kappa_c*(D-_1-D+_1) - 1/beta =",S(2*wstar/dM[-1]*gap1-1/b))
print("IDENTITY Lambda_1 - beta*gap1^2/4 =",S(gap1*dM[-1]/(8*wstar)-b*gap1**2/4))
print("Lambda_1 as square: sqrt(beta^3 Lambda_1) =",S(sp.sqrt(b**3*gap1*dM[-1]/(8*wstar))))
rr=sp.symbols('r',positive=True); dd=sp.symbols('d',positive=True)
sgn=S((gap1-gap2)*(b**2*Y*(b*Y+2*yL)**2)/(2*(b*Y+2*yH)))
print("sign factor of gap1-gap2:",sgn," | in r=y_L/d:",S(sgn.subs({yL:rr*dd,yH:(1+rr)*dd})/dd))
y1=(1+b-b**2)/(2*b*(1+b)); y0=(sp.sqrt(2*b*(1+b))-b**2)/(2*b*(1+b))
print("y1(beta) =",y1,"| lab y1 =",y1.subs(LAB),"| y1 - y0 numerator check: (1+b)^2-2b(1+b) =",S((1+b)**2-2*b*(1+b)))
print("gap2>0 always: numerator factors",sp.factor_list(sp.numer(gap2)))
print("(W0*) y_L > (1/b-1)B*  <=> ",S(yL-(1/b-1)*Bs),"> 0 ; lab:",(yL-(1/b-1)*Bs).subs(LAB))
print("Lambda/c general =",S(b*gap1**2/4/c_rate))
print("cross-check vs the two-cohort solver of branch_float_check.py (Part 2: D+=(-6.363,-2.272), D-=(-2.346,1.279), x/|eps|=1.2632): ",[sp.N(v,6) for v in (L['Dp1'],L['Dp2'],L['Dm1'],L['Dm2'],-L['dx'])])
# ---- exact rho identity, re-derived
fB=f; fstar=f.subs(B,Bs)
print("f(R;B) - f(R;B*) - (B*-B)(1+R)(1+bR) =",S(fB-fstar-(Bs-B)*(1+R)*(1+b*R)))
print("f(R;B*) + b B*(R-1/b)(R-r*) =",S(fstar+b*Bs*(R-1/b)*(R-rstar)))
print("r* =",S(rstar),"| lab:",rstar.subs(LAB),"| r*-1/b =",S(rstar-1/b))
print("lim (1+R)(1+bR)/(B*(r*-R)) at R=1/b equals c:",S(((1+R)*(1+b*R)/(Bs*(rstar-R))).subs(R,1/b)*b-c_rate*b) if False else S(((1+R)*(1+b*R)/(Bs*(rstar-R))).subs(R,1/b)-c_rate))
