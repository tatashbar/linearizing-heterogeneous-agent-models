"""Exact verification of the strict inequalities and identities used by the proof of the laboratory
theorem (error constant on the constructed branch) and of its corollary.

Exact arithmetic only; no floats are used in any check.
Part A: symbolic in (beta, y_H, y_L): every strict inequality and identity that the proof uses. A sign check exhibits
the expression as (positive constant) x a product of factors that are positive under (W0*) (y_H > y_L > 0,
0 < beta < 1, beta Y - y_H + 3 y_L > 0), verified by sympy factor and per-factor positivity.
Part B: an exact-rational route at the laboratory values only, through the full linearized budget/Euler/market
system (laboratory/linearized_lcp.py, python-flint fmpq): D+, D-, Delta*, kappa_c and Lambda are recomputed from the
LCP formulation (different equations and code). One test checks that the imported module is the shipped file
(md5 prefix).
Each check prints PASS or FAIL; the last line says whether every check passed.

Run from the repository root:  python3 -I -B code/laboratory/verify_constants.py
Needs: sympy, python-flint.  Run time: under a minute.  Saved output: code/outputs/verify_constants.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sympy as sp
ok=True
ncheck=0
def check(name,cond):
    global ok,ncheck; ncheck+=1; ok&=bool(cond); print(("PASS " if cond else "FAIL ")+name)
b,yL,d,B,eps,R=sp.symbols('beta y_L d B epsilon R',positive=True)   # y_H = y_L + d, d>0
yH=yL+d; Y=yH+yL
LAB={b:sp.Rational(9,10),yL:sp.Rational(1,2),d:1}
S=lambda e: sp.factor(sp.simplify(e))
def uncond_pos(expr):
    """True iff expr>0 for all beta in (0,1) and y_L,d>0 (no (W0*)). Test: after beta=1/(1+u), y_L=v, d=w (u,v,w>0),
    numer and denom are polynomials with all coefficients strictly the same sign."""
    u,v,w=sp.symbols('u v w',positive=True)
    e=sp.together(sp.factor(sp.together(expr.subs({b:1/(1+u),yL:v,d:w}))))
    n,dn=sp.fraction(e)
    def sgn(p):
        cs=sp.Poly(sp.expand(p),u,v,w).coeffs()
        if not cs: return 0
        if all(c>0 for c in cs): return 1
        if all(c<0 for c in cs): return -1
        return 0
    sn,sd=sgn(n),sgn(dn)
    return sn!=0 and sd!=0 and sn*sd>0
positive_under_W0=uncond_pos  # alias kept; the test does not use (W0*)
# ---------------- model
w  = lambda R_,Rp: yH-R_*B+(yL+B)/Rp
sH = lambda R_,Rp: (b*yH-b*R_*B+(1+b)*B-(yL+B)/Rp)/(1+b)
k  = lambda R_,Rp: sH(R_,Rp)/2
Bs = b*d/(2*(1+b)); Rb=1/b
f  = b*R*(yH-(1+R)*B)-(yL+(1+R)*B)
W0slack=S(b*Y-yH+3*yL)
print("(W0*) slack sW := beta*Y - y_H + 3y_L =",W0slack)
check("f(1/beta;B*)=0", S(f.subs({R:Rb,B:Bs}))==0)
rstar=1+yL/Bs
check("simple root: d_R f(1/beta;B*) = beta B*(r*-1/beta) = beta*sW/(2(1+beta)) > 0 under W0*",
      S(sp.diff(f,R).subs({R:Rb,B:Bs})-b*Bs*(rstar-Rb))==0 and S(b*Bs*(rstar-Rb)-b*W0slack/(2*(1+b)))==0)
# ---------------- C system at B*: h, rho_W, orbit
at={B:Bs}
Rp_=sp.symbols('Rp',positive=True)
hp = S((-sp.diff(k(R,Rp_),R)/sp.diff(k(R,Rp_),Rp_)).subs({R:Rb,Rp_:Rb}).subs(at))   # h'(1/b) by IFT on k(R,h(R))=B
rhoW=S(hp)
check("h'(R_ss)=rho_W=d/(beta*Y+2y_L) at B*", S(rhoW-d/(b*Y+2*yL))==0)
check("0<rho_W<1 (1-rho_W = (beta*Y+2y_L-d)/(..) ; numerator = beta*Y+3y_L-y_H = sW... )", S((1-rhoW)*(b*Y+2*yL)-W0slack)==0)
check("d_{R'}k>0 at base (unique solvability of the C recursion)", positive_under_W0(sp.diff(k(Rb,Rp_),Rp_).subs(Rp_,Rb).subs(at)))
ap=S(2*sp.diff(k(Rb,Rp_),Rp_).subs(Rp_,Rb).subs(at)); Dp1=S(-2/ap)
Dp=lambda t: Dp1*rhoW**(t-1)
# margins on C path (first order) and orbit function mu
e=sp.symbols('e')
def Rpath(t,D): return Rb+(0 if t<=0 else e*D(t))
def Mt(t,D,Wm1=None):
    Wt = w(Rb,Rb) if t==-1 else w(Rpath(t,D),Rpath(t+1,D))
    return w(Rpath(t+2,D),Rpath(t+3,D))-b**2*Rpath(t+1,D)*Rpath(t+2,D)*Wt
dM={t:S(sp.diff(Mt(t,Dp).subs(at),e).subs(e,0)) for t in (-1,0,1,2)}
wstar=S(w(Rb,Rb).subs(at))
for t in (-1,0,1): check(f"dM*_{t} > 0", positive_under_W0(dM[t]))
check("dM*_2 = rho_W dM*_1 (< dM*_1)", S(dM[2]-rhoW*dM[1])==0)
Qs=S(dM[1]/Dp1); check("Q* := mu'(1/beta) = dM*_1/D+_1 < 0", positive_under_W0(-Qs))
check("M_ss identity: W_ss(1-(beta R)^2) = W_ss rho(2-rho) with rho=1-beta R", S((1-(b*R)**2)-(1-b*R)*(2-(1-b*R)))==0)
check("w* = (1+beta)Y/2 > 0", S(wstar-(1+b)*Y/2)==0)
# (D)
r=sp.symbols('r',positive=True)
p0=4*b*(1+b)**2*r**2+4*b**2*(1+b)*r+(b**3-2*b-2)
p1=8*(1+b)**3*r**3+4*(1+b)**2*(3*b+2)*r**2+2*(1+b)*(3*b**2+4*b-2)*r+(b**3+2*b**2-2*b-2)
check("dM-1 - dM0 = 2(1+b) d^2 p0(r)/(b(bY+2yL)^2)", S(dM[-1]-dM[0]-2*(1+b)*d**2*p0.subs(r,yL/d)/(b*(b*Y+2*yL)**2))==0)
check("dM-1 - dM1 = 2(1+b)^2 d^3 p1(r)/(b(bY+2yL)^3)", S(dM[-1]-dM[1]-2*(1+b)**2*d**3*p1.subs(r,yL/d)/(b*(b*Y+2*yL)**3))==0)
check("identity b p1 = (2(1+b)r+b+2)p0 + 4(1+b)(1+r)", sp.expand(b*p1-(2*(1+b)*r+b+2)*p0-4*(1+b)*(1+r))==0)
# ---------------- U0 system at B*
x,R1,R2=sp.symbols('x R1 R2')
tau=lambda RR:(RR-1)*B
U1=(sH(Rb,R1)+x)/2+eps-B
U2=(b*(R1*x+yH-tau(R1))/(1+b)-(yL-tau(R2))/((1+b)*R2))/2-B
c0=2*B*Rb+yL-tau(Rb)-x; c1=(R1*x+w(R1,R2))/(1+b); U3=c1-b*R1*c0
F=sp.Matrix([U1,U2,U3]).subs(at); V=[x,R1,R2]; base={x:0,R1:Rb,R2:Rb,eps:0}
check("U0 base point solves", all(S(v.subs(base))==0 for v in F))
J=F.jacobian(V).subs(base); detJ=S(J.det())
check("S5: det J != 0 (never vanishes for beta in (0,1), y_L,d>0; sign unused, depends on normalisation)", S(detJ)!=0 and (uncond_pos(detJ) or uncond_pos(-detJ)))
sol=-(J.LUsolve(F.diff(eps).subs(base))); dx,Dm1,Dm2=[S(v) for v in sol]
check("dx/deps < 0 (x>0 for eps<eps_c)", positive_under_W0(-dx))
check("D-_2 > 0", positive_under_W0(Dm2))
# coincidence: U3 at x=0 equals M_{-1}/(1+beta) on the C equations (uses steady state at general B)
Bss=sp.solve(f,B)[0]
coin=S((U3.subs(x,0)-(w(R1,R2)-b**2*Rb*R1*w(Rb,Rb))/(1+b)).subs(at))
coinB=S(((c1-b*R1*c0).subs(x,0)-(w(R1,R2)-b**2*R*R1*w(R,R))/(1+b)).subs(Rb,R)) if False else None
# general-B coincidence with R_0=R_ss(B): c0 uses R_0; check identity on the steady-state manifold B=B(R)
c0g=2*B*R+yL-tau(R); c1g=w(R1,R2)/(1+b)
coin_g=S((c1g-b*R1*c0g-(w(R1,R2)-b**2*R*R1*w(R,R))/(1+b)).subs(B,Bss))
check("coincidence (U3 at x=0) == M_{-1}/(1+beta), on the steady-state manifold (all B)", coin_g==0)
# U0 margins: cohort L at 1 (M_0) and deviating cohort as L at 2 (M_1), derivatives at (0,B*)
DmU=lambda t: Dm1 if t==1 else Dm2*rhoW**(t-2)
RU=lambda t: Rb+(0 if t<=0 else e*DmU(t))
xe=e*dx
M0U=w(RU(2),RU(3))-b**2*RU(1)*RU(2)*w(Rb,RU(1))
M1U=w(RU(3),RU(4))-b**2*RU(2)*RU(3)*(RU(1)*xe+w(RU(1),RU(2)))
dM0U=S(sp.diff(M0U.subs(at),e).subs(e,0)); dM1U=S(sp.diff(M1U.subs(at),e).subs(e,0))
check("U0: dM_0/deps = -2(1-b^2)d/(b(bY+2yL)) < 0", S(dM0U+2*(1-b**2)*d/(b*(b*Y+2*yL)))==0 and positive_under_W0(-dM0U))
check("U0: dM_1/deps = -2(1+b)d(2b yL+Y)/(b(bY+2yL)^2) < 0", S(dM1U+2*(1+b)*d*(2*b*yL+Y)/(b*(b*Y+2*yL)**2))==0 and positive_under_W0(-dM1U))
# H savings at base = 2B*>0
# Written-out U0 margins (). The deviating cohort (L at 0, H at 1) carries assets x, so its date-1 wealth is R_1 x + w(R_1,R_2).
#   M^{U0}_0 = w(R_2,R_3) - beta^2 R_1 R_2 w(R_0,R_1)          (cohort L at 1; started with a=0)
#   M^{U0}_1 = w(R_3,R_4) - beta^2 R_2 R_3 (R_1 x + w(R_1,R_2)) (deviating cohort as L at 2)
M1_extra=-b**2*RU(2)*RU(3)*RU(1)*xe
# CONSISTENCY PRINT (definitional, not a test, ): M1U was *defined* above with the R_1 x term, so this identity holds by construction.
_cons=S(M1U-(w(RU(3),RU(4))-b**2*RU(2)*RU(3)*w(RU(1),RU(2)))-M1_extra)==0
print(("CONSISTENCY PRINT (definitional; not counted as a test): U0 margin M^{U0}_1 carries the extra term -beta^2 R2 R3 R1 x -> "+("consistent" if _cons else "INCONSISTENT")))
ok&=bool(_cons)
check("H saving at base s_H(1/b,1/b)=2B*", S(sH(Rb,Rb).subs(at)-2*Bs)==0)
# gaps, t*, kappa_c, Lambda
g1=S(Dm1-Dp(1)); g2=S(Dm2-Dp(2))
check("g1>0", positive_under_W0(g1)); check("g2>0", positive_under_W0(g2))
check("t>=2: D-_t - D+_t = rho_W^(t-2) g2", S((Dm2*rhoW-Dp(3))-rhoW*g2)==0)
Pst=S((g1-g2)*b**2*Y*(b*Y+2*yL)**2/(2*(b*Y+2*yH)))
check("g1-g2 = 2(bY+2yH) d [2b(1+b)r + b^2 - b - 1] / (b^2 Y (bY+2yL)^2)", S(Pst-d*(2*b*(1+b)*(yL/d)+b**2-b-1))==0)
kap=S(2*wstar/dM[-1])
check("kappa_c * g1 = 1/beta", S(kap*g1-1/b)==0)
check("kappa_c = beta Y (bY+2yL)/(2(1+b)(bY+2yH))", S(kap-b*Y*(b*Y+2*yL)/(2*(1+b)*(b*Y+2*yH)))==0)
Lam1=S(g1/(4*kap)); check("Lambda (t*=1) = beta g1^2/4", S(Lam1-b*g1**2/4)==0)
# rate
cR=S(4*(1+b)**2/(b*W0slack))
Rss1=S((-sp.diff(f,B)/sp.diff(f,R)).subs({R:Rb,B:Bs}))
check("rho ~ c(B*-B), c = beta R_ss'(B*) = 4(1+b)^2/(b sW)", S(b*Rss1-cR)==0)
check("exact identity f(R;B)=f(R;B*)+(B*-B)(1+R)(1+bR)", S(f-f.subs(B,Bs)-(Bs-B)*(1+R)*(1+b*R))==0)
# ---------------- which signs need (W0*) or (D)
# 0<rho_W is unconditional; rho_W<1, the simple root, and c>0 are each a positive prefactor times s_W, hence equivalent to (W0*).
# S10 is (D). All other S-inequalities are unconditional on beta in (0,1), y_L,d>0.
uncond_list=[
    ("S1", sp.diff(k(Rb,Rp_),Rp_).subs(Rp_,Rb).subs(at)),
    ("S3 dM-1", dM[-1]), ("S3 dM0", dM[0]), ("S3 dM1", dM[1]),
    ("S4 -Q*", -Qs), ("S6 -dx", -dx), ("S7 D-2", Dm2),
    ("S8 -dM0U", -dM0U), ("S8 -dM1U", -dM1U),
    ("S9 2B*", 2*Bs), ("S11 g1", g1), ("S11 g2", g2), ("0<rho_W", rhoW),
]
check("S1,S3,S4,S6,S7,S8,S9,S11 and 0<rho_W are uncond. positive for all beta in (0,1) and y_L,d>0 (no W0*)",
      all(uncond_pos(e) for _,e in uncond_list))
check("1-rho_W, d_R f(1/beta;B*), and c are each a positive prefactor times s_W, so they need (W0*); they are not uncond. positive",
      S((1-rhoW)*(b*Y+2*yL)-W0slack)==0
      and S(sp.diff(f,R).subs({R:Rb,B:Bs})-b*W0slack/(2*(1+b)))==0
      and S(cR*b*W0slack-4*(1+b)**2)==0
      and (not uncond_pos(1-rhoW)) and (not uncond_pos(cR)) and (not uncond_pos(W0slack)))
# ---------------- lab, exact

labv={n:S(v.subs(LAB)) for n,v in dict(Bs=Bs,rhoW=rhoW,Dp1=Dp1,Dm1=Dm1,Dm2=Dm2,g1=g1,g2=g2,kap=kap,Lam=Lam1,c=cR,dMm1=dM[-1],dM0=dM[0],dM1=dM[1],p0=p0.subs(r,yL/d)).items()}
print("LAB exact:",labv)
check("lab (W0*): sW>0", W0slack.subs(LAB)>0)
check("lab (D): p0(1/2)=407/125>0", labv['p0']==sp.Rational(407,125))
check("lab t*=1: g1-g2=620/1323>0", labv['g1']-labv['g2']==sp.Rational(620,1323))
check("lab Lambda = 14440/3969", labv['Lam']==sp.Rational(14440,3969))
check("lab c = 722/81", labv['c']==sp.Rational(722,81))
check("lab Lambda/c = 20/49", S(labv['Lam']/labv['c'])==sp.Rational(20,49))
# ---------------- Part B: independent route via the full linearized system (lab_lcp_p, fmpq), T=10
import hashlib, linearized_lcp
from linearized_lcp import build
_lcp_path=linearized_lcp.__file__
_lcp_md5=hashlib.md5(open(_lcp_path,'rb').read()).hexdigest()[:8]
print("Part B import path:", _os.path.relpath(_lcp_path, _os.path.join(_HERE, "..", "..")).replace(_os.sep, "/"), "md5 prefix:", _lcp_md5)
check("Part B (at the lab only): linearized_lcp.py md5 prefix is dde9443e and the import is laboratory/linearized_lcp.py",
      _lcp_md5=="dde9443e" and _lcp_path.endswith("linearized_lcp.py"))

from flint import fmpq
Dd=build(10,10)   # lab defaults
Mm,Qm,G,Gz=Dd['M'],Dd['Q'],Dd['dRdx'],Dd['dRdz']
toS=lambda q: sp.Rational(int(q.p),int(q.q))
# blow-up normalization: m_bar = lim M_ss/rho in the w-margin units of build(); compute exactly from the stationary margin
bb,yh,yl=sp.Rational(9,10),sp.Rational(3,2),sp.Rational(1,2)
BB=sp.symbols('BB'); RR=sp.symbols('RR')
Rs=sp.solve(bb*RR*(yh-(1+RR)*BB)-(yl+(1+RR)*BB),BB)[0]          # B as function of R on the ss manifold
cL=RR*Rs+Rs+yl; cH=yh-Rs-RR*Rs; wss=1/cL-bb*RR/cH                   # L margin (units of build)
mbar=S(sp.diff(wss,RR).subs(RR,1/bb)/(-bb))                         # w_ss ~ mbar * rho
check("Part B: mbar = 2 (exact)", mbar==2)
Q00,M00,G00=toS(Qm[0,0]),toS(Mm[0,0]),toS(G[0,0])
Dp_B=[toS(Gz[t,0]) for t in range(3)]
print("Part B: Q00 =",Q00," M00 =",M00," Gamma00 =",G00," dR/dz0 (rows R_1..R_3) =",Dp_B)
# z in build() is outside bond demand, the shock of the text is z_0=eps with the same sign convention:
check("Part B: dR/dz_0 equals D+ (lab): -3610/567, -9025/3969", Dp_B[0]==labv['Dp1'] and Dp_B[1]==sp.Rational(-9025,3969))
# U0 at B*: x_0 = -Q00 eps/M00 (margin of cohort L at 0 held at 0), so D- = D+ + Gamma[:,0]*(-Q00/M00)
DmB=[Dp_B[t]+toS(G[t,0])*(-Q00/M00) for t in range(2)]
check("Part B: D-_1, D-_2 reproduce -190/81, 725/567", DmB[0]==labv['Dm1'] and DmB[1]==labv['Dm2'])
check("Part B: Gamma00/M00 = -5/9", G00/M00==sp.Rational(-5,9))
kapB=mbar/Q00; LamB=(-G00/M00)*Q00**2/(4*mbar)
check("Part B: kappa_c = mbar/Q00 = 21/76", kapB==labv['kap'])
check("Part B: Lambda = |Gamma00|/M00 * Q00^2/(4 mbar) = 14440/3969", LamB==sp.Rational(14440,3969))
print("TEST COUNT:", ncheck, "(+ 1 consistency print, definitional, not counted)")
print("\nALL CHECKS PASS" if ok else "\nSOME CHECK FAILED")
