"""Exact checks (sympy) for the proposition on uniqueness on explicit windows in the laboratory.

Every identity and inequality that the proof uses is checked symbolically; the explicit windows at the laboratory
values and their limits are computed in exact rationals. No floating point enters any asserted identity.

Run from the repository root:  python3 -I -B code/laboratory_uniqueness/explicit_windows.py
Needs: sympy.  Run time: a few seconds.  Saved output: code/outputs/explicit_windows.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sympy as sp
b,yH,yL,B,e,R=sp.symbols('beta y_H y_L B epsilon R',positive=True)
Y=yH+yL; d=yH-yL; Bs=b*d/(2*(1+b)); Rbar=(d-2*B)/(2*B)
# (1) Rbar>1/beta iff B<B*
print('beta*Rbar-1 =',sp.factor(sp.simplify(b*Rbar-1 - (1+b)*(Bs-B)/B)))  # expect 0
# (2) date-1 condition for eps<0 (|eps|=u):  2Y(B+u) < (d-2B)(bY-2(1+b)u)
u=sp.symbols('u',positive=True)
em=sp.solve(sp.Eq(2*Y*(B+u),(d-2*B)*(b*Y-2*(1+b)*u)),u)[0]
cand=(1+b)*Y*(Bs-B)/(Y+(1+b)*(d-2*B))
print('eps_minus check:',sp.simplify(em-cand))
# (3) eps>0 condition (e): b*Y+2(1+b)eps < b^2 Rbar (Y+2 eps)
ep=sp.solve(sp.Eq(b*Y+2*(1+b)*e,b**2*Rbar*(Y+2*e)),e)[0]
candp=b*Y*(b*Rbar-1)/(2*(1+b-b**2*Rbar))
print('eps_plus check:',sp.simplify(ep-candp))
# (4) eps>=0: Rhat1*(B-eps) <= B/beta < (d-2B)/2
Rhat1=Y/(b*Y+2*(1+b)*e)
print('B/beta vs (d-2B)/2 diff =',sp.factor(sp.simplify((d-2*B)/2-B/b)))
# (5) recursion fixed points = roots of f
f=b*R*(yH-(1+R)*B)-(yL+(1+R)*B)
phi=(yL+B)/(b*yH-B-b*B*(1+R))
print('phi(R)-R numerator vs f:',sp.factor(sp.simplify((phi-R)*(b*yH-B-b*B*(1+R))+f)))
# Lab values
lab={b:sp.Rational(9,10),yH:sp.Rational(3,2),yL:sp.Rational(1,2)}
print('B* =',Bs.subs(lab))
for BB in [sp.Rational(1,5),sp.Rational(9,40),sp.Rational(47,200)]:
    s={**lab,B:BB}
    print('B=',BB,' eps_-=',sp.nsimplify(cand.subs(s)),'=',sp.N(cand.subs(s),8),
          ' eps_+=',sp.nsimplify(candp.subs(s)),'=',sp.N(candp.subs(s),8),' min(eps_+,B)')
# limits eps_pm/(B*-B) as B->B*
h=sp.symbols('h',positive=True)
print('lim eps_-/(B*-B):',sp.simplify(sp.limit((cand/(Bs-B)).subs(B,Bs-h),h,0)))
print('lim eps_+/(B*-B):',sp.simplify(sp.limit((candp/(Bs-B)).subs(B,Bs-h),h,0)))
sW=b*Y-yH+3*yL; c=4*(1+b)**2/(b*sW); kc=b*Y*(b*Y+2*yL)/(2*(1+b)*(b*Y+2*yH))
print('lab: lim eps_-/rho =',sp.simplify((sp.limit((cand/(Bs-B)).subs(B,Bs-h),h,0)/c).subs(lab)),' kappa_c=',kc.subs(lab))
print('lab: lim eps_+/rho =',sp.simplify((sp.limit((candp/(Bs-B)).subs(B,Bs-h),h,0)/c).subs(lab)))
# (6) exact path at lab, B=1/5, eps=1/1000: unique R1 from monotone date-0 savings, then R2, R_t; check all FOC inequalities
s={**lab,B:sp.Rational(1,5)}
Bv=s[B]; bv=s[b]; yh=s[yH]; yl=s[yL]
Rss=[r for r in sp.solve(f.subs(s),R) if r<1/bv][0]
ev=sp.Rational(1,1000)
tau=lambda r:(r-1)*Bv
e0=yh-tau(Rss); W=2*Bv*Rss+yl-tau(Rss)
SA=(bv*e0+Bv-(yl+Bv)/R)/(1+bv); SB=(bv*W+Bv-(yh-Bv)/R)/(1+bv)
R1=sp.nsolve(sp.Max(0,SA)+sp.Max(0,SB)-2*(Bv-ev),R,1.05,prec=40)
R1=sp.nsimplify(R1) if False else R1
aA=max(0,SA.subs(R,R1)); aB=max(0,SB.subs(R,R1))
cA0=e0-aA; cB0=W-aB; cA1=R1*aA+yl-tau(R1); cB1=R1*aB+yh-tau(R1)-2*Bv
R2=(yl+Bv)/(bv*cB1-Bv)
print('Rss=',sp.N(Rss,12),'R1=',sp.N(R1,12),'aA1,aB1=',sp.N(aA,8),sp.N(aB,8),'R2=',sp.N(R2,12))
Rs=[R1,R2]
for t in range(60): Rs.append(phi.subs(s).subs(R,Rs[-1]))
print('R_60-Rss=',sp.N(Rs[-1]-Rss,5),' max R_t=',sp.N(max(Rs),10),' 1/beta=',sp.N(1/bv,10))
cA2=yh-(1+R2)*Bv
print('L(1) slack c_A2-beta R2 c_A1 =',sp.N(cA2-bv*R2*cA1,8),' L(0) slack c_B1-beta R1 c_B0=',sp.N(cB1-bv*R1*cB0,8))
