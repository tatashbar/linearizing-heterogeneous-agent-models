"""Explicit local constants for the pattern exclusion of the theorem on uniform uniqueness near the knife edge,
at the laboratory values (the proposition giving its explicit local version).

Exact rational arithmetic throughout (sympy Rational). Augmented unknown u = (R1, R2, R3, b1, a2, b3, R0) with the
extra equation f(R0; B) = 0; parameters q = (eps, B - B*). All functions are polynomials, so the nonlinear remainder is
bounded exactly by the sum of absolute coefficients (|h|, |q| <= 1).
The program prints its results and writes the same lines to code/outputs/explicit_local_constants.txt.

Run from the repository root:  python3 -I -B code/knife_edge_uniqueness/explicit_local_constants.py
Needs: sympy.  Run time: a few seconds.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sympy as sp, itertools
from fractions import Fraction as Fr
be,yH,yL=sp.Rational(9,10),sp.Rational(3,2),sp.Rational(1,2)
d=yH-yL; Y=yH+yL; Bs=be*d/(2*(1+be))
h=sp.symbols('h0:7'); q=sp.symbols('q0:2')   # h = u-u*, q=(eps, B-B*)
R1,R2,R3=[1/be+h[i] for i in range(3)]; b1,a2,b3=h[3],h[4],h[5]; R0=1/be+h[6]
eps=q[0]; B=Bs+q[1]
tau=lambda R:(R-1)*B
aA1=2*(B-eps)-b1; aB2=2*B-a2; aA3=2*B-b3
cA0=yH-tau(R0)-aA1; cB0=R0*2*B+yL-tau(R0)-b1
cA1=R1*aA1+yL-tau(R1)-a2; cB1=R1*b1+yH-tau(R1)-aB2
cA2=R2*a2+yH-tau(R2)-aA3; cB2=R2*aB2+yL-tau(R2)-b3
cA3=R3*aA3+yL-tau(R3); cB3=R3*b3+yH-tau(R3)-2*B
E=[cA1-be*R1*cA0, cB2-be*R2*cB1, cA3-be*R3*cA2]
M=[cB1-be*R1*cB0, cA2-be*R2*cA1, cB3-be*R3*cB2]
f=be*R0*(yH-(1+R0)*B)-(yL+(1+R0)*B)
allv=list(h)+list(q)
def split(expr):
    P=sp.Poly(sp.expand(expr),*allv)
    lin={}; C=0
    for mon,c in P.terms():
        deg=sum(mon)
        assert deg>0 or c==0, (expr,mon,c)
        if deg==1: lin[allv[mon.index(1)]]=c
        else: C+=abs(c)
    return lin,C
def linrow(lin,vars_): return [lin.get(x,0) for x in vars_]
results=[]
out=open(_os.path.join(_HERE,'..','outputs','explicit_local_constants.txt'),'w',encoding='utf-8',newline='\n')
def P_(*a):
    s=' '.join(str(x) for x in a); print(s); out.write(s+'\n')
P_('B* =',Bs)
for S in [s for k in range(1,4) for s in itertools.combinations(range(3),k) if (1 in s or 2 in s)]:
    rows=[]; Cs=[]
    eqs=E+[f]+[M[i] if i in S else h[3+i] for i in range(3)]
    A=[];Pm=[]
    for e in eqs:
        lin,C=split(e); A.append(linrow(lin,h)); Pm.append(linrow(lin,q)); Cs.append(C)
    A=sp.Matrix(A); Pm=sp.Matrix(Pm)
    Ai=A.inv(); CN=max(Cs)
    a=max(sum(abs(x) for x in Ai.row(i)) for i in range(7))
    LL=Ai*Pm; L=max(sum(abs(x) for x in LL.row(i)) for i in range(7))
    r=min(sp.Rational(1),1/(2*a*CN)); K=max(sp.Rational(1),2*L)
    Herr=a*CN*K**2          # |h - hhat| <= Herr |q|^2
    # constraints: list of (linear form in q at hhat, error coefficient)
    cons=[]
    for i in range(3):
        if i in S:
            lf=LL.row(3+i)*(-1)   # hhat = -A^{-1}P q
            cons.append(('w%d'%i,[lf[0],lf[1]],Herr))
        else:
            lin,C=split(M[i]); lh=sp.Matrix([linrow(lin,h)]); lq=sp.Matrix([linrow(lin,q)])
            lf=lh*(-LL)+lq
            cons.append(('M%d'%i,[lf[0],lf[1]],sum(abs(x) for x in lh)*Herr+C*K**2))
    # delta = -(q1) >= 0 handled as domain: q1<=0. gamma = min over {|q|_inf=1, q1<=0} of max_k(-l_k.q)
    # boundary of the half-square: edges q0=1 (q1 in[-1,0]), q0=-1, q1=-1 (q0 in[-1,1]), plus q1=0 is a domain edge
    def val(qq): return max(-(l[0]*qq[0]+l[1]*qq[1]) for _,l,_ in cons)
    cands=[]
    edges=[((1,0),(1,-1)),((1,-1),(-1,-1)),((-1,-1),(-1,0))]
    for (p0,p1) in edges:
        cands+= [p0,p1]
        # pairwise crossings on edge
        for (_,l1,_),(_,l2,_) in itertools.combinations(cons,2):
            # param t in [0,1]: qq=p0+t(p1-p0); solve l1.qq=l2.qq
            dl=[l1[0]-l2[0],l1[1]-l2[1]]
            a0=dl[0]*p0[0]+dl[1]*p0[1]; a1=dl[0]*(p1[0]-p0[0])+dl[1]*(p1[1]-p0[1])
            if a1!=0:
                t=-a0/a1
                if 0<=t<=1: cands.append((p0[0]+t*(p1[0]-p0[0]),p0[1]+t*(p1[1]-p0[1])))
    gamma=min(val(c) for c in cands)
    errmax=max(e for _,_,e in cons)
    rho=min(r/K, gamma/errmax) if gamma>0 else 0
    P_('pattern',S,' a=|A^-1|=',a,' C_N=',CN,' L=',L,' r=',r,' K=',K,' gamma=',gamma,' errmax=',errmax,' rho=',rho,' ~',sp.N(rho,6))
    results.append((S,r,rho))
rmin=min(x[1] for x in results); rho_min=min(x[2] for x in results)
# positivity of the H savings in the ball: aA1>=2(B*-2rho)-r etc.
P_('r_min =',rmin,'~',sp.N(rmin,6)); P_('rho_min =',rho_min,'~',sp.N(rho_min,6))
P_('check H savings positive in ball:', 2*(Bs-2*rho_min)-rmin>0, 2*(Bs-rho_min)-rmin>0)

# R0 localisation: f(R;B) is linear in B and concave in R; check f(1/be - r_min;B)<0 and f_R>0 on [1/be-r_min,1/be] at both ends B=B*-rho_min, B*.
Rs=sp.Symbol('Rs'); Bv=sp.Symbol('Bv')
fx=be*Rs*(yH-(1+Rs)*Bv)-(yL+(1+Rs)*Bv); fR=sp.diff(fx,Rs)
okR=True
for BB in [Bs-rho_min,Bs]:
    okR&= fx.subs({Rs:1/be-rmin,Bv:BB})<0
    for RR in [1/be-rmin,1/be]: okR&= fR.subs({Rs:RR,Bv:BB})>0
P_('R0 in (1/beta-r_min,1/beta] for 0<=B*-B<=rho_min:',okR)
out.close()

