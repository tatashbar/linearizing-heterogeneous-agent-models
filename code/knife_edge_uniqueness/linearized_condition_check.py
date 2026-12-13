"""Exact check of condition (Lin) for the theorem on uniform uniqueness near the knife edge, and for its
corollary at the laboratory values.

Reduced system at dates 0-3, unknowns v = (R1, R2, R3, b1, a2, b3) with b1 = a^B_1, a2 = a^A_2, b3 = a^B_3;
parameters (eps, delta = B* - B). All arithmetic is exact (sympy rationals).
Without an argument the program checks (Lin) at the laboratory values. With an integer argument N it also draws N
random rational parameter points (seed 1) and checks (Lin) exactly at each: this is the only support of the
conjecture on general parameters, and no stated result rests on it.

Run from the repository root:  python3 -I -B code/knife_edge_uniqueness/linearized_condition_check.py
           python3 -I -B code/knife_edge_uniqueness/linearized_condition_check.py 40
Needs: sympy.  Saved outputs: code/outputs/linearized_condition_check.txt and linearized_condition_check_40.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sympy as sp, itertools, random, sys
R1,R2,R3,b1,a2,b3,eps,B,R=sp.symbols('R1 R2 R3 b1 a2 b3 eps B R')
ed,de=sp.symbols('ed de')

def check(be,yH,yL,verbose=False,return_J=False):
    d=yH-yL; Y=yH+yL; Bs=be*d/(2*(1+be))
    f=be*R*(yH-(1+R)*B)-(yL+(1+R)*B)
    fR=sp.diff(f,R).subs({R:1/be,B:Bs})
    assert f.subs({R:1/be,B:Bs})==0
    if fR==0: return False,'fR=0'
    dR0=-sp.diff(f,B).subs({R:1/be,B:Bs})/fR
    R0=sp.Symbol('R0')
    tau=lambda Rt:(Rt-1)*B
    aA1=2*(B-eps)-b1; aB2=2*B-a2; aA3=2*B-b3
    cA0=yH-tau(R0)-aA1; cB0=R0*2*B+yL-tau(R0)-b1
    cA1=R1*aA1+yL-tau(R1)-a2; cB1=R1*b1+yH-tau(R1)-aB2
    cA2=R2*a2+yH-tau(R2)-aA3; cB2=R2*aB2+yL-tau(R2)-b3
    cA3=R3*aA3+yL-tau(R3); cB3=R3*b3+yH-tau(R3)-2*B
    E=[cA1-be*R1*cA0, cB2-be*R2*cB1, cA3-be*R3*cA2]
    M=[cB1-be*R1*cB0, cA2-be*R2*cA1, cB3-be*R3*cB2]
    G=E+M; v=[R1,R2,R3,b1,a2,b3]
    star={R1:1/be,R2:1/be,R3:1/be,b1:0,a2:0,b3:0,eps:0,B:Bs,R0:1/be}
    assert all(sp.nsimplify(g.subs(star))==0 for g in G)
    # stationary consumptions positive at the base point
    for c in [cA0,cB0,cA1,cB1,cA2,cB2,cA3,cB3]: assert c.subs(star)>0
    Jv=sp.Matrix([[sp.diff(g,x).subs(star) for x in v] for g in G])
    # d/d delta = -(d/dB + dR0/dB * d/dR0)
    Jp=sp.Matrix([[sp.diff(g,eps).subs(star), -(sp.diff(g,B)+dR0*sp.diff(g,R0)).subs(star)] for g in G])
    p=sp.Matrix([ed,de]); ok=True; out=[]
    for S in itertools.chain.from_iterable(itertools.combinations(range(3),k) for k in range(4)):
        A=[list(Jv.row(k)) for k in range(3)]; bb=[-(Jp.row(k)*p)[0] for k in range(3)]
        for i in range(3):
            if i in S: A.append(list(Jv.row(3+i))); bb.append(-(Jp.row(3+i)*p)[0])
            else:
                r=[0]*6; r[3+i]=1; A.append(r); bb.append(0)
        A=sp.Matrix(A); det=A.det()
        if det==0: ok=False; out.append((S,'singular')); continue
        sol=A.LUsolve(sp.Matrix(bb)).applyfunc(sp.expand)
        cons=[]
        for i in range(3):
            if i in S: cons.append(('a%d'%i,sol[3+i]))
            else: cons.append(('M%d'%i,sp.expand((Jv.row(3+i)*sol)[0]+(Jp.row(3+i)*p)[0])))
        cons.append(('delta',de))
        rays=set()
        for _,l in cons:
            cx,cy=l.coeff(ed),l.coeff(de)
            for ray in [(-cy,cx),(cy,-cx)]:
                if ray!=(0,0) and all(ll.subs({ed:ray[0],de:ray[1]})>=0 for _,ll in cons): rays.add(ray)
        bad = (1 in S or 2 in S) and len(rays)>0
        if bad: ok=False
        out.append((S,det,[(n,str(l)) for n,l in cons],sorted(rays)))
    if verbose:
        print('beta,yH,yL =',be,yH,yL,' B* =',Bs,' dR0/dB(B*) =',dR0)
        print('Jv ='); sp.pprint(Jv); print('Jp (columns eps, delta) ='); sp.pprint(Jp)
        for o in out: print('pattern',o[0],'det',o[1]); print('   constraints',o[2]); print('   nonzero feasible rays',o[3])
    return (ok,out,Jv,Jp) if return_J else (ok,out)

if __name__=='__main__':
    be,yH,yL=sp.Rational(9,10),sp.Rational(3,2),sp.Rational(1,2)
    ok,out=check(be,yH,yL,verbose=True)
    kc=be*2*(be*2+2*yL)/(2*(1+be)*(be*2+2*yH)); c=4*(1+be)**2/(be*(be*2-yH+3*yL))
    print('kappa_c*c =',kappa:=kc*c,' (C-pattern boundary ray eps/delta should be -kappa_c*c)')
    print('LAB CHECK PASSED' if ok else 'LAB CHECK FAILED')
    # numerical-evidence sample over other parameters (exact per point, points chosen at random)
    random.seed(1); npass=ntot=0; fails=[]
    while ntot<int(sys.argv[1]) if len(sys.argv)>1 else ntot<0:
        be=sp.Rational(random.randint(10,98),100); yL=sp.Rational(random.randint(5,95),100); yH=yL+sp.Rational(random.randint(5,150),100)
        d=yH-yL; Y=yH+yL; r=yL/d
        sW=be*Y-yH+3*yL
        y0=(sp.sqrt(2*be*(1+be))-be**2)/(2*be*(1+be))
        if sW<=0 or not r>y0: continue
        ntot+=1; okk,_=check(be,yH,yL); npass+=okk
        if not okk: fails.append((be,yH,yL))
    if ntot: print('sample: %d/%d parameter points pass; fails: %s'%(npass,ntot,fails))
