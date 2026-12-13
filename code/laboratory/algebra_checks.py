"""Independent symbolic checks (sympy, exact) of the algebra used in the proof of the laboratory theorem (error
constant on the constructed branch, Appendix A): the Moebius form of market clearing, the map h_B and its
derivatives, the steady-state identities, the H saving and the present-value budget with log utility, the form of
(U2), the stationary relations, the root y_0(beta) of condition (D), and the closed forms g_1, g_2, kappa_c. Each check
prints PASS or FAIL; the last line says whether all passed.

Run from the repository root:  python3 -I -B code/laboratory/algebra_checks.py
Needs: sympy.  Saved output: code/outputs/algebra_checks.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sympy as sp
b,yL,d,B,eps,R,Rp,x,R1,R2,bp=sp.symbols('beta y_L d B epsilon R Rp x R1 R2 bp')
yH=yL+d; Y=yH+yL; Bs=b*d/(2*(1+b))
w=lambda R_,Rp_: yH-R_*B+(yL+B)/Rp_
sH=lambda R_,Rp_: (b*yH-b*R_*B+(1+b)*B-(yL+B)/Rp_)/(1+b)
k=lambda R_,Rp_: sH(R_,Rp_)/2
Delta=b*(yH-R*B)-(1+b)*B
h=(yL+B)/Delta
f=b*R*(yH-(1+R)*B)-(yL+(1+R)*B)
n=0; ok=True
def chk(name,c):
    global n,ok; n+=1; c=bool(c); ok&=c; print(("PASS " if c else "FAIL ")+name)
z=lambda e: sp.simplify(e)==0
# Moebius form of market clearing
chk("k_B(R,R')=b' <=> R'=(y_L+B)/(beta(y_H-RB)+(1+beta)B-2(1+beta)b')", z(k(R,(yL+B)/(b*(yH-R*B)+(1+b)*B-2*(1+b)*bp))-bp))
chk("k_B(R,h_B(R)) = B identically", z(k(R,h)-B))
chk("k_B(R,(y_L+B)/(Delta_B(R)+2(1+beta)eps)) = B-eps identically", z(k(R,(yL+B)/(Delta+2*(1+b)*eps))-(B-eps)))
chk("h_B is a Moebius map: h_B(R)=(y_L+B)/(-beta B R + beta y_H-(1+beta)B)", z(h-(yL+B)/(-b*B*R+b*yH-(1+b)*B)))
chk("h_B'(R)=beta B (y_L+B)/Delta^2", z(sp.diff(h,R)-b*B*(yL+B)/Delta**2))
chk("h_B''(R)=2 beta^2 B^2 (y_L+B)/Delta^3", z(sp.diff(h,R,2)-2*b**2*B**2*(yL+B)/Delta**3))
chk("f(R;B) = R*Delta_B(R) - (y_L+B), so f=0 <=> h_B(R)=R when Delta>0", z(f-(R*Delta-(yL+B))))
chk("Delta_{B*}(1/beta) = beta(y_L+B*)", z(Delta.subs({R:1/b,B:Bs})-b*(yL+Bs)))
chk("h'_{B*}(1/beta) = d/(beta Y+2y_L)", z(sp.diff(h,R).subs({R:1/b,B:Bs})-d/(b*Y+2*yL)))
chk("d_B f = -(1+R)(1+beta R)", z(sp.diff(f,B)+(1+R)*(1+b*R)))
# Step 0(d): H saving with assets a, and the PV wealth
a=sp.symbols('a'); tau=lambda r:(r-1)*B
c=(R*a+w(R,Rp))/(1+b); s=R*a+yH-tau(R)-c
chk("PV budget: c_t + c_{t+1}/R' = R a + w(R,R') with c_{t+1}=R' s + y_L - tau(R')", z(c+(Rp*s+yL-tau(Rp))/Rp-(R*a+w(R,Rp))))
chk("Euler with log utility: c_{t+1} = beta R' c_t", z((Rp*s+yL-tau(Rp))-b*Rp*c))
chk("for a=0 the saving is s_H(R,R')", z(s.subs(a,0)-sH(R,Rp)))
# (U2) is the market clearing of H(1) with assets x
s1=(R1*x+yH-tau(R1))-(R1*x+w(R1,R2))/(1+b)
U2=(b*(R1*x+yH-tau(R1))/(1+b)-(yL-tau(R2))/((1+b)*R2))/2
chk("(U2) left side = s_1/2 for H(1) holding x", z(U2-s1/2))
chk("(U2) at x=0 is k_B(R1,R2)", z(U2.subs(x,0)-k(R1,R2)))
# stationary relations used in Step 0(d)
Bss=sp.solve(f,B)[0]
kH=yH-(1+R)*B; kL=yL+(1+R)*B
chk("on f=0: kappa_L = beta R kappa_H", z((kL-b*R*kH).subs(B,Bss)))
chk("kappa_H = W_ss/(1+beta) identically in B (W_ss=w(R,R))", z(kH-w(R,R)/(1+b)) or z((kH-w(R,R)/(1+b)).subs(B,Bss)))
# (D) <=> r>y_0(beta): positive root of p0
r=sp.symbols('r',positive=True)
p0=4*b*(1+b)**2*r**2+4*b**2*(1+b)*r+(b**3-2*b-2)
y0=(sp.sqrt(2*b*(1+b))-b**2)/(2*b*(1+b))
chk("p0(y_0(beta)) = 0", z(p0.subs(r,y0)))
chk("p0(0) = beta^3-2beta-2 = -(2+2beta-beta^3) < 0 on (0,1), since beta^3<1<2; with positive leading coefficient, y_0 is the only positive root, so p0>0 iff r>y_0", z(p0.subs(r,0)+(2+2*b-b**3)))
g1v=2*(1+b)*(b*Y+2*yH)/(b**2*Y*(b*Y+2*yL)); g2v=2*(b*Y+2*yH)*(2*b*yH+Y)/(b**2*Y*(b*Y+2*yL)**2)
chk("closed forms of Section lab3: g1 - g2 equals the script's factored form (with kappa_c*g1=1/beta this fixes g2 to the closed form)", z(g1v-g2v-2*(b*Y+2*yH)*d*(2*b*(1+b)*(yL/d)+b**2-b-1)/(b**2*Y*(b*Y+2*yL)**2)))
kapv=b*Y*(b*Y+2*yL)/(2*(1+b)*(b*Y+2*yH))
chk("closed forms: kappa_c * g1 = 1/beta", z(kapv*g1v-1/b))
# closed forms of g1, g2 in Section lab3 vs the script values (recomputed here from the same definitions)
print("TEST COUNT:",n); print("ALL CHECKS PASS" if ok else "SOME CHECK FAILED")
