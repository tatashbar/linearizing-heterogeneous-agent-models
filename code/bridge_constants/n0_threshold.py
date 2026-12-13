"""The threshold n_0 of the bridge theorem (Step 10 of its proof). Arb ball arithmetic (python-flint), 200 bits.
Computes: (1) the (B1) Kolmogorov bound (5/2) Pbar_z h_n at n = 7; (2) a threshold N1 above which m_n <= 1.04
follows from the second-moment bound; (3) enclosures of m_n for 7 <= n < N1 from m_n in [min_i (P^k v)_i, max_i (P^k v)_i],
v_j = exp(z_j); (4) an upper bound Ck_sharp of the constant C_k of Step 4 over m in [1.00, 1.04], and the value of
eta_T for which n_0 = 7.

Run from the repository root:  python3 -I -B code/bridge_constants/n0_threshold.py
Needs: python-flint.  Saved output: code/outputs/n0_threshold.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
from flint import arb, arb_mat, ctx
ctx.prec=200
rho=arb(9)/10; sz=arb(2)/10; zb=arb(3)/5
s=sz*(1-rho**2).sqrt()
Phi=lambda x: (1+(x/arb(2).sqrt()).erf())/2
pi=arb.pi()
# Z_min: mass of N(rho z, s^2) on [-zb,zb] is minimal at |z|=zb (symmetric unimodal law, mass decreasing in |mean|)
Zmin=Phi((zb-rho*zb)/s)-Phi((-zb-rho*zb)/s)
Pbar=1/(s*(2*pi).sqrt()*Zmin)
epsK=arb(5)/2*Pbar
h7=2*zb/6
print("s =",s.str(10)); print("Z_min =",Zmin.str(10)); print("Pbar_z =",Pbar.str(10))
print("(B1) bound at n=7: (5/2) Pbar_z h_7 =",(epsK*h7).str(10))
# (2) second-moment bound: V <= Vstar(h), Vstar root of phi(V)=s^2+rho^2 V+h sqrt(s^2+rho^2 V)+h^2/4-V
f06=(zb.exp()-1-zb)/zb**2
target=arb("0.04")/f06
def phi(V,h): return s**2+rho**2*V+h*(s**2+rho**2*V).sqrt()+h**2/4-V
# phi concave in V, phi(0)>0: V<=Vstar(h)<=target iff phi(target,h)<0 (rigorous: upper bound of phi(target) < 0)
N1=None
for n in range(7,5000):
    h=2*zb/(n-1)
    val=phi(target,h)
    if val<0:
        N1=n; break
print("f(zbar) =",f06.str(10)," target V =",target.str(10))
print("N1 (smallest n with phi(target,h_n)<0; then also for all larger n, phi increasing in h) =",N1)
# (3) enclosures of m_n for 7<=n<N1
def chain(n):
    h=2*zb/(n-1); z=[-zb+j*h for j in range(n)]
    P=arb_mat(n,n)
    for i in range(n):
        mu=rho*z[i]
        lo=Phi((-zb-h/2-mu)/s); hi=Phi((zb+h/2-mu)/s); Zi=hi-lo
        for j in range(n):
            P[i,j]=(Phi((z[j]+h/2-mu)/s)-Phi((z[j]-h/2-mu)/s))/Zi
    return P,z
worst=None
K=600
for n in range(7,N1):
    P,z=chain(n)
    v=arb_mat(n,1,[zz.exp() for zz in z])
    for k in range(K): v=P*v
    los=[v[i,0].lower() for i in range(n)]; his=[v[i,0].upper() for i in range(n)]
    lo=min(los); hi=max(his)
    ok = (hi < arb("1.04")) and (lo > arb(1)-arb("1e-30"))
    if n<=12 or n%10==0 or not ok: print("n=%d  m_n in [%s, %s]  in [1.00,1.04]: %s"%(n,lo.str(12),hi.str(12),ok))
    if not ok: worst=n
print("all 7<=n<N1 have m_n<=1.04:", worst is None)
# (4) Ck_sharp over m in [1.00,1.04]; b=0, w=1, beta=24/25, R=33/32, gamma=2
beta=arb(24)/25; R=arb(33)/32; g=arb(2); w=arb(1)
clo=w*(-zb).exp()/arb("1.04")          # smallest c_lo
ehi=zb.exp()/arb(1)                     # largest e_hi
upp_max=g*(clo/2)**(-g-1)               # |u''| on [c_lo/2, inf)
up_clo=clo**(-g)
xbar=(beta*R)**(-1/g)*w*ehi
kstar=g*xbar**(-g-1)
CY=w*(4*zb).exp()*2*zb*epsK/(1-rho)
Ceps=beta*R*(upp_max*CY+epsK*up_clo)
Cxi=Ceps/(1-beta*R)
CH=beta*R*(Cxi+upp_max*CY+epsK*up_clo)
Ck=(CH/kstar+CY)/R
print("C_Y <=",CY.upper().str(8)," C_xi <=",Cxi.upper().str(8)," C_H <=",CH.upper().str(8))
print("Ck_sharp (upper bound of C_k over m in [1.00,1.04]) <=",Ck.upper().str(8))
print("eta_T needed for n=7 (4 Ck h_7) <=",(4*Ck*h7).upper().str(8))
