"""Floating-point sanity checks of the laboratory (numerical, not a proof): alternating income, log utility,
tau_t = (R_t - 1) B.

Part 1: rho(B) = 1 - beta R_ss as an identity and its bounds; the validity radius delta_W = min(delta_M, delta_H) from
the corner roots of the L-margin and of the H-saving; the constants kappa_c, Delta*, Delta*/(4 kappa_c) of the
corollary with the laboratory values; and rho * sup err / eps^2 from a nonlinear solve of the branch (rows whose
solver residual exceeds 1e-8 are dropped). These are the sanity numbers quoted in the scope note of that corollary.
Part 2: at B = B* (R = 1/beta), the exact two-cohort perfect-foresight equilibrium with borrowing constraints for a
one-time outside bond demand shock z_0 = eps (both signs): one-sided derivatives of the price path.

Run from the repository root:  python3 -I -B code/laboratory/branch_float_check.py
Needs: numpy, scipy.  Saved output: code/outputs/branch_float_check.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, warnings
warnings.filterwarnings("ignore")
from scipy.optimize import brentq, fsolve
beta,yH,yL=0.9,1.5,0.5
Bs=(yH-yL)/(2*(1+1/beta)); rstar=1+yL/Bs
def Rss(B): return brentq(lambda R: beta*R*(yH-B-R*B)-(R*B+B+yL),1e-9,1/beta) if B<Bs else 1/beta
def w(R,Rn,B): return yH-R*B+(yL+B)/Rn
def m(d,B):  # worst-corner L margin
    R=Rss(B); return w(R+d,R+d,B)-beta**2*(R+d)**2*w(R-d,R+d,B)
def Hsave_min(d,B):  # H saving at worst corner: s = (yH-tau)-w/(1+beta) minimized: R_t high, R_{t+1} low? check corners
    R=Rss(B); best=1e9
    for a in (R-d,R+d):
        for b_ in (R-d,R+d):
            best=min(best,(yH-(a-1)*B)-w(a,b_,B)/(1+beta))
    return best
def s_H(R,Rn,B): return (beta*yH-beta*R*B+(1+beta)*B-(yL+B)/Rn)/(1+beta)   # H saving at a=0 (= phi^H)
def dM_root(B):
    R=Rss(B); return brentq(lambda d: m(d,B),1e-12,0.999*R) if m(0.999*R,B)<0 else float('inf')
def dH_root(B):
    R=Rss(B); return brentq(lambda d: s_H(R+d,R-d,B),0,0.999*R)   # worst corner (R_t high, R_{t+1} low)
def dW_exact(B): return min(dM_root(B),dH_root(B))
print(f"B*={Bs:.6f}, r*={rstar:.4f} > 1/beta={1/beta:.4f}: {rstar>1/beta}")
print(" B      rho=1-bR  identity  dW(exact)  dW/rho  Hsave_min@dW  Gamma   c_k(dW)  2Gc_k*dW  bounds lo<=rho<=hi")
B0=0.15; R0=Rss(B0)
for B in [0.15,0.20,0.22,0.23,0.235,0.2365,0.2368]:
    R=Rss(B); rho=1-beta*R
    ident=(Bs-B)*(1+R)*(1+beta*R)/(Bs*(rstar-R))
    dM=dM_root(B); dH=dH_root(B); dW=min(dM,dH)
    ap=(yL+B)/((1+beta)*R**2); rW=beta*B*R**2/(yL+B); G=2/(ap*(1-rW))
    ck=(yL+B)/(2*(1+beta)*(R-dW)**3)
    lo=(Bs-B)*(1+R0)*(1+beta*R0)/(Bs*(rstar-R0)); hi=(Bs-B)*2*(1+1/beta)/(Bs*(rstar-1/beta))
    print(f"{B:.4f} {rho:.6f} {ident:.6f} {dW:.6f} {dW/rho:.4f} {Hsave_min(dM,B):+.4f}@dM {'(H-saving binds: dW=dH)' if dH<dM else ''} {G:.3f} {ck:.4f} {2*G*ck*dW:.4f}  {lo:.5f}<={rho:.5f}<={hi:.5f}")
ws=yH-Bs/beta+beta*(yL+Bs); kap=(1/beta)*(1-(Bs/beta)/(yH+beta*(yL+Bs)))
print("H-saving at the worst corner at delta_M; it is < 0 (so the L-margin characterization fails) iff B < B_H:")
BH=brentq(lambda B: s_H(Rss(B)+dM_root(B),Rss(B)-dM_root(B),B),0.12,0.2)
Bsuf=brentq(lambda B: s_H(Rss(B)+(1-beta*Rss(B))/beta,Rss(B)-(1-beta*Rss(B))/beta,B),0.12,0.23)
print(f"  B_H = {BH:.5f} (rho = {1-beta*Rss(BH):.4f});  sufficient closed-form condition s_H at delta=rho/beta > 0 holds iff B > {Bsuf:.5f} (rho = {1-beta*Rss(Bsuf):.4f})")
print(f"asymptotic kappa* = 2w*/G* = {kap:.4f}")

# ---------- Part 2: exact equilibrium at B* ----------
B=Bs; T=40; Rbar=1/beta
y={0:yH,1:yL}   # cohort A: H at even t; cohort B: L at even t
def cohort_path(Rp,a0,first,aT):
    """deterministic log CS with a>=0, cash m_t=R_t a_t + y_t - tau_t; horizon T with a_T=aT.
    c_s = min over horizons k of unconstrained-to-k consumption (a_k=0 for k<T, a_T=aT)."""
    a=np.zeros(T+1); c=np.zeros(T); a[0]=a0
    inc=np.array([y[(first+t)%2]-(Rp[t]-1)*B for t in range(T)])
    for s in range(T):
        best=np.inf; disc=1.0; pv=Rp[s]*a[s]+inc[s]; den=1.0
        for k in range(s+1,T+1):
            target=aT if k==T else 0.0
            cand=(pv-target*disc/Rp[k] if k<T else pv-target*disc/Rbar)/den
            # disc = 1/prod_{i=s+1}^{k-1} R_i ; target discounted by one more R
            best=min(best,cand)
            if k<T:
                disc/=Rp[k]; pv+=inc[k]*disc; den+=beta**(k-s)
        c[s]=best; a[s+1]=Rp[s]*a[s]+inc[s]-c[s]
        a[s+1]=max(a[s+1],0.0) if abs(a[s+1])<1e-12 else a[s+1]
    return a,c
def excess(Rfree,eps):
    Rp=np.concatenate([[Rbar],Rfree])          # R_0..R_{T-1}
    aA,_=cohort_path(Rp,0.0,0,0.0 if T%2==0 else 2*B)
    aB,_=cohort_path(Rp,2*B,1,2*B if T%2==0 else 0.0)
    z=np.zeros(T); z[0]=eps
    return (0.5*(aA[1:T]+aB[1:T])+z[:T-1]-B)
for eps in [1e-4,-1e-4,1e-3,-1e-3]:
    sol=fsolve(lambda r: excess(r,eps),np.full(T-1,Rbar),xtol=1e-14)
    d=(sol-Rbar)/eps
    print(f"eps={eps:+.0e}: dR_t/eps t=1..6:",np.round(d[:6],4)," max resid",f"{np.max(np.abs(excess(sol,eps))):.1e}")
ap=(yL+B)/((1+beta)*Rbar**2); rW=B/(beta*(yL+B))
print("constrained-regime (linear SSJ) IRF  :",np.round([-(2/ap)*rW**(t-1) for t in range(1,7)],4))

# --- regime structure of the eps<0 branch at B*, and closed-form one-sided derivatives ---
eps=-1e-3; sol=fsolve(lambda r: excess(r,eps),np.full(T-1,Rbar),xtol=1e-14)
Rp=np.concatenate([[Rbar],sol])
aA,_=cohort_path(Rp,0.0,0,0.0); aB,_=cohort_path(Rp,2*B,1,2*B)
Ldates=[(t, aB[t+1] if t%2==0 else aA[t+1]) for t in range(6)]   # savings chosen by the cohort that is L at t
print("eps<0: savings/|eps| of the cohort that is L at t, t=0..5:",[(t,round(v/abs(eps),4)) for t,v in Ldates])
cbar=(yH+yL)/2; bp=beta*B/(1+beta); kx=beta*(B+beta*cbar)/(1+beta)
r1m=-2/(ap+kx); r2m=(bp-kx/(1+beta))*r1m/ap
print(f"closed form D^-: r1={r1m:.4f}, r2={r2m:.4f}, then x rho_W={rW:.4f}; kappa_x={kx:.4f}; x/|eps|={-kx*r1m:.4f}")
print(f"closed form D^+: r1={-2/ap:.4f}; gap in r1 = {r1m+2/ap:.4f} = 2kx/(a'(a'+kx)) = {2*kx/(ap*(ap+kx)):.4f}")

# --- non-uniformity for B<B*: exact error of the linear IRF vs eps ---
def solve_B(Bv,eps):
    global B,Rbar
    B=Bv; Rbar=Rss(Bv); s=2*Bv
    def exc(Rfree):
        Rp=np.concatenate([[Rbar],Rfree])
        aA,_=cohort_path(Rp,0.0,0,0.0); aB,_=cohort_path(Rp,s,1,s)
        z=np.zeros(T); z[0]=eps
        return 0.5*(aA[1:T]+aB[1:T])+z[:T-1]-Bv
    sol=fsolve(exc,np.full(T-1,Rbar),xtol=1e-14); return sol-Rbar, np.max(np.abs(exc(sol)))
for Bv in [0.22,0.235,0.2365]:
    Rv=Rss(Bv); rho=1-beta*Rv
    apv=(yL+Bv)/((1+beta)*Rv**2); rWv=beta*Bv*Rv**2/(yL+Bv)
    lin=np.array([-(2/apv)*rWv**(t-1) for t in range(1,T)])
    print(f"B={Bv} rho={rho:.4f}:")
    for eps in [-0.02*rho,-0.5*rho,-2*rho,-5*rho,+2*rho]:
        d,res=solve_B(Bv,eps); err=np.max(np.abs(d-eps*lin))
        if res>1e-8: print(f"    eps={eps:+.2e}: DROPPED (fsolve not converged, resid {res:.0e})"); continue
        print(f"    eps={eps:+.2e}: err/|eps|={err/abs(eps):.3f}  err/eps^2={err/eps**2:.1f}  (resid {res:.0e})")

# --- explicit two-sided bounds on delta_W (Theorem S4b(ii)) ---
print("explicit bounds: B, lo <= dW <= hi, dW/rho, (lo/rho, hi/rho)")
for Bv in [0.20,0.22,0.23,0.235,0.2365,0.2368]:
    R=Rss(Bv); rho=1-beta*R; W=yH-R*Bv+(yL+Bv)/R; Mss=W*rho*(2-rho)
    whi=yH-(R-rho/beta)*Bv+(yL+Bv)/R; wlo=yH-R*Bv+beta*(yL+Bv)
    Gmax=2*Bv+(yL+Bv)*rho*(2-rho)/R**2+2*beta*whi; Gmin=Bv+2*beta**2*R*wlo+beta**2*R**2*Bv
    dW=brentq(lambda d: m(d,Bv),0,0.99*R); lo=Mss/Gmax; hi=min(rho/beta,Mss/Gmin)
    print(f"  {Bv}: {lo:.6f} <= {dW:.6f} <= {hi:.6f}  ok={lo<=dW<=hi}  ratios {lo/rho:.4f},{dW/rho:.4f},{hi/rho:.4f}")

# ---------- constants of the corollary with the laboratory values, and rho * sup_{|eps|<=eps0} err/eps^2 ----------
B=Bs; R=1/beta; ap=(yL+B)/((1+beta)*R**2); bp=beta*B/(1+beta); rW=bp/ap; cbar=(yH+yL)/2
kx=beta*(B+beta*cbar)/(1+beta); ws=yH-Bs/beta+beta*(yL+Bs)
dMm1=(2/ap)*((Bs+beta*ws)+beta**2*(yL+Bs)*rW); dM0=(2/ap)*((beta*yH-Bs)+(Bs+beta*ws)*rW+beta**2*(yL+Bs)*rW**2)
Q=Bs-(beta*yH-Bs)*rW-(Bs+beta*ws)*rW**2-beta**2*(yL+Bs)*rW**3
Delta=2*kx/(ap*(ap+kx)); kc=2*ws/dMm1
print(f"\nConstants of the laboratory corollary at B*: dM_-1={dMm1:.4f} > dM_0={dM0:.4f} > dM_t(t>=1)={[round(-(2/ap)*rW**(t-1)*Q,4) for t in (1,2,3)]}")
print(f"  kappa_c = 2w*/dM_-1 = {kc:.4f} (switch eps_c ~ -kappa_c rho);  Delta* = D-_1 - D+_1 = {Delta:.4f};  predicted lim rho*sup err/eps^2 = Delta*/(4 kappa_c) = {Delta/(4*kc):.4f}")
print("  B      rho     eps_c/rho(num)  rho*sup_{|eps|<=.02} err/eps^2 (grid; converged points only)")
for Bv in [0.20,0.22,0.23,0.235,0.236,0.2365,0.2368]:
    Rv=Rss(Bv); rho=1-beta*Rv
    apv=(yL+Bv)/((1+beta)*Rv**2); rWv=beta*Bv*Rv**2/(yL+Bv)
    lin=np.array([-(2/apv)*rWv**(t-1) for t in range(1,T)])
    grid=sorted(set([-0.02,-0.01,0.01,0.02]+[-k*rho for k in np.linspace(0.30,1.20,31) if k*rho<=0.02]))
    best=0.0; first_dev=None
    for eps in grid:
        d,res=solve_B(Bv,eps)
        if res>1e-8: continue
        err=np.max(np.abs(d-eps*lin)); best=max(best,err/eps**2)
    # switch point: the C-branch is the causal recursion k(R_t,R_{t+1}) = B - z_t; the exact solver leaves it
    # exactly when the t=0 L cohort starts to save. Bisect on |exact - C-recursion| > 1e-9.
    def Cpath(eps):
        Rp=[Rv]
        for t in range(T-1):
            zt=eps if t==0 else 0.0
            Rp.append(brentq(lambda x: 0.5*(beta*(yH-(Rp[-1]-1)*Bv)/(1+beta)-(yL-(x-1)*Bv)/((1+beta)*x))+zt-Bv,0.05,3.0))
        return np.array(Rp[1:])-Rv
    lo,hi=-0.6*rho,-0.1*rho
    for _ in range(22):
        mid=(lo+hi)/2; d,res=solve_B(Bv,mid); off=np.max(np.abs(d-Cpath(mid)))>1e-9
        lo,hi=((mid,hi) if off else (lo,mid))
    print(f"  {Bv:.4f}  {rho:.4f}  {(lo+hi)/2/rho:+.4f}         {rho*best:.3f}   (2 kappa_c rho = {2*kc*rho:.4f} {'<=' if 2*kc*rho<=0.02 else '>'} eps0=.02)")
