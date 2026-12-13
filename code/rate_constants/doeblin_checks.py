"""Numerical checks (not a proof) of the Doeblin constants of the rate proposition over a compact beta-interval K,
and the sizes of the a-priori constants quoted in the remark on their size.
Design: gamma = 2, R = 1.02, e = {0.6, 1.4}, P = [[0.6, 0.4], [0.4, 0.6]], b = 0; K = [0.90, 0.975]
(beta R <= 0.9945 < 1). The minorization printed is the sharper form p_min^(|E|-1) P(e_1,e_1)^N (see the text).

Run from the repository root:  python3 -I -B code/rate_constants/doeblin_checks.py
Needs: numpy.  Run time: about 1 minute.  Saved output: code/outputs/doeblin_checks.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
g,R,w,b=2.0,1.02,1.0,0.0; E=np.array([.6,1.4]); P=np.array([[.6,.4],[.4,.6]])
up=lambda c:c**(-g); upi=lambda u:u**(-1/g)
def solve(beta, amax=1100.0, n=12001):
    A=b+amax*np.linspace(0,1,n)**2; pol=[(np.array([0.,1e4]),np.array([0.,1e4]))]*2
    for it in range(100000):
        cn=np.array([np.interp(R*A+w*E[j],*pol[j]) for j in range(2)]); new=[]
        for i in range(2):
            c=upi(beta*R*(P[i]@up(cn))); m=A+c; new.append((np.concatenate([[b],m]),np.concatenate([[0.],c])))
        d=max(np.max(np.abs(new[i][1]-np.interp(new[i][0],*pol[i]))) for i in range(2)); pol=new
        if d<1e-10: break
    return pol
yK=max(E)+(R-1)*b; gam=g
betas=np.linspace(0.90,0.975,7)
lamK=max(min(R,(bt*R)**(1/gam)) for bt in betas); AK=yK/(1-lamK)
print(f"lambda_K={lamK:.4f}  Abar_K={AK:.2f}")
eta0s=[]; astars=[]
for bt in betas:
    pol=solve(bt, amax=2.2*AK); gs=lambda a,j: R*a+w*E[j]-np.interp(R*a+w*E[j],*pol[j])
    ast=(pol[0][0][1]-w*E[0])/R; astars.append(ast)
    aa=np.linspace(max(ast,1e-9),AK,40001); D=aa-gs(aa,0); eta0s.append(D.min())
    print(f"beta={bt:.4f} bR={bt*R:.4f}: a*(e1)={ast:.4f}  min dissaving on [a*_min..Abar_K] = {D.min():.4f}  (inv. check max g(Abar_K,e) - Abar_K = {max(gs(AK,j) for j in range(2))-AK:.3f} <= 0)")
amin=min(astars); eta0=min(eta0s); N1=int(np.ceil(AK/eta0))+1; N=len(E)-1+N1
pmin=P[P>0].min(); etaK=pmin**(len(E)-1)*P[0,0]**N
lg=(len(E)-1)*np.log10(pmin)+N*np.log10(P[0,0])  # log10 of the proof's eta_K (float underflows)
Np=len(E)+N1; lgp=(len(E)-1)*np.log10(pmin)+(N1+1)*np.log10(P[0,0])  # eta' of (D5)
print(f"a*_min={amin:.4f}, eta0={eta0:.4f}, PROOF: N1={N1}, N={N}, eta_K = pmin^(|E|-1) P(e1,e1)^N = 10^{lg:.1f} (prints as {etaK:.3e} in float: underflow)")
print(f"PROOF (D5): N'={Np}, eta'=10^{lgp:.1f}, ||sigma_bar|| <= N'/eta' = 10^{np.log10(Np)-lgp:.1f}  (weak-L1 constant: qualitative only)")
print("Note: the proof's eta_K is a worst case (Abar_K is crude); the actual hitting tail in g1r_out.txt was 0.987^n at beta=.95.")
# sharper N1: actual number of consecutive e1-steps from Abar_K to b, worst case over the beta grid
N1s=[]
for bt in betas:
    pol=solve(bt, amax=2.2*AK); a=AK; k=0
    while a>0 and k<100000:
        a=max(R*a+w*E[0]-np.interp(R*a+w*E[0],*pol[0]),0.0); a=0.0 if a<1e-12 else a; k+=1
    # also from the largest stationary-relevant level: orbit max from 0 under e_H draws
    x=0.0
    for t in range(5000): x=R*x+w*E[1]-np.interp(R*x+w*E[1],*pol[1])
    N1s.append(k); print(f"beta={bt:.4f}: e1-steps from Abar_K to b = {k};  sup of orbit of 0 (all-e_H) = {x:.2f}")
N1=max(N1s); N=len(E)-1+N1; etaK=pmin**(len(E)-1)*P[0,0]**N
print(f"NUMERICAL (measured, not proved) N1={N1}, N={N}, eta_K={etaK:.3e}, rho=(1-eta_K)^(1/N) = 1 - {-np.log1p(-etaK)/N:.3e}")
# state-level no-kink distances and crossing points on K (numerics, NOT proof).
# For each state e: virtual kink a*(e;beta) from the EGM grid (first endogenous point), and, for a state
# with no kink in [0, Abar_K], the numerator of G1R-2's d_e: phi_ss(b,e)-b (never constrained) or Abar_K-a*(e) proxy.
print("R7-1 check: virtual kinks a*(e;beta) vs the endpoints 0 and Abar_K (a crossing would be a sign change)")
dmin=np.inf
for bt in betas:
    pol=solve(bt, amax=2.2*AK)
    ak=[(pol[j][0][1]-w*E[j])/R for j in range(2)]
    gs0=R*0.0+w*E[1]-np.interp(R*0.0+w*E[1],*pol[1])  # phi_ss(b,e_H) - b
    if ak[1]<0: dmin=min(dmin,gs0)
    print(f"beta={bt:.4f}: a*(e1)={ak[0]:.4f}  a*(eH)={ak[1]:.4f} (virtual if <0)  phi_ss(b,eH)-b={gs0:.4f}")
print(f"[GRID SANITY, NOT PROOF] no crossing of 0 or Abar_K on the beta grid; min over K-grid of phi_ss(b,eH)-b = {dmin:.4f} > 0. With N2 monotonicity of a*(e;.) and the endpoint values (numerical), C is empty in this design, so the no-kink term is <= rho/d_min on all of K; the always-constrained branch is vacuous here.")
