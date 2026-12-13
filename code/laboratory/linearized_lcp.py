"""First-order linear complementarity problem (LCP) of the alternating-income laboratory at B*, in exact
rationals, with (beta, y_H, y_L) as arguments. Imported by laboratory/verify_constants.py (Part B).

Model (perfect foresight, log utility, a >= 0, tau_t = (R_t - 1) B, R_0 = 1/beta fixed, one-time or news shocks z):
  type A: H at even t, a_0 = 0;  type B: L at even t, a_0 = 2B*.
  budget:  c_t + a_{t+1} = R_t a_t + y_t - tau_t
  H date:  1/c_t = beta R_{t+1}/c_{t+1}          (interior; H saves about 2B* > 0 near the steady state)
  L date:  a_{t+1} = x_t (complementarity variable), margin w_t := 1/c_t - beta R_{t+1}/c_{t+1}
  market:  (a^A_{t+1} + a^B_{t+1})/2 + z_t = B
LCP: x_t >= 0, w_t >= 0, x_t w_t = 0. First order at the B* steady state: w = q_s z_s + M x.
Truncation: x_t = 0 for t >= T (tail cohorts constrained). Then w_0..w_{T-1} are exact functions of x_0..x_{T-1}
(w_t depends on x_j only for j <= t+2 and on prices up to R_{t+2}); dates are carried to N = T+3 with a terminal
H-saving condition at the last date, which does not reach w_{<T} (segments decouple when x = 0 beyond T).
Index convention: w_0 is the cohort that is L at date 0 (the margin dM*_{-1} of the text); w_t corresponds to dM*_{t-1}.
Not a stand-alone program.
"""
import sympy as sp
from flint import fmpq, fmpq_mat
def build(T, nshock=None, beta=sp.Rational(9,10), yH=sp.Rational(3,2), yL=sp.Rational(1,2)):
    Bs=(yH-yL)/(2*(1+1/beta)); cbar=(yH+yL)/2
    N=T+3; nshock=nshock or T
    R=[sp.Integer(1)/beta]+list(sp.symbols(f'R1:{N+2}'))       # R_0 fixed; R_1..R_{N+1}
    cA=sp.symbols(f'cA0:{N+1}'); cB=sp.symbols(f'cB0:{N+1}')
    aA=[sp.Integer(0)]+list(sp.symbols(f'aA1:{N+2}')); aB=[2*Bs]+list(sp.symbols(f'aB1:{N+2}'))
    w=sp.symbols(f'w0:{T}'); x=sp.symbols(f'x0:{T}'); z=sp.symbols(f'z0:{nshock}')
    xs=lambda t: x[t] if t<T else sp.Integer(0)
    zs=lambda t: z[t] if t<nshock else sp.Integer(0)
    tau=lambda t:(R[t]-1)*Bs
    eqs=[]; unk=[]
    for t in range(N+1):
        for (c,a,Hpar) in ((cA,aA,0),(cB,aB,1)):
            H=(t%2==Hpar)
            y=yH if H else yL
            eqs.append(c[t]+a[t+1]-(R[t]*a[t]+y-tau(t)))                  # budget
            if H:
                if t<N: eqs.append(1/c[t]-beta*R[t+1]/c[t+1])             # H Euler
                else:   eqs.append(a[t+1]-2*Bs)                            # terminal (does not reach w_{<T})
            else:
                eqs.append(a[t+1]-xs(t))                                   # L saving fixed
                if t<T: eqs.append(w[t]-(1/c[t]-beta*R[t+1]/c[t+1]))       # margin of the cohort L at t
            unk += [c[t],a[t+1]]
        if t<N: eqs.append((aA[t+1]+aB[t+1])/2+zs(t)-Bs); unk.append(R[t+1])   # at t=N the market holds identically (terminal) and R_{N+1} is unused
    unk+=list(w)
    ss={}
    for t in range(N+2):
        if t>=1: ss[R[t]]=1/beta
        H_A=(t%2==0)
        if t>=1: ss[aA[t]]= (0 if H_A else 2*Bs); ss[aB[t]]=(2*Bs if H_A else 0)
    for t in range(N+1): ss[cA[t]]=cbar; ss[cB[t]]=cbar
    for s in w: ss[s]=0
    par=list(x)+list(z)
    for s in par: ss[s]=0
    F=sp.Matrix(eqs)
    res=[sp.simplify(e.subs(ss)) for e in eqs]
    assert all(r==0 for r in res), "steady state residual nonzero"
    assert len(eqs)==len(unk), (len(eqs),len(unk))
    Jv=F.jacobian(unk).subs(ss); Jp=F.jacobian(par).subs(ss)
    toq=lambda A: fmpq_mat(A.rows,A.cols,[fmpq(int(sp.fraction(v)[0]),int(sp.fraction(v)[1])) for v in A])
    D=toq(Jv).solve(-toq(Jp))          # d unk / d par
    iw=[unk.index(s) for s in w]; iR=[unk.index(R[t]) for t in range(1,N+1)]
    M=fmpq_mat(T,T,[D[iw[i],j] for i in range(T) for j in range(T)])
    Q=fmpq_mat(T,nshock,[D[iw[i],T+j] for i in range(T) for j in range(nshock)])
    dRdx=fmpq_mat(len(iR),T,[D[iR[i],j] for i in range(len(iR)) for j in range(T)])
    dRdz=fmpq_mat(len(iR),nshock,[D[iR[i],T+j] for i in range(len(iR)) for j in range(nshock)])
    return dict(M=M,Q=Q,dRdx=dRdx,dRdz=dRdz,eqs=eqs,unk=unk,par=par,ss=ss,R=R,w=w)

