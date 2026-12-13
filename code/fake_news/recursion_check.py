"""Numerical sanity check (not a proof) of the fake-news lemma on a random toy block: the Jacobian assembled by the
recursion J_{t,s} = J_{t-1,s-1} + F_{t,s} from the fake-news matrix F agrees with finite differences of the
nonlinear block.

Run from the repository root:  python3 -I -B code/fake_news/recursion_check.py
Needs: numpy.  Run time: a few seconds.  Saved output: code/outputs/recursion_check.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
rng=np.random.default_rng(1)
na,ne=7,2; nv=6
a=np.array([0,.3,.7,1.2,1.8,2.5,3.3]); P=np.array([[.8,.2],[.3,.7]])
A=rng.random((nv,nv)); A=0.6*A/A.sum(1,keepdims=True); b=rng.random(nv); Rss=1.0
def K(v,R): return A@v+0.3*R*b+0.05*np.sin(v)*R
v=np.zeros(nv)
for _ in range(2000): v=K(v,Rss)
vs=v
S=na*ne
base=np.array([ (0.0 if (k==0 and i==0) or (k==1 and i==0) else 0.5*(a[min(k,na-2)]+a[min(k,na-2)+1])) for i in range(ne) for k in range(na)])
C=rng.standard_normal((S,nv)); ca=rng.standard_normal(S); cn=rng.standard_normal(S)
cons=(base==0)
def Pi(v,Rc,Rn):
    g=base+0.02*np.tanh(C@(v-vs)+ca*(Rc-Rss)*(1+base)+cn*(Rn-Rss)+0.3*np.sin(Rc*Rn-Rss**2))
    g[cons]=0; return g
def Lam(g):
    L=np.zeros((S,S))
    for i in range(ne):
        for k in range(na):
            x=i*na+k; gx=g[x]; kk=min(np.searchsorted(a,gx,side='right')-1,na-2)
            w=(a[kk+1]-gx)/(a[kk+1]-a[kk])
            for j in range(ne):
                L[x,j*na+kk]+=P[i,j]*w; L[x,j*na+kk+1]+=P[i,j]*(1-w)
    return L
gs=Pi(vs,Rss,Rss); L0=Lam(gs)
w_,V_=np.linalg.eig(L0.T); D=np.real(V_[:,np.argmin(abs(w_-1))]); D/=D.sum()
T=12
def block(p):  # p length T+2, R_t, beyond = Rss
    R=lambda t: p[t] if t<len(p) else Rss
    vv=[None]*(T+2); vv[T+1]=vs.copy()
    # beyond horizon path is ss so v=vs
    for t in range(T,-1,-1): vv[t]=K(vv[t+1],R(t+1))
    Dt=D.copy(); Y=[]
    for t in range(T+1):
        g=Pi(vv[t+1],R(t),R(t+1)); Y.append(Dt@g); Dt=Dt@Lam(g)
    return np.array(Y)
h=1e-6; J=np.zeros((T+1,T+1))
for s in range(T+1):
    p=np.full(T+2,Rss); p[s]+=h; Yp=block(p); p[s]-=2*h; Ym=block(p); J[:,s]=(Yp-Ym)/(2*h)
# fake news via lemma formulas
def dnum(f,x0,eps=1e-6): return (f(x0+eps)-f(x0-eps))/(2*eps)
psi=[]
for k in range(T+1):
    if k==0: f=lambda e: Pi(vs,Rss+e,Rss)
    elif k==1: f=lambda e: Pi(vs,Rss,Rss+e)
    else:
        def f(e,k=k):
            v=K(vs,Rss+e)
            for _ in range(k-2): v=K(v,Rss)
            return Pi(v,Rss,Rss)
    psi.append(dnum(f,0.0))
Ecal=[gs]
for t in range(T): Ecal.append(L0@Ecal[-1])
def sigma(f):
    out=np.zeros(S)
    for i in range(ne):
        fb=np.array([sum(P[i,j]*f[j*na+k] for j in range(ne)) for k in range(na)])
        for k in range(na):
            x=i*na+k
            if cons[x]: continue
            kk=min(np.searchsorted(a,gs[x],side='right')-1,na-2)
            out[x]=(fb[kk+1]-fb[kk])/(a[kk+1]-a[kk])
    return out
F=np.zeros((T+1,T+1))
for s in range(T+1):
    F[0,s]=D@psi[s]
    for t in range(1,T+1): F[t,s]=np.sum(D*psi[s]*sigma(Ecal[t-1]))
Jr=np.zeros_like(F)
for t in range(T+1):
    for s in range(T+1):
        Jr[t,s]=F[t,s]+(Jr[t-1,s-1] if t>0 and s>0 else 0)
print("max|J|",abs(J).max(),"max|J-Jrec|",abs(J-Jr).max())
print("min distance of g* to nodes (unconstrained):",min(min(abs(gs[x]-a)) for x in range(S) if not cons[x]))

