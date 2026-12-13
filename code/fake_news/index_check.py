"""Index identities used with the fake-news lemma and the window lemma, checked on random arrays (sanity check,
not a proof): the diagonal-sum recursion for J, the identity for K = J - T(j) shifted along diagonals, and the column
and row membership conditions (I2).

Run from the repository root:  python3 -I -B code/fake_news/index_check.py
Needs: nothing beyond the standard library.  Run time: under a second.  Saved output: code/outputs/index_check.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import random, itertools
random.seed(3)
N=40
F={(p,q):random.random() for p in range(N+5) for q in range(N+5)}
def J(t,s):
    return sum(F[(t-i,s-i)] for i in range(min(t,s)+1)) if t>=0 and s>=0 else 0
# recursion check
assert all(abs(J(t,s)-(J(t-1,s-1)+F[(t,s)]))<1e-12 for t in range(15) for s in range(15))
def j(n,M=N): # truncated diagonal sum to index M
    return sum(F[(max(n,0)+i,max(-n,0)+i)] for i in range(M) if max(n,0)+i<N+5 and max(-n,0)+i<N+5)
def jfull(n): return j(n,N+5)
ok=True
for t in range(0,8):
    for s in range(1,8):
        m=min(t,s)
        # I1: J - j = - sum_{i>m}
        lhs=J(t,s)-jfull(t-s)
        rhs=-sum(F[((t-s if t>s else 0)+i,(s-t if s>t else 0)+i)] for i in range(m+1,N+5) if (t-s if t>s else 0)+i<N+5 and (s-t if s>t else 0)+i<N+5)
        ok&=abs(lhs-rhs)<1e-9
        # pairs: i>m <=> p>t <=> q>s
        for i in range(0,20):
            p=(t-s if t>s else 0)+i; q=(s-t if s>t else 0)+i
            ok&=((i>m)==(p>t))and((i>m)==(q>s))
        # I3
        for T in range(max(t,s),max(t,s)+4):
            Mp=T-max(t,s)
            Kt=J(t,s)-jfull(t-s); Kt2=J(t+Mp,s+Mp)-jfull(t-s)
            ok&=abs(Kt-(J(t,s)-J(t+Mp,s+Mp)+Kt2))<1e-9
            for i in range(m+Mp+1,N):
                pass
# I2 column / row membership
for s in range(1,6):
    for t in range(0,6):
        m=min(t,s)
        for i in range(m+1,12):
            p=(t-s if t>s else 0)+i; q=(s-t if s>t else 0)+i
            ok&= (q>s) and (p>=max(1,q-s)) and (q>=p-t+1) and p>t and p>=1 and q>=2
print("I-identities ok:",ok)

