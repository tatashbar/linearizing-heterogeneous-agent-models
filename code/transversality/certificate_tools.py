"""Vectorised interval arithmetic on binary64 numpy arrays and a rigorous matrix-vector product (Hypothesis F).
Every elementwise numpy ufunc (+, -, *, /) is correctly rounded to nearest, so nextafter(fl(x op y), +-inf) bounds the
exact result; transcendentals are never evaluated in float (all exp and erf values come from Arb balls).
Matrix-vector products: for any summation order (fused multiply-add allowed), |fl(A x) - A x| <= g_n |A||x|,
g_n = n u/(1 - n u), u = 2^-53, plus an underflow term <= 2n 2^-1074 (bounded by 1e-290 here).
Not a stand-alone program.
"""
import numpy as np
INF = np.inf
def U(x): return np.nextafter(x, INF)
def D(x): return np.nextafter(x, -INF)
def add(a, b): return D(a[0]+b[0]), U(a[1]+b[1])
def sub(a, b): return D(a[0]-b[1]), U(a[1]-b[0])
def mul(a, b):
    p = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return D(np.minimum(np.minimum(p[0], p[1]), np.minimum(p[2], p[3]))), U(np.maximum(np.maximum(p[0], p[1]), np.maximum(p[2], p[3])))
def scal(c, a):   # exact-double scalar c >= 0 times interval
    return D(c*a[0]), U(c*a[1])
def neg(a): return -a[1], -a[0]
def pos_pow(a, n):  # a > 0 interval, integer n >= 1: a^n
    lo, hi = a[0], a[1]; rl, rh = lo, hi
    for _ in range(n-1): rl, rh = D(rl*lo), U(rh*hi)
    return rl, rh
def inv_pow(a, n):  # a > 0: a^-n
    assert np.all(a[0] > 0)
    pl, ph = pos_pow(a, n); return D(1.0/ph), U(1.0/pl)
def hull(a, b): return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])
def absup(a): return np.maximum(np.abs(a[0]), np.abs(a[1]))
def midrad(a):
    m = 0.5*(a[0]+a[1]); r = U(np.maximum(U(a[1]-m), U(m-a[0]))); return m, r
def fromMR(m, r): return D(m-r), U(m+r)
U53 = 2.0**-53
def gam(n): return 1.01*n*U53/(1-n*U53)
def mv(Am, Ar, xm, xr):
    """Rigorous [A]x for interval matrix Am+-Ar (Ar>=0) and interval vector xm+-xr (xr>=0); returns (lo, hi)."""
    n = Am.shape[-1]; g = gam(n+2)
    aA = np.abs(Am); ax = np.abs(xm)
    c = Am @ xm
    E = aA @ xr + Ar @ U(ax + xr)
    F = aA @ ax
    rad = U(U(U(E + U(g*F)) * (1+2*g)) + 1e-290)
    return fromMR(c, rad)
def bs_le(Arr, rows, q):
    """largest i with Arr[rows,i] <= q (invariant-maintained, valid without monotonicity); -1 if none."""
    n = Arr.shape[1]; lo = np.full(len(q), -1); hi = np.full(len(q), n)
    while True:
        act = hi - lo > 1
        if not act.any(): return lo
        mid = (lo + hi)//2; midc = np.clip(mid, 0, n-1)
        c = Arr[rows, midc] <= q
        lo = np.where(act & c, mid, lo); hi = np.where(act & ~c, mid, hi)
def bs_ge(Arr, rows, q):
    """smallest i with Arr[rows,i] >= q (invariant-maintained); n if none."""
    n = Arr.shape[1]; lo = np.full(len(q), -1); hi = np.full(len(q), n)
    while True:
        act = hi - lo > 1
        if not act.any(): return hi
        mid = (lo + hi)//2; midc = np.clip(mid, 0, n-1)
        c = Arr[rows, midc] >= q
        hi = np.where(act & c, mid, hi); lo = np.where(act & ~c, mid, lo)
def rng_minmax(Lo, Hi, rows, k0, k1):
    """min of Lo[rows,i], max of Hi[rows,i] over i in [k0, k1] inclusive (k1 >= k0)."""
    L = int((k1 - k0).max()) + 1
    mn = Lo[rows, k0].copy(); mx = Hi[rows, k0].copy()
    for d in range(1, L):
        idx = np.minimum(k0 + d, k1)
        mn = np.minimum(mn, Lo[rows, idx]); mx = np.maximum(mx, Hi[rows, idx])
    return mn, mx
