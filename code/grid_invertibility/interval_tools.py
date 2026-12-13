"""Interval evaluation of the fixed-cash-grid economy at P0 for a nodewise box v_lo <= v* <= v_hi of the cash-node
marginal values, and the exact derivative coefficients (fac, G_c, omega, ...). Every returned [lo, hi] encloses the
exact real quantity for every v in the box (and every true m in [m_lo, m_hi]).
Arithmetic: binary64, round to nearest, each elementwise result moved one ulp outward (np.nextafter); no libm
transcendental (rounding model of Appendix A, section on the invertibility certificate).
Reads code/data/grid_invertibility/w1j_policy_P0.npz. Not a stand-alone program.
"""
import numpy as np, os, sys
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'grid_invertibility')
INF = np.inf
U = lambda x: np.nextafter(x, INF); D = lambda x: np.nextafter(x, -INF)
UR = 2.0**-53; TINY = 2.0**-1074; ADDT = 2.0**-1040
gam = lambda n: n*UR/(1 - n*UR)
Z1 = np.load(os.path.join(HERE, 'w1j_policy_P0.npz'))
X, Ag, E, Plo, Pup, Pmid = Z1['X'], Z1['Ag'], Z1['E'], Z1['Plo'], Z1['Pup'], Z1['Pmid']
beta, R = float(Z1['beta']), float(Z1['R']); GAM = 2; nE = 7; NX = len(X); NA = len(Ag)
bR_hi = U(beta*R); bR_lo = D(beta*R)
vhat = Z1['vhat']

def powi_lo(x, g):
    r = x.copy()
    for _ in range(g-1): r = D(r*x)
    return np.maximum(r, 0.0)
def powi_hi(x, g):
    r = x.copy()
    for _ in range(g-1): r = U(r*x)
    return r
def up_lo(chi): return D(1.0/powi_hi(chi, 2))           # u'(c) = c^-2 lower, c <= chi
def up_hi(clo): return U(1.0/powi_lo(clo, 2))
def upp_lo(chi): return D(2.0/powi_hi(chi, 3))          # |u''(c)| = 2 c^-3
def upp_hi(clo): return U(2.0/powi_lo(clo, 3))

def cell(x):
    return np.clip(np.searchsorted(X, x, 'right') - 1, 0, NX-2)

def Iv_bounds(vlo_j, vhi_j, p_lo, p_hi):
    """[lo, hi] of Iv_j(p; v) over p in [p_lo, p_hi], v_j in [vlo_j, vhi_j] (any node signs). Also returns
    l (cell of p_lo), inside (p interval strictly inside one open cell, or strictly beyond X_top), top (p_lo > X_top)."""
    l = cell(p_lo); x0, x1 = X[l], X[l+1]
    top = p_lo > X[-1]
    inside = ((p_lo > x0) & (p_hi < x1)) | top
    dxl, dxh = D(x1 - x0), U(x1 - x0)
    tl = np.clip(D(D(p_lo - x0)/dxh), 0.0, 1.0); th = np.clip(U(U(p_hi - x0)/dxl), 0.0, 1.0)
    # Iv = v0 + (v1 - v0) t, t in [tl, th]
    dlo = D(vlo_j[l+1] - vhi_j[l]); dhi = U(vhi_j[l+1] - vlo_j[l])
    pr_lo = np.minimum(np.minimum(D(dlo*tl), D(dlo*th)), np.minimum(D(dhi*tl), D(dhi*th)))
    pr_hi = np.maximum(np.maximum(U(dlo*tl), U(dlo*th)), np.maximum(U(dhi*tl), U(dhi*th)))
    lo = D(vlo_j[l] + pr_lo); hi = U(vhi_j[l] + pr_hi)
    lo = np.maximum(lo, np.minimum(vlo_j[l], vlo_j[l+1])); hi = np.minimum(hi, np.maximum(vhi_j[l], vhi_j[l+1]))
    # straddle (cell not unique): fall back to hull of the nodes l..l+2 (valid, flagged by inside=False)
    st = ~inside
    if st.any():
        l2 = np.minimum(l+2, NX-1)
        lo = np.where(st, np.minimum(np.minimum(vlo_j[l], vlo_j[l+1]), vlo_j[l2]), lo)
        hi = np.where(st, np.maximum(np.maximum(vhi_j[l], vhi_j[l+1]), vhi_j[l2]), hi)
    lo = np.where(top, vlo_j[-1], lo); hi = np.where(top, vhi_j[-1], hi)
    return lo, hi, l, inside, top

def a_bounds(m_lo, m_hi, c_lo, c_hi):
    return np.maximum(D(m_lo - c_hi), 0.0), np.maximum(U(m_hi - c_lo), 0.0)
def p_bounds(a_lo, a_hi, j):
    return D(D(R*a_lo) + E[j]), U(U(R*a_hi) + E[j])

def G_bounds(vlo, vhi, i, a_lo, a_hi):
    """[lo, hi] of G_i = beta R sum_j P_ij Iv_j(R a' + e_j) for a' in [a_lo, a_hi], v in box."""
    lo = np.zeros_like(a_lo); hi = np.zeros_like(a_lo)
    for j in range(nE):
        p_lo, p_hi = p_bounds(a_lo, a_hi, j)
        l_, h_, _, _, _ = Iv_bounds(vlo[j], vhi[j], p_lo, p_hi)
        lo = D(lo + D(Plo[i, j]*np.maximum(l_, 0.0))); hi = U(hi + U(Pup[i, j]*h_))
    return D(bR_lo*lo), U(bR_hi*hi)

def croot_float(v, i, m):
    m = np.asarray(m, float)
    Gm = beta*R*sum(Pmid[i, j]*np.interp(E[j], X, v[j]) for j in range(nE))
    cons = m**(-GAM) >= Gm
    lo = np.zeros_like(m); hi = m.copy()
    for _ in range(64):
        mid = 0.5*(lo+hi); a = m - mid
        phi = mid**(-GAM) - beta*R*sum(Pmid[i, j]*np.interp(R*a + E[j], X, v[j]) for j in range(nE))
        lo = np.where(phi > 0, mid, lo); hi = np.where(phi > 0, hi, mid)
    return np.where(cons, m, 0.5*(lo+hi))

def c_encl(vlo, vhi, i, m_lo, m_hi, chat):
    """Enclosure of c*(m, i; v) for all v in [vlo, vhi] (nodewise, true v* in V assumed inside) and all m in [m_lo, m_hi].
    status +1: certified constrained (c* = m); -1: certified unconstrained (c_hi < m_lo); 0: ambiguous (enclosure valid)."""
    m_lo = np.asarray(m_lo, float); m_hi = np.asarray(m_hi, float); n = len(m_lo)
    chat = np.minimum(np.asarray(chat, float), m_lo)
    z0 = np.zeros(n)
    _, Gu0 = G_bounds(vlo, vhi, i, z0, z0)                      # G at a' = 0 (independent of m)
    cons = up_lo(m_hi) >= Gu0
    Gl0, _ = G_bounds(vlo, vhi, i, z0, z0)
    cmarg = np.where(cons, D(up_lo(m_hi) - Gu0), np.inf)       # constraint margin in u' units (cons states)
    clo = np.where(cons, m_lo, 0.0); chi = np.where(cons, m_hi, m_hi.copy()); okl = cons.copy(); okh = cons.copy()
    rel = 2.0**-51
    while rel < 1e-2:
        need = ~(okl & okh)
        if not need.any(): break
        idx = np.where(need)[0]; ch = chat[idx]
        cl = np.minimum(D(ch*(1 - rel)), m_lo[idx]); cu = np.minimum(U(ch*(1 + rel)), m_lo[idx])
        a_lo, a_hi = a_bounds(m_lo[idx], m_hi[idx], cl, cl)
        _, Gu = G_bounds(vlo, vhi, i, a_lo, a_hi)
        gl = (up_lo(cl) >= Gu) & ~okl[idx]
        a_lo, a_hi = a_bounds(m_lo[idx], m_hi[idx], cu, cu)
        Gl, _ = G_bounds(vlo, vhi, i, a_lo, a_hi)
        gh = (up_hi(cu) <= Gl) & ~okh[idx]
        clo[idx[gl]] = cl[gl]; okl[idx[gl]] = True
        chi[idx[gh]] = cu[gh]; okh[idx[gh]] = True
        rel *= 2
    status = np.where(cons, 1, np.where(okh & (chi < m_lo), -1, 0))
    clo = np.where(okl, clo, 0.0)
    return clo, chi, status, cmarg

def coef(vlo, vhi, i, m_lo, m_hi, c_lo, c_hi, status):
    """Exact-derivative coefficients at unconstrained points (status -1), as intervals:
    a' = m - c, p_j, cells l_j, omega_j (weight on l_j) and 1-omega_j, -slope_j, G_c, |u''|, u'(c), fac, den = |u''| + G_c.
    Also cash-node gap data. Arrays are (n,) or (n, 7)."""
    n = len(m_lo); a_lo, a_hi = a_bounds(m_lo, m_hi, c_lo, c_hi)
    L = np.zeros((n, nE), int); om = np.zeros((n, nE, 2)); on = np.zeros((n, nE, 2)); ns = np.zeros((n, nE, 2))
    gap = np.full((n, nE), np.inf); prad = np.zeros((n, nE)); inside_all = np.ones(n, bool); topgap = np.full(n, np.inf); anytop = np.zeros(n, bool)
    Sl = np.zeros(n); Sh = np.zeros(n)
    for j in range(nE):
        p_lo, p_hi = p_bounds(a_lo, a_hi, j)
        _, _, l, inside, top = Iv_bounds(vlo[j], vhi[j], p_lo, p_hi)
        x0, x1 = X[l], X[l+1]; dxl, dxh = D(x1 - x0), U(x1 - x0)
        L[:, j] = np.where(top, NX-2, l)
        om[:, j, 0] = np.where(top, 0.0, np.clip(D(D(x1 - p_hi)/dxh), 0, 1)); om[:, j, 1] = np.where(top, 0.0, np.clip(U(U(x1 - p_lo)/dxl), 0, 1))
        on[:, j, 0] = np.where(top, 1.0, np.clip(D(D(p_lo - x0)/dxh), 0, 1)); on[:, j, 1] = np.where(top, 1.0, np.clip(U(U(p_hi - x0)/dxl), 0, 1))
        sl = np.maximum(D(D(vlo[j][l] - vhi[j][l+1])/dxh), 0.0); sh = U(U(vhi[j][l] - vlo[j][l+1])/dxl)
        ns[:, j, 0] = np.where(top, 0.0, sl); ns[:, j, 1] = np.where(top, 0.0, sh)
        Sl = D(Sl + D(Plo[i, j]*ns[:, j, 0])); Sh = U(Sh + U(Pup[i, j]*ns[:, j, 1]))
        gap[:, j] = np.where(top, D(p_lo - X[-1]), np.minimum(D(p_lo - x0), D(x1 - p_hi)))
        prad[:, j] = U(p_hi - p_lo)/2
        topgap = np.minimum(topgap, np.where(top, D(p_lo - X[-1]), D(X[-1] - p_hi))); anytop |= top
        inside_all &= inside
    Gc = (D(bR_lo*D(R*Sl)), U(bR_hi*U(R*Sh)))
    uab = (upp_lo(c_hi), upp_hi(np.maximum(c_lo, 1e-300)))
    upv = (up_lo(c_hi), up_hi(np.maximum(c_lo, 1e-300)))
    fac = (D(uab[0]/U(uab[0] + Gc[1])), np.minimum(U(uab[1]/D(uab[1] + Gc[0])), 1.0))
    den = (D(uab[0] + Gc[0]), U(uab[1] + Gc[1]))
    return dict(a=(a_lo, a_hi), L=L, om=om, on=on, ns=ns, Gc=Gc, uab=uab, upv=upv, fac=fac, den=den, gap=gap, prad=prad,
                inside=inside_all, topgap=topgap, anytop=anytop)

def imul(a, b):
    p = [f(x*y) for f in (D,) for x in a for y in b]; q = [U(x*y) for x in a for y in b]
    return np.minimum.reduce(p), np.maximum.reduce(q)
def idiv_pos(a, d):   # a interval, d = (dlo, dhi) with dlo > 0
    lo = np.where(a[0] >= 0, D(a[0]/d[1]), D(a[0]/d[0])); hi = np.where(a[1] >= 0, U(a[1]/d[0]), U(a[1]/d[1]))
    return lo, hi
def midrad(lo, hi):
    lo = np.asarray(lo, float); hi = np.asarray(hi, float); mid = 0.5*lo + 0.5*hi
    return mid, np.maximum(np.maximum(U(hi - mid), U(mid - lo)), 0.0)
def safe(x, n):
    """upper bound of an exact nonnegative quantity computed as fl(x) by <= n-term dot products (+3 extra ops)."""
    return U(U(x*U(1/D(1 - gam(n + 4)))) + ADDT)
def mr_matvec(Am, Ar, Aabs, xm, xr, n):
    """mid-rad product (A x): A in Am +- Ar (sparse or dense), x in xm +- xr; n = max terms per row. Returns (ym, yr)."""
    ym = Am @ xm
    t = Aabs @ xr + Ar @ (np.abs(xm) + xr) + gam(n)*(Aabs @ np.abs(xm))
    return ym, safe(t, n)
