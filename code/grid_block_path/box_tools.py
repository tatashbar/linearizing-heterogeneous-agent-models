"""Interval evaluation of the fixed-cash-grid economy at P0 on a box: v in [vlo, vhi] (nodewise), next-period return
R in [R_lo, R_hi] and cash return R_c in [R_lo, R_hi]. The same enclosures of Iv, G and c as
grid_invertibility/interval_tools.py, extended from a point R to an interval of returns, plus enclosures of first and
second derivative bounds of the root. Arithmetic: binary64, round to nearest, each operation moved one ulp outward
(Hypothesis AM). Reads code/data/grid_invertibility/w1j_policy_P0.npz. Not a stand-alone program.
"""
import numpy as np, os
INF = np.inf
U = lambda x: np.nextafter(x, INF); D = lambda x: np.nextafter(x, -INF)
UR = 2.0**-53; TINY = 2.0**-1074; ADDT = 2.0**-1040
gam = lambda n: n*UR/(1 - n*UR)
W1J = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'grid_invertibility')
Z1 = np.load(os.path.join(W1J, 'w1j_policy_P0.npz'))
X, Ag, E, Plo, Pup, Pmid = Z1['X'], Z1['Ag'], Z1['E'], Z1['Plo'], Z1['Pup'], Z1['Pmid']
beta_f, R_ss = float(Z1['beta']), float(Z1['R']); nE = 7; NX = len(X); NA = len(Ag)
assert R_ss == 33/32 and float(Z1['w']) == 1.0 and float(Z1['b']) == 0.0
b_lo, b_hi = D(beta_f), U(beta_f)          # contains 24/25 and the binary64 0.96
BOX = {}
def set_box(R_lo, R_hi):
    BOX.update(R_lo=R_lo, R_hi=R_hi, bR_lo=D(b_lo*R_lo), bR_hi=U(b_hi*R_hi))

def powi_lo(x, g):
    r = x.copy()
    for _ in range(g-1): r = D(r*x)
    return np.maximum(r, 0.0)
def powi_hi(x, g):
    r = x.copy()
    for _ in range(g-1): r = U(r*x)
    return r
def up_lo(chi): return D(1.0/powi_hi(chi, 2))
def up_hi(clo): return U(1.0/powi_lo(clo, 2))
def upp_lo(chi): return D(2.0/powi_hi(chi, 3))
def upp_hi(clo): return U(2.0/powi_lo(clo, 3))
def uppp_hi(clo): return U(6.0/powi_lo(clo, 4))

def cell(x):
    return np.clip(np.searchsorted(X, x, 'right') - 1, 0, NX-2)

def Iv_bounds(vlo_j, vhi_j, p_lo, p_hi):
    l = cell(p_lo); x0, x1 = X[l], X[l+1]
    top = p_lo > X[-1]
    inside = ((p_lo > x0) & (p_hi < x1)) | top
    dxl, dxh = D(x1 - x0), U(x1 - x0)
    tl = np.clip(D(D(p_lo - x0)/dxh), 0.0, 1.0); th = np.clip(U(U(p_hi - x0)/dxl), 0.0, 1.0)
    dlo = D(vlo_j[l+1] - vhi_j[l]); dhi = U(vhi_j[l+1] - vlo_j[l])
    pr_lo = np.minimum(np.minimum(D(dlo*tl), D(dlo*th)), np.minimum(D(dhi*tl), D(dhi*th)))
    pr_hi = np.maximum(np.maximum(U(dlo*tl), U(dlo*th)), np.maximum(U(dhi*tl), U(dhi*th)))
    lo = D(vlo_j[l] + pr_lo); hi = U(vhi_j[l] + pr_hi)
    lo = np.maximum(lo, np.minimum(vlo_j[l], vlo_j[l+1])); hi = np.minimum(hi, np.maximum(vhi_j[l], vhi_j[l+1]))
    st = ~inside
    if st.any():
        l2 = np.minimum(l+2, NX-1)
        lo = np.where(st, np.minimum(np.minimum(vlo_j[l], vlo_j[l+1]), vlo_j[l2]), lo)
        hi = np.where(st, np.maximum(np.maximum(vhi_j[l], vhi_j[l+1]), vhi_j[l2]), hi)
    lo = np.where(top, vlo_j[-1], lo); hi = np.where(top, vhi_j[-1], hi)
    return lo, hi, l, inside, top

def a_bounds(m_lo, m_hi, c_lo, c_hi):
    return np.maximum(D(m_lo - c_hi), 0.0), np.maximum(U(m_hi - c_lo), 0.0)
def p_bounds(a_lo, a_hi, j):   # p = R a' + w e_j, R in [R_lo, R_hi], a' >= 0
    return D(D(BOX['R_lo']*a_lo) + E[j]), U(U(BOX['R_hi']*a_hi) + E[j])

def G_bounds(vlo, vhi, i, a_lo, a_hi):
    lo = np.zeros_like(a_lo); hi = np.zeros_like(a_lo)
    for j in range(nE):
        p_lo, p_hi = p_bounds(a_lo, a_hi, j)
        l_, h_, _, _, _ = Iv_bounds(vlo[j], vhi[j], p_lo, p_hi)
        lo = D(lo + D(Plo[i, j]*np.maximum(l_, 0.0))); hi = U(hi + U(Pup[i, j]*h_))
    return D(BOX['bR_lo']*lo), U(BOX['bR_hi']*hi)

def croot_float(v, i, m, R=R_ss):
    m = np.asarray(m, float)
    Gm = beta_f*R*sum(Pmid[i, j]*np.interp(E[j], X, v[j]) for j in range(nE))
    cons = m**(-2) >= Gm
    lo = np.zeros_like(m); hi = m.copy()
    for _ in range(64):
        mid = 0.5*(lo+hi); a = m - mid
        phi = mid**(-2) - beta_f*R*sum(Pmid[i, j]*np.interp(R*a + E[j], X, v[j]) for j in range(nE))
        lo = np.where(phi > 0, mid, lo); hi = np.where(phi > 0, hi, mid)
    return np.where(cons, m, 0.5*(lo+hi))

def c_encl(vlo, vhi, i, m_lo, m_hi, chat):
    """Enclosure of c*(m,i;v,R) for all (v,R) in the box and m in [m_lo,m_hi]; valid when every v in the box is
    nonincreasing in the node index (then phi is strictly decreasing in c). status +1 constrained, -1 unconstrained, 0 ambiguous."""
    m_lo = np.asarray(m_lo, float); m_hi = np.asarray(m_hi, float); n = len(m_lo)
    chat = np.minimum(np.asarray(chat, float), m_lo)
    z0 = np.zeros(n)
    Gl0, Gu0 = G_bounds(vlo, vhi, i, z0, z0)
    cons = up_lo(m_hi) > Gu0                                   # STRICT
    cmarg = np.where(cons, D(up_lo(m_hi) - Gu0), np.inf)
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
    status = np.where(cons, 1, np.where(okl & okh & (chi < m_lo), -1, 0))
    clo = np.where(okl, clo, 0.0)
    return clo, chi, status, cmarg

def coef(vlo, vhi, i, m_lo, m_hi, c_lo, c_hi):
    """At unconstrained points: cells, cash-node gaps, and upper bounds of the derivative coefficients
    (all >= 0): S=|sum_j P_ij sigma_j| in [Sl,Sh], H=sum_j P_ij/dX_{l_j}, Ibar=sum_j P_ij Iv_j(p_j), den=|u''|+G_c, fac."""
    n = len(m_lo); a_lo, a_hi = a_bounds(m_lo, m_hi, c_lo, c_hi)
    L = np.zeros((n, nE), int); gap = np.full((n, nE), np.inf); inside_all = np.ones(n, bool); anytop = np.zeros(n, bool)
    Sl = np.zeros(n); Sh = np.zeros(n); H = np.zeros(n); Ib = np.zeros(n); topgap = np.full(n, np.inf)
    for j in range(nE):
        p_lo, p_hi = p_bounds(a_lo, a_hi, j)
        _, ivh, l, inside, top = Iv_bounds(vlo[j], vhi[j], p_lo, p_hi)
        x0, x1 = X[l], X[l+1]; dxl, dxh = D(x1 - x0), U(x1 - x0)
        L[:, j] = l
        sl = np.maximum(D(D(vlo[j][l] - vhi[j][l+1])/dxh), 0.0); sh = U(U(vhi[j][l] - vlo[j][l+1])/dxl)
        Sl = D(Sl + D(Plo[i, j]*sl)); Sh = U(Sh + U(Pup[i, j]*sh))
        H = U(H + U(Pup[i, j]/dxl)); Ib = U(Ib + U(Pup[i, j]*ivh))
        gap[:, j] = np.minimum(D(p_lo - x0), D(x1 - p_hi))
        topgap = np.minimum(topgap, D(X[-1] - p_hi)); anytop |= top
        inside_all &= inside & ~top
    R_lo, R_hi, bR_lo, bR_hi = BOX['R_lo'], BOX['R_hi'], BOX['bR_lo'], BOX['bR_hi']
    Gc = (D(bR_lo*D(R_lo*Sl)), U(bR_hi*U(R_hi*Sh)))
    uab = (upp_lo(c_hi), upp_hi(c_lo))
    fac_hi = np.minimum(U(uab[1]/D(uab[1] + Gc[0])), 1.0)
    den_lo = D(uab[0] + Gc[0])
    return dict(a=(a_lo, a_hi), L=L, gap=gap, inside=inside_all, topgap=topgap, anytop=anytop,
                Sl=Sl, Sh=Sh, H=H, Ib=Ib, Gc=Gc, fac_hi=fac_hi, den_lo=den_lo)

def deriv_bounds(cf, c_lo, a_state=None):
    """Upper bounds, per row, for the root c(y) of F = u'(c) - G(c; v, R_n, x) = 0 on one affine piece.
    Nodes (a_state None): y = (v, R).  States: y = (v, R_n, R_c), x = R_c a + w e_i (dx = a dR_c).
    Norm on y: |z|_1 = ||dv||_inf + |dR_n| (+ |dR_c|). Returns dict of first-derivative coefficients and M2 = bound of D^2 of
    K = u'(c) (nodes) or g = x - c (states) as a bilinear form w.r.t. |.|_1."""
    bR, b, R = BOX['bR_hi'], b_hi, BOX['R_hi']
    Sh, H, Ib, a_hi = cf['Sh'], cf['H'], cf['Ib'], cf['a'][1]
    dinv = U(1.0/cf['den_lo']); c3 = upp_hi(c_lo); c4 = uppp_hi(c_lo)
    GR = U(U(b*Ib) + U(bR*U(Sh*a_hi)))           # |G_R| <= beta*Ibar + beta R |S| a'
    Gx = U(bR*U(R*Sh))                            # |G_x| = G_c = beta R^2 |S|
    Gcv = U(2*U(bR*U(R*H))); GcR = U(2*U(bR*Sh))
    GvR = U(b + U(2*U(bR*U(a_hi*H)))); GRR = U(2*U(b*U(Sh*a_hi)))
    Gxv = U(2*U(bR*U(R*H))); GxR = U(2*U(bR*Sh))
    dc_v = U(bR*dinv); dc_R = U(GR*dinv)
    out = dict(dc_v=dc_v, dc_R=dc_R)
    if a_state is None:
        Dc = np.maximum(dc_v, dc_R)
        Gyy = np.maximum(GvR, GRR); Gcy = np.maximum(Gcv, GcR)
        D2c = U(dinv*U(U(Gyy + U(2*U(Gcy*Dc))) + U(c4*U(Dc*Dc))))
        M2 = U(U(c4*U(Dc*Dc)) + U(c3*D2c))       # |D^2 u'(c)| <= |u'''| |Dc|^2 + |u''| |D^2 c|
        out.update(theta=U(cf['fac_hi']*bR), kappa=U(cf['fac_hi']*GR), M2=M2)
    else:
        a = a_state
        dc_c = U(a*U(Gx*dinv))
        Dc = np.maximum(np.maximum(dc_v, dc_R), dc_c)
        Gyy = np.maximum(np.maximum(GvR, GRR), np.maximum(U(a*Gxv), U(a*GxR))); Gcy = np.maximum(Gcv, GcR)
        M2 = U(dinv*U(U(Gyy + U(2*U(Gcy*Dc))) + U(c4*U(Dc*Dc))))   # D^2 g = -D^2 c (x is linear in R_c)
        out.update(Gam_v=dc_v, Gam_n=dc_R, Gam_c=U(a*cf['fac_hi']), M2=M2)
    return out
