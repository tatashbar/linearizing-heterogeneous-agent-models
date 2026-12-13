"""Certified steady-state policy of the fixed-cash-grid economy at P0 (item (i) of the proposition on the
invertibility certificate, Lemma on the node map).

Economy (definition): cash m = R a + w e, a' = m - c >= 0 (b = 0), w = 1. Cash grid X = e_1 + 300 linspace(0,1,3001)^2.5
(binary64), per income state i a node vector v_i = u'(c(X, i)); Iv_j = piecewise-linear interpolant of (X, v_j),
constant beyond X[-1]. Coleman operator K: (Kv)(m, i) = u'(c*) where c* in (0, m] solves
u'(c) = G_i(c; v) := beta R sum_j P_ij Iv_j(R(m - c) + w e_j) if u'(m) < G_i(m; v), else c* = m.
P = exact Tauchen-7 (rho 0.9, s.d. 0.2, m = 3) enclosed in Arb (mixing_constants/policy_core.py).
Certificate: K is monotone and K(v + k) <= Kv + beta R k on the nonincreasing node vectors, a beta R contraction, so
||v* - vhat|| <= r/(1 - beta R), r = rigorous upper bound of ||K vhat - vhat||_inf (binary64 with outward widening).
Writes w1j_policy_P0.npz and w1j_policy_P0_summary.json in code/data/grid_invertibility/. This overwrites the stored
file: the certified economy is the one defined by the stored binary64 nodes, and a different mathematical library can
change a node in the last bit.

Run from the repository root:  python3 -I -B code/grid_invertibility/policy_certificate.py
Needs: numpy, scipy, python-flint.  Run time: about 2 minutes.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, os, json, time, hashlib
import scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.stats import norm
HERE = _DATA
from policy_core import U, D, tauchen_arb, up_lo, up_hi
t0 = time.time()
GAM = 2
# ---- calibration doubles of Section 6 ----
def tauchen(n, rho, sd, m=3.0):
    se = sd*np.sqrt(1-rho**2); y = np.linspace(-m*sd, m*sd, n); d = y[1]-y[0]; P = np.zeros((n, n))
    for i in range(n):
        P[i, 0] = norm.cdf((y[0]-rho*y[i]+d/2)/se); P[i, -1] = 1-norm.cdf((y[-1]-rho*y[i]-d/2)/se)
        for j in range(1, n-1): P[i, j] = norm.cdf((y[j]-rho*y[i]+d/2)/se)-norm.cdf((y[j]-rho*y[i]-d/2)/se)
    e = np.exp(y); pi = np.linalg.matrix_power(P, 500)[0]; e = e/(pi@e); return e, P, pi
E, Pfl, _ = tauchen(7, .9, .2); nE = 7
beta = .96; R = .99/beta; w = 1.0; b = 0.0
PA, Plo, Pup = tauchen_arb()
Pmid = np.array([[float(PA[i][j].mid()) for j in range(7)] for i in range(7)])
assert np.all(Plo > 0), "exact Tauchen has full support"
bR_hi = U(beta*R); bR_lo = D(beta*R)
# ---- grids ----
NX = 3001
X = E[0] + 300.0*np.linspace(0, 1, NX)**2.5
assert X[0] == E[0] and np.all(np.diff(X) > 0)
Ag = b + 120*np.linspace(0, 1, 1201)**2; NA = len(Ag)
# ================= float solver =================
def Gfl(v, i, m, c):
    a = m - c; return beta*R*sum(Pmid[i, j]*np.interp(R*a + E[j], X, v[j]) for j in range(nE))
def croot(v, i, m):
    """float root (bisection, 64 steps) of u'(c) = G_i(c; v) on (0, m]; returns c and constrained mask"""
    m = np.asarray(m, float)
    Gm = beta*R*sum(Pmid[i, j]*np.interp(E[j], X, v[j]) for j in range(nE))   # G at c = m (a' = 0)
    cons = m**(-GAM) >= Gm
    lo = np.zeros_like(m); hi = m.copy()
    for _ in range(64):
        mid = 0.5*(lo+hi); phi = mid**(-GAM) - Gfl(v, i, m, mid)
        lo = np.where(phi > 0, mid, lo); hi = np.where(phi > 0, hi, mid)
    c = np.where(cons, m, 0.5*(lo+hi)); return c, cons
def Kfl(v):
    C = np.zeros((nE, NX)); CONS = np.zeros((nE, NX), bool)
    for i in range(nE): C[i], CONS[i] = croot(v, i, X)
    return C**(-GAM), C, CONS
def jac(v, C, CONS):
    rows, cols, vals = [], [], []
    for i in range(nE):
        unc = np.where(~CONS[i])[0]; c = C[i, unc]; a = X[unc] - c
        Gc = np.zeros(len(unc)); parts = []
        for j in range(nE):
            p = R*a + E[j]; l = np.clip(np.searchsorted(X, p, 'right')-1, 0, NX-2)
            top = p >= X[-1]; om = np.where(top, 0.0, (X[l+1]-p)/(X[l+1]-X[l])); s = np.where(top, 0.0, (v[j][l+1]-v[j][l])/(X[l+1]-X[l]))
            Gc += -beta*R*R*Pmid[i, j]*s; parts.append((j, l, om))
        upp = -GAM*c**(-GAM-1); fac = upp/(upp - Gc)
        for j, l, om in parts:
            r_ = i*NX + unc
            rows += [r_, r_]; cols += [j*NX + l, j*NX + l + 1]; vals += [fac*beta*R*Pmid[i, j]*om, fac*beta*R*Pmid[i, j]*(1-om)]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nE*NX, nE*NX))
# initial guess: EGM (A = 300 s^2.5) -> c on X
A = b + 300*np.linspace(0, 1, 3001)**2.5
pol = [(np.array([b, b+1e4]), np.array([0., 1e4]))]*nE
for it in range(20000):
    cn = np.array([np.interp(R*A + w*E[j], *pol[j]) for j in range(nE)]); new = []
    for i in range(nE):
        c = (beta*R*(Pmid[i] @ cn**(-GAM)))**(-1/GAM); new.append((np.concatenate([[b], A + c]), np.concatenate([[0.0], c])))
    d = max(np.max(np.abs(new[i][1]-np.interp(new[i][0], *pol[i]))) for i in range(nE)); pol = new
    if d < 1e-11: break
v = np.array([np.interp(X, *pol[i])**(-GAM) for i in range(nE)])
print(f"EGM init: {it} its [{time.time()-t0:.1f}s]")
best = (np.inf, None)
for k in range(12):
    Kv, C, CONS = Kfl(v); res = np.abs(Kv - v).max()
    if res < best[0]: best = (res, v.copy())
    print(f"newton {k}: ||Kv-v||={res:.3e} (rel {np.abs(Kv/v-1).max():.2e}) [{time.time()-t0:.1f}s]")
    if res < 1e-15: break
    J = jac(v, C, CONS); dv = spl.spsolve((sp.identity(nE*NX, format='csc') - J).tocsc(), (Kv - v).ravel())
    vn = v + dv.reshape(nE, NX)
    if k >= 4 and res < 1e-13: vn = Kv          # polish with plain steps once cells settle
    v = vn
vhat = best[1].copy(); print(f'vhat: float residual {best[0]:.3e}')
assert np.all(np.diff(vhat, axis=1) <= 0), "vhat not nonincreasing: not in V"
assert np.all(vhat > 0)
# ================= interval layer =================
TINY = 2.0**-1074
def Iv_up(vj, x):   # upper bound of Iv_j(t) for all real t >= x (Iv nonincreasing)
    l = np.clip(np.searchsorted(X, x, 'right')-1, 0, NX-2)
    x0, x1, v0, v1 = X[l], X[l+1], vj[l], vj[l+1]
    t = np.maximum(D(x - x0), 0.0); dv = np.maximum(D(v0 - v1), 0.0)
    r = U(v0 - D(D(dv*t)/U(x1 - x0))); r = np.minimum(np.maximum(r, v1), v0)
    return np.where(x >= X[-1], vj[-1], r)
def Iv_lo(vj, x):   # lower bound of Iv_j(t) for all real t <= x
    l = np.clip(np.searchsorted(X, x, 'right')-1, 0, NX-2)
    x0, x1, v0, v1 = X[l], X[l+1], vj[l], vj[l+1]
    t = np.maximum(U(x - x0), 0.0); dv = U(v0 - v1)
    r = D(v0 - U(U(dv*t)/D(x1 - x0))); r = np.minimum(np.maximum(r, v1), v0)
    return np.where(x >= X[-1], vj[-1], r)
def G_bounds(vv, i, m, c):
    """[lo, hi] for G_i(c; vv) at the exact doubles m, c (c <= m)."""
    a_lo = np.maximum(D(m - c), 0.0); a_hi = np.maximum(U(m - c), 0.0)
    lo = np.zeros_like(m); hi = np.zeros_like(m); plos, phis = [], []
    for j in range(nE):
        p_lo = D(D(R*a_lo) + E[j]); p_hi = U(U(R*a_hi) + E[j]); plos.append(p_lo); phis.append(p_hi)
        hi = U(hi + U(Pup[i, j]*Iv_up(vv[j], p_lo))); lo = D(lo + D(Plo[i, j]*Iv_lo(vv[j], p_hi)))
    return D(bR_lo*lo), U(bR_hi*hi), plos, phis
def c_encl(vv, i, m, chat, s_up, s_dn):
    """Enclosure [c_lo, c_hi] of c*(m) for EVERY v with vv - s_dn <= v <= vv + s_up (constants s >= 0).
    status: +1 certified constrained, -1 certified unconstrained (c_hi < m), 0 ambiguous (enclosure still valid)."""
    m = np.asarray(m, float); chat = np.minimum(np.asarray(chat, float), m)
    bu = U(bR_hi*s_up); bd = U(bR_hi*s_dn)
    _, Gu_m, _, _ = G_bounds(vv, i, m, m)
    cons = up_lo(m, GAM) >= U(Gu_m + bu)
    clo = np.where(cons, m, 0.0); chi = m.copy(); okl = cons.copy(); okh = cons.copy()
    for k in [4, 64, 2**10, 2**14, 2**20, 2**26, 2**32, 2**40]:
        need = ~(okl & okh)
        if not need.any(): break
        idx = np.where(need)[0]; ch = chat[idx]
        cl = D(ch*(1 - k*2.0**-52)); cl = np.minimum(cl, m[idx]); cu = np.minimum(U(ch*(1 + k*2.0**-52)), m[idx])
        _, Gu, _, _ = G_bounds(vv, i, m[idx], cl)
        gl = up_lo(cl, GAM) >= U(Gu + bu)                       # phi(cl) >= 0  => c* >= cl
        Gl, _, _, _ = G_bounds(vv, i, m[idx], cu)
        gh = up_hi(cu, GAM) <= D(Gl - bd)                       # phi(cu) <= 0  => c* <= cu
        sel = gl & ~okl[idx]; clo[idx[sel]] = cl[sel]; okl[idx[sel]] = True
        sel = gh & ~okh[idx]; chi[idx[sel]] = cu[sel]; okh[idx[sel]] = True
    status = np.where(cons, 1, np.where(okh & (chi < m), -1, 0))
    return clo, chi, status, okl
# ---- 1. residual of one Coleman step at vhat ----
Kc = np.zeros((nE, NX)); Klo = np.zeros((nE, NX)); Khi = np.zeros((nE, NX)); nfail = 0
for i in range(nE):
    ch, _ = croot(vhat, i, X)
    clo, chi, st, okl = c_encl(vhat, i, X, ch, 0.0, 0.0); nfail += (~okl).sum()
    Klo[i] = up_lo(chi, GAM); Khi[i] = up_hi(np.maximum(clo, 1e-300), GAM)
assert nfail == 0, f"lower root bound failed at {nfail} nodes"
r = max(np.max(U(Khi - vhat)), np.max(U(vhat - Klo)), 0.0)
eps = U(r/D(1.0 - bR_hi))
print(f"[rig] r = ||K vhat - vhat|| <= {r:.4e};  beta R <= {bR_hi!r};  eps = r/(1-beta R) <= {eps:.4e}  [{time.time()-t0:.1f}s]")
v_lo = np.maximum(D(vhat - eps), 0.0); v_hi = U(vhat + eps)
# tighten by one monotone step: v* = K v* in [K(vhat - eps), K(vhat + eps)]  (done below via c enclosures with shifts)
# ---- 2. policy at cash nodes, valid for v* ----
cN_lo = np.zeros((nE, NX)); cN_hi = np.zeros((nE, NX)); stN = np.zeros((nE, NX), int)
cellmarg = np.inf; nstraddle_X = 0; consmarg = np.inf; uncmarg = np.inf
def cell_margin(plos, phis, st):
    """min over j of the relative gap of [p_lo,p_hi] to the cash nodes (unconstrained points only); count straddles"""
    mg = np.full(len(st), np.inf); nst = 0
    for p_lo, p_hi in zip(plos, phis):
        l = np.clip(np.searchsorted(X, p_lo, 'right')-1, 0, NX-2)
        inside = (p_lo > X[l]) & (p_hi < X[l+1]) | (p_lo > X[-1])
        g = np.where(p_lo > X[-1], p_lo - X[-1], np.minimum(p_lo - X[l], X[l+1] - p_hi)/(X[l+1]-X[l]))
        g = np.where(st == -1, g, np.inf); mg = np.minimum(mg, g); nst += ((st == -1) & ~inside).sum()
    return mg, nst
for i in range(nE):
    ch, _ = croot(vhat, i, X)
    clo, chi, st, okl = c_encl(vhat, i, X, ch, eps, eps); assert okl.all()
    cN_lo[i], cN_hi[i], stN[i] = clo, chi, st
    _, _, plos, _ = G_bounds(vhat, i, X, chi); _, _, _, phis = G_bounds(vhat, i, X, clo)
    mg, nst = cell_margin(plos, phis, st); cellmarg = min(cellmarg, mg.min()); nstraddle_X += nst
print(f"[rig] cash nodes: constrained {np.sum(stN==1)}, unconstrained {np.sum(stN==-1)}, ambiguous {np.sum(stN==0)}; max c width {np.max(cN_hi-cN_lo):.3e}; "
      f"max rel c width {np.max((cN_hi-cN_lo)/cN_hi):.3e}; eval-point straddles {nstraddle_X}, min rel cell margin {cellmarg:.3e} [{time.time()-t0:.1f}s]")
# kinks of the grid economy in cash: constrained iff m <= mbar_i, mbar_i = G_i(m)^(-1/2) (G at a'=0 independent of m)
mbar = []
for i in range(nE):
    Gl, Gu, _, _ = G_bounds(vhat, i, np.array([1.0]), np.array([1.0]))
    Gl = D(Gl[0] - U(bR_hi*eps)); Gu = U(Gu[0] + U(bR_hi*eps))
    mbar.append((D(1/U(np.sqrt(Gu))), U(1/D(np.sqrt(Gl)))))   # sqrt correctly rounded (IEEE)
astar = [(D(D(lo - E[i])/R), U(U(hi - E[i])/R)) for i, (lo, hi) in enumerate(mbar)]
# ---- 3. policy on the distribution grid Ag (states (a_k, e_i)) ----
g_lo = np.zeros((NA, nE)); g_hi = np.zeros((NA, nE)); c_lo = np.zeros((NA, nE)); c_hi = np.zeros((NA, nE)); stA = np.zeros((NA, nE), int)
cellmargA = np.inf; nstraddle_A = 0; lot_marg = np.inf; nstraddle_lot = 0; ntop = 0
Rag = R*Ag
for i in range(nE):
    m_lo = D(D(Rag) + E[i]); m_hi = U(U(Rag) + E[i])
    m_lo = np.where(Ag == 0, E[i], m_lo); m_hi = np.where(Ag == 0, E[i], m_hi)   # R*0 + e exact
    ch, _ = croot(vhat, i, m_lo); cl1, ch1, st1, ok1 = c_encl(vhat, i, m_lo, ch, eps, eps)
    ch, _ = croot(vhat, i, m_hi); cl2, ch2, st2, ok2 = c_encl(vhat, i, m_hi, ch, eps, eps); assert ok1.all() and ok2.all()
    cons = st2 == 1                                         # constrained at m_hi => at true m (threshold in m)
    c_lo[:, i] = np.where(cons, m_lo, cl1); c_hi[:, i] = np.where(cons, m_hi, ch2)
    g_lo[:, i] = np.where(cons, 0.0, np.maximum(D(m_lo - ch1), 0.0))  # a'(m) nondecreasing in m
    g_hi[:, i] = np.where(cons, 0.0, U(m_hi - cl2))
    stA[:, i] = np.where(cons, 1, np.where((st1 == -1) & (st2 == -1), -1, 0))
    _, _, plos, _ = G_bounds(vhat, i, m_lo, ch1); _, _, _, phis = G_bounds(vhat, i, m_hi, cl2)
    mg, nst = cell_margin(plos, phis, stA[:, i]); cellmargA = min(cellmargA, mg.min()); nstraddle_A += nst
    # lottery cells on Ag
    unc = ~cons; l = np.clip(np.searchsorted(Ag, g_lo[:, i], 'right')-1, 0, NA-2)
    inside = (g_lo[:, i] > Ag[l]) & (g_hi[:, i] < Ag[l+1]); ntop += (unc & (g_hi[:, i] >= Ag[-1])).sum()
    mgl = np.minimum(g_lo[:, i] - Ag[l], Ag[l+1] - g_hi[:, i])/(Ag[l+1]-Ag[l])
    lot_marg = min(lot_marg, np.where(unc, mgl, np.inf).min()); nstraddle_lot += (unc & ~inside).sum()
print(f"[rig] Ag states: constrained {np.sum(stA==1)}, unconstrained {np.sum(stA==-1)}, ambiguous {np.sum(stA==0)}; max g width {np.max(g_hi-g_lo):.3e}; "
      f"cash-eval straddles {nstraddle_A} (min rel margin {cellmargA:.3e}); lottery straddles {nstraddle_lot} (min rel margin {lot_marg:.3e}); g>=Ag_top: {ntop}")
print("[rig] grid kinks a*(e_i) (constrained iff a <= a*):", [(f"{lo:.10f}", f"{hi:.10f}") for lo, hi in astar])
akd = []
for i, (lo, hi) in enumerate(astar):
    if hi < 0: akd.append(None); continue
    l = np.clip(np.searchsorted(Ag, lo, 'right')-1, 0, NA-2); akd.append(float(min(lo - Ag[l], Ag[l+1] - hi)/(Ag[l+1]-Ag[l])))
print("[rig] relative distance of a*(e_i) to nearest Ag node (grid-(N) margin; None = no kink above b):", akd)
out = os.path.join(HERE, 'w1j_policy_P0.npz')
np.savez_compressed(out, X=X, Ag=Ag, E=E, Plo=Plo, Pup=Pup, Pmid=Pmid, beta=beta, R=R, w=w, b=b, gamma=GAM, vhat=vhat, v_lo=v_lo, v_hi=v_hi, eps=eps, r=r, bR_hi=bR_hi,
                    cnode_lo=cN_lo, cnode_hi=cN_hi, status_node=stN, policy_lo=g_lo, policy_hi=g_hi, c_lo=c_lo, c_hi=c_hi, status_A=stA,
                    astar_lo=np.array([a[0] for a in astar]), astar_hi=np.array([a[1] for a in astar]))
summ = dict(r=r, eps=eps, bR_hi=bR_hi, NX=NX, N_v=nE*NX, NA=NA, N_states=NA*nE, nodes_constrained=int(np.sum(stN==1)), nodes_unconstrained=int(np.sum(stN==-1)),
            nodes_ambiguous=int(np.sum(stN==0)), cnode_width_max=float(np.max(cN_hi-cN_lo)), g_width_max=float(np.max(g_hi-g_lo)), A_ambiguous=int(np.sum(stA==0)),
            cash_straddles_nodes=int(nstraddle_X), cash_margin_nodes=float(cellmarg), cash_straddles_A=int(nstraddle_A), cash_margin_A=float(cellmargA),
            lottery_straddles=int(nstraddle_lot), lottery_margin=float(lot_marg), g_at_top=int(ntop), astar=[[float(a), float(c)] for a, c in astar], astar_Ag_rel_margin=akd,
            time_s=time.time()-t0)
json.dump(summ, open(os.path.join(HERE, 'w1j_policy_P0_summary.json'), 'w', newline='\n'), indent=1)
print(json.dumps(summ)); print(f"done [{time.time()-t0:.1f}s]")
