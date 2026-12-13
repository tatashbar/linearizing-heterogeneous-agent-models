"""Tightened nodewise enclosure of v*, margins re-certified on all 8,407 states, theta-bar, and the stationary
distribution D re-enclosed (target ||rad D||_1 <= 1e-8): items (i) and (ii) of the proposition on the invertibility
certificate.

Tightening (mean-value, componentwise Krawczyk) on the box B = [vhat - eps, vhat + eps] of
grid_invertibility/policy_certificate.py: on B every status and every cash cell is constant (certified), so K is C^1
on B with DK(v) = M3(v) >= 0, M3(v) <= Mbar; delta := v* - vhat satisfies |delta| <= |K vhat - vhat| + Mbar |delta|,
so u_{n+1} := min(u_n, r + Mbar u_n), u_0 = eps, keeps |delta| <= u_n at every n (all sums rounded up).
D: exact regeneration sum at z = (0, e_1) with a supervector tail certificate (the method of
mixing_constants/return_tail.py applied to this grid chain). The regeneration loop runs exactly N steps (first argument,
default N = 26000, the value of the stored run, with tail <= 8.8e-19); the result does not depend on the speed of
the machine.
Writes w1j_tight_P0.npz and w1j_tight_P0.json in code/data/grid_invertibility/ (overwrites the stored files).

Run from the repository root:  python3 -I -B code/grid_invertibility/tight_steady_state.py [N]
Needs: numpy, scipy, python-flint.  Run time: about 4 minutes.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, os, sys, json, time, hashlib
import scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.sparse.csgraph import breadth_first_order
from flint import arb, ctx
ctx.prec = 120
t0 = time.time()
HERE = _DATA
from interval_tools import *
eps = float(Z1['eps'])
N_FIX = int(sys.argv[1]) if len(sys.argv) > 1 else 26000   # fixed number of regeneration steps
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
log = {}
# ---------- 1. nodewise residual of one Coleman step at vhat (fine bracket ladder, factor 2) ----------
chat = np.array([croot_float(vhat, i, X) for i in range(nE)])
rvec = np.zeros((nE, NX))
for i in range(nE):
    cl, ch, st, _ = c_encl(vhat, vhat, i, X, X, chat[i])
    assert np.all(cl > 0)
    Klo, Khi = up_lo(ch), up_hi(cl)
    rvec[i] = np.maximum(np.maximum(U(Khi - vhat[i]), U(vhat[i] - Klo)), 0.0)
log['r_sup'] = float(rvec.max()); print(f"[rig] nodewise |K vhat - vhat| <= {rvec.max():.3e} (sup), median {np.median(rvec):.3e}  [{time.time()-t0:.1f}s]")
# ---------- 2. Mbar on the J1 box ----------
def build_M(vlo, vhi, chat):
    rows, cols, vals = [], [], []; info = dict(st=np.zeros((nE, NX), int), cl=np.zeros((nE, NX)), ch=np.zeros((nE, NX)), facmax=0.0,
                                                gapmin=np.inf, pradmax=0.0, ratio=np.inf, inside=True, topgap=np.inf, anytop=False, cmarg=np.inf)
    for i in range(nE):
        cl, ch, st, cm = c_encl(vlo, vhi, i, X, X, chat[i]); info['st'][i], info['cl'][i], info['ch'][i] = st, cl, ch
        assert np.all(st != 0), "ambiguous status on box"
        info['cmarg'] = min(info['cmarg'], float(np.min(cm)))
        un = np.where(st == -1)[0]
        cf = coef(vlo, vhi, i, X[un], X[un], cl[un], ch[un], st[un])
        info['inside'] &= bool(cf['inside'].all()); info['facmax'] = max(info['facmax'], float(cf['fac'][1].max()))
        info['gapmin'] = min(info['gapmin'], float(cf['gap'].min())); info['pradmax'] = max(info['pradmax'], float(cf['prad'].max()))
        info['ratio'] = min(info['ratio'], float((cf['gap']/np.maximum(cf['prad'], 1e-300)).min()))
        info['topgap'] = min(info['topgap'], float(cf['topgap'].min())); info['anytop'] |= bool(cf['anytop'].any())
        info['uncmarg'] = min(info.get('uncmarg', np.inf), float(np.min(D(X[un] - ch[un]))))
        for j in range(nE):
            base = U(U(cf['fac'][1]*bR_hi)*Pup[i, j]); r_ = i*NX + un
            rows += [r_, r_]; cols += [j*NX + cf['L'][:, j], j*NX + cf['L'][:, j] + 1]
            vals += [U(base*cf['om'][:, j, 1]), U(base*cf['on'][:, j, 1])]
    Mb = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nE*NX, nE*NX))
    Mb.sum_duplicates()   # (can only merge entries of the same node pair; rounding of a sum of two upper bounds -> re-bound below)
    return Mb, info
Mb1, inf1 = build_M(D(vhat - eps), U(vhat + eps), chat)
assert inf1['inside'], "cash point straddles a node on the J1 box"
nmax = int(np.diff(Mb1.indptr).max()) + 2
print(f"[rig] J1 box: statuses constant, cash cells constant; max fac <= {inf1['facmax']:.6f}  [{time.time()-t0:.1f}s]")
# ---------- 3. componentwise contraction for |v* - vhat| ----------
u = np.full(nE*NX, eps); r = rvec.ravel()
for it in range(6000):
    un = safe(r + Mb1 @ u, nmax)
    un = np.minimum(u, un)
    if np.array_equal(un, u): break
    u = un
u = u.reshape(nE, NX)
log['u_sup'] = float(u.max()); log['u_iters'] = it
vlo = np.maximum(D(vhat - u), 0.0); vhi = U(vhat + u)
print(f"[rig] tightened: |v* - vhat| <= u, sup u = {u.max():.3e} (was eps = {eps:.3e}), median {np.median(u):.3e}, {it} its  [{time.time()-t0:.1f}s]")
# ---------- 4. node data on the tight box; theta-bar ----------
Mb, inf = build_M(vlo, vhi, chat)
assert inf['inside']
ones = np.ones(nE*NX)
th1 = float(safe(Mb @ ones, nmax).max())
x = ones.copy(); th = {}
for k in range(1, 101):
    x = safe(Mb @ x, nmax)
    if k in (50, 100): th[k] = float(x.max())
log.update(theta1_hi=th1, theta50_hi=th[50], theta100_hi=th[100], bR_maxfac_hi=float(U(bR_hi*inf['facmax'])),
           node_c_width_max=float((inf['ch'] - inf['cl']).max()), node_c_relwidth_max=float(((inf['ch'] - inf['cl'])/inf['ch']).max()),
           node_cons=int((inf['st'] == 1).sum()), node_unc=int((inf['st'] == -1).sum()), node_cash_gap_min=inf['gapmin'],
           node_cash_prad_max=inf['pradmax'], node_cash_gap_over_rad_min=inf['ratio'], node_top_gap=inf['topgap'], node_any_beyond_top=inf['anytop'],
           node_constr_margin_uprime=inf['cmarg'], node_unconstr_margin_cash=inf['uncmarg'])
print(f"[rig] theta1 = max(Mbar 1) <= {th1:.8f}; beta R max fac <= {log['bR_maxfac_hi']:.8f}; theta50 <= {th[50]:.4e}, theta100 <= {th[100]:.4e}")
print(f"[rig] nodes: cons {log['node_cons']}, unc {log['node_unc']}; c width max {log['node_c_width_max']:.3e} (rel {log['node_c_relwidth_max']:.2e}); "
      f"cash gap min {inf['gapmin']:.3e}, cash-point radius max {inf['pradmax']:.3e}, min gap/radius {inf['ratio']:.3e}; top gap {inf['topgap']:.4f}  [{time.time()-t0:.1f}s]")
# ---------- 5. Ag states (all 8,407) ----------
gl = np.zeros((NA, nE)); gh = np.zeros((NA, nE)); clA = np.zeros((NA, nE)); chA = np.zeros((NA, nE)); stA = np.zeros((NA, nE), int)
mlo = np.zeros((NA, nE)); mhi = np.zeros((NA, nE)); A_gap = np.inf; A_prad = 0.0; A_ratio = np.inf; A_top = np.inf; A_anytop = False; A_cm = np.inf
Gb0 = []
for i in range(nE):
    ml = np.where(Ag == 0, E[i], D(D(R*Ag) + E[i])); mh = np.where(Ag == 0, E[i], U(U(R*Ag) + E[i])); mlo[:, i], mhi[:, i] = ml, mh
    ch0 = croot_float(vhat, i, 0.5*ml + 0.5*mh)
    cl, ch, st, cm = c_encl(vlo, vhi, i, ml, mh, ch0); assert np.all(st != 0); stA[:, i] = st; A_cm = min(A_cm, float(cm.min()))
    clA[:, i], chA[:, i] = cl, ch
    a_lo, a_hi = a_bounds(ml, mh, cl, ch); gl[:, i] = np.where(st == 1, 0.0, a_lo); gh[:, i] = np.where(st == 1, 0.0, a_hi)
    un = np.where(st == -1)[0]
    cf = coef(vlo, vhi, i, ml[un], mh[un], cl[un], ch[un], st[un]); assert cf['inside'].all()
    A_gap = min(A_gap, float(cf['gap'].min())); A_prad = max(A_prad, float(cf['prad'].max())); A_ratio = min(A_ratio, float((cf['gap']/cf['prad']).min()))
    A_top = min(A_top, float(cf['topgap'].min())); A_anytop |= bool(cf['anytop'].any())
    z0 = np.zeros(1); Gb0.append((G_bounds(vlo, vhi, i, z0, z0)))
cons = stA == 1
# kinks a*(e_i): constrained iff m <= mbar_i = G_i(a'=0)^(-1/2)
astar = []
for i in range(nE):
    Gl0, Gu0 = Gb0[i][0][0], Gb0[i][1][0]
    mb_lo, mb_hi = D(1/U(np.sqrt(Gu0))), U(1/D(np.sqrt(Gl0)))
    astar.append((D(D(mb_lo - E[i])/R), U(U(mb_hi - E[i])/R)))
cmA = np.zeros((NA, nE))
for i in range(nE): cmA[:, i] = np.where(cons[:, i], D(astar[i][0] - Ag), D(Ag - astar[i][1]))
L = np.clip(np.searchsorted(Ag, gl, 'right') - 1, 0, NA-2); L = np.where(cons, 0, L)
ins = cons | ((gl > Ag[L]) & (gh < Ag[L+1])); assert ins.all(), "lottery straddle"
dn = np.where(cons, np.inf, np.minimum(D(gl - Ag[L]), D(Ag[L+1] - gh)))
log.update(A_cons=int(cons.sum()), A_unc=int((~cons).sum()), A_cash_gap_min=A_gap, A_cash_prad_max=A_prad, A_cash_gap_over_rad_min=A_ratio, A_top_cash_gap=A_top,
           A_any_beyond_Xtop=A_anytop, constr_margin_asset_lo_all=float(cmA.min()), constr_margin_uprime_lo=A_cm,
           delta_node_lo_all=float(dn.min()), g_rad_max=float(np.max(U(gh - gl))/2), g_width_max=float(np.max(U(gh - gl))), top_margin_lo=float(D(Ag[-1] - gh.max())),
           astar=[[float(a), float(b)] for a, b in astar])
gm = 0.5*gl + 0.5*gh; Lf = np.clip(np.searchsorted(Ag, gm, 'right') - 1, 0, NA-2)
fgap = np.where(cons, np.inf, np.minimum(gm - Ag[Lf], Ag[Lf+1] - gm))
print(f"[rig] Ag states (all {NA*nE}): cons {log['A_cons']}, unc {log['A_unc']}, ambiguous 0; g width max {log['g_width_max']:.3e}; delta_node >= {log['delta_node_lo_all']:.4e}; "
      f"constr margin (asset) >= {log['constr_margin_asset_lo_all']:.4e}; cash gap min {A_gap:.3e} vs cash-point radius max {A_prad:.3e} (min ratio {A_ratio:.3e}); "
      f"cash top gap {A_top:.3f}; Ag top margin {log['top_margin_lo']:.6f}  [{time.time()-t0:.1f}s]")
# ---------- 6. lottery kernel and D ----------
NS = NA*nE
dl, dh = D(Ag[L+1] - Ag[L]), U(Ag[L+1] - Ag[L])
om_lo = np.clip(D(D(Ag[L+1] - gh)/dh), 0, 1); om_hi = np.clip(U(U(Ag[L+1] - gl)/dl), 0, 1)
on_lo = np.clip(D(D(gl - Ag[L])/dh), 0, 1); on_hi = np.clip(U(U(gh - Ag[L])/dl), 0, 1)
om_lo[cons] = om_hi[cons] = 1.0; on_lo[cons] = on_hi[cons] = 0.0
log['lot_w_width_max'] = float(max((om_hi-om_lo).max(), (on_hi-on_lo).max())); log['lot_w_width_mean'] = float((om_hi-om_lo).mean())
rows, cols, vlo_, vhi_ = [], [], [], []
kk, ii = np.meshgrid(np.arange(NA), np.arange(nE), indexing='ij'); xs = (kk*nE + ii).ravel()
for tgt, wl, wh, msk in [(L, om_lo, om_hi, np.ones_like(cons)), (L+1, on_lo, on_hi, ~cons)]:
    for j in range(nE):
        sel = msk.ravel()
        rows.append(xs[sel]); cols.append((tgt.ravel()*nE + j)[sel])
        vlo_.append(D(wl.ravel()[sel]*Plo[ii.ravel()[sel], j])); vhi_.append(U(wh.ravel()[sel]*Pup[ii.ravel()[sel], j]))
rows, cols = np.concatenate(rows), np.concatenate(cols)
Lhi = sp.csr_matrix((np.concatenate(vhi_), (rows, cols)), shape=(NS, NS)); Llo = sp.csr_matrix((np.concatenate(vlo_), (rows, cols)), shape=(NS, NS))
assert Lhi.nnz == len(rows)
LThi, LTlo = Lhi.T.tocsr(), Llo.T.tocsr()
z = 0
reach = np.sort(breadth_first_order(Lhi, z, directed=True, return_predecessors=False)); inR = np.zeros(NS, bool); inR[reach] = True
Rn = reach[reach != z]; Q = Lhi[Rn][:, Rn].tocsr()
h = np.ones(len(Rn)); lam = 0
for it in range(30000):
    h2 = Q @ h; l2 = h2.max(); h2 /= l2
    if it > 100 and abs(l2 - lam) < 1e-12 and np.abs(h2-h).max() < 1e-10: h = h2; lam = l2; break
    h = h2; lam = l2
nq = np.diff(Q.indptr); rho_c = None
for f in [1e-3, 1e-2, 3e-2, 1e-1]:
    rp = float(U(lam + f*(1 - lam)))
    hv = spl.spsolve((rp*sp.identity(len(Rn), format='csc') - Q.tocsc()), np.ones(len(Rn)))
    if not np.all(hv > 0): continue
    hv = hv/hv.max()
    if np.all(safe(Q @ hv, int(nq.max())) <= D(rp*hv)): rho_c = rp; h = hv; break
assert rho_c is not None
hmin = float(h.min())
nrow = np.diff(LThi.indptr); mhi_ = U(1/D(1 - gam(nrow + 1))); mlo_ = D(1/U(1 + gam(nrow + 1)))
add = np.where(inR, U((nrow + 1)*TINY), 0.0); add[z] = 0.0
u_lo = np.zeros(NS); u_hi = np.zeros(NS); u_lo[z] = u_hi[z] = 1.0; S_lo = u_lo.copy(); S_hi = u_hi.copy()
def tail(uh): return U(U(safe(float(uh[Rn] @ h), len(Rn))/D(hmin))/D(1 - rho_c))
n = 0
while True:
    n += 1
    u_hi = U(U((LThi @ u_hi)*mhi_) + add); u_hi[z] = 0.0
    u_lo = np.maximum(D(D((LTlo @ u_lo)*mlo_) - add), 0.0); u_lo[z] = 0.0
    S_hi = U(S_hi + u_hi); S_lo = D(S_lo + u_lo)
    if n % 500 == 0:
        T = tail(u_hi)
    if n >= N_FIX: break   # fixed N (the stored run: N = 26000, tail <= 8.8e-19)
Ttail = tail(u_hi)
Etau_lo = D(float(S_lo.sum())*D(1/U(1 + gam(NS)))); Etau_hi = U(safe(float(S_hi.sum()), NS) + Ttail)
D_lo = D(S_lo/Etau_hi); D_hi = np.where(inR, U(U(S_hi + Ttail)/Etau_lo), 0.0)
Dm, Dr = midrad(D_lo, D_hi)
log.update(rho_tail=rho_c, h_min=hmin, N_regen=n, tail=Ttail, Etau=[Etau_lo, Etau_hi], D_l1_width=float((D_hi - D_lo).sum()), D_rad_l1=float(safe(Dr.sum(), NS)),
           D_max_width=float((D_hi - D_lo).max()), D_lo_pos_on_reach=bool(np.all(D_lo[reach] > 0)), N_reach=int(len(reach)))
print(f"[rig] D: supervector rho = {rho_c!r}, h_min {hmin:.3e}; N = {n}, tail <= {Ttail:.2e}; E_z tau in [{Etau_lo:.15f}, {Etau_hi:.15f}]")
print(f"[rig] ||rad D||_1 <= {log['D_rad_l1']:.3e}  (l1 width {log['D_l1_width']:.3e}, max entry width {log['D_max_width']:.3e}); D_lo > 0 on reach: {log['D_lo_pos_on_reach']}  [{time.time()-t0:.1f}s]")
# float gap on this economy
reachk = inR.reshape(NA, nE)
log.update(float_gap_all=float(fgap.min()), float_gap_reach=float(fgap[reachk].min()), delta_node_lo_reach=float(dn[reachk].min()))
# ---------- 7. A_ss, m, lambda_g ----------
a_of = np.repeat(Ag, nE)
A_lo = D(float(D(D_lo*a_of).sum())*D(1/U(1 + gam(NS)))); A_hi = safe(float(U(D_hi*a_of).sum()), NS)
al, de = arb(36)/100, arb(8)/100; rr = arb(R) - 1
mf_lo = arb(A_lo)/((1-al)*(rr+de)); mf_hi = arb(A_hi)/((1-al)*(rr+de))
m_lo_, m_hi_ = float(mf_lo.lower()), float(mf_hi.upper())
dA_lo = D(np.diff(Ag))[:, None]; dA_hi = U(np.diff(Ag))[:, None]
sl_hi = U(U(gh[1:] - gl[:-1])/dA_lo); sl_lo = D(D(gl[1:] - gh[:-1])/dA_hi)
log.update(A_ss=[A_lo, A_hi], m_firm=[m_lo_, m_hi_], lam_g=[float(sl_lo.max()), float(sl_hi.max())])
print(f"[rig] A_ss in [{A_lo:.13f}, {A_hi:.13f}]; m in [{m_lo_:.11f}, {m_hi_:.11f}]; lambda_g in [{sl_lo.max():.12f}, {sl_hi.max():.12f}]")
np.savez_compressed(os.path.join(HERE, 'w1j_tight_P0.npz'), vlo=vlo, vhi=vhi, u=u, rvec=rvec, chat=chat, node_cl=inf['cl'], node_ch=inf['ch'], node_st=inf['st'],
    m_lo=mlo, m_hi=mhi, c_lo=clA, c_hi=chA, g_lo=gl, g_hi=gh, status_A=stA, lot_cell=L, om_lo=om_lo, om_hi=om_hi, on_lo=on_lo, on_hi=on_hi,
    D_lo=D_lo.reshape(NA, nE), D_hi=D_hi.reshape(NA, nE), reach=reach, supervector_h=h, rho_tail=rho_c, A_lo=A_lo, A_hi=A_hi, m_lo_firm=m_lo_, m_hi_firm=m_hi_,
    slope_cell_hi=sl_hi, slope_cell_lo=sl_lo, theta1_hi=th1, theta50_hi=th[50], theta100_hi=th[100], label="CERTIFIED (outward rounding)")
log['time_s'] = time.time() - t0
json.dump(log, open(os.path.join(HERE, 'w1j_tight_P0.json'), 'w', newline='\n'), indent=1, default=float)
print(json.dumps(log, default=float)); print(f"done [{time.time()-t0:.1f}s]")
