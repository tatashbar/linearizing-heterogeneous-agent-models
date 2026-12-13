"""Box certificate for (H-K_grid) (proposition on the fixed-cash-grid economy at P0, conditional on Hypothesis AM):
on the box B(eps, r) = {v: vlo* - eps <= v <= vhi* + eps} x {R, R_c in [R_ss - r, R_ss + r]} (vlo*, vhi* = the
certified nodewise enclosure of v* from grid_invertibility/tight_steady_state.py), every (G1)/(G2) assignment is
constant, and the derivative constants of the node map K and of the state policy Gamma are enclosed.
Arguments: EPS R_RAD TAG. Writes hk_box_<TAG>.json and hk_box_<TAG>.npz in code/data/grid_block_path/.

Run from the repository root:  python3 -I -B code/grid_block_path/box_enclosure.py 1e-9 2.2727272727272728e-11 E1e-9
Needs: numpy.  Run time: under a minute.  Saved output: code/outputs/box_enclosure.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_block_path'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_block_path/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '1'
import numpy as np, sys, json, time, hashlib
t0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from box_tools import *
eps, rr, tag = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
T = np.load(os.path.join(W1J, 'w1j_tight_P0.npz'))
vlo0, vhi0 = T['vlo'], T['vhi']
R_lo, R_hi = D(R_ss - rr), U(R_ss + rr)
set_box(R_lo, R_hi)
log = dict(eps=eps, r=rr, R_lo=R_lo, R_hi=R_hi, bR_hi=BOX['bR_hi'],
           inputs={'w1j_tight_P0.npz': md5(os.path.join(W1J, 'w1j_tight_P0.npz')), 'w1j_policy_P0.npz': md5(os.path.join(W1J, 'w1j_policy_P0.npz')),
                   'box_tools.py': md5(os.path.join(HERE, 'box_tools.py')), 'box_enclosure.py': md5(os.path.abspath(__file__))})
assert BOX['bR_hi'] < 1.0
vlo = np.maximum(D(vlo0 - eps), 0.0); vhi = U(vhi0 + eps)
# (M) every v in the box is strictly decreasing in k: min_k (vlo*_k - vhi*_{k+1}) > 2 eps
mg = float(D(vlo0[:, :-1] - vhi0[:, 1:]).min()); log['mono_gap'] = mg; log['mono_ok'] = bool(mg > U(2*eps)) and bool(vlo.min() > 0)
vhat = 0.5*vlo0 + 0.5*vhi0
# ---------- nodes ----------
thN = np.zeros((nE, NX)); kaN = np.zeros((nE, NX)); LN = np.zeros((nE, NX, nE), int); stN = np.zeros((nE, NX), int)
th = 0.0; ka = 0.0; MK = 0.0; ok = True; ngap = np.inf; ntop = np.inf; ncm = np.inf; nunc = np.inf; ncons = 0; nst_eq = True
for i in range(nE):
    chat = croot_float(vhat, i, X)
    cl, ch, st, cm = c_encl(vlo, vhi, i, X, X, chat)
    ok &= bool(np.all(st != 0)); ncons += int((st == 1).sum()); ncm = min(ncm, float(cm.min()))
    nst_eq &= bool(np.array_equal(st, T['node_st'][i]))
    un = np.where(st == -1)[0]
    nunc = min(nunc, float(D(X[un] - ch[un]).min()))
    cf = coef(vlo, vhi, i, X[un], X[un], cl[un], ch[un])
    ok &= bool(cf['inside'].all()) and not bool(cf['anytop'].any())
    ngap = min(ngap, float(cf['gap'].min())); ntop = min(ntop, float(cf['topgap'].min()))
    db = deriv_bounds(cf, cl[un])
    thN[i, un] = db['theta']; kaN[i, un] = db['kappa']; LN[i, un] = cf['L']; stN[i] = st
    th = max(th, float(db['theta'].max())); ka = max(ka, float(db['kappa'].max())); MK = max(MK, float(db['M2'].max()))
log.update(nodes_ok=ok, node_status_equal_to_tight=nst_eq, node_cons=ncons, node_cash_gap_min=ngap, node_top_gap=ntop,
           node_constr_margin_uprime=ncm, node_unconstr_margin_cash=nunc, theta_U=th, kappa_R=ka, M_K=MK)
print(f"[nodes] ok={ok} status==tight {nst_eq} cons={ncons} gap>={ngap:.3e} top>={ntop:.3f} cm>={ncm:.3e} uncm>={nunc:.3e} theta_U<={th:.8f} kappa_R<={ka:.6e} M_K<={MK:.6e} [{time.time()-t0:.1f}s]")
# ---------- states ----------
gl = np.zeros((NA, nE)); gh = np.zeros((NA, nE)); stA = np.zeros((NA, nE), int)
Gv = 0.0; MG = 0.0; LGrow = []; aok = True; agap = np.inf; atop = np.inf; acm = np.inf
LA = np.zeros((NA, nE, nE), int); GvA = np.zeros((NA, nE)); GnA = np.zeros((NA, nE)); GcA = np.zeros((NA, nE))
for i in range(nE):
    ml = np.where(Ag == 0, E[i], D(D(R_lo*Ag) + E[i])); mh = np.where(Ag == 0, E[i], U(U(R_hi*Ag) + E[i]))
    ch0 = croot_float(vhat, i, 0.5*ml + 0.5*mh)
    cl, ch, st, cm = c_encl(vlo, vhi, i, ml, mh, ch0)
    aok &= bool(np.all(st != 0)); stA[:, i] = st; acm = min(acm, float(cm.min()))
    a_lo, a_hi = a_bounds(ml, mh, cl, ch)
    gl[:, i] = np.where(st == 1, 0.0, a_lo); gh[:, i] = np.where(st == 1, 0.0, a_hi)
    un = np.where(st == -1)[0]
    cf = coef(vlo, vhi, i, ml[un], mh[un], cl[un], ch[un])
    aok &= bool(cf['inside'].all()) and not bool(cf['anytop'].any())
    agap = min(agap, float(cf['gap'].min())); atop = min(atop, float(cf['topgap'].min()))
    db = deriv_bounds(cf, cl[un], a_state=Ag[un])
    LA[un, i] = cf['L']; GvA[un, i] = db['Gam_v']; GnA[un, i] = db['Gam_n']; GcA[un, i] = db['Gam_c']
    MG = max(MG, float(db['M2'].max()))
cons = stA == 1
st_eq = bool(np.array_equal(stA, T['status_A']))
L = np.clip(np.searchsorted(Ag, gl, 'right') - 1, 0, NA-2); L = np.where(cons, 0, L)
ins = cons | ((gl > Ag[L]) & (gh < Ag[L+1]))
lot_eq = bool(np.array_equal(np.where(cons, 0, L), np.where(cons, 0, T['lot_cell'])))
dn = np.where(cons, np.inf, np.minimum(D(gl - Ag[L]), D(Ag[L+1] - gh)))
rho_g = float(np.max(U(gh - gl)))                    # sup over box of |g - g*| (g* in the same enclosure)
dA_lo = D(np.diff(Ag)); dAmin = float(dA_lo.min())
sl = np.maximum(U(gh[1:] - gl[:-1]), U(gh[:-1] - gl[1:]))
lam_U = float(U(sl/dA_lo[:, None]).max())
log.update(states_ok=aok and bool(ins.all()), status_A_equal_to_tight=st_eq, lottery_cells_equal_to_tight=lot_eq, A_cons=int(cons.sum()),
           A_cash_gap_min=agap, A_top_cash_gap=atop, A_constr_margin_uprime=acm, delta_node_box=float(dn.min()), rho_g=rho_g,
           top_margin=float(D(Ag[-1] - gh.max())), dA_min=dAmin, lambda_U=lam_U,
           Gam_v_max=float(GvA.max()), Gam_n_max=float(GnA.max()), Gam_c_max=float(GcA.max()), M_Gamma=MG)
np.savez_compressed(os.path.join(_DATA, f'hk_box_{tag}.npz'), GvA=GvA, GnA=GnA, GcA=GcA, gl=gl, gh=gh, stA=stA, thN=thN, kaN=kaN, LN=LN, stN=stN, LA=LA)
print(f"[states] ok={log['states_ok']} status==tight {st_eq} cells==tight {lot_eq} cons={int(cons.sum())} cashgap>={agap:.3e} cm>={acm:.3e} "
      f"delta_node(box)>={dn.min():.3e} rho_g<={rho_g:.3e} lambda_U<={lam_U:.8f} Gv<={GvA.max():.4e} Gn<={GnA.max():.4e} Gc<={GcA.max():.4e} M_G<={MG:.4e} [{time.time()-t0:.1f}s]")
log['time_s'] = time.time() - t0
json.dump(log, open(os.path.join(_DATA, f'hk_box_{tag}.json'), 'w', newline='\n'), indent=1, default=float)
