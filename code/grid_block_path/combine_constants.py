"""Combines the box certificate (hk_box_<TAG>.json and .npz) into the constants of (H-K_grid): the componentwise
derivative majorant u of the backward block, the state weights w, the forward constants, C_eta, delta_1 and the
validity radius of the implicit function theorem. Scalar algebra in Arb (100 bits). Argument: TAG (default E1e-9).
Writes hk_constants_<TAG>.json in code/data/grid_block_path/.

Run from the repository root:  python3 -I -B code/grid_block_path/combine_constants.py
Needs: numpy, python-flint.  Run time: a few seconds.  Saved output: code/outputs/combine_constants.txt.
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
import numpy as np, sys, json, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from box_tools import *
from flint import arb, ctx
ctx.prec = 100
tag = sys.argv[1] if len(sys.argv) > 1 else 'E1e-9'
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
J = json.load(open(os.path.join(_DATA, f'hk_box_{tag}.json'))); Z = np.load(os.path.join(_DATA, f'hk_box_{tag}.npz'))
assert J['mono_ok'] and J['nodes_ok'] and J['states_ok'] and J['node_status_equal_to_tight'] and J['status_A_equal_to_tight'] and J['lottery_cells_equal_to_tight']
up = lambda x: float(x.upper()); a_ = lambda x: arb(float(x))
eps, r = a_(J['eps']), a_(J['r'])
thU, kaR, MK, MG, lamU, dAmin = (a_(J[k]) for k in ('theta_U', 'kappa_R', 'M_K', 'M_Gamma', 'lambda_U', 'dA_min'))
sP = float(max(U(U(U(U(U(U(Pup[i,0]+Pup[i,1])+Pup[i,2])+Pup[i,3])+Pup[i,4])+Pup[i,5])+Pup[i,6]) for i in range(nE)))
out = dict(tag=tag, inputs=dict(J['inputs'], **{f'hk_box_{tag}.json': md5(os.path.join(_DATA, f'hk_box_{tag}.json')),
           f'hk_box_{tag}.npz': md5(os.path.join(_DATA, f'hk_box_{tag}.npz')), 'combine_constants.py': md5(os.path.abspath(__file__))}), sumPup=sP)
# ---- backward block, uniform constants ----
assert up(thU) < 1
delta1 = arb('0.99')*min(r, eps*(1 - thU)/kaR)
L_V = kaR/(1 - thU)
L_V2 = MK*(L_V + 1)**2/(1 - thU)
# ---- componentwise majorant u >= sup_t |DV_t(p) h| / ||h|| (nodes) ----
thN, kaN, LN = Z['thN'], Z['kaN'], Z['LN']
th_eff = up(thU*arb(sP)); assert th_eff < 1
u = np.full((nE, NX), up(kaR/(1 - arb(th_eff)))); u[Z['stN'] == -1] = u[Z['stN'] == -1]; u[Z['stN'] == 1] = 0.0
def Mbar(u):
    s = np.zeros((nE, NX))
    for j in range(nE):
        mj = np.maximum(u[j][LN[:, :, j]], u[j][LN[:, :, j] + 1])
        s = U(s + U(Pup[:, j][:, None]*mj))
    return np.where(Z['stN'] == -1, U(kaN + U(thN*s)), 0.0)
for it in range(3000):
    un = np.minimum(u, Mbar(u))
    if np.array_equal(un, u): break
    u = un
out.update(u_iters=it, u_max=float(u.max()), u_median=float(np.median(u[Z['stN'] == -1])))
# ---- state weights w(x) >= sup ||D g_t(x)|| ----
LA, stA = Z['LA'], Z['stA']
sv = np.zeros((NA, nE))
for i in range(nE):
    for j in range(nE):
        sv[:, i] = U(sv[:, i] + U(Pup[i, j]*np.maximum(u[j][LA[:, i, j]], u[j][LA[:, i, j] + 1])))
w = np.where(stA == -1, U(U(U(Z['GvA']*sv) + Z['GnA']) + Z['GcA']), 0.0)
w_unif = np.where(stA == -1, U(U(U(Z['GvA']*up(L_V)) + Z['GnA']) + Z['GcA']), 0.0)
dA_lo = D(np.diff(Ag))
W2 = float(U(U(w[1:] + w[:-1])/dA_lo[:, None]).max())
LG = a_(w.max()); LGu = a_(w_unif.max())
kmax = np.unravel_index(np.argmax(w), w.shape); kW2 = np.unravel_index(np.argmax(U(w[1:] + w[:-1])/dA_lo[:, None]), (NA-1, nE))
# ---- forward block ----
assert up(lamU) < 1
L_A = 1/(1 - lamU)
L_A2 = 4/(dAmin*(1 - lamU)**2)                  # sup ||D^2 A_t|| on W (all directions)
C_A2 = 2*LG*a_(W2)/(1 - lamU)**2                 # D^2 A_t on directions bounded by w
L_G2 = MG*(L_V + 2)**2 + a_(J['Gam_v_max'])*L_V2
C_eta = C_A2 + L_A*L_G2
C_eta_unif = L_A2*LGu**2 + L_A*L_G2
Gamma = arb('0.7357')
out.update(delta_1=up(delta1), delta_1_lo=float(delta1.lower()), theta_U=J['theta_U'], kappa_R=J['kappa_R'], L_V=up(L_V), M_K=J['M_K'], L_V2=up(L_V2),
           L_G_weighted=up(LG), L_G_uniform=up(LGu), argmax_w=[int(kmax[0]), int(kmax[1])], W2=W2, argmax_W2=[int(kW2[0]), int(kW2[1])],
           lambda_U=J['lambda_U'], L_A=up(L_A), L_A2=up(L_A2), C_A2=up(C_A2), M_Gamma=J['M_Gamma'], L_G2=up(L_G2), C_eta=up(C_eta), C_eta_uniform=up(C_eta_unif),
           J_rowsum_bound=up(L_A*LG), eta_at_delta1=up(C_eta*delta1), IFT_radius_eta_le_half_over_Gamma=float((1/(2*Gamma*C_eta)).lower()),
           rho_g=J['rho_g'], delta_node_box=J['delta_node_box'])
for k, v in out.items():
    if k != 'inputs': print(f"{k:32s} {v}")
json.dump(out, open(os.path.join(_DATA, f'hk_constants_{tag}.json'), 'w', newline='\n'), indent=1, default=float)
