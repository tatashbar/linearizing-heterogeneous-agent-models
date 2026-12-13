"""Enclosure of the sequence-space Jacobian J and of DF for the fixed-cash-grid economy at P0 (items (ii) and (iii)
of the proposition on the invertibility certificate): exact forward-mode psi/y/p/q, the exact slope recursion ell,
F by the fake-news identity, J, DF, the band of the symbol (with the remainders of Lemma on the tail in a_rad,
M = T_c - 1), eps_a, tau, rho_N and eta_N.
All quantities mid-rad and outward-rounded (Higham gamma_n a-priori bounds for every product and sum; elementwise
operations moved one ulp outward). Inputs: w1j_tight_P0.npz/.json and W1J_ss.npz. Writes W1J_DF.npz, J.npz,
W1J_band.npz, W1J_KJ.npz, W1J_F_blk*.npz, W1J_ell.npz, W1J_psi.npz, W1J_rho_eps.json, W1J_eta.json and
w1j_stageB_log.json in code/data/grid_invertibility/ (W1J_DF.npz, J.npz, W1J_KJ.npz and W1J_F_blk0-9 are large and
are in the data archive; see DATA.md). A floating-point cross-check with float_J_NONCERT.npz is skipped when that
file is absent (it is not part of this folder).

Run from the repository root:  python3 -I -B code/grid_invertibility/jacobian_enclosure.py
Needs: numpy, scipy.  Run time: about 5 minutes; memory about 2 GB.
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
import scipy.sparse as sp
t0 = time.time()
HERE = _DATA
from interval_tools import *
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
TC = 1000; M = TC - 1; NS = NA*nE; NC = (NA-1)*nE
TT = np.load(os.path.join(HERE, 'w1j_tight_P0.npz')); TJ = json.load(open(os.path.join(HERE, 'w1j_tight_P0.json')))
SS = np.load(os.path.join(HERE, 'W1J_ss.npz'))
vlo, vhi = TT['vlo'], TT['vhi']
m_mid = float(SS['m_mid'][0]); m_rad = float(SS['m_rad'][0])          # m ONLY from the npz
theta1 = float(TT['theta1_hi']); lamg = float(TJ['lam_g'][1])
D_lo, D_hi = TT['D_lo'].ravel(), TT['D_hi'].ravel(); Dm, Dr = midrad(D_lo, D_hi)
gl, gh, stA, L = TT['g_lo'], TT['g_hi'], TT['status_A'], TT['lot_cell']
LAB = "CERTIFIED (outward-rounded mid-rad enclosures, rounding model of the invertibility certificate; uses the fake-news lemma and the window and tail lemmas), fixed-cash-grid economy at P0"
log = {}
def sp_from(rows, cols, lo, hi, shape):
    mid, rad = midrad(lo, hi)
    Am = sp.csr_matrix((mid, (rows, cols)), shape=shape); Ar = sp.csr_matrix((rad, (rows, cols)), shape=shape)
    return Am, Ar, abs(Am)
# ================= (f) coefficients at cash nodes: M3 and z =================
rows, cols, lo_, hi_ = [], [], [], []; zlo = np.zeros(nE*NX); zhi = np.zeros(nE*NX)
for i in range(nE):
    st = TT['node_st'][i]; un = np.where(st == -1)[0]; cl, ch = TT['node_cl'][i][un], TT['node_ch'][i][un]
    cf = coef(vlo, vhi, i, X[un], X[un], cl, ch, st[un]); assert cf['inside'].all()
    for j in range(nE):
        base_lo = D(D(cf['fac'][0]*bR_lo)*Plo[i, j]); base_hi = U(U(cf['fac'][1]*bR_hi)*Pup[i, j]); r_ = i*NX + un
        rows += [r_, r_]; cols += [j*NX + cf['L'][:, j], j*NX + cf['L'][:, j] + 1]
        lo_ += [D(base_lo*cf['om'][:, j, 0]), D(base_lo*cf['on'][:, j, 0])]; hi_ += [U(base_hi*cf['om'][:, j, 1]), U(base_hi*cf['on'][:, j, 1])]
    Q = (D(cf['upv'][0] - U(cf['Gc'][1]*cf['a'][1])), U(cf['upv'][1] - D(cf['Gc'][0]*cf['a'][0])))
    zz = imul(cf['fac'], Q); zz = (D(zz[0]/R), U(zz[1]/R))      # R > 0 exact double
    zlo[i*NX + un], zhi[i*NX + un] = zz
rows, cols = np.concatenate(rows), np.concatenate(cols)
Mm, Mr, Mabs = sp_from(rows, cols, np.concatenate(lo_), np.concatenate(hi_), (nE*NX, nE*NX))
nM = int(np.diff(Mm.indptr).max())
log['M3_rowsum_hi'] = float(safe(abs(Mm) @ np.ones(nE*NX) + Mr @ np.ones(nE*NX), nM).max())
print(f"M3: nnz {Mm.nnz}, max row sum of upper entries {log['M3_rowsum_hi']:.8f} (theta1 job1 {theta1:.8f})  [{time.time()-t0:.1f}s]")
# ================= (f) coefficients at Ag states: Psi, psi0, psi1, W3 =================
rows, cols, lo_, hi_ = [], [], [], []
p0 = [np.zeros(NS), np.zeros(NS)]; p1 = [np.zeros(NS), np.zeros(NS)]; w3s = np.zeros(NS)
for i in range(nE):
    un = np.where(stA[:, i] == -1)[0]
    cf = coef(vlo, vhi, i, TT['m_lo'][un, i], TT['m_hi'][un, i], TT['c_lo'][un, i], TT['c_hi'][un, i], stA[un, i]); assert cf['inside'].all()
    x = un*nE + i
    for j in range(nE):
        blo = D(D(bR_lo*Plo[i, j])/cf['den'][1]); bhi = U(U(bR_hi*Pup[i, j])/cf['den'][0])
        rows += [x, x]; cols += [j*NX + cf['L'][:, j], j*NX + cf['L'][:, j] + 1]
        lo_ += [D(blo*cf['om'][:, j, 0]), D(blo*cf['on'][:, j, 0])]; hi_ += [U(bhi*cf['om'][:, j, 1]), U(bhi*cf['on'][:, j, 1])]
    a_ = Ag[un]
    p0[0][x] = D(a_*cf['fac'][0]); p0[1][x] = U(a_*cf['fac'][1])
    Q = (D(cf['upv'][0] - U(cf['Gc'][1]*cf['a'][1])), U(cf['upv'][1] - D(cf['Gc'][0]*cf['a'][0])))
    p1[0][x], p1[1][x] = idiv_pos(Q, (D(R*cf['den'][0]), U(R*cf['den'][1])))
    w3s[x] = U(U(bR_hi*U(np.sum(Pup[i])*(1 + 8*UR)))/cf['den'][0])     # beta R sum_j P_ij / (|u''| + G_c), upper
    # consistency: these g enclosures equal those of tight_steady_state.py
    assert np.all(cf['a'][0] <= gh[un, i]) and np.all(cf['a'][1] >= gl[un, i])
rows, cols = np.concatenate(rows), np.concatenate(cols)
Pm_, Pr_, Pabs = sp_from(rows, cols, np.concatenate(lo_), np.concatenate(hi_), (NS, nE*NX))
nP = int(np.diff(Pm_.indptr).max())
W3 = float(safe(float(D_hi @ w3s), NS)); log['W3_hi'] = W3
w3vec = safe(abs(Pm_).T @ D_hi + Pr_.T @ D_hi, NS)                  # w3 = D^T Psi (upper, per node)
print(f"Psi: nnz {Pm_.nnz}; W3 <= {W3:.6f}  [{time.time()-t0:.1f}s]")
# aggregation x -> (cell of g(x), i) over unconstrained states with D_hi > 0
xs = np.arange(NS); kk, ii = xs//nE, xs % nE
use = (stA.ravel() == -1) & (D_hi > 0)
Agg = sp.csr_matrix((np.ones(use.sum()), ((L.ravel()*nE + ii)[use], xs[use])), shape=(NC, NS)); nAgg = int(np.diff(Agg.indptr).max())
# ================= psi_s, y_s, p_s, q_s, Y_s, W_s =================
S1 = TC + 1
Wm = np.zeros((NC, S1)); Wr = np.zeros((NC, S1)); WrD = np.zeros((NC, S1))
p_hi = np.zeros(S1); q_hi = np.zeros(S1); Y_hi = np.zeros(S1); F0m = np.zeros(S1); F0r = np.zeros(S1); F0rD = np.zeros(S1)
def push(s, psm, psr):
    a = np.abs(psm) + psr
    p_hi[s] = safe(float(D_hi @ a), NS); q_hi[s] = float(U(a.max()))
    pm = Dm*psm
    prD = U(Dr*a)
    pr = U(U(U(Dm*psr) + prD) + U(2*UR*np.abs(pm)))
    Wm[:, s] = Agg @ pm; Wr[:, s] = safe(Agg @ pr + gam(nAgg)*(Agg @ np.abs(pm)), nAgg); WrD[:, s] = safe(Agg @ prD, nAgg)
    F0m[s] = float(pm.sum()); F0r[s] = safe(float(pr.sum()) + gam(NS)*float(np.abs(pm).sum()), NS); F0rD[s] = safe(float(prD.sum()), NS)
push(0, *midrad(*p0)); push(1, *midrad(*p1))
ym, yr = midrad(zlo, zhi)
for s in range(2, S1):
    Y_hi[s] = float(U((np.abs(ym) + yr).max()))
    psm, psr = mr_matvec(Pm_, Pr_, Pabs, ym, yr, nP); push(s, psm, psr)
    if s < TC: ym, yr = mr_matvec(Mm, Mr, Mabs, ym, yr, nM)
log.update(Y_hi_Tc=Y_hi[TC], p_hi=[p_hi[k] for k in (0, 1, 2, 20, 60, 300, 1000)], q_hi=[q_hi[k] for k in (0, 1, 2, 20, 60, 300, 1000)],
           y_rad_over_Y_Tc=float(yr.max()/max(Y_hi[TC], 1e-300)))
print(f"psi: p_0..={p_hi[[0,1,2,20,60]]}, p_300={p_hi[300]:.3e}, p_1000={p_hi[1000]:.3e}; q_1={q_hi[1]:.4f}; Y_1000={Y_hi[TC]:.3e}  [{time.time()-t0:.1f}s]")
# ================= (e) ell_t: exact slope recursion =================
Ab = Ag; dal = D(np.diff(Ab)); dah = U(np.diff(Ab))
S0lo = D(D(gl[1:] - gh[:-1])/dah[:, None]); S0hi = U(U(gh[1:] - gl[:-1])/dal[:, None])
rows, cols, lo_, hi_ = [], [], [], []
for i in range(nE):
    Lk, Lk1 = L[:-1, i], L[1:, i]; assert np.all(Lk1 >= Lk)
    span = Lk1 - Lk; gkl, gkh, g1l, g1h = gl[:-1, i], gh[:-1, i], gl[1:, i], gh[1:, i]
    for d in range(int(span.max()) + 1):
        v = span >= d; c = Lk + d
        cc = np.minimum(c, NA-2)
        same = span == 0; first = (d == 0) & (span > 0); last = (d == span) & (span > 0)
        llo = np.where(same, np.maximum(D(g1l - gkh), 0.0), np.where(first, D(Ab[cc+1] - gkh), np.where(last, D(g1l - Ab[cc]), D(Ab[cc+1] - Ab[cc]))))
        lhi = np.where(same, U(g1h - gkl), np.where(first, U(Ab[cc+1] - gkl), np.where(last, U(g1h - Ab[cc]), U(Ab[cc+1] - Ab[cc]))))
        v &= lhi > 0
        k_ = np.where(v)[0]
        rows.append(k_*nE + i); cols.append(cc[k_]*nE + i)
        lo_.append(np.maximum(D(llo[k_]/dah[k_]), 0.0)); hi_.append(U(lhi[k_]/dal[k_]))
rows, cols = np.concatenate(rows), np.concatenate(cols)
Bm, Br, Babs = sp_from(rows, cols, np.concatenate(lo_), np.concatenate(hi_), (NC, NC)); nB = int(np.diff(Bm.indptr).max())
PmT, PrT = midrad(Plo, Pup); PmT, PrT = PmT.T.copy(), PrT.T.copy()
Sm, Sr = midrad(S0lo.ravel(), S0hi.ravel())
SIGm = np.zeros((TC, NC)); SIGr = np.zeros((TC, NC)); ell = np.zeros(TC + 1)
for t in range(TC + 1):
    S2m, S2r = Sm.reshape(NA-1, nE), Sr.reshape(NA-1, nE)
    sm = S2m @ PmT; sr = safe(np.abs(S2m) @ PrT + S2r @ (np.abs(PmT) + PrT) + gam(7)*(np.abs(S2m) @ np.abs(PmT)), 7)
    sm, sr = sm.ravel(), sr.ravel()
    ell[t] = float(U((np.abs(sm) + sr).max()))
    if t < TC: SIGm[t], SIGr[t] = sm, sr; Sm, Sr = mr_matvec(Bm, Br, Babs, sm, sr, nB)
log.update(ell_hi=[ell[k] for k in (0, 1, 100, 200, 300, 500, 800, 1000)], sig_rad_max=float(SIGr.max()))
print(f"ell: {[f'{ell[k]:.3e}' for k in (0,100,200,400,600,800,1000)]}; max sigma rad {SIGr.max():.2e}  [{time.time()-t0:.1f}s]")
# ================= (g) F via the fake-news identity =================
F_m = np.zeros((S1, S1)); F_r = np.zeros((S1, S1)); F_rD = np.zeros((S1, S1))
F_m[0], F_r[0], F_rD[0] = F0m, F0r, F0rD
As = np.abs(SIGm); Aw = np.abs(Wm)
F_m[1:] = SIGm @ Wm
F_r[1:] = safe(As @ Wr + SIGr @ (Aw + Wr) + gam(NC)*(As @ Aw), NC)
F_rD[1:] = safe(As @ WrD + SIGr @ WrD, NC)
del As, Aw
print(f"F: |F_00|={F_m[0,0]:.6f}, max F rad {F_r.max():.3e}, max F rad from D {F_rD.max():.3e}  [{time.time()-t0:.1f}s]")
# ================= (h) J, DF =================
Jm = np.zeros((S1, S1)); Jr = np.zeros((S1, S1)); JrD = np.zeros((S1, S1))
Jm[0], Jr[0], JrD[0] = F_m[0], F_r[0], F_rD[0]
for t in range(1, S1):
    Jm[t, 0], Jr[t, 0], JrD[t, 0] = F_m[t, 0], F_r[t, 0], F_rD[t, 0]
    sm_ = Jm[t-1, :-1] + F_m[t, 1:]
    Jr[t, 1:] = U(U(Jr[t-1, :-1] + F_r[t, 1:]) + U(UR*2*np.abs(sm_))); Jm[t, 1:] = sm_
    JrD[t, 1:] = U(JrD[t-1, :-1] + F_rD[t, 1:])
DFm = Jm[:TC, 1:].copy(); DFr = Jr[:TC, 1:].copy(); DFrD = JrD[:TC, 1:].copy(); ix = np.arange(TC)
dd = DFm[ix, ix] + m_mid; DFr[ix, ix] = U(U(DFr[ix, ix] + m_rad) + U(2*UR*np.abs(dd))); DFm[ix, ix] = dd
# ================= majorants f, g and tails =================
lam = lamg; th = theta1; PMAX = 6000
f = np.zeros(PMAX + 1); f[0] = 1.0; f[1:TC+2] = ell[:TC+1]
for p_ in range(TC + 2, PMAX + 1): f[p_] = U(f[p_-1]*lam)              # ell_{p-1} <= ell_TC lam^{p-1-TC}
g = np.zeros(PMAX + 1); g[:TC+1] = p_hi; g[TC+1] = U(U(W3*Y_hi[TC])*th)
for q_ in range(TC + 2, PMAX + 1): g[q_] = U(g[q_-1]*th)              # p_q <= W3 Y_TC theta^{q-TC}
lt = U(lam*th); geo = U(1/D(1 - lt))
fR = U(f[PMAX]*U(lam/D(1 - lam))); gR = U(g[PMAX]*U(th/D(1 - th)))   # sum_{p>PMAX} f_p, sum_{q>PMAX} g_q
def ssum(v): return safe(float(np.sum(v)), len(v) + 1)
Fge = lambda n: U(ssum(f[n:]) + fR)          # F_{>=n}
Gge = lambda n: U(ssum(g[n:]) + gR)          # G_{>=n}
F0 = Fge(0); Lf = Fge(1); G0 = Gge(0)
tau = U(U(Lf*Gge(TC+1)) + U(Gge(2)*Fge(TC+1)))
tau_band = U(U(G0*Fge(TC+1)) + U(F0*Gge(TC+1)))
eps_a = U(U(G0*Fge(M)) + U(F0*Gge(M+2)))
log.update(tau=tau, tau_band=tau_band, eps_a=eps_a, F_ge_TC1=Fge(TC+1), G_ge_TC1=Gge(TC+1), Lambda_f=Lf, G0=G0)
# per-diagonal remainders t_n (pairs with max(p,q) > TC), n = k-1, k = -M..M
ks = np.arange(-M, M+1); tn = np.zeros(len(ks))
I = np.arange(PMAX - TC - 2)
for idx, k in enumerate(ks):
    n = k - 1
    if n >= 0:
        i0 = max(0, TC - n + 1); ii_ = np.arange(i0, PMAX - n + 1); v = U(f[n + ii_]*g[ii_])
        rem = U(U(f[PMAX]*g[PMAX - n])*geo)   # i > PMAX-n: ratio <= lam*th
    else:
        dg = -n; i0 = TC - dg + 1; ii_ = np.arange(i0, PMAX - dg + 1); v = U(f[ii_]*g[dg + ii_])
        rem = U(U(f[PMAX - dg]*g[PMAX])*geo)
    tn[idx] = U(ssum(v) + rem)
# ================= (i) band =================
am = np.zeros(len(ks)); ar = np.zeros(len(ks)); arD = np.zeros(len(ks))
for idx, k in enumerate(ks):
    n = k - 1
    if n >= 0: tt, ss = TC, TC - n
    else: tt, ss = TC + n, TC
    am[idx], ar[idx], arD[idx] = Jm[tt, ss], U(Jr[tt, ss] + tn[idx]), JrD[tt, ss]
k0 = M; v0 = am[k0] + m_mid; ar[k0] = U(U(ar[k0] + m_rad) + U(2*UR*abs(v0))); am[k0] = v0
log.update(sum_a_rad=ssum(ar), sum_tn=ssum(tn), sum_a_radD=ssum(arD), a0=am[k0], a1=am[k0+1], am1=am[k0-1])
print(f"band: a0={am[k0]:.6f} a1={am[k0+1]:.6f} a-1={am[k0-1]:.6f}; sum rad_k = {log['sum_a_rad']:.3e} (tails {log['sum_tn']:.3e}); eps_a <= {eps_a:.3e}; tau <= {tau:.3e}  [{time.time()-t0:.1f}s]")
# ================= rho_N (L1.2) and eta_N =================
T_, S_ = np.meshgrid(np.arange(TC + 1), np.arange(1, TC + 1), indexing='ij')
Mp = TC - np.maximum(T_, S_)
KJm = Jm[T_, S_] - Jm[T_ + Mp, S_ + Mp]
KJr = np.where(Mp == 0, 0.0, U(U(Jr[T_, S_] + Jr[T_ + Mp, S_ + Mp]) + U(2*UR*np.abs(KJm))))
KJm = np.where(Mp == 0, 0.0, KJm); KJup = U(np.abs(KJm) + KJr)
Tidx = np.arange(TC + 1)[:, None]; Uidx = np.arange(TC)[None, :]
res = {}
idxk = np.subtract.outer(np.arange(TC), np.arange(TC)) + M
Kr_full = U(U(DFr + ar[idxk]) + U(2*UR*np.abs(DFm - am[idxk])))
KrD_full = U(DFrD + arD[idxk])
for N in (148, 200, 300, 500):
    out = (Tidx >= N) | (Uidx >= N)
    rinf = U(safe(float((KJup*out).sum(1).max()), TC) + tau); r1 = U(safe(float((KJup*out).sum(0).max()), TC + 1) + tau)
    Kr = Kr_full[:N, :N]; sa = log['sum_a_rad']
    einf = U(safe(float(Kr.sum(1).max()), N) + sa); e1 = U(safe(float(Kr.sum(0).max()), N) + sa)
    eD = U(safe(float(KrD_full[:N, :N].sum(1).max()), N) + log['sum_a_radD'])
    res[N] = dict(rho_inf=rinf, rho_1=r1, eta_inf=einf, eta_1=e1, eta_inf_from_D=eD, K_rad_rowsum=float(safe(float(Kr.sum(1).max()), N)))
    print(f"N={N}: rho_inf <= {rinf:.4e}, rho_1 <= {r1:.4e}; eta_inf <= {einf:.4e}, eta_1 <= {e1:.4e} (D part {eD:.3e})")
log['N'] = res
# ================= optional float cross-check (NON-CERT; skipped if float_J_NONCERT.npz is absent) =================
try:
    fz = np.load(os.path.join(HERE, 'float_J_NONCERT.npz'))
    key = [k for k in fz.files if 'J_mid' in k][0]; Jf = fz[key]; nn = min(Jf.shape[0], S1)
    log['xcheck_float_J_maxabs'] = float(np.abs(Jf[:nn, :nn] - Jm[:nn, :nn]).max()); log['xcheck_shape'] = list(Jf.shape)
    print(f"cross-check vs float J ({key}, {Jf.shape}): max |diff| = {log['xcheck_float_J_maxabs']:.3e}")
except Exception as ex:
    log['xcheck'] = repr(ex)
# ================= outputs =================
W = lambda name, **kw: np.savez_compressed(os.path.join(HERE, name), label=LAB, **kw)
W('W1J_ell.npz', ell_hi=ell, lam_g_hi=lamg, t=np.arange(TC + 1))
W('W1J_psi.npz', p_hi=p_hi, q_hi=q_hi, Y_hi=Y_hi, W3_hi=W3, w3_hi=w3vec, theta1_hi=theta1, theta50_hi=float(TT['theta50_hi']), theta100_hi=float(TT['theta100_hi']), s=np.arange(S1))
for b in range(0, S1, 100):
    s1 = min(b + 100, S1); W(f'W1J_F_blk{b//100}.npz', F_mid=F_m[:, b:s1], F_rad=F_r[:, b:s1], s0=b, s1=s1)
W('W1J_DF.npz', J_mid=Jm, J_rad=Jr, DF_mid=DFm, DF_rad=DFr, m_mid=np.array([m_mid]), m_rad=np.array([m_rad]), T_c=TC)
W('W1J_band.npz', k=ks, a_mid=am, a_rad=ar, atilde_mid=am, atilde_rad=ar, eps_a=eps_a, M=M, tail_rad=tn)
W('J.npz', J_mid=Jm, J_rad=Jr, m_mid=np.array([m_mid]), m_rad=np.array([m_rad]), k=ks, a_mid=am, a_rad=ar, T_c=TC)
W('W1J_KJ.npz', KJ_mid=KJm, KJ_rad=KJr, note="K^J_{t,u}=J_{t,s}-J_{b(t,s)}, t=0..T_c, u=s-1=0..T_c-1 (window lemma)")
json.dump(dict(eps_a=eps_a, rho_beyond_inf=tau, rho_beyond_1=tau, T_c=TC, M=M,
               provenance="jacobian_enclosure.py: eps_a by the tail lemma with certified majorants f=ell-bar (+lam_g), g=p-bar (+L2' W3 Y theta1); rho_beyond = tau (window lemma: outside the DF window every K entry is pure tail; K^J row T_c vanishes)",
               label=LAB), open(os.path.join(HERE, 'W1J_rho_eps.json'), 'w', newline='\n'), indent=1)
json.dump(dict(label=LAB, M=M, T_c=TC, eps_a=eps_a, tau=tau, tau_band=tau_band, sum_rad_k=log['sum_a_rad'],
               eta_N={str(N): dict(eta_N_inf=r['eta_inf'], eta_N_1=r['eta_1'], eta_N_inf_from_D=r['eta_inf_from_D']) for N, r in res.items()},
               rho_N={str(N): dict(rho_N_inf=r['rho_inf'], rho_N_1=r['rho_1']) for N, r in res.items()},
               definitions="eta_N = sum_{|k|<=M} rad_k + ||K_rad,N||_p (rad(DF)+rad(a_{t-u}) on [0,N)^2); eps_a = sum_{|k|>=T_c}|a_k| separately; rho_N = window-lemma hybrid (|K^J|^up outside the N-window) + tau"),
          open(os.path.join(HERE, 'W1J_eta.json'), 'w', newline='\n'), indent=1, default=float)
log['time_s'] = time.time() - t0
json.dump(log, open(os.path.join(HERE, 'w1j_stageB_log.json'), 'w', newline='\n'), indent=1, default=float)
print(json.dumps({k: v for k, v in log.items() if k != 'N'}, default=float)); print(f"done [{time.time()-t0:.1f}s]")
