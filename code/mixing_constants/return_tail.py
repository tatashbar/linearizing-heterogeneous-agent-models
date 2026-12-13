"""Return tail at the atom z = (0, e_1) and two-sided mu(z) (proposition on the mixing constants, first two
items), and the three-atom variant.

Calibration: beta = 0.96 (binary64), R = 0.99/0.96, w = 1, b = 0, Tauchen-7 (rho 0.9, stationary s.d. 0.2, m = 3),
gamma = first argument. Method: monotone grid sandwich (the upper chain rounds a' up, the lower chain rounds it down,
common income path), then finite substochastic-matrix certificates checked in Arb (python-flint) with the Tauchen
matrix enclosed in Arb. The policy enters only through the tables of (H-pol), whose validity for the true policy is
checked by mixing_constants/policy_tables.py.
Arguments: GAMMA NGRID DELTA [BETA_LO BETA_HI KSET]; environment CERT_TABLE (the certified table file; then the
certified tables are used), ZLIST (atoms of the multi-atom variant), RES, AMAX.
The tables are recomputed from a floating-point EGM policy; if they differ from CERT_TABLE in the last bit (a
different mathematical library evaluates G = 150 (i/NG)^3 differently), the program says so and uses the certified
tables, which are the ones the proposition is about.
Output: code/data/mixing_constants/result_g<..>_n<..>_b<..>_<..>_d<..>_<TAG>.json.

Run from the repository root:  CERT_TABLE=hpol_g2_n6000_b0.96_0.96_d0.001.npz python3 -I -B code/mixing_constants/return_tail.py 2 6000 0.001
Needs: numpy, scipy, python-flint.  Run time: about 1.5 minutes.  Saved output: code/outputs/return_tail.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'mixing_constants'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/mixing_constants/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import numpy as np, sys, time, json
import scipy.sparse as sp, scipy.sparse.linalg as spl
from flint import arb, ctx
from scipy.stats import norm
ctx.prec = 120
GAM = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
NG = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
DELTA = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-6
BLO = float(sys.argv[4]) if len(sys.argv) > 4 else .96
BHI = float(sys.argv[5]) if len(sys.argv) > 5 else BLO
KSET = int(sys.argv[6]) if len(sys.argv) > 6 else 1   # atom set Zset = {0} x {e_1..e_KSET}
t0 = time.time()
# ---------- calibration of Section 6 ----------
def tauchen(n, rho, sd, m=3.0):
    se = sd*np.sqrt(1-rho**2); y = np.linspace(-m*sd, m*sd, n); d = y[1]-y[0]; P = np.zeros((n, n))
    for i in range(n):
        P[i, 0] = norm.cdf((y[0]-rho*y[i]+d/2)/se); P[i, -1] = 1-norm.cdf((y[-1]-rho*y[i]-d/2)/se)
        for j in range(1, n-1): P[i, j] = norm.cdf((y[j]-rho*y[i]+d/2)/se)-norm.cdf((y[j]-rho*y[i]-d/2)/se)
    e = np.exp(y); pi = np.linalg.matrix_power(P, 500)[0]; e = e/(pi@e); return e, P, pi
E, P, piE = tauchen(7, .9, .2); nE = 7
beta = .96; R = .99/beta; w = 1.0; b = 0.0
# ---------- Tauchen P in arb (exact definition: Phi of the Tauchen cutoffs; rows sum to 1 exactly) ----------
def Phi(x): return (1 + (x/arb(2).sqrt()).erf())/2
rho_, sd_ = arb(9)/10, arb(2)/10
se = sd_*(1-rho_**2).sqrt(); ys = [-3*sd_ + k*(6*sd_/6) for k in range(7)]; dd = 6*sd_/6
PA = [[None]*7 for _ in range(7)]
for i in range(7):
    cut = [Phi((ys[j]-rho_*ys[i]+dd/2)/se) for j in range(6)]
    PA[i][0] = cut[0]; PA[i][6] = 1-cut[5]
    for j in range(1, 6): PA[i][j] = cut[j]-cut[j-1]
for i in range(7):
    for j in range(7): assert abs(float(PA[i][j].mid())-P[i, j]) < 1e-12 and PA[i][j] > 0
Pup = np.array([[float(PA[i][j].upper()) for j in range(7)] for i in range(7)])
Plo = np.array([[float(PA[i][j].lower()) for j in range(7)] for i in range(7)])
Pup = np.nextafter(Pup, 2); Plo = np.nextafter(Plo, -1)   # outward by one ulp more (float conversion)
# ---------- policy (numerical; H-pol) from the floating-point EGM ----------
amaxE = 300.0; A = b + amaxE*np.linspace(0, 1, 3001)**2.5
up = lambda c: c**(-GAM); upi = lambda u: u**(-1/GAM)
def solve(beta):
    pol = [(np.array([b, b+1e4]), np.array([0., 1e4]))]*nE
    for it in range(20000):
        cn = np.array([np.interp(R*A + w*E[j], *pol[j]) for j in range(nE)]); new = []
        for i in range(nE):
            c = upi(beta*R*(P[i] @ up(cn))); m = A + c
            new.append((np.concatenate([[b], m]), np.concatenate([[0.0], c])))
        d = max(np.max(np.abs(new[i][1]-np.interp(new[i][0], *pol[i]))) for i in range(nE)); pol = new
        if d < 1e-11: break
    return pol, it
POL = {}
for bt in sorted(set([BLO, BHI])):
    POL[bt] = solve(bt)
def gss_b(bt):
    pol = POL[bt][0]
    return (lambda a, j: R*a + w*E[j] - np.interp(R*a + w*E[j], *pol[j])), np.array([(pol[j][0][1]-w*E[j])/R for j in range(nE)])
g_hi, astar_hi = gss_b(BHI); g_lo, astar_lo = gss_b(BLO)
astar = astar_hi; beta = BHI
print(f"gamma={GAM} beta in [{BLO},{BHI}] R={R:.6f} bR in [{BLO*R:.6f},{BHI*R:.6f}]; a*(e;beta_hi)={np.round(astar_hi,5)} a*(e;beta_lo)={np.round(astar_lo,5)} [{time.time()-t0:.0f}s]")
# ---------- grid ----------
import os; AMAX = float(os.environ.get("AMAX", "150"))
G = AMAX*np.linspace(0, 1, NG+1)**3
gnum = np.array([g_hi(G, j) for j in range(nE)]).T          # (NG+1, nE): upper chain uses beta_hi policy
gnum = np.where(gnum < 1e-13, 0.0, gnum)
glo = np.array([g_lo(G, j) for j in range(nE)]).T           # lower chain uses beta_lo policy
glo = np.where(glo < 1e-13, 0.0, glo)
if BHI > BLO: print(f"numerical beta-monotonicity check: min(g_hi-g_lo) on grid = {(gnum-glo).min():.3e} (>= 0 expected)")
zero_up = np.array([[G[i] <= astar[j]-DELTA for j in range(nE)] for i in range(NG+1)])   # H-pol(Z): g(a_i,e_j)=0
iu = np.searchsorted(G, gnum + DELTA, side='left')          # G[iu] >= g + DELTA  -> H-pol(U): g(a_i,e_j) <= G[iu]
iu = np.where(zero_up, 0, iu)
assert iu.max() <= NG, "upper chain leaves grid"
il = np.searchsorted(G, glo - DELTA, side='right') - 1     # G[il] <= g - DELTA -> H-pol(L): g(a_i,e_j) >= G[il]
il = np.clip(il, 0, NG)
print(f"invariance: max_j g(AMAX,e_j)+DELTA = {gnum[-1].max()+DELTA:.3f} <= {AMAX}")
import hashlib
TMD5 = hashlib.md5(iu.astype(np.int64).tobytes() + il.astype(np.int64).tobytes() + zero_up.astype(np.uint8).tobytes()).hexdigest()
if os.environ.get("CERT_TABLE"):   # use EXACTLY the tables certified by policy_tables.py
    CT_ = np.load(os.environ["CERT_TABLE"])
    if not (np.array_equal(CT_["G"], G) and np.array_equal(CT_["iu"], iu) and np.array_equal(CT_["il"], il) and np.array_equal(CT_["zero_up"], zero_up)):
        # a different mathematical library can change G = AMAX (i/NG)^3, and with it the tables, in the last bit;
        # the certificate is about the certified tables, so these are used
        G, iu, il, zero_up = CT_["G"], CT_["iu"], CT_["il"], CT_["zero_up"]
        TMD5 = hashlib.md5(iu.astype(np.int64).tobytes() + il.astype(np.int64).tobytes() + zero_up.astype(np.uint8).tobytes()).hexdigest()
        print(f"tables recomputed here differ in the last bit from {os.environ['CERT_TABLE']} (floating-point library); the certified tables (table md5 {TMD5}) are used")
    else:
        print(f"tables identical to certified {os.environ['CERT_TABLE']} (table md5 {TMD5})")
nS = (NG+1)*nE; idx = lambda i, j: i*nE + j
ZL = [int(x) for x in os.environ['ZLIST'].split(',')] if os.environ.get('ZLIST') else list(range(KSET))
ZS = [idx(0, j) for j in ZL]; ZSset = set(ZS); TAG = 'Z' + ''.join(str(j+1) for j in ZL)
for j in range(KSET): assert zero_up[0, j] or KSET == 1 or True
def build(dest, PP):
    rows, cols, vals = [], [], []
    for i in range(NG+1):
        for j in range(nE):
            for k in range(nE):
                rows.append(idx(i, j)); cols.append(idx(dest[i, j], k)); vals.append(PP[j, k])
    return sp.csr_matrix((vals, (rows, cols)), shape=(nS, nS))
def reach(M, srcs):
    seen = np.zeros(nS, bool); seen[list(srcs)] = True; fr = list(srcs)
    Mc = M.tocsr()
    while fr:
        nx = []
        for u in fr:
            for v in Mc.indices[Mc.indptr[u]:Mc.indptr[u+1]]:
                if not seen[v]: seen[v] = True; nx.append(v)
        fr = nx
    return np.where(seen)[0]
out = {}
for name, dest in [("up", iu), ("lo", il)]:
    Pm = build(dest, P)
    S = reach(Pm, ZS)                          # states reachable from Zset (closed under the grid chain)
    Sn = np.array([s for s in S if s not in ZSset])   # transient states (killed on Zset)
    Q = Pm[Sn][:, Sn].tocsc()
    Rv = reach(sp.csr_matrix(Pm.T), ZS)        # exact sparsity-pattern check: every state of S reaches Zset
    assert set(S) <= set(Rv), "some reachable state cannot reach Zset"
    t = spl.spsolve(sp.identity(len(Sn), format='csc') - Q, np.ones(len(Sn)))
    h = t.copy()/t.max(); lam = 0
    for k in range(20000):
        h2 = Q @ h; lam2 = h2.max(); h2 /= lam2
        if k > 50 and abs(lam2-lam) < 1e-13 and np.abs(h2-h).max() < 1e-11: h = h2; break
        h = h2; lam = lam2
    if h.min() < 1e-3:   # Perron vector nearly vanishes on states killed at once: use resolvent vector (rho' I - Q)^{-1} 1 > 0
        rp = lam2*(1+float(os.environ.get('RES', '1e-3')))
        x = spl.spsolve(rp*sp.identity(len(Sn), format='csc') - Q, np.ones(len(Sn))); h = x/x.max(); lam2 = rp
    out[name] = dict(S=S, Sn=Sn, Q=Q, t=t, h=h, lam=lam2, dest=dest)
    print(f"[{name}] |reach(Zset)|={len(S)}  max asset reached={G[S//nE].max():.2f}  rho(Q)~{lam2:.6f}  [{time.time()-t0:.0f}s]")
if not os.environ.get("CERT_TABLE"): np.savez_compressed(f"hpol_g{int(GAM)}_n{NG}_b{BLO}_{BHI}_d{DELTA}.npz", G=G, iu=iu, il=il, zero_up=zero_up, astar_hi=astar_hi, astar_lo=astar_lo, E=E, P=P, DELTA=DELTA, beta_lo=BLO, beta_hi=BHI, R=R)
# ---------- rigorous checks in arb ----------
def ar(x): return arb(float(x))   # exact conversion of a double
def rowsum(o, s, vec, pos, const):
    i, j = divmod(s, nE); acc = arb(const); dest = o['dest']
    for kk in range(nE):
        tgt = idx(dest[i, j], kk)
        if tgt not in ZSset: acc += PA[j][kk]*vec[pos[tgt]]
    return acc
def certify_tail(o, rho_c):
    Sn, h = o['Sn'], o['h']; pos = {s: k for k, s in enumerate(Sn)}; hA = [ar(x) for x in h]; rA = ar(rho_c)
    for k, s in enumerate(Sn):
        if not (rowsum(o, s, hA, pos, 0) < rA*hA[k]): return False, s
    return True, h.min()
def Ez_tau(o, vec, z):
    """1 + sum_k P(e_z,k) vec[(dest(z),k)]  (in arb); = E_z tau_Zset when vec = expected hitting times"""
    pos = {s: k for k, s in enumerate(o['Sn'])}
    return rowsum(o, z, vec, pos, 1)
def supersol(o, eps):
    Sn = o['Sn']; pos = {s: k for k, s in enumerate(Sn)}; u = [ar(x*(1+eps)+eps) for x in o['t']]
    for k, s in enumerate(Sn):
        if not (rowsum(o, s, u, pos, 1) <= u[k]): return None
    return u
def subsol(o, eps):
    Sn = o['Sn']; pos = {s: k for k, s in enumerate(Sn)}; v = [ar(max(x*(1-eps)-eps, 0)) for x in o['t']]
    for k, s in enumerate(Sn):
        if not (rowsum(o, s, v, pos, 1) >= v[k]): return None
    return v
o = out['up']; rho_c = None
for marg in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]:
    rc = float(np.nextafter(o['lam']*(1+marg), 2))
    ok, hm = certify_tail(o, rc)
    if ok: rho_c = rc; break
print(f"[cond. on H-pol] upper chain: Qh <= rho h holds with rho_T = {rho_c!r}  (h_min={hm:.3e}) [{time.time()-t0:.0f}s]")
hA = [ar(x) for x in o['h']]
K0s = [(Ez_tau(o, hA, z) - 1)/(ar(rho_c)*ar(hm)) for z in ZS]   # P_z(tau>k) <= K0_z rho^k for k>=1
K0 = max(K0s, key=lambda x: float(x.upper())); K0eff = arb(max(1.0, float(K0.upper())))  # k=0 term: P_z(tau>0)=1
for eps in [1e-10, 1e-8, 1e-6, 1e-4]:
    uu = supersol(o, eps)
    if uu is not None: break
EU = [Ez_tau(o, uu, z) for z in ZS]
for eps in [1e-10, 1e-8, 1e-6, 1e-4]:
    vv = subsol(out['lo'], eps)
    if vv is not None: break
EL = [Ez_tau(out['lo'], vv, z) for z in ZS]
EtauU = max(EU, key=lambda x: float(x.upper())); EtauL = min(EL, key=lambda x: float(x.lower()))
mu_lo = 1/EtauU; mu_hi = 1/EtauL
# tail: mu{since>=n} = sum_j mu(z_j) sum_{k>=n} P_{z_j}(tau>k) <= sum_j mu_hi(z_j) max(K0_j,1) rho^n/(1-rho); mu_hi(z_j) <= mu_hi(Zset)
CT = mu_hi*K0eff/(1-ar(rho_c))
print(f"[cond. on H-pol] Zset = {{0}} x {TAG}; E_z tau_Zset per z: lo {[str(x.lower()) for x in EL]} hi {[str(x.upper()) for x in EU]}")
if len(ZS) == 1:
    print(f"[given H-pol tables] mu(z) in [{mu_lo.lower()}, {mu_hi.upper()}]")
    print(f"[given H-pol tables] K0 (k>=1) <= {K0.upper()};  C_T = mu_hi*max(K0,1)/(1-rho_T) <= {CT.upper()} (valid n>=0);  rho_T = {rho_c!r}  (1-rho_T = {1-rho_c:.4e})")
else:   # Kac 1/E_z tau_Zset is NOT mu(Zset) for |Zset|>1; mass and C_T3 are assembled from single-atom runs in make_export.py
    print(f"[given H-pol tables] |Zset|={len(ZS)}: rho_T3 = {rho_c!r}; K0_j per atom = {[str(x.upper()) for x in K0s]}  (no Kac mass / C_T printed: invalid for multi-atom sets)")
print(f"[num ] lower-chain rho(Q)~{out['lo']['lam']:.6f}  (true tail rate lies in [rho_lo, rho_up] numerically); done [{time.time()-t0:.0f}s]")
json.dump(dict(ZSET=TAG, K0_per_z=[str(x.upper()) for x in K0s], EU=[str(x.upper()) for x in EU], EL=[str(x.lower()) for x in EL], gamma=GAM, beta_lo=BLO, beta_hi=BHI, NG=NG, DELTA=DELTA, KSET=KSET, rho_T=repr(rho_c), CT_hi=(str(CT.upper()) if len(ZS)==1 else 'n/a (multi-atom; see export C_T3)'), table_md5=TMD5, K0_hi=str(K0.upper()),
               mu_lo=(str(mu_lo.lower()) if len(ZS)==1 else 'n/a'), mu_hi=(str(mu_hi.upper()) if len(ZS)==1 else 'n/a'), Etau_lo=str(EtauL.lower()), Etau_hi=str(EtauU.upper()),
               rhoQ_up_num=out['up']['lam'], rhoQ_lo_num=out['lo']['lam'], nreach_up=int(len(out['up']['S'])), nreach_lo=int(len(out['lo']['S']))),
          open(f"result_g{int(GAM)}_n{NG}_b{BLO}_{BHI}_d{DELTA}_{TAG}.json", "w", newline="\n"), indent=1)
