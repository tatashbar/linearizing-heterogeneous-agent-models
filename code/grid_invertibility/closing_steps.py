"""Steps S1 to S4 of the closing test, imported by grid_invertibility/closing_test.py (which runs them with the
checks Q1 to Q5). Also usable alone on an input file:
  python3 -I -B code/grid_invertibility/closing_steps.py input <w1_input.npz> [out.json]
  python3 -I -B code/grid_invertibility/closing_steps.py jnpz <J.npz> <N> [out.json]
  python3 -I -B code/grid_invertibility/closing_steps.py synth <N> [out.json]    (timing only; a synthetic toy)
The test mode "fromJ" needs a floating-point Jacobian that is not part of this folder.

INPUT FORMAT (w1_input.npz), all float64, enclosures as midpoint + nonnegative radius (|true - mid| <= rad):
  k        int64[2M+1]     k = -M..M (contiguous)
  a_mid, a_rad             a_k = j(k-1) + m delta_{k0}  (symbol a(z) = sum a_k z^k; the firm term m is included)
  eps_a    float[1]        rigorous bound on sum_{|k|>M} |a_k|
  K_mid, K_rad  [N,N]      P_N K P_N with K = DF - T(a), T(a)_{tu} = a_{t-u}; reduced indexing (row t = A_t, col u = R_{u+1})
  DF_mid, DF_rad [N,N]     optional, P_N DF P_N for the diagnostics
  label    str             provenance ("CERTIFIED-INPUT: ..." or "NON-CERTIFIED: ...")
Floats are read as exact binary64 values; all uncertainty must be in *_rad and eps_a.

Methods (rigorous given the input enclosures and the rounding model of smallest_singular_value.py / interval_linalg.py):
 S1  symbol data: Symbol(a_mid +- a_rad, tail eps_a).
 S2  Arb DFT of a on G points; Re a(theta) >= min_j Re a(theta_j) - L_a h/2 - eps_a for all theta, L_a = sum |k||a_k|,
     h = 2 pi/G. Re a > 0 on the circle implies winding number 0. The same bound for |a| gives a certified min |a|.
 S3  A-posteriori Wiener-Hopf factorization (no analyticity needed): a float cepstrum gives polynomials f+ (powers
     z^0..z^P) close to a_+^{-1} and f- (z^-P..z^0) close to a_-^{-1}. Rigorously (arb_poly): g := f- a f+ = 1 - e,
     ||e||_W <= ||1 - f- a_fin f+||_W + ||f-||_W ||f+||_W eps_a. With T(b c+) = T(b) T(c+) and T(c- b) = T(c-) T(b) for
     analytic c+ and anti-analytic c-: T(f-) T(a) T(f+) = T(g). If ||e||_W < 1, T(g) is invertible on every l^p with
     ||T(g)^{-1}|| <= 1/(1 - ||e||_W). f+ and f- are certified zero-free on the closed disc and its exterior
     (symbol_enclosure.winding_cert), so T(a)^{-1} = T(f+) T(g)^{-1} T(f-) and
     ||T(a)^{-1}||_p <= gamma_T := ||f+||_W ||f-||_W / (1 - ||e||_W) for all p.
 S4  P_N T(a)^{-1} P_N = T_N(f+) G_N T_N(f-) exactly (triangularity), G_N := P_N T(g)^{-1} P_N, ||G_N - I||_p <= d_e
     := ||e||/(1 - ||e||). So M_N = I + K_N T_N(f+) G_N T_N(f-) = M_c + Delta, M_c := I + K_N T_N(f+) T_N(f-),
     ||Delta||_p <= kappa_N ||f+||_W ||f-||_W d_e; M_c enclosed entrywise (mid-rad products, interval_linalg.py).
     nu_N = ||M_N^{-1}||_p by a verified inverse (X = float inverse, ||I - X M|| < 1), p = inf, 1.
     kappa_N = || |K_mid| + K_rad ||_p. sigma_min(M_N) >= sigma_min(M_mid) - ||M_rad||_2 - ||Delta||_2 (Weyl),
     ||.||_2 <= sqrt(||.||_1 ||.||_inf); sigma_min(M_mid) by smallest_singular_value.py.
     Diagnostics: sigma_min(P_N DF P_N), ||(P_N DF P_N)^{-1}||_inf (verified inverse).
"""
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from flint import arb, acb, arb_poly, ctx
from symbol_enclosure import Symbol, winding_cert, s2_grid_lipschitz
from smallest_singular_value import smin_chol
from interval_linalg import mm_enclose, norms_upper, verified_inverse_norms, fup

ctx.prec = 80
TESTDATA = HERE   # test-mode input (not part of this folder)
M_FIRM = 27.0793063      # firm slope, closed form K/((1-alpha)(r+delta)); TEST MODE ONLY


def s(x):
    return float(x.upper()) if isinstance(x, arb) else x


# ------------------------------------------------------------------ inputs
def input_fromJ(N):
    J = np.load(os.path.join(TESTDATA, "test_J_float.npy")); T = J.shape[0]
    DF = J.copy()
    for t in range(T - 1):
        DF[t, t + 1] += M_FIRM
    DF = DF[:T - 1, 1:]; n = T - 1
    s0 = 150; ks = np.arange(-s0, n - s0)                     # k = -150..148 convention, column s0)
    a = np.array([DF[s0 + k, s0] for k in ks])
    M = min(s0, n - 1 - s0)                                  # symmetric window -148..148 for the input format
    sel = (ks >= -M) & (ks <= M); ks, a = ks[sel], a[sel]
    rp, rm = 0.9736, 0.9328                                  # float decay fits (NOT certified)
    eps = abs(DF[s0 + M, s0]) * rp / (1 - rp) + abs(DF[s0 - M, s0]) * rm / (1 - rm) \
        + sum(abs(DF[s0 + k, s0]) for k in range(M + 1, n - s0)) + sum(abs(DF[s0 - k, s0]) for k in range(M + 1, s0 + 1))
    if N > M:
        raise SystemExit("N=%d exceeds the T=300 data window (K needs t-u in [-%d,%d]); use N <= %d" % (N, M, M, M))
    Ta = np.array([[a[t - u + M] for u in range(N)] for t in range(N)])
    K = DF[:N, :N] - Ta
    z = lambda X: np.zeros_like(X)
    return dict(k=ks, a_mid=a, a_rad=np.zeros_like(a), eps_a=float(eps), K_mid=K, K_rad=z(K),
                DF_mid=DF[:N, :N].copy(), DF_rad=np.zeros((N, N)),
                label="NON-CERTIFIED: finite-difference J (h=1e-5), column s=150, radii 0, eps_a = float geometric tail estimate")


def input_synth(N):
    """DF-scale toy: a_0 = 30.5 + m-like, a_k = 5.2*.9736^k (k>=1), a_-k = 3.5*.9328^k; K = decaying corner block. Timing only."""
    M = 1500; ks = np.arange(-M, M + 1)
    a = np.where(ks > 0, 5.2 * 0.9736 ** ks, np.where(ks < 0, 3.5 * 0.9328 ** (-ks), 30.5))
    eps = 5.2 * 0.9736 ** (M + 1) / (1 - 0.9736) + 3.5 * 0.9328 ** (M + 1) / (1 - 0.9328)
    t = np.arange(N)
    K = -3.0 * np.outer(0.97 ** t, 0.93 ** t)
    DF = np.array([[a[ti - u + M] for u in range(N)] for ti in range(N)]) + K
    return dict(k=ks, a_mid=a, a_rad=np.zeros_like(a), eps_a=float(eps) * 1.01, K_mid=K, K_rad=np.zeros_like(K),
                DF_mid=DF, DF_rad=np.zeros_like(DF), label="SYNTHETIC toy (timing only; not the economy)")


def input_jnpz(path, N, s0=None, M=None):
    """GRID-AGNOSTIC adapter for an exported J (any asset/cash grid; only J matters here).
    File keys: J_mid, J_rad [T,T] (J_{t,s} = dA_t/dR_s, interval), m_mid, m_rad (firm slope, interval),
    optional k, a_mid, a_rad (symbol from the diagonal sums j(n); preferred), optional eps_a, label.
    Builds DF_{t,u} = J_{t,u+1} + m delta_{tu} (reduced indexing, T-1 x T-1) with radii; if a_* absent, takes
    a_k = DF[s0+k, s0] (column convention, radius carried). K = DF_N - T_N(a) with radius K_rad = DF_rad + a_rad (+ rounding)."""
    z = np.load(path, allow_pickle=False)
    Jm, Jr = z["J_mid"], z["J_rad"]; T = Jm.shape[0]
    mm, mr = float(np.atleast_1d(z["m_mid"])[0]), float(np.atleast_1d(z["m_rad"])[0])
    DFm = Jm[:T - 1, 1:].copy(); DFr = Jr[:T - 1, 1:].copy()
    idx = np.arange(T - 1)
    DFm[idx, idx] += mm
    DFr[idx, idx] = (DFr[idx, idx] + mr + np.abs(DFm[idx, idx]) * 2.0 ** -52) * (1 + 2.0 ** -50)
    if "a_mid" in z.files:
        ks, am, ar = z["k"], z["a_mid"], z["a_rad"]
    else:
        n = T - 1; s0 = n // 2 if s0 is None else s0; M = min(s0, n - 1 - s0) if M is None else M
        ks = np.arange(-M, M + 1); am = np.array([DFm[s0 + k, s0] for k in ks]); ar = np.array([DFr[s0 + k, s0] for k in ks])
    Mk = int(-ks[0])
    if N > Mk + 1 or N > T - 1:
        raise SystemExit("N=%d needs the symbol band |k| <= N-1 (have %d) and DF size >= N (have %d)" % (N, Mk, T - 1))
    Ta = np.array([[am[t - u + Mk] for u in range(N)] for t in range(N)])
    Tr = np.array([[ar[t - u + Mk] for u in range(N)] for t in range(N)])
    K = DFm[:N, :N] - Ta
    Kr = (DFr[:N, :N] + Tr + np.abs(K) * 2.0 ** -52) * (1 + 2.0 ** -50)
    return dict(k=ks, a_mid=am, a_rad=ar, eps_a=float(np.atleast_1d(z["eps_a"])[0]) if "eps_a" in z.files else float("nan"),
                K_mid=K, K_rad=Kr, DF_mid=DFm[:N, :N].copy(), DF_rad=DFr[:N, :N].copy(),
                label=str(z["label"]) if "label" in z.files else "J export (label missing)")


def input_npz(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["eps_a"] = float(np.atleast_1d(d["eps_a"])[0]); d["label"] = str(d.get("label", "unlabelled"))
    return d


# ------------------------------------------------------------------ steps
def s1(d):
    ks = d["k"]; M = int(-ks[0]); assert ks[-1] == M and np.all(np.diff(ks) == 1)
    co = [arb(float(m), float(r)) if r > 0 else arb(float(m)) for m, r in zip(d["a_mid"], d["a_rad"])]
    S = Symbol(co, M)
    S.tau = arb(fup(arb(d["eps_a"])))          # eps_a enters as the tail radius
    W = sum((c.abs_upper() for c in co), arb(0))
    return S, dict(M=M, eps_a=d["eps_a"], max_a_rad=float(np.max(d["a_rad"])), wiener_fin_upper=s(W),
                   eps_a_target_ok=bool(d["eps_a"] <= 0.1))


def s2(S, mu=25, log2G=15):
    t = time.time(); r = s2_grid_lipschitz(S, log2G)
    return dict(G=r["G"], L_a_upper=s(r["L_a"]), lipschitz_loss_upper=s(r["lipschitz_loss"]), eps_a=s(r["eps_a"]),
                min_grid_Re_lower=float(r["min_grid_Re_lower"].lower()),
                Re_a_lower=float(r["Re_a_lower"].lower()), min_abs_a_lower=float(r["abs_a_lower"].lower()),
                mu=mu, pass_mu=bool(r["Re_a_lower"] >= mu), Re_positive=bool(r["Re_a_lower"] > 0),
                winding=(0 if r["Re_a_lower"] > 0 else None), secs=round(time.time() - t, 2))


def wh_float(d, L=1 << 15, tol=1e-18):
    ks, a = d["k"], d["a_mid"]
    th = 2 * np.pi * np.arange(L) / L
    v = np.zeros(L); v[ks % L] = a                     # coefficient of z^k at index k mod L
    sym = np.fft.ifft(v) * L                           # sum_k a_k e^{+ik th_j}
    c = np.fft.fft(np.log(sym)) / L                    # c[k mod L] = k-th Fourier coeff of log a
    cp = c.copy(); cp[L // 2:] = 0                     # k >= 0  -> log a_+
    cm = c.copy(); cm[:L // 2] = 0                     # k < 0   -> log a_-
    fp = np.fft.fft(np.exp(-np.fft.ifft(cp) * L)) / L  # coefficients of a_+^{-1}, k>=0 at index k
    fm = np.fft.fft(np.exp(-np.fft.ifft(cm) * L)) / L  # coefficients of a_-^{-1}, k<=0 at index k mod L
    fp = fp.real[:L // 2]; fmv = np.r_[fm.real[0], fm.real[L - 1:L // 2:-1]]   # fmv[j] = coeff of z^{-j}
    Pp = int(np.max(np.nonzero(np.abs(fp) > tol * np.abs(fp).max())[0])); Pm = int(np.max(np.nonzero(np.abs(fmv) > tol * np.abs(fmv).max())[0]))
    return fp[:Pp + 1].copy(), fmv[:Pm + 1].copy()


def b5w_from_factors(fp, fmv, atilde_coeffs, NL=0):
    """Certified (B5-w) check for prescribed finite factors of a reference symbol ã (no cepstrum).
    fp[j] = coeff of z^j in b̃₊; fmv[j] = coeff of z^{-j} in b̃₋.
    Also reports ||e||_W for e = 1 - b̃₋ ã b̃₊ (reference ã; no ε_a in δ)."""
    t = time.time()
    Pm = len(fmv) - 1
    A = arb_poly([arb(str(c) if not isinstance(c, (int, float)) else float(c)) if not isinstance(c, arb) else c
                  for c in atilde_coeffs])
    # simpler: floats
    A = arb_poly([arb(float(c)) for c in atilde_coeffs])
    Fp = arb_poly([arb(float(x)) for x in fp])
    Fm = arb_poly([arb(float(x)) for x in fmv[::-1]])  # z^{Pm} b̃₋(z)
    Q = Fm * A * Fp
    qc = Q.coeffs(); off = Pm + NL
    e_fin = arb(0)
    for i, q in enumerate(qc):
        e_fin += abs((1 if i == off else 0) - q)
    e = arb(e_fin.upper())
    wp = winding_cert(Symbol([float(x) for x in fp], 0), m0=10, m_max=18)
    wm = winding_cert(Symbol([float(x) for x in fmv], 0), m0=10, m_max=18)   # b̃₋^♭(z) = b̃₋(1/z)
    wa = winding_cert(Symbol([float(c) for c in atilde_coeffs], NL), m0=8, m_max=18)
    def _minabs(r):
        return None if r.get("min_lower") is None else float(arb(r["min_lower"]).lower())
    ok = (bool(e < 1) and wp["ok"] and wp["wind"] == 0 and wm["ok"] and wm["wind"] == 0
          and wa["ok"] and wa["wind"] == 0)
    return dict(ok=ok, e_W_upper=float(e.upper()), B5w_minabs_plus=_minabs(wp), B5w_minabs_minus=_minabs(wm),
                wind_bplus=wp["wind"], wind_bminus=wm["wind"], wind_atilde=wa["wind"],
                secs=round(time.time() - t, 2))


def s3(d, S):
    t = time.time()
    fp, fmv = wh_float(d)                              # f+(z) = sum_j fp[j] z^j ; f-(z) = sum_j fmv[j] z^{-j}
    Pp, Pm = len(fp) - 1, len(fmv) - 1; M = S.NL
    A = arb_poly([c.real for c in S.c])                # z^M a_fin(z)
    Fp = arb_poly([arb(float(x)) for x in fp])
    Fm = arb_poly([arb(float(x)) for x in fmv[::-1]])  # z^Pm f-(z)
    Q = Fm * A * Fp                                    # z^{Pm+M} g(z)
    qc = Q.coeffs(); off = Pm + M
    e_fin = arb(0)
    for i, q in enumerate(qc):
        e_fin += abs((1 if i == off else 0) - q)
    Wp = sum((abs(arb(float(x))) for x in fp), arb(0)); Wm = sum((abs(arb(float(x))) for x in fmv), arb(0))
    # G11: e is the residual for the REFERENCE band symbol ã = a_mid (I1). δ = ||e||_W carries
    # no ε_a and no band radii (those enter the closing inequality through Lemma B4, not δ).
    # S.tau is ignored here on purpose. If a residual were formed for the TRUE a, δ would have
    # to include ||f-||_W ||f+||_W (ε_a + Σ_{|k|≤M} rad_k).
    e = arb(e_fin.upper())
    # (B5-w), Lemma B5 / G12: f+ has no zero in the closed disc; f- has no zero for |z|≥1
    # (including ∞). On the circle, f-_♭(z) := f-(1/z) is the polynomial z^{Pm} f-(z) up to
    # the monomial z^{Pm}; we certify nonvanishing and winding 0 for f+ and for f-_♭
    # (equivalently wind f- = 0, since wind f- = -wind f-_♭). Failure of any check, or of
    # wind ã = 0, is a FAIL (gamma_T is not certified).
    wp = winding_cert(Symbol([float(x) for x in fp], 0), m0=10, m_max=18)
    # f-_♭(z) = Σ_j fmv[j] z^j  (the flip; / notation a^♭(z) = a(1/z))
    wm = winding_cert(Symbol([float(x) for x in fmv], 0), m0=10, m_max=18)
    wa = winding_cert(S, m0=10, m_max=18)
    def _minabs(r):
        if r.get("min_lower") is None:
            return None
        return float(arb(r["min_lower"]).lower())  # exact lower endpoint as float (radius-0 arb)
    ok = (bool(e < 1) and wp["ok"] and wp["wind"] == 0 and wm["ok"] and wm["wind"] == 0
          and wa["ok"] and wa["wind"] == 0)
    # gamma_T I1): bound on ||a~_+^{-1}||_W ||a~_-^{-1}||_W for an exact WH factorisation of the symbol:
    # g = 1 - e = g_- g_+ with g_+- = exp(P_+- log g), ||g_+-^{-1}||_W <= exp(||log(1-e)||_W) <= 1/(1-||e||_W);
    # a~ = (f-^{-1} g_-)(g_+ f+^{-1}) is a WH factorisation (f+- zero-free), so
    # ||a~_+^{-1}||_W ||a~_-^{-1}||_W <= ||f+||_W ||f-||_W / (1-||e||_W)^2   (normalisation constant cancels).
    # It also bounds ||T(a~)^{-1}||_p (the direct bound ||f+|| ||f-||/(1-||e||) is reported as Tinv_bound_upper).
    gT = Wp * Wm / (1 - e) ** 2 if e < 1 else None
    tinv = Wp * Wm / (1 - e) if e < 1 else None
    out = dict(P_plus=Pp, P_minus=Pm, fplus_W_upper=s(Wp), fminus_W_upper=s(Wm), e_W_upper=s(e), e_fin_upper=s(e_fin),
               e_includes_eps_a=False,  # G11: residual is for ã
               fplus_zero_free=bool(wp["ok"] and wp["wind"] == 0), fminus_zero_free=bool(wm["ok"] and wm["wind"] == 0),
               B5w_ok=ok, B5w_minabs_plus=_minabs(wp), B5w_minabs_minus=_minabs(wm),
               wind_bplus=wp["wind"], wind_bminus=wm["wind"], wind_atilde=wa["wind"],
               gamma_T_upper=(fup(gT) if ok else None), Tinv_bound_upper=(fup(tinv) if ok else None),
               target_0_10=bool(ok and gT <= arb("0.10")), secs=round(time.time() - t, 2))
    return out, dict(fp=fp, fmv=fmv, Wp=Wp, Wm=Wm, e=e)


def s4(d, wh, N):
    t = time.time()
    Km, Kr = d["K_mid"][:N, :N], d["K_rad"][:N, :N]
    fp, fmv, Wp, Wm, e = wh["fp"], wh["fmv"], wh["Wp"], wh["Wm"], wh["e"]
    Tp = np.zeros((N, N)); Tm = np.zeros((N, N))
    for j in range(min(len(fp), N)):
        Tp += np.diag(np.full(N - j, fp[j]), -j)      # lower triangular T_N(f+)
    for j in range(min(len(fmv), N)):
        Tm += np.diag(np.full(N - j, fmv[j]), j)      # upper triangular T_N(f-)
    Wm_, Wr_ = mm_enclose(Tp, None, Tm, None)
    Qm, Qr = mm_enclose(Km, (Kr if Kr.any() else None), Wm_, Wr_)
    Mm = np.eye(N) + Qm; Mr = (Qr + np.abs(Qm) * 2.0 ** -52) * (1 + 2.0 ** -50)   # + rounding of I + Qm (diag)
    kinf, k1 = norms_upper(np.abs(Km) + Kr)
    de = e / (1 - e)
    dinf, d1 = kinf * Wp * Wm * de, k1 * Wp * Wm * de
    nu, _ = verified_inverse_norms(Mm, Mr, dinf, d1)
    ri, r1 = norms_upper(Mr)
    sm = smin_chol(Mm)
    smin_M = None
    if sm["ok"]:
        lo = arb(sm["sigma_min_lower"]) - (ri * r1).sqrt() - (dinf * d1).sqrt()
        smin_M = float(lo.lower()) if lo > 0 else None
    out = dict(N=N, kappa_inf_upper=s(kinf), kappa_1_upper=s(k1), Delta_inf_upper=s(dinf), Delta_1_upper=s(d1),
               nu_inf_upper=nu["inf"]["inv_norm_upper"], nu_1_upper=nu["1"]["inv_norm_upper"],
               R_inf=nu["inf"]["R_upper"], R_1=nu["1"]["R_upper"], sigma_min_M_lower=smin_M,
               targets=dict(kappa_inf_le_50=bool(kinf <= 50), kappa_1_le_110=bool(k1 <= 110),
                            nu_inf_le_2=bool(nu["inf"]["inv_norm_upper"] is not None and nu["inf"]["inv_norm_upper"] <= 2),
                            nu_1_le_4=bool(nu["1"]["inv_norm_upper"] is not None and nu["1"]["inv_norm_upper"] <= 4),
                            sigma_min_M_ge_0_6=bool(smin_M is not None and smin_M >= 0.6)))
    if "DF_mid" in d:
        Dm, Dr = d["DF_mid"][:N, :N], d["DF_rad"][:N, :N]
        sd = smin_chol(Dm); di, d1_ = norms_upper(Dr)
        sl = (arb(sd["sigma_min_lower"]) - (di * d1_).sqrt()) if sd["ok"] else None
        inv, _ = verified_inverse_norms(Dm, Dr if Dr.any() else None)
        out["diag"] = dict(sigma_min_DFN_lower=(float(sl.lower()) if sl is not None else None),
                           DFN_inv_inf_upper=inv["inf"]["inv_norm_upper"],
                           sigma_ge_26=bool(sl is not None and sl >= 26),
                           inv_inf_le_0_07=bool(inv["inf"]["inv_norm_upper"] is not None and inv["inf"]["inv_norm_upper"] <= 0.07))
    out["secs"] = round(time.time() - t, 2)
    return out


def eta_G1(d, N):
    """Notation G1: eta_p >= ||DF - D~F||_p on the computed band, D~F = T(a~) + K~ with a~ = a_mid, K~ = K_mid:
    eta_p = ||K_rad||_p (max row sum p=inf / max col sum p=1) + sum_{|k|<=M} a_rad_k + eps_a  (eps_a = tail sum_{|k|>M}|a_k|).
    Entries beyond N are rho_N, not eta."""
    ki, k1 = norms_upper(d["K_rad"][:N, :N])
    ar = sum((arb(float(x)) for x in d["a_rad"]), arb(0)) * (1 / (1 - arb(2) ** -50))
    tail = arb(fup(arb(d["eps_a"]))) if np.isfinite(d["eps_a"]) else None
    if tail is None:
        return dict(eta_inf_upper=None, eta_1_upper=None, note="eps_a missing")
    return dict(eta_inf_upper=fup(ki + ar + tail), eta_1_upper=fup(k1 + ar + tail),
                parts=dict(K_rad_inf=s(ki), K_rad_1=s(k1), sum_a_rad=s(ar), eps_a=s(tail)))


def run(d, N, mu=25, mode="G1"):
    """mode 'G1' (default, notation): S1-S4 certify the MIDPOINT operator D~F = T(a_mid) + K_mid exactly
    (radii and tail set to 0 there); all input uncertainty goes into eta_p. Closing:
    ||DF^{-1}||_p <= beta_N/(1 - beta_N(rho_N + eta_p)), needs beta_N(rho_N + eta_p) <= 1/2.
    mode 'encl': radii and tail are absorbed inside S2-S4 (gamma_T, nu_N cover every operator in the enclosure)."""
    T0 = time.time()
    eta = eta_G1(d, N)
    if mode == "G1":
        d = dict(d); d["a_rad"] = np.zeros_like(d["a_rad"]); d["K_rad"] = np.zeros_like(d["K_rad"]); d["eps_a"] = 0.0
        if "DF_rad" in d:
            d["DF_rad"] = np.zeros_like(d["DF_rad"])
    S, r1 = s1(d)
    r2 = s2(S, mu)
    r3, wh = s3(d, S)
    r4 = s4(d, wh, N) if r3["gamma_T_upper"] is not None else dict(skipped="S3 failed")
    if isinstance(r4, dict) and r3["gamma_T_upper"] is not None and r4.get("nu_inf_upper") is not None:
        g = arb(r3["gamma_T_upper"])
        for p in ("inf", "1"):
            k = arb(r4["kappa_%s_upper" % p]); nu = arb(r4["nu_%s_upper" % p])
            b = g * (1 + g * k * nu)
            r4["beta_N_%s_upper" % p] = fup(b)
            e = eta.get("eta_%s_upper" % p)
            if e is not None and mode == "G1":
                r4["rho_N_%s_max_for_closing" % p] = float((1 / (2 * b) - arb(e)).lower())
    return dict(label=d["label"], mode=mode, eta_N=eta, S1=r1, S2=r2, S3=r3, S4=r4,
                total_secs=round(time.time() - T0, 2))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fromJ":
        N = int(sys.argv[2]); d = input_fromJ(N)
    elif mode == "synth":
        N = int(sys.argv[2]); d = input_synth(N)
    elif mode == "jnpz":
        N = int(sys.argv[3]); d = input_jnpz(sys.argv[2], N); sys.argv = sys.argv[:2] + sys.argv[4:] if len(sys.argv) > 4 else sys.argv[:2]
    else:
        d = input_npz(sys.argv[2]); N = d["K_mid"].shape[0]
    if os.environ.get("EPS_OVERRIDE"):
        d["eps_a"] = float(os.environ["EPS_OVERRIDE"])
        d["label"] += " | eps_a OVERRIDDEN to %s (HYPOTHETICAL tail value, to exercise S2-S4)" % os.environ["EPS_OVERRIDE"]
    try:
        import resource
    except ImportError:   # resource is Unix-only; the memory use is then not recorded
        resource = None
    res = run(d, N, mode=os.environ.get("W1_MODE", "G1"))
    res["maxrss_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024) if resource else None
    out = sys.argv[3] if len(sys.argv) > 3 else None
    js = json.dumps(res, indent=1, default=str)
    print(js)
    if out:
        open(out, "w", newline="\n").write(js + "\n")
