"""Closing test for DF on l-infinity (proposition on the invertibility certificate, item (iv) and (v), and its
corollary (H-DF)): checks Q1 to Q5 at a section size N.

  python3 -I -B code/grid_invertibility/closing_test.py --w1j W1J_DF.npz W1J_band.npz W1J_rho_eps.json N [OUT.json]
  (file arguments relative to code/data/grid_invertibility/; W1J_DF.npz is in the data archive)
  python3 -I -B code/grid_invertibility/closing_test.py J.npz RHO_EPS.json|- N [OUT.json]   (grid-agnostic form)

Input J.npz: J_mid, J_rad [T,T] (J_{t,s} = dA_t/dR_s, |true - mid| <= rad, outward-rounded); m_mid, m_rad (firm slope
m = -K^d'(r)); optional k, a_mid, a_rad (diagonal-sum symbol a_k = j(k-1) + m delta_k0, k = -M..M; if absent it is
built from J as the full diagonal sum); label. Input rho_eps.json: {"eps_a": bound on sum_{|k|>=T_c} |a_k|,
"rho_beyond_inf": bound on the row-sum mass of K outside the computed window, "rho_beyond_1": the same for column
sums, "provenance"}. '-' means not available: PASS is then null and the largest admissible rho_N + eps_a is printed.
Definitions: a^(M) = band |k| <= M of the diagonal-sum symbol (midpoints; radii go to eta). DF = T(a) + K on l_inf;
K_N = P_N DF P_N - T_N(a^(M)).
 Q1 a_k, |k| <= M with M = T_c - 1; eps_a = sum_{|k|>=T_c} |a_k|.
 Q2 Re a~ on 2^16 points (a~ = midpoint band symbol): certified min Re a~ = min over the grid - L_a h/2; the true
    symbol has Re a >= min Re a~ - sum_{|k|<=M} rad_k - eps_a. Pass iff the certified Re a > 0 (winding number 0).
 Q3 gamma_T >= ||a~_+^{-1}||_W ||a~_-^{-1}||_W by an a-posteriori Wiener-Hopf factorization (closing_steps.s3):
    float factors f+-, rigorous residual e = 1 - f- a~ f+, gamma_T = ||f+|| ||f-|| / (1 - ||e||)^2; all FFT and
    aliasing error is inside e. gamma_T' = gamma_T / (1 - gamma_T eps_a).
 Q4 kappa_N = ||K_N||_inf, nu_N = ||M_N^{-1}||_inf (verified inverse), M_N = I + K_N T_N(a+^{-1}) T_N(a-^{-1}).
    gamma_T, kappa_N, nu_N, beta_N are certified for the reference operator T(a~) + P_N K~ P_N (midpoints);
    eta_N = sum_{|k|<=T_c-1} rad_k + ||K_rad (N x N)||_inf.
 Q5 rho_N^inf = sup_t sum_u |K_tu| 1[(t,u) not in [0,N)^2] over the computed window (|K_mid| + K_rad), plus
    rho_beyond_inf.
 PASS: beta_N (rho_N + eps_a + eta_N) <= 1/2, beta_N = gamma_T'(1 + gamma_T' kappa_N nu_N), and then
       ||DF^{-1}||_inf <= beta_N / (1 - beta_N (rho_N + eps_a + eta_N)).
 Diagnostic: sigma_min(P_N DF P_N).
Arithmetic: binary64 mid-rad products with a-priori error bounds (interval_linalg.py), Arb ball arithmetic for the
symbol, the residual and the scalar assembly.
Needs: numpy, scipy, python-flint.  Run time: 1 to 3 minutes per N; memory about 2 GB.
Saved outputs: code/data/grid_invertibility_n300.json and W1J_specq_N<N>.json, code/outputs/closing_test_N<N>.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from flint import arb
import closing_steps as PL
from interval_linalg import norms_upper, fup
from closing_steps import s as arb_upper
from smallest_singular_value import smin_chol

PAD = 1 + 2.0 ** -50


def load_J(path):
    z = np.load(path, allow_pickle=False)
    Jm, Jr = z["J_mid"], z["J_rad"]; T = Jm.shape[0]
    assert Jm.shape == Jr.shape == (T, T) and (Jr >= 0).all()
    mm, mr = float(np.atleast_1d(z["m_mid"])[0]), float(np.atleast_1d(z["m_rad"])[0])
    n = T - 1
    DFm = Jm[:n, 1:].copy(); DFr = Jr[:n, 1:].copy(); i = np.arange(n)
    DFm[i, i] += mm
    DFr[i, i] = (DFr[i, i] + mr + np.abs(DFm[i, i]) * 2.0 ** -52) * PAD      # rounding of the diagonal add
    if "a_mid" in z.files:
        ks, am, ar = z["k"], z["a_mid"], z["a_rad"]
    else:   # diagonal-sum symbol: full diagonal sum of F = last window entry of each DF diagonal
        M = n - 1; ks = np.arange(-M, M + 1)
        am = np.array([DFm[n - 1, n - 1 - k] if k >= 0 else DFm[n - 1 + k, n - 1] for k in ks])
        ar = np.array([DFr[n - 1, n - 1 - k] if k >= 0 else DFr[n - 1 + k, n - 1] for k in ks])
        # NOTE: k=0 entry includes m (diagonal of DF). For |k| near M the diagonal has few terms: the 'sum' is short;
        # whether that is the limit j(n) to within the stated radius is the responsibility of the input (tail lemma).
    label = str(z["label"]) if "label" in z.files else "UNLABELLED"
    out = dict(DFm=DFm, DFr=DFr, k=ks, a_mid=am, a_rad=ar, label=label, T=T)
    if "T_c" in z.files:
        out["T_c"] = int(np.atleast_1d(z["T_c"])[0])
    return out


def load_w1j(df_path, band_path=None):
    """Thin adapter for the exports of jacobian_enclosure.py (grid-agnostic). Expected keys, if the files exist:

    W1J_DF.npz  (required):
      J_mid, J_rad  float64 [T,T]   J_{t,s}=dA_t/dR_s  (preferred)
        OR DF_mid, DF_rad [T-1,T-1] already-reduced DF_{t,u}=J_{t,u+1}+m δ_{tu}
      m_mid, m_rad  float64         firm slope interval from THIS file (never a hardcoded 27.0793)
      label         optional str
    W1J_band.npz (optional but preferred; if omitted, the diagonal-sum of J in the window is used):
      k, a_mid, a_rad   diagonal-sum band ã_k = j(k-1)+m δ_{k0}, k=-M..M
        OR atilde_mid / atilde_rad with k
      eps_a             optional, out-of-band tail (else comes from rho_eps.json)
      label             optional

    m is taken only from the npz (m_mid ± m_rad). Conventions:
    reduced DF_{t,u}=J_{t,u+1}+m δ_{tu}, T(a)_{tu}=a_{t-u}, a(z)=Σ a_k z^k.
    """
    z = np.load(df_path, allow_pickle=False)
    files = set(z.files)
    label_parts = []
    if "label" in files:
        label_parts.append(str(z["label"]))
    if "m_mid" not in files:
        raise SystemExit("W1J_DF.npz must contain m_mid/m_rad (the firm-slope interval). "
                         "Do not fall back to 27.0793.")
    Tc = int(np.atleast_1d(z["T_c"])[0]) if "T_c" in files else None
    mm = float(np.atleast_1d(z["m_mid"])[0])
    mr = float(np.atleast_1d(z["m_rad"])[0]) if "m_rad" in files else 0.0
    if "J_mid" in files:
        J = dict(J_mid=z["J_mid"], J_rad=z["J_rad"] if "J_rad" in files else np.zeros_like(z["J_mid"]),
                 m_mid=np.array([mm]), m_rad=np.array([mr]))
        # reuse load_J by writing a temporary view via a simple inline path: call the same logic
        tmp = {**J, "label": " ".join(label_parts)}
        # flatten into load_J by building the DF here (duplicated, kept in sync with load_J)
        out = _df_from_J(tmp["J_mid"], tmp["J_rad"], mm, mr, label=tmp["label"])
    elif "DF_mid" in files:
        DFm = z["DF_mid"]; DFr = z["DF_rad"] if "DF_rad" in files else np.zeros_like(DFm)
        n = DFm.shape[0]
        # reconstruct a dummy J (T=n+1) so the rest of the pipeline is unchanged: J[:n,1:]=DF-mI, J elsewhere 0
        T = n + 1
        Jm = np.zeros((T, T)); Jr = np.zeros((T, T))
        Jm[:n, 1:] = DFm.copy(); Jr[:n, 1:] = DFr.copy()
        Jm[np.arange(n), np.arange(1, n + 1)] -= mm
        # radii on those entries already in DFr (includes m_rad on the diagonal of DF)
        out = _df_from_J(Jm, Jr, mm, 0.0, label=" ".join(label_parts) + " [DF_mid supplied]")
        # restore the given DF radii exactly (don't re-add m_rad)
        out["DFm"], out["DFr"] = DFm, DFr
    else:
        raise SystemExit("W1J_DF.npz must have J_mid/J_rad or DF_mid/DF_rad")
    if band_path:
        b = np.load(band_path, allow_pickle=False)
        bf = set(b.files)
        if "label" in bf and str(b["label"]) not in label_parts:  # no duplicate label
            label_parts.append(str(b["label"]))
        if "a_mid" in bf:
            out["k"], out["a_mid"], out["a_rad"] = b["k"], b["a_mid"], b["a_rad"] if "a_rad" in bf else np.zeros_like(b["a_mid"])
        elif "atilde_mid" in bf:
            out["k"] = b["k"]
            out["a_mid"], out["a_rad"] = b["atilde_mid"], b["atilde_rad"] if "atilde_rad" in bf else np.zeros_like(b["atilde_mid"])
        else:
            raise SystemExit("W1J_band.npz must have k, a_mid/a_rad (or atilde_mid/atilde_rad)")
        if "eps_a" in bf:
            out["eps_a_from_band"] = float(np.atleast_1d(b["eps_a"])[0])
    if label_parts:
        out["label"] = " | ".join(label_parts)
    if Tc is None and band_path:
        b2 = np.load(band_path, allow_pickle=False)
        if "T_c" in b2.files:
            Tc = int(np.atleast_1d(b2["T_c"])[0])
    if Tc is not None:
        out["T_c"] = Tc
    return out


def _df_from_J(Jm, Jr, mm, mr, label=""):
    T = Jm.shape[0]; n = T - 1
    DFm = Jm[:n, 1:].copy(); DFr = Jr[:n, 1:].copy(); i = np.arange(n)
    DFm[i, i] += mm
    DFr[i, i] = (DFr[i, i] + mr + np.abs(DFm[i, i]) * 2.0 ** -52) * (1 + 2.0 ** -50)
    M = n - 1; ks = np.arange(-M, M + 1)
    am = np.array([DFm[n - 1, n - 1 - k] if k >= 0 else DFm[n - 1 + k, n - 1] for k in ks])
    ar = np.array([DFr[n - 1, n - 1 - k] if k >= 0 else DFr[n - 1 + k, n - 1] for k in ks])
    return dict(DFm=DFm, DFr=DFr, k=ks, a_mid=am, a_rad=ar, label=label or "UNLABELLED", T=T)


def run_spec(J, rho_eps, N, mu=25, w1j=False):
    t0 = time.time()
    ks, am, ar = np.asarray(J["k"]), np.asarray(J["a_mid"]), np.asarray(J["a_rad"])
    n = J["DFm"].shape[0]
    # band rule: band edge M = T_c - 1; eta_N sums rad_k over |k|<=M; eps_a covers |k|>=T_c.
    Tc = J.get("T_c")
    if Tc is None and (rho_eps or {}).get("T_c") is not None:
        Tc = rho_eps["T_c"]
    if Tc is not None:
        Tc = int(np.atleast_1d(Tc)[0]); M = Tc - 1
        sel = np.abs(ks) <= M
        if not sel.all():
            J = dict(J)  # trimmed copy
        ks, am, ar = ks[sel], am[sel], ar[sel]
    else:
        M = int(max(-int(ks[0]), int(ks[-1])))
        Tc = M + 1
    assert int(ks[0]) == -M and int(ks[-1]) == M and len(ks) == 2*M+1 and np.all(np.diff(ks) == 1), "k must be contiguous -M..M (M=T_c-1)"
    # after possible trim, keep arrays in J for eta_N / Toeplitz
    J = dict(J); J["k"], J["a_mid"], J["a_rad"], J["T_c"], J["M"] = ks, am, ar, Tc, M
    assert N - 1 <= M and N <= n, "need N-1 <= M (band) and N <= window"
    eps = (rho_eps.get("eps_a") if rho_eps else None)
    if eps is None:
        eps = J.get("eps_a_from_band")
    # band Toeplitz on the whole window (|t-u| <= n-1; entries with |t-u| > M are treated as 0 -> their true
    # a_{t-u} is part of eps_a's tail, so K there = DF entry, conservative for rho)
    W = n
    idx = np.subtract.outer(np.arange(W), np.arange(W))
    inband = np.abs(idx) <= M
    Ta = np.where(inband, am[np.clip(idx + M, 0, 2 * M)], 0.0)
    Tr = np.where(inband, ar[np.clip(idx + M, 0, 2 * M)], 0.0)
    Kw = J["DFm"] - Ta
    Kwr = (J["DFr"] + Tr + np.abs(Kw) * 2.0 ** -52) * PAD
    # Q1 / symbol object (midpoint operator; radii -> eta_N)
    d = dict(k=ks, a_mid=am, a_rad=np.zeros_like(am), eps_a=0.0, K_mid=Kw[:N, :N], K_rad=np.zeros((N, N)),
             DF_mid=J["DFm"][:N, :N], DF_rad=np.zeros((N, N)), label=J["label"])
    S, q1 = PL.s1(d)
    q1.update(eps_a=eps, eps_a_le_0_1=(None if eps is None else bool(eps <= 0.1)),
              max_a_rad=float(ar.max()), sum_a_rad_upper=fup(sum((arb(float(x)) for x in ar), arb(0)) * PAD),
              T_c=Tc, M=M, band_rule="M=T_c-1; eta_N sums rad_k over |k|<=M; eps_a covers |k|>=T_c (band rule)")
    # Q2: two enclosures of Re ã, then subtract
    # ε_a + Σ_{|k|≤M} rad_k (I2). (i) Lipschitz: min_grid Re ã − L_a h/2, L_a = Σ|k||a_k|
    # (computed upper; float value 7778). The grid of the text is 2^16; the 2^15 form
    # (L_a h/2 ≈ 0.75, slack ≈ 0.35) is also reported. (ii) DFT-ball (centered form), tighter.
    from symbol_enclosure import s2_grid_lipschitz, s2_dft_ball
    _t2=time.time()
    lip16 = s2_grid_lipschitz(S, 16)
    lip15 = s2_grid_lipschitz(S, 15)
    ball = s2_dft_ball(S, 16)
    q2 = dict(G=lip16["G"], L_a_upper=arb_upper(lip16["L_a"]), L_a_ref=7778,
              lipschitz_loss_2_16=arb_upper(lip16["lipschitz_loss"]),
              lipschitz_loss_2_15=arb_upper(lip15["lipschitz_loss"]),
              min_grid_Re_lower=float(lip16["min_grid_Re_lower"].lower()),
              dft_ball_radius_max=arb_upper(ball["radius_max"]), secs=round(time.time()-_t2, 2))
    e = arb(fup(arb(eps))) if eps is not None else arb(0)
    rs = arb(q1["sum_a_rad_upper"])
    def _true(lo):
        v = arb(lo) - e - rs
        # official S2 pass: certified Re a > 0 (mu=25 is a float target only)
        return float(v.lower()), bool(v > 0), (0 if v > 0 else None), float((v - arb(mu)).lower())
    # Lipschitz 2^16 (official Q2)
    q2["Re_atilde_lip_2_16"] = float(lip16["Re_a_lower"].lower())
    q2["Re_a_lip_2_16"], pass16, w16, m16 = _true(lip16["Re_a_lower"])
    q2["Re_atilde_lip_2_15"] = float(lip15["Re_a_lower"].lower())
    q2["Re_a_lip_2_15"], pass15, w15, m15 = _true(lip15["Re_a_lower"])
    q2["Re_atilde_dft_ball"] = float(ball["Re_a_lower"].lower())
    q2["Re_a_dft_ball"], passB, wB, mB = _true(ball["Re_a_lower"])
    q2["min_abs_atilde_dft_ball"] = float(ball["abs_a_lower"].lower())
    q2["min_abs_a_dft_ball"] = float((arb(ball["abs_a_lower"]) - e - rs).lower()) if eps is not None else None
    # S2 pass of the text: certified Re a > 0 on the 2^16 Lipschitz bound (and we also record DFT-ball).
    # mu=25 is a float target; margin_vs_25 is informational (may be negative).
    if eps is None:
        q2["pass_Re_positive"] = None; q2["note"] = "eps_a missing"
    else:
        q2["pass_Re_positive"] = pass16
        q2["pass_Re_positive_lip_2_15"] = pass15
        q2["pass_Re_positive_dft_ball"] = passB
        q2["margin_vs_25_lip_2_16"] = m16
        q2["margin_vs_25_lip_2_15"] = m15
        q2["margin_vs_25_dft_ball"] = mB
        q2["float_target_mu"] = mu
        q2["above_float_target_25"] = bool(m16 > 0)  # informational only
        q2["winding_true_a"] = w16
        q2["winding_atilde"] = 0 if lip16["Re_a_lower"] > 0 else None
        q2["Re_atilde_lower"] = q2["Re_atilde_lip_2_16"]
        q2["Re_a_lower_true"] = q2["Re_a_lip_2_16"]
        q2["lipschitz_loss_upper"] = q2["lipschitz_loss_2_16"]
    # Q3
    q3, wh = PL.s3(d, S)
    gT = arb(q3["gamma_T_upper"]) if q3["gamma_T_upper"] is not None else None
    q3["gamma_T_le_0_10"] = bool(gT is not None and gT <= arb("0.10"))
    gTp = None
    if gT is not None and eps is not None and gT * arb(eps) < 1:
        gTp = gT / (1 - gT * arb(fup(arb(eps)))); q3["gamma_T_prime_upper"] = fup(gTp)
    # Q4
    q4 = PL.s4(d, wh, N)
    q4 = {k: v for k, v in q4.items() if not k.startswith("Delta")} | {"Delta_inf_upper": q4["Delta_inf_upper"]}
    Kri, _ = norms_upper(Kwr[:N, :N])
    etaN = arb(fup(Kri + arb(q1["sum_a_rad_upper"])))
    q4["eta_N_inf_upper"] = s_ = fup(etaN); q4["kappa_le_50"] = bool(q4["kappa_inf_upper"] <= 50)
    q4["nu_le_2"] = bool(q4["nu_inf_upper"] is not None and q4["nu_inf_upper"] <= 2)
    if "diag" in q4:
        q4["diag"]["enclosed"] = False
        q4["diag"]["note"] = "not enclosed (midpoint only): radii of P_N DF P_N were not carried into these two diagnostics"
    # Q5
    A = np.abs(Kw) + Kwr   # one float addition per entry; true sum <= fl*(1+2u) (since fl >= true(1-u))
    out_mask = np.ones((W, W), bool); out_mask[:N, :N] = False
    rows = (A * out_mask).sum(axis=1); cols = (A * out_mask).sum(axis=0)
    from interval_linalg import gam, U as U_ARB
    # inflate by (1+2u) in arb (exact), then by 1/(1-gamma_W) for the row/column sums
    two_u = 1 + 2 * U_ARB
    rho_win_inf = arb(float(rows.max())) * two_u / (1 - gam(W))
    rho_win_1 = arb(float(cols.max())) * two_u / (1 - gam(W))
    q5 = dict(window=W, rho_window_inf_upper=fup(rho_win_inf), rho_window_1_upper=fup(rho_win_1),
              argmax_row=int(rows.argmax()))
    rb = rho_eps.get("rho_beyond_inf") if rho_eps else None
    rho = (rho_win_inf + arb(rb)) if rb is not None else None
    q5["rho_beyond_inf"] = rb
    q5["rho_window_plus_beyond"] = fup(rho) if rho is not None else None
    # rho_N_inf is a float placeholder. In --w1j mode it is refused (the certificate must use
    # the computed window remainder plus rho_beyond_inf). In other modes it is accepted but
    # any PASS that uses it is labelled NON-CERTIFIED.
    if rho_eps and rho_eps.get("rho_N_inf") is not None:
        if w1j:
            raise SystemExit("closing_test --w1j refuses rho_eps.json key rho_N_inf "
                             "(a float placeholder). Supply only rho_beyond_inf; "
                             "Q5 will form rho_N from the computed window remainder plus that bound.")
        q5["rho_N_inf_placeholder"] = rho_eps["rho_N_inf"]
        q5["rho_N_inf_upper"] = float(rho_eps["rho_N_inf"])
        q5["rho_source"] = "placeholder from rho_eps.json (rho_N_inf); window computation kept as diagnostic"
        q5["placeholder_forces_noncertified"] = True
        rho = arb(fup(arb(rho_eps["rho_N_inf"])))
    else:
        q5["rho_N_inf_upper"] = fup(rho) if rho is not None else None
        q5["rho_source"] = "window + rho_beyond_inf"
        q5["placeholder_forces_noncertified"] = False
    # PASS
    res = dict()
    if gTp is not None and q4["nu_inf_upper"] is not None:
        beta = gTp * (1 + gTp * arb(q4["kappa_inf_upper"]) * arb(q4["nu_inf_upper"]))
        res["beta_N_inf_upper"] = fup(beta)
        res["max_rho_plus_eps_plus_eta_for_pass"] = float((1 / (2 * beta)).lower())
        res["max_rho_N_for_pass"] = float((1 / (2 * beta) - arb(fup(arb(eps))) - etaN).lower())
        if rho is not None:
            lhs = beta * (rho + arb(fup(arb(eps))) + etaN)
            res["beta_times_sum_upper"] = fup(lhs)
            passed = bool(lhs <= arb("0.5"))
            if q5.get("placeholder_forces_noncertified") and passed:
                res["PASS"] = False
                res["PASS_if_placeholder_accepted"] = True
                res["note"] = "NON-CERTIFIED: rho_N was a float placeholder (rho_N_inf)"
            else:
                res["PASS"] = passed
            if lhs < 1:
                res["DFinv_inf_upper"] = fup(beta / (1 - lhs))
        else:
            res["PASS"] = None; res["note"] = "rho_beyond_inf missing"
    else:
        res["PASS"] = None; res["note"] = "gamma_T' or nu_N unavailable (eps_a missing or Q3/Q4 failed)"
    return dict(label=J["label"], spec="closing test, checks Q1-Q5", N=N, M=M, window=W, rho_eps_provenance=(rho_eps or {}).get("provenance"),
                Q1=q1, Q2=q2, Q3=q3, Q4=q4, Q5=q5, closing=res, total_secs=round(time.time() - t0, 2))


def make_certgate_test(out):
    J = np.load(os.path.join(PL.TESTDATA, "test_J_float.npy"))
    np.savez(out, J_mid=J, J_rad=np.zeros_like(J), m_mid=np.array([PL.M_FIRM]), m_rad=np.array([0.0]),
             label=np.array("NON-CERTIFIED: finite-difference J (h=1e-5), T=300, radii 0, m float"))


if __name__ == "__main__":
    if sys.argv[1] == "--make-certgate-test":
        make_certgate_test(sys.argv[2]); sys.exit()
    _w1j_inputs = None
    _is_w1j = False
    if sys.argv[1] == "--w1j":
        _is_w1j = True
        _w1j_inputs = sys.argv[2:5]
        J = load_w1j(sys.argv[2], sys.argv[3] if sys.argv[3] != "-" else None)
        rho_eps = None if sys.argv[4] == "-" else json.load(open(sys.argv[4]))
        N = int(sys.argv[5])
        if len(sys.argv) > 6:
            sys.argv = [sys.argv[0], "W1J", "-", str(N), sys.argv[6]]
        else:
            sys.argv = [sys.argv[0], "W1J", "-", str(N)]
    else:
        _w1j_inputs = [sys.argv[1], sys.argv[2]]
        J = load_J(sys.argv[1])
        rho_eps = None if sys.argv[2] == "-" else json.load(open(sys.argv[2]))
        N = int(sys.argv[3])
    try:
        import resource
    except ImportError:   # resource is Unix-only; the memory use is then not recorded
        resource = None
    r = run_spec(J, rho_eps, N, w1j=_is_w1j)
    # provenance: md5 of this script and of every input file (plus upstream J.npz if beside DF)
    import hashlib, os
    _md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()
    prov = {"closing_test.py": _md5(os.path.abspath(__file__))}
    if _w1j_inputs:
        for f in _w1j_inputs:
            if f != "-": prov[os.path.basename(f)] = _md5(f)
        up = os.path.join(os.path.dirname(os.path.abspath(_w1j_inputs[0])), "J.npz")
        if os.path.exists(up): prov["J.npz (upstream of W1J_DF; not read by closing_test)"] = _md5(up)
    r["input_md5"] = prov
    r["maxrss_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024) if resource else None
    js = json.dumps(r, indent=1, default=str); print(js)
    if len(sys.argv) > 4:
        open(sys.argv[4], "w", encoding="utf-8", newline="\n").write(js + "\n")
