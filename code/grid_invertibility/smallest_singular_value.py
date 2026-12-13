"""Certified lower bound on sigma_min of a dense real n x n matrix T (finite section); used for diagnostics of the
closing test (not in any closing inequality). Imported by grid_invertibility/closing_steps.py.

Rounding model (an assumption): numpy and its BLAS evaluate every matrix product with IEEE-754 binary64 operations in
round-to-nearest, with gradual underflow (no flush-to-zero), any summation order and possibly fused multiply-add, and
no Strassen-type fast multiplication. Under this model (Higham 2002, Thm 3.5 and Sec. 3.1 with the underflow term),
for x, y in F^n: |fl(x^T y) - x^T y| <= gamma_n |x|^T |y| + n eta, gamma_n = n u/(1 - n u), u = 2^-53, eta = 2^-1074
(2 n eta is used); for nonnegative x, y: x^T y <= (fl(x^T y) + 2 n eta)/(1 - gamma_n). A float sum of n nonnegative
numbers satisfies true <= fl/(1 - gamma_n); a single subtraction satisfies |a - b| <= |fl(a - b)|/(1 - u). Every scalar
combination is done in arb. Overflow and NaN are excluded by explicit isfinite checks. The float factors (L, X) are
not assumed accurate: the bounds are a-posteriori and hold for any float L, X.

Method C (primary; 'chol'): G = fl(T^T T); s2 = a float slightly below the estimated lambda_min(G);
  Mf = fl(G - s2 I); L = float Cholesky of Mf. E := T^T T - s2 I - L L^T = (T^T T - G) + (G - s2 I - Mf) + (Mf - L L^T).
  Since L L^T >= 0, T^T T >= (s2 - ||E||_2) I, so sigma_min(T) >= sqrt(s2 - ||E||_2) when positive. Entrywise |E| <= B
  with B = gamma_n (A1 + 2n eta)/(1 - gamma_n) + 2n eta + diag(u |Mf_ii|/(1 - u)) + |D|/(1 - u)
  + gamma_n (A2 + 2n eta)/(1 - gamma_n) + 2n eta (A1 = fl(|T|^T |T|), D = fl(Mf - H), H = fl(L L^T), A2 = fl(|L||L|^T)),
  and ||E||_2 <= ||B||_2 <= sqrt(||B||_1 ||B||_inf).
Method X (cross-check; 'inv'): X = fl(T^{-1}); R = I - X T. If ||R||_2 < 1 then sigma_min(T) >= (1 - ||R||_2)/||X||_2,
  with ||R||_2 <= sqrt(||B_R||_1 ||B_R||_inf), |R| <= B_R = |I - C| + gamma_n (A + 2n eta)/(1 - gamma_n) + 2n eta,
  C = fl(XT), A = fl(|X||T|). Method X is looser.
Not a stand-alone program.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import time
import numpy as np
import scipy.linalg as sla
from flint import arb, ctx

ctx.prec = 80
U = arb(2) ** -53
ETA = arb(2) ** -1074


def _down(x):
    """float <= the arb lower endpoint (float() rounds to nearest; step one ulp down)."""
    return float(np.nextafter(float(x.lower()), -np.inf))


def _up(x):
    return float(np.nextafter(float(x.upper()), np.inf))


def _gam(n):
    return (n * U) / (1 - n * U)


def _rowcol_sums_upper(M, g):
    """M nonnegative float matrix. Returns (arb max row-sum upper, arb max col-sum upper) of the TRUE sums."""
    r = float(M.sum(axis=1).max()); c = float(M.sum(axis=0).max())
    return arb(r) / (1 - g), arb(c) / (1 - g)


def _sums(M, g, axis):
    """Vector of float sums of nonnegative M along axis (true <= value/(1-g)); returned raw (float64)."""
    return M.sum(axis=axis)


def smin_chol(T, s2=None, margin=1e-6, tries=6, verbose=False):
    t0 = time.time()
    T = np.ascontiguousarray(T, dtype=np.float64); n = T.shape[0]
    assert T.shape == (n, n) and np.isfinite(T).all()
    g = _gam(n); n_eta = 2 * n * ETA
    G = T.T @ T
    if s2 is None:
        try:
            cf = sla.cho_factor(G, lower=True, check_finite=True)
        except np.linalg.LinAlgError:
            return dict(ok=False, reason="T^T T not numerically PD (sigma_min ~ 0)", secs=time.time() - t0)
        # estimate lambda_min(G) (estimate only; rigor comes from the residual bound below). Dense MRRR on the
        # smallest eigenvalue: robust for clustered Toeplitz spectra (ARPACK shift-invert stalled on the DF-scale toy).
        lam = float(sla.eigh(G, eigvals_only=True, subset_by_index=[0, 0], driver="evr")[0])
        del cf
        s2 = lam * (1 - margin)
    A1 = np.abs(T).T @ np.abs(T)
    a1r = A1.sum(axis=1); a1c = A1.sum(axis=0); del A1
    for k in range(tries):
        Mf = G.copy(); Mf[np.diag_indices(n)] -= s2
        try:
            L = np.linalg.cholesky(Mf)
            break
        except np.linalg.LinAlgError:
            s2 *= (1 - 10 ** (k + 1) * margin) if 10 ** (k + 1) * margin < 0.5 else 0.5
    else:
        return dict(ok=False, reason="float Cholesky of G - s2 I failed", secs=time.time() - t0)
    diag_err = np.abs(np.diag(Mf)).max()
    H = L @ L.T
    D = np.abs(Mf - H); del H, Mf
    dr = D.sum(axis=1); dc = D.sum(axis=0); del D
    aL = np.abs(L); A2 = aL @ aL.T; del aL, L
    a2r = A2.sum(axis=1); a2c = A2.sum(axis=0); del A2
    assert all(np.isfinite(v).all() for v in (a1r, a1c, dr, dc, a2r, a2c))
    # per-row (resp. column) bound on sums of B, maximised; each float sum inflated by 1/(1-g)
    infl = 1 / (1 - g)
    cg = g / (1 - g)
    const_row = 2 * cg * n * n_eta + 2 * n * n_eta + U * arb(float(diag_err)) / (1 - U)
    def maxsum(dv, a1v, a2v):
        # max over i of  dv_i/(1-u) + cg*(a1v_i + a2v_i)  (all inflated) ; done as: bound by max of float combos + slack
        # rigorous: max_i(x_i + y_i) <= max_i x_i + max_i y_i, but use exact combination per row via arb on the argmax
        # candidates would be costly; take the sum of maxima (slightly looser, fully rigorous).
        return (arb(float(dv.max())) * infl / (1 - U) + cg * infl * (arb(float(a1v.max())) + arb(float(a2v.max()))))
    Binf = maxsum(dr, a1r, a2r) + const_row
    B1 = maxsum(dc, a1c, a2c) + const_row
    Enorm = arb((Binf * B1).sqrt().upper())
    lo = arb(float(s2)) - Enorm
    ok = bool(lo > 0)
    out = dict(ok=ok, n=n, method="chol", s2=float(s2), E2_upper=_up(Enorm),
               sigma_min_lower=(_down(arb(lo.lower()).sqrt()) if ok else None), secs=round(time.time() - t0, 2))
    if verbose:
        print(out)
    return out


def smin_best(T):
    """Run both methods; each bound is rigorous on its own, so the max of the valid ones is reported."""
    a = smin_chol(T); b = smin_inv(T)
    vals = [r["sigma_min_lower"] for r in (a, b) if r.get("ok")]
    return dict(ok=bool(vals), sigma_min_lower=(max(vals) if vals else None), chol=a, inv=b)


def smin_inv(T, verbose=False):
    t0 = time.time()
    T = np.ascontiguousarray(T, dtype=np.float64); n = T.shape[0]
    assert np.isfinite(T).all()
    g = _gam(n); n_eta = 2 * n * ETA; infl = 1 / (1 - g); cg = g / (1 - g)
    try:
        X = np.linalg.inv(T)
    except np.linalg.LinAlgError:
        return dict(ok=False, reason="float inverse failed", secs=time.time() - t0)
    if not np.isfinite(X).all():
        return dict(ok=False, reason="non-finite inverse", secs=time.time() - t0)
    C = X @ T
    dC = np.diag(C).copy()
    np.abs(C, out=C); C[np.diag_indices(n)] = 0.0
    cr = C.sum(axis=1); cc = C.sum(axis=0); del C
    dmax = max(abs(arb(1) - arb(float(d))).upper() for d in (dC.min(), dC.max()))  # |1 - C_ii| <= max at extremes
    A = np.abs(X) @ np.abs(T)
    ar = A.sum(axis=1); ac = A.sum(axis=0); del A
    aX = np.abs(X); xr = aX.sum(axis=1).max(); xc = aX.sum(axis=0).max(); del aX, X
    const = arb(dmax) + 2 * cg * n * n_eta + 2 * n * n_eta
    Rinf = arb(float(cr.max())) * infl + cg * infl * arb(float(ar.max())) + const
    R1 = arb(float(cc.max())) * infl + cg * infl * arb(float(ac.max())) + const
    Rn = (Rinf * R1).sqrt()
    Xn = (arb(float(xr)) * infl * arb(float(xc)) * infl).sqrt()
    lo = (1 - Rn) / Xn
    ok = bool(Rn < 1 and lo > 0)
    out = dict(ok=ok, n=n, method="inv", R2_upper=_up(Rn), X2_upper=_up(Xn),
               sigma_min_lower=(_down(lo) if ok else None), secs=round(time.time() - t0, 2))
    if verbose:
        print(out)
    return out
