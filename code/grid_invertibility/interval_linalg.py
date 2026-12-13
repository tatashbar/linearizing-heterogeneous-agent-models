"""Rigorous mid-rad matrix products and verified inverse norms with round-to-nearest BLAS. Imported by
grid_invertibility/closing_steps.py and closing_test.py.
Rounding model: as in smallest_singular_value.py (IEEE binary64, round-to-nearest, gradual underflow, any summation
order, fused multiply-add allowed, no Strassen-type multiplication). For nonnegative float data, fl of an expression
with k roundings is >= exact (1 - u)^k. The longest assembly of the radius matrix Cr in mm_enclose (both Ar and Br
set) has 7 entrywise float operations (scale S, scale aA@Br, add, aB+Br, scale Ar@, add, add TINY) before the final
inflation multiply; 1/(1-u)^7 (1+u) = 1 + 8u + O(u^2), so the inflation is 1 + 16u (exact in binary64), which covers
k <= 14 plus the final multiply. Dot products: |fl(x.y) - x.y| <= gamma_n |x|.|y| + 2n eta.
All scalar norm assembly is in arb; returned norms are arb upper bounds. Not a stand-alone program.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from flint import arb, ctx

ctx.prec = 80
U = arb(2) ** -53
ETA = arb(2) ** -1074
UPF = 1 + 16 * 2.0 ** -53         # float factor 1+16u (exact in binary64); see header
TINY = 1e-290                     # absorbs all underflow terms (n <= 1e5: 2n*eta*(row length) << 1e-290)


def gam(n):
    return n * U / (1 - n * U)


def fup(x):
    """float >= arb x."""
    return float(np.nextafter(float(x.upper()), np.inf))


def mm_enclose(Am, Ar, Bm, Br):
    """Enclosure of {AB : |A-Am|<=Ar, |B-Bm|<=Br} as (Cm, Cr) with |AB - Cm| <= Cr entrywise (Cr float upper bound).
    Ar/Br may be None (exact)."""
    n = Am.shape[1]
    g = gam(n)
    Cm = Am @ Bm
    aA, aB = np.abs(Am), np.abs(Bm)
    S = aA @ aB                                   # fl, true |Am||Bm| <= (S + 2n eta)/(1-g)
    c1 = fup(g / (1 - g) / (1 - g))               # gamma_n * |Am||Bm| bound factor (incl. inflation of S)
    Cr = c1 * S
    if Br is not None:
        Cr += fup(1 / (1 - g)) * (aA @ Br)
    if Ar is not None:
        Cr += fup(1 / (1 - g)) * (Ar @ (aB + (Br if Br is not None else 0)))
    Cr = (Cr + TINY) * UPF
    assert np.isfinite(Cm).all() and np.isfinite(Cr).all()
    return Cm, Cr


def norms_upper(Mabs):
    """(||M||_inf, ||M||_1) arb upper bounds for a nonnegative float matrix (true row/col sums <= fl/(1-gamma_n))."""
    n = max(Mabs.shape); g = gam(n)
    return arb(float(Mabs.sum(axis=1).max())) / (1 - g), arb(float(Mabs.sum(axis=0).max())) / (1 - g)


def verified_inverse_norms(Mm, Mr=None, rho_inf=arb(0), rho_1=arb(0)):
    """For every M with |M - Mm| <= Mr entrywise and an extra perturbation of ell_inf / ell_1 norm <= rho_inf / rho_1:
    M is invertible and ||M^{-1}||_p <= ||X||_p / (1 - ||I - X Mm||_p - ||X|| ||Mr||_p - ||X||_p rho_p), p = inf, 1,
    with X = float inverse of Mm (Rump-style a-posteriori; M^{-1} = (I - R)^{-1} X, ||R|| < 1)."""
    n = Mm.shape[0]
    X = np.linalg.inv(Mm)
    assert np.isfinite(X).all()
    C, Cr = mm_enclose(X, None, Mm, None)         # X Mm in C +- Cr
    D = -C; D[np.diag_indices(n)] += 1.0          # fl(I - C): off-diag exact, diag rounded (rel. u)
    Rb = (np.abs(D) * (1 + 2.0 ** -52) + Cr) * UPF
    if Mr is not None:
        Rb = (Rb + (np.abs(X) @ Mr) * fup(1 / (1 - gam(n)))) * UPF   # + |X| Mr (upper bound)
    R_inf, R_1 = norms_upper(Rb)
    X_inf, X_1 = norms_upper(np.abs(X))
    out = {}
    for p, Rn, Xn, rho in (("inf", R_inf, X_inf, rho_inf), ("1", R_1, X_1, rho_1)):
        den = 1 - Rn - Xn * rho
        out[p] = dict(R_upper=float(Rn.upper()), X_upper=float(Xn.upper()),
                      inv_norm_upper=(fup(Xn / den) if den > 0 else None))
    return out, X
