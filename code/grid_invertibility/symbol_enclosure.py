"""Enclosure of a Laurent symbol on the unit circle and a certified winding number (python-flint arb/acb ball
arithmetic). Imported by grid_invertibility/closing_steps.py.

Conventions: a_k = DF_{s+k,s} (row minus column), symbol a(z) = sum_k a_k z^k, z = e^{i theta}, theta = 2 pi t.
Input: coefficients a_k for k = -NL..NR, each a float, exact string, arb or acb (scalar case) or an m x m array of those
(block case). Floats are taken as exact binary64 values; coefficient uncertainty must be passed as arb balls.
Tails: sum_{k>N_R} |a_k| <= C_R q_R^{N_R}/(1 - q_R) and sum_{m>N_L} |a_{-m}| <= C_L q_L^{N_L}/(1 - q_L). In the block
case |.| is the spectral norm (any bound on it, e.g. Frobenius). If the tail is stated for an index N smaller than the
stored truncation, coefficients beyond N are dropped (the tail bound covers them); a larger tail index is rejected.
(a) Enclosure on a theta-cell [tc - h, tc + h] (second-order centred form, all in arb): f(theta) = f(tc) +
  f'(tc)(theta - tc) + R, |R| <= M2 h^2/2, M2 = sum k^2 |a_k|; the full symbol is f + tail, |tail| <= tau_L + tau_R;
  enclosure = disc(f(tc), |f'(tc)| h + M2 h^2/2 + tau). f and f' are evaluated on uniform grids t_j = j/G by an arb DFT
  (radix 2, log2 G levels; coefficients folded k -> k mod G, exact at G-th roots of unity), or at a single rational t by
  the direct sum with sin_cos_pi of the exact rational 2kt. (Horner evaluation in acb_poly is rigorous but inflates
  rectangular balls by up to sqrt(2) per multiplication by a rotation, which is why the DFT is used.)
(b) Nonvanishing: a cell passes iff |f(tc)|_lower - rho > 0. Winding: each passing cell's values lie in a disc not
  containing 0, so the continuous argument change across the cell equals the principal Arg of
  a(theta_{j+1})/a(theta_j), and |.| < pi. wind = (1/2pi) sum_j Arg_j, accepted only if the ball contains exactly one
  integer. Block case: A(theta) = A0 + Delta, ||Delta||_2 <= r := ||A'(tc)||_F h + ||M2||_F h^2/2 + tau; a cell
  passes iff rho := r ||A0^{-1}||_F < sin(pi/(2m)); then the continuous arg of det A(theta) differs from arg det A0
  by less than m arcsin(rho) < pi/2 on the cell.
Not a stand-alone program.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from flint import arb, acb, acb_mat, fmpq, ctx

ctx.prec = 80


def _to_acb(x):
    if isinstance(x, acb):
        return x
    if isinstance(x, arb):
        return acb(x)
    if isinstance(x, str):
        return acb(arb(x))
    if isinstance(x, (complex, np.complexfloating)):
        return acb(arb(float(x.real)), arb(float(x.imag)))
    return acb(arb(float(x)))          # exact binary64 value


def tail_radius(C, q, N):
    """Upper bound (arb) of C q^N / (1-q); C, q as exact strings or arb."""
    C = arb(C) if not isinstance(C, arb) else C
    q = arb(q) if not isinstance(q, arb) else q
    if not (q < 1 and q >= 0 and C >= 0):
        raise ValueError("tail needs 0 <= q < 1, C >= 0 (certain)")
    return arb((C * q ** N / (1 - q)).upper())


class Symbol:
    def __init__(self, coeffs, NL, tail_R=None, tail_L=None):
        """coeffs: sequence for k=-NL..NR. tail_R/tail_L: (C, q, N) or None (finite symbol)."""
        coeffs = list(coeffs)
        NR = len(coeffs) - 1 - NL
        if tail_R is not None and tail_R[2] < NR:
            coeffs = coeffs[: NL + tail_R[2] + 1]; NR = tail_R[2]
        if tail_L is not None and tail_L[2] < NL:
            coeffs = coeffs[NL - tail_L[2]:]; NL = tail_L[2]
        if tail_R is not None and tail_R[2] > NR:
            raise ValueError("right tail index > truncation")
        if tail_L is not None and tail_L[2] > NL:
            raise ValueError("left tail index > truncation")
        self.NL, self.NR = NL, NR
        self.tau = arb(0)
        if tail_R is not None:
            self.tau += tail_radius(*tail_R)
        if tail_L is not None:
            self.tau += tail_radius(*tail_L)
        self.tau = arb(self.tau.upper())
        first = coeffs[0]
        self.block = np.ndim(first) == 2 or isinstance(first, (list, tuple))
        if not self.block:
            c = [_to_acb(x) for x in coeffs]
            self.c = c
            ks = range(-NL, NR + 1)
            self.M2 = arb(sum((arb(k * k) * ci.abs_upper() for k, ci in zip(ks, c)), arb(0)).upper())
            self.L1 = arb(sum((arb(abs(k)) * ci.abs_upper() for k, ci in zip(ks, c)), arb(0)).upper())
            self.m = 1
        else:
            arr = [np.asarray(x, dtype=object) for x in coeffs]
            self.m = m = arr[0].shape[0]
            self.cij = {}
            M2 = arb(0)
            for i in range(m):
                for j in range(m):
                    c = [_to_acb(a[i, j]) for a in arr]
                    self.cij[i, j] = c
                    s = sum((arb(k * k) * ci.abs_upper() for k, ci in zip(range(-NL, NR + 1), c)), arb(0))
                    M2 += s * s
            self.M2 = arb(M2.sqrt().upper())        # Frobenius norm of the entrywise k^2 sums

    # ---- evaluation of the finite part f and f' = df/dtheta
    @staticmethod
    def _sum_point(c, NL, t):
        f = acb(0); d = acb(0)
        for i, ci in enumerate(c):
            k = i - NL
            if ci == 0:
                continue
            sn, cs = arb.sin_cos_pi(arb(2 * k * fmpq(t)))
            e = acb(cs, sn); f += ci * e; d += acb(0, k) * ci * e
        return f, d

    @staticmethod
    def _dft(c, NL, G):
        """values of sum_k c_k e^{2 pi i k j/G}, j=0..G-1, and of sum_k (ik) c_k e^{...}, by arb DFT with folding."""
        v = [acb(0)] * G; w = [acb(0)] * G
        for i, ci in enumerate(c):
            k = i - NL
            v[(-k) % G] += ci; w[(-k) % G] += acb(0, k) * ci
        return acb.dft(v), acb.dft(w)

    def _eval_fd(self, t):
        if not self.block:
            return self._sum_point(self.c, self.NL, t)
        m = self.m; A = acb_mat(m, m); D = acb_mat(m, m)
        for (i, j), c in self.cij.items():
            A[i, j], D[i, j] = self._sum_point(c, self.NL, t)
        return A, D

    def eval_point(self, t, with_tail=True):
        if not self.block:
            f = self._sum_point(self.c, self.NL, t)[0]
            return _widen(f, self.tau) if with_tail else f
        A, _ = self._eval_fd(t)
        if with_tail:
            for i in range(self.m):
                for j in range(self.m):
                    A[i, j] = _widen(A[i, j], self.tau)
        return A

    def grid(self, G):
        """f, f' at t_j = j/G (lists; block: dict of lists per entry)."""
        if not self.block:
            return self._dft(self.c, self.NL, G)
        return {ij: self._dft(c, self.NL, G) for ij, c in self.cij.items()}

    def enclose(self, t0, t1):
        """(a) Enclosure of the full symbol on theta in [2 pi t0, 2 pi t1] (t0<t1 rationals).
        Scalar: returns (centre acb, radius arb): a(theta) in disc(centre, radius).
        Block:  returns (A0 acb_mat, r arb): ||A(theta) - A0||_2 <= r."""
        t0, t1 = fmpq(t0), fmpq(t1)
        tc = (t0 + t1) / 2
        h = arb(arb.pi() * arb(t1 - t0)).upper()       # half-width in theta = pi (t1-t0)
        h = arb(h)
        f, d = self._eval_fd(tc)
        if not self.block:
            r = d.abs_upper() * h + self.M2 * h * h / 2 + self.tau
            return f, arb(r.upper())
        frob = arb(0)
        for i in range(self.m):
            for j in range(self.m):
                frob += arb(d[i, j].abs_upper()) ** 2
        r = frob.sqrt() * h + self.M2 * h * h / 2 + self.tau
        return f, arb(r.upper())

    def _cell_from(self, f, d, h):
        """centre values f (acb or acb_mat), d = f'(centre), half-width h (arb, theta units) -> certified lower or None."""
        if not self.block:
            r = d.abs_upper() * h + self.M2 * h * h / 2 + self.tau
            lo = arb(f.abs_lower()) - r
            return arb(lo.lower()) if lo > 0 else None
        frob = arb(0)
        for i in range(self.m):
            for j in range(self.m):
                frob += arb(d[i, j].abs_upper()) ** 2
        r = frob.sqrt() * h + self.M2 * h * h / 2 + self.tau
        try:
            Ainv = f.inv()
        except Exception:
            return None
        fr = arb(0)
        for i in range(self.m):
            for j in range(self.m):
                fr += arb(Ainv[i, j].abs_upper()) ** 2
        lo = 1 - r * fr.sqrt() / arb.sin(arb.pi() / (2 * self.m))
        return arb(lo.lower()) if lo > 0 else None

    def cell_ok(self, t0, t1):
        """Any rational cell [t0,t1] (direct point sums; slower than the grid route)."""
        t0, t1 = fmpq(t0), fmpq(t1)
        f, d = self._eval_fd((t0 + t1) / 2)
        return self._cell_from(f, d, arb(arb.pi() * arb(t1 - t0)))


def _widen(v, tau):
    """acb ball containing every w with |w - v| <= tau (box widening of both parts)."""
    return acb(v.real + arb(0, tau.upper()), v.imag + arb(0, tau.upper()))


def winding_cert(S, m0=8, m_max=20):
    """(b) Uniform refinement G = 2^m points: odd points are cell centres, even points cell edges, centre-to-edge
    h = 2 pi / G. All cells must pass; otherwise m += 1 (up to m_max). Returns dict."""
    for mm in range(m0, m_max + 1):
        G = 1 << mm
        h = arb((2 * arb.pi() / G).upper())
        if not S.block:
            F, D = S.grid(G)
            cen = lambda i: (F[i], D[i])
            edge = lambda i: _widen(F[i], S.tau)
        else:
            gr = S.grid(G); m = S.m
            def cen(i):
                A = acb_mat(m, m); B = acb_mat(m, m)
                for (p, q), (Fv, Dv) in gr.items():
                    A[p, q] = Fv[i]; B[p, q] = Dv[i]
                return A, B
            def edge(i):
                A = acb_mat(m, m)
                for (p, q), (Fv, Dv) in gr.items():
                    A[p, q] = _widen(Fv[i], S.tau)
                return A.det()
        minlo = None; bad = None
        for c in range(1, G, 2):
            lo = S._cell_from(*cen(c), h)
            if lo is None:
                bad = c; break
            if minlo is None or lo < minlo:
                minlo = lo
        if bad is not None:
            continue
        E = [edge(i) for i in range(0, G, 2)] ; E.append(E[0])
        total = arb(0)
        for j in range(len(E) - 1):
            total += (E[j + 1] / E[j]).arg()
        w = total / (2 * arb.pi()); n = w.unique_fmpz()
        return dict(ok=n is not None, wind=(int(n) if n is not None else None), ncells=G // 2, grid_log2=mm,
                    wind_ball=str(w), min_lower=(str(minlo.lower()) if not S.block else None),
                    reason=None if n is not None else "winding ball not isolating an integer")
    return dict(ok=False, wind=None, ncells=G // 2, grid_log2=m_max, failed_centre_t=str(fmpq(bad, G)),
                reason="some cell not shown zero-free at the finest grid (possible zero of the symbol / det)")


def s2_grid_lipschitz(S, log2G=15):
    """Spec (S2), scalar: on t_j = j/G, Re a(theta) >= min_j Re f(theta_j) - L_a h/2 - eps_a for ALL theta, with
    L_a = sum |k||a_k| (Lipschitz constant of f), h = 2 pi/G, eps_a = tail radius. Same for |a|. Returns arb bounds."""
    G = 1 << log2G
    F, _ = S._dft(S.c, S.NL, G)
    h = 2 * arb.pi() / G
    loss = S.L1 * h / 2 + S.tau
    minre = min((arb(x.real.lower()) for x in F), key=lambda y: float(y.mid()))
    # exact min of lower endpoints (comparison of exact values; float key only picks a candidate, then verify)
    for x in F:
        if arb(x.real.lower()) < minre:
            minre = arb(x.real.lower())
    minab = None
    for x in F:
        v = arb(x.abs_lower())
        if minab is None or v < minab:
            minab = v
    return dict(G=G, L_a=S.L1, eps_a=S.tau, lipschitz_loss=arb((S.L1 * h / 2).upper()),
                min_grid_Re_lower=minre, Re_a_lower=arb((minre - loss).lower()),
                abs_a_lower=arb((minab - loss).lower()), argmin_t=None)


def s2_dft_ball(S, log2G=16):
    """Centered-form (DFT-ball) enclosure of Re a and |a| on the circle.
    At each grid point θ_j = 2π j/G the values f, f' come from an arb DFT; on the cell
    |θ-θ_j| ≤ h, h = π/G, a(θ) lies in disc(f(θ_j), |f'|h + M2 h^2/2 + τ). Hence
    Re a ≥ min_j (Re f(θ_j)_lower - radius_j) and likewise for |a|. Tighter than L_a h
    (full-period Lipschitz) when |f'| << L_a. Covers the circle because cells of radius π/G meet."""
    G = 1 << log2G
    F, D = S._dft(S.c, S.NL, G)
    h = arb.pi() / G
    minre = None; minab = None; worst_r = arb(0)
    for fj, dj in zip(F, D):
        r = arb((dj.abs_upper() * h + S.M2 * h * h / 2 + S.tau).upper())
        if r > worst_r:
            worst_r = r
        lo_re = arb(fj.real.lower()) - r
        lo_ab = arb(fj.abs_lower()) - r
        if minre is None or lo_re < minre:
            minre = lo_re
        if minab is None or lo_ab < minab:
            minab = lo_ab
    return dict(G=G, radius_max=arb(worst_r.upper()),
                Re_a_lower=arb(minre.lower()), abs_a_lower=arb(minab.lower()))


def kernel_from_matrix(DF, s, NL, NR):
    """Data adapter / convention): a_k = DF[s+k, s], k=-NL..NR. Returns float list (exact binary64).
    """
    return [float(DF[s + k, s]) for k in range(-NL, NR + 1)]
