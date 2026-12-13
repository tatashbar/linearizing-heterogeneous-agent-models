"""Floating-point solver (numerical, sanity only) for Markov income with a smooth transition density: calibration
beta = 0.96, R = 0.99/0.96, w = 1, b = 0, gamma = 2; log e AR(1) with stationary s.d. 0.2, support truncated at
+-3 s.d., e normalized to (truncated-stationary) mean 1. Transition density: truncated Gaussian
p(z, z') = phi((z' - rho z)/s)/s / Z(z) on [-zmax, zmax]. The policy is stored as EGM curves (M[i,k], C[i,k]) at
z-nodes i, a'-grid k; between nodes the curves are interpolated in z (cubic), so the policy at any z' has exactly one
kink at M(z', 0). Expectations by Gauss-Legendre in z'. Imported by ar1_constants/margin_float.py.
"""
import os, sys, time
import numpy as np
np.set_printoptions(linewidth=250)
from scipy.interpolate import CubicSpline
from scipy.special import erf

beta = float(os.environ.get('BETA', 0.96)); R = float(os.environ.get('RR', 0.99/0.96)); w, b = 1.0, 0.0
gam = float(os.environ.get('GAM', 2.0)); sdz = float(os.environ.get('SDZ', 0.2)); mtr = float(os.environ.get('MTR', 3.0))
rho = float(sys.argv[1]) if len(sys.argv) > 1 else 0.9
nz  = int(sys.argv[2]) if len(sys.argv) > 2 else 41
nq  = int(sys.argv[3]) if len(sys.argv) > 3 else 120
na  = int(sys.argv[4]) if len(sys.argv) > 4 else 200
amax = 80.0
zmax = mtr * sdz
s = sdz * np.sqrt(1 - rho**2)
zn = np.linspace(-zmax, zmax, nz)
xq, wq = np.polynomial.legendre.leggauss(nq); zq = zmax * xq; wq = zmax * wq
def Ncdf(x): return 0.5 * (1 + erf(x / np.sqrt(2)))
def trans(zfrom, zto, wto):
    Wt = np.exp(-0.5 * ((zto[None, :] - rho * zfrom[:, None]) / s) ** 2) * wto[None, :]
    return Wt / Wt.sum(1, keepdims=True)
# mean normalisation of e under the stationary law of the quadrature chain
Pq = trans(zq, zq, wq)
pi = np.ones(nq) / nq
for _ in range(3000): pi = pi @ Pq
scale = pi @ np.exp(zq)
def e_of(z): return np.exp(z) / scale
ag = b + (amax - b) * np.linspace(0, 1, na) ** 2
W = trans(zn, zq, wq)                       # nodes -> quadrature points
def up(c): return c ** (-gam)
def upinv(x): return x ** (-1 / gam)

def curves_at(M, C, z):
    """cubic interpolation of EGM curves in z (natural spline across nodes)."""
    csM = CubicSpline(zn, M, axis=0); csC = CubicSpline(zn, C, axis=0)
    return csM(z), csC(z)

def cons(Mz, Cz, m):
    """policy at one z: constrained below Mz[0]; linear interp/extrap on the EGM curve above."""
    c = np.interp(m, Mz, Cz)
    sl = (Cz[-1] - Cz[-2]) / (Mz[-1] - Mz[-2])
    c = np.where(m > Mz[-1], Cz[-1] + sl * (m - Mz[-1]), c)
    return np.where(m <= Mz[0], m - b, c)

def solve(tol=1e-10, maxit=6000):
    C = np.tile(0.5 * (ag + 1), (nz, 1)); M = ag[None, :] + C
    eq = e_of(zq)
    for it in range(maxit):
        Mq, Cq = curves_at(M, C, zq)
        U = np.empty((na, nq))
        for q in range(nq):
            U[:, q] = up(cons(Mq[q], Cq[q], R * ag + w * eq[q]))
        EU = U @ W.T                          # na x nz
        Cn = upinv(beta * R * EU).T
        err = np.max(np.abs(Cn - C)); C = Cn; M = ag[None, :] + C
        if err < tol: break
    return M, C, it, err

if __name__ == "__main__":
    t0 = time.time()
    M, C, it, err = solve()
    en = e_of(zn)
    astar = (M[:, 0] - w * en) / R           # virtual kink in assets at each node
    d = np.diff(astar)
    print("rho=%.2f nz=%d nq=%d na=%d  it=%d err=%.1e  (%.1fs)" % (rho, nz, nq, na, it, err, time.time() - t0))
    print(" a*(z) at nodes:", np.array2string(astar[::max(1, nz // 20)], precision=4))
    print(" #positive diffs of a*(z) across nodes: %d (max diff %+.2e)" % ((d > 0).sum(), d.max()))
    k = np.argmax(astar); print(" max a* = %.5f at z=%.4f (node %d/%d); a*(zlo)=%.4f; increasing on nodes 0..%d" % (astar[k], zn[k], k, nz, astar[0], k))
    cr = np.where(np.diff(np.sign(astar - b)) != 0)[0]
    for j in cr:
        sl = (astar[j + 1] - astar[j]) / (zn[j + 1] - zn[j])
        print(" crossing a*=b between z=%.4f and %.4f, slope da*/dz = %.4f" % (zn[j], zn[j + 1], sl))
    # fine evaluation of the kink curve with the spline to locate the hump
    zf = np.linspace(-zmax, zmax, 4001)
    Mf, Cf = curves_at(M, C, zf)
    af = (Mf[:, 0] - w * e_of(zf)) / R
    kf = np.argmax(af); ah = af[kf]
    print(" spline: a_h = %.6f at z=%.4f ; second derivative there ~ %.3f" % (ah, zf[kf], np.gradient(np.gradient(af, zf), zf)[kf]))
    # H'(a'; z0) = beta R^2 int p(z0,z') u''(c) c_m dz' on a fine z' grid; cusp test at a_h
    eqf = e_of(zf); dzf = zf[1] - zf[0]
    def Hprime(z0, aps):
        pw = trans(np.array([z0]), zf, np.full(zf.size, dzf))[0]
        out = np.zeros(aps.size)
        for q in range(zf.size):
            Mz, Cz = Mf[q], Cf[q]
            m = R * aps + w * eqf[q]
            j = np.clip(np.searchsorted(Mz, m) - 1, 0, na - 2)
            slope = (Cz[j + 1] - Cz[j]) / (Mz[j + 1] - Mz[j])
            c = np.where(m <= Mz[0], m - b, Cz[j] + slope * (m - Mz[j]))
            cm = np.where(m <= Mz[0], 1.0, slope)
            out += pw[q] * gam * c ** (-gam - 1) * cm
        return -beta * R * R * out
    rs = np.array([3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6])
    gf = np.gradient(af, zf); crit = [i for i in range(5, zf.size - 5) if gf[i - 1] * gf[i] < 0]
    print(" interior critical points of a*(z) (fine spline): " + ", ".join("%s z=%.3f a=%.5f" % ("max" if gf[i-1] > 0 else "min", zf[i], af[i]) for i in crit))
    tests = [(zn[nz // 2], "hump a_h", ah), (zn[nz // 2], "control a_h+0.3", ah + 0.3)]
    for i in crit:
        z0 = np.clip(zf[i] / rho, -zmax, zmax)
        tests += [(z0, "crit %s a=%.4f" % ("max" if gf[i-1] > 0 else "min", af[i]), af[i] + (1e-7 if gf[i-1] > 0 else -1e-7)), (z0, "control +0.3", af[i] + 0.3)]
    for z0, lab, a0 in tests:
        if True:
            aps = np.concatenate(([a0], a0 - rs, a0 + rs))
            Hp = Hprime(z0, aps)
            Dm = np.abs(Hp[1:1 + rs.size] - Hp[0]); Dp = np.abs(Hp[1 + rs.size:] - Hp[0])
            slm = np.diff(np.log(Dm)) / np.diff(np.log(rs)); slp = np.diff(np.log(Dp)) / np.diff(np.log(rs))
            print(" z0=%+.3f %-16s |H'(a0-r)-H'(a0)|/r: %s  loglog slopes left %s right %s" % (
                z0, lab, np.array2string(Dm / rs, precision=4), np.array2string(slm, precision=2), np.array2string(slp, precision=2)))
    np.save("markov_cont_%g_%d.npy" % (rho, nz), np.vstack([zn, astar]))
