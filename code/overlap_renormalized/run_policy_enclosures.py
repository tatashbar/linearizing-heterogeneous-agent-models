"""Runs the policy enclosures of the row-renormalized chain used by the proposition on its seven windows, one
after the other (argument g2, g5 or all). Each run is overlap_renormalized/policy_enclosure.py on the closed interval
[previous binary64 number, next binary64 number] around the stored endpoint beta, with the parameters listed below;
the results are written to code/data/overlap_renormalized/rig/rigbint_ren_*.json.

Run from the repository root:  python3 -I -B code/overlap_renormalized/run_policy_enclosures.py all
Needs: numpy, python-flint.  Run time: about 15 minutes in total on one core.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, subprocess, time, math
# (gam, stored beta, S, HSPEC, M1, L, KF, H, MS)
G2 = [
    (2, 0.96,   0.001, "400:5e-4", 170, 100, 0.999, 0.0, 1e300),
    (2, 0.93,   0.001, "400:5e-4", 120, 100, 0.999, 0.0, 1e300),
    (2, 0.95,   0.001, "400:5e-4", 120, 100, 0.999, 0.0, 1e300),
    (2, 0.9599, 0.001, "400:5e-4", 120, 100, 0.999, 0.0, 1e300),
    (2, 0.9601, 0.001, "400:5e-4", 120, 100, 0.999, 0.0, 1e300),
    (2, 0.965,  0.001, "400:5e-4", 120, 100, 0.999, 0.0, 1e300),
    (2, 0.969,  0.05,  "4000:2e-3", 120, 100, 0.999, 0.0, 1e300),
]
G5 = [
    (5, 0.95,   0.01, "2000:2e-3", 600, 300, 0.999, 0.0,  600.0),
    (5, 0.9599, 0.01, "2000:2e-3", 600, 300, 0.999, 0.0,  600.0),
    (5, 0.96,   0.01, "2000:2e-3", 600, 300, 0.999, 0.0,  600.0),
    (5, 0.9601, 0.01, "2000:2e-3", 600, 300, 0.999, 0.0,  600.0),
    (5, 0.965,  0.01, "2000:2e-3", 600, 300, 0.999, 8.28, 1e300),  # window-6 kappa(m+H) tail
]
sel = sys.argv[1] if len(sys.argv)>1 else "all"
jobs = {"g2": G2, "g5": G5, "all": G2+G5}[sel]
t_all = time.time(); rec = []
for (GAM, beta, S, HSPEC, M1, L, KF, H, MS) in jobs:
    cen = f"center_x3_g{int(GAM)}_b{beta:.5f}_ren.npz"
    blo, bhi = repr(math.nextafter(beta, -1)), repr(math.nextafter(beta, 2))
    env = os.environ.copy()
    env.update(CENTER=cen, KERNEL="ren", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [_sys.executable, "-I", "-B", "-u", _os.path.join(_HERE, "policy_enclosure.py"), str(GAM), blo, bhi, str(S), HSPEC, str(M1), str(L), str(KF), f"{H:g}", f"{MS:g}"]
    print("RUN", " ".join(cmd), "CENTER="+cen, flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env)
    rec.append((GAM, beta, p.returncode, time.time()-t0))
    print(f"  -> rc={p.returncode} t={time.time()-t0:.0f}s", flush=True)
    if p.returncode != 0:
        print("FAIL", GAM, beta)
print("BATCH", rec, "total", time.time()-t_all)
sys.exit(0 if all(r[2]==0 for r in rec) and len(rec)==len(jobs) else 1)
