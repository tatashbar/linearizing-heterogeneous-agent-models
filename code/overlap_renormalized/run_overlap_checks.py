"""Runs the overlap check of the row-renormalized chain for all seven windows, with the requirements of
oc_points_x3.json and the enclosures of run_policy_enclosures.py (each on the closed interval [previous binary64
number, next binary64 number] around a stored endpoint); prints one line per window, with the certified closed
interval of discount factors, and whether all windows pass.

Run from the repository root:  python3 -I -B code/overlap_renormalized/run_overlap_checks.py
Needs: numpy, python-flint.  Run time: under a minute.  Saved output: code/outputs/run_overlap_checks.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('mixing_constants',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'overlap_renormalized'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/overlap_renormalized/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, glob, subprocess, math
WINDOWS = [(2,.96,.96),(2,.9599,.9601),(2,.95,.965),(2,.93,.969),(5,.96,.96),(5,.9599,.9601),(5,.95,.965)]
def sandwich(g, b):
    f = glob.glob(f"rig/rigbint_ren_g{g}_b{math.nextafter(b, -1)!r}_{math.nextafter(b, 2)!r}_*.json")
    assert len(f) == 1, (g, b, f)
    return f[0].replace(os.sep, "/")
env = os.environ.copy()
env.update(KERNEL="ren", OCP="oc_points_x3.json", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
rc=0
for i,(g,blo,bhi) in enumerate(WINDOWS):
    files=[sandwich(g, b) for b in sorted({blo, bhi})]
    cmd=[_sys.executable,"-I","-B",_os.path.join(_HERE,"overlap_check.py"),str(i),*files]
    print("RUN", i, g, blo, bhi, files, flush=True)
    p=subprocess.run(cmd, env=env)
    rc |= p.returncode
sys.exit(rc)
