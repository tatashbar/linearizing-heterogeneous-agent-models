"""Cover of [0, 0.168] by 84 intervals of width 0.002 for the lemma "low persistence implies (T)": runs
low_persistence/threshold_certificate.py on each interval (NC = 400 cells in z, Arb ball arithmetic) and prints its line;
the last line says whether every interval is certified. On the last interval [0.166, 0.168] the certified e-unit
margin is s_T >= 0.00897.

Run from the repository root:  python3 -I -B code/low_persistence/threshold_cover.py
Needs: numpy, python-flint.  Run time: about 2 minutes.  Saved output: code/outputs/threshold_cover.txt.
"""
import os as _os, sys as _sys, subprocess
_HERE = _os.path.dirname(_os.path.abspath(__file__))
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
prog = _os.path.join(_HERE, "threshold_certificate.py")
ok = True
for i in range(84):
    lo, hi = f"{i*0.002:.3f}", f"{(i+1)*0.002:.3f}"
    p = subprocess.run([_sys.executable, "-I", "-B", prog, lo, "400", hi], capture_output=True, text=True, encoding="utf-8")
    line = p.stdout.strip()
    print(line, flush=True)
    ok &= (p.returncode == 0 and line.endswith("-> CERTIFIED (T)"))
print("all 84 intervals of [0, 0.168] certified:", ok)
_sys.exit(0 if ok else 1)
