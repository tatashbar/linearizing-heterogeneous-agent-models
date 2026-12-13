"""Interval evaluation (mpmath.iv) of the analytic upper bound m_inf <= 1 + sigma^2 (e^zbar - 1 - zbar)/zbar^2 used in
the proof of the bridge theorem.

Run from the repository root:  python3 -I -B code/bridge_constants/minf_bound.py
Needs: mpmath.  Run time: under a second.  Saved output: code/outputs/minf_bound.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
from mpmath import iv
iv.dps=40
zb=iv.mpf('0.6'); sig2=iv.mpf('0.2')**2
f=(iv.exp(zb)-1-zb)/zb**2
print('f(zbar) =',iv.nstr(f,15)); print('upper bound =',iv.nstr(1+sig2*f,15))
