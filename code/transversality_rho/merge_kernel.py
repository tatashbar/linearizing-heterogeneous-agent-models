"""Concatenates kernel row-chunks (outputs of kernel_enclosure.py over consecutive [r0, r1)) into one kernel file
(used at rho = 0.97). Arguments: OUT IN1 IN2 ... (relative to code/data/transversality_rho/).

Run from the repository root:  python3 -I -B code/transversality_rho/merge_kernel.py runs/k97g.npz runs/kg_a.npz runs/kg_b.npz
Needs: numpy.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'transversality_rho'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/transversality_rho/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sys, numpy as np
out, files = sys.argv[1], sys.argv[2:]
Ks = [np.load(f) for f in files]
for a, b in zip(Ks[:-1], Ks[1:]): assert int(a["r1"]) == int(b["r0"]) and int(a["NS"]) == int(b["NS"]) and int(a["HZDIV"]) == int(b["HZDIV"])
keys = ["Pm", "Pr", "M1m", "M1r", "PZm", "PZr", "dPm", "dPr", "W1", "zc", "hz", "za", "zb", "j"]
D = {k: np.concatenate([K[k] for K in Ks], axis=0) for k in keys}
np.savez(out, **D, r0=int(Ks[0]["r0"]), r1=int(Ks[-1]["r1"]), NS=int(Ks[0]["NS"]), HZDIV=int(Ks[0]["HZDIV"]))
print("merged", out, D["Pm"].shape)
