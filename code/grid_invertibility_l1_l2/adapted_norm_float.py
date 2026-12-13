"""Floating-point evaluation (numerical, not a proof): entrywise l^1 norm of Delta(DF) on the 1000 x 1000 section
and a floating-point V(DF_N^{-1}), compared with the bound V(X) <= ||X||_inf + ||X||_1 (1 + ||Delta(DF)||_e1 ||X||_inf).
These are the floating-point values quoted to show that the certified bound on V(DF^{-1}) is far from sharp.

Run from the repository root:  python3 -I -B code/grid_invertibility_l1_l2/adapted_norm_float.py
Needs: numpy, and W1J_DF.npz from the data archive.  Run time: about a minute.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('grid_invertibility',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility_l1_l2'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility_l1_l2/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
z=np.load("../grid_invertibility/W1J_DF.npz"); DF=z["DF_mid"]; n=DF.shape[0]
D=DF.copy(); D[1:,1:]-=DF[:-1,:-1]
print("||Delta(DF)||_e1 (1000x1000, float) = %.4f ; of which row0+col0 = %.4f"%(np.abs(D).sum(), np.abs(D[0]).sum()+np.abs(D[1:,0]).sum()))
X=np.linalg.inv(DF); DX=X.copy(); DX[1:,1:]-=X[:-1,:-1]
ni=np.abs(X).sum(1).max(); n1=np.abs(X).sum(0).max()
# V per hank_V.py definition, rows t<=n/2
Vrow=np.zeros(n)
for k in range(-(n-1),n):
    t0,s0=(0,k) if k>=0 else (-k,0); L=n-max(t0,s0); tt=np.arange(L)+t0; ss=np.arange(L)+s0
    seq=np.abs(DX[tt,ss]); seq[0]=abs(X[t0,s0]); Vrow[tt]+=np.cumsum(seq)
print("float X=DF_1000^-1: ||X||_inf=%.4f ||X||_1=%.4f V(X)[rows<=500]=%.4f ||Delta X||_e1=%.4f"%(ni,n1,Vrow[:500].max(),np.abs(DX).sum()))
print("float bound ||X||_inf+||X||_1(1+||Delta DF||_e1 ||X||_inf) = %.4f"%(ni+n1*(1+np.abs(D).sum()*ni)))
print("with certified-style uppers (.7356, 3.538): %.2f"%(.7356+3.538*(1+np.abs(D).sum()*.7356)))
