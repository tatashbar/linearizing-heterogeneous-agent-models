"""Floating-point (numerical) margin of (T) for the truncated AR(1) economy at the calibration, one rho per run
(the table of floating-point (T) margins in Section 9). Uses markov_continuous.solve (EGM; Gauss-Legendre in z';
curves cubic in z).

Run from the repository root:  python3 -I -B code/ar1_constants/margin_float.py RHO [NZ NQ NA]
Needs: numpy, scipy.  Saved output: code/outputs/margin_float.txt (one block per rho).
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import sys, time, numpy as np
rho=sys.argv[1]; nz=sys.argv[2] if len(sys.argv)>2 else "81"; nq=sys.argv[3] if len(sys.argv)>3 else "200"; na=sys.argv[4] if len(sys.argv)>4 else "300"
sys.argv=["markov_continuous.py",rho,nz,nq,na]
import markov_continuous as mc
t0=time.time(); M,C,it,err=mc.solve()
zf=np.linspace(-mc.zmax,mc.zmax,4001); Mf,Cf=mc.curves_at(M,C,zf); ef=mc.e_of(zf)
af=(Mf[:,0]-mc.w*ef)/mc.R; dz=np.gradient(af,zf); de=dz/ef
rel=af>=mc.b-0.01
k=np.argmin(np.abs(de)); kr=np.where(rel)[0][np.argmin(np.abs(de[rel]))] if rel.any() else -1
crit=int((np.diff(np.sign(dz))!=0).sum())
print(f"rho={float(rho):.3f} nz={nz} it={it} err={err:.1e} | min|da*/de| all Z = {abs(de[k]):.5f} at z={zf[k]:+.3f} | on {{a*>=b-.01}}: "
      f"{(abs(de[kr]) if kr>=0 else float('nan')):.5f} at z={(zf[kr] if kr>=0 else float('nan')):+.3f} | sign changes of da*/dz: {crit} | max a*={af.max():.4f} | crossing b: "
      f"{'yes' if (af.max()>mc.b>af.min()) else 'no'} [{time.time()-t0:.1f}s]",flush=True)
