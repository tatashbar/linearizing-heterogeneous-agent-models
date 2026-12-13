"""A-priori validity radius (remark on the size of the a-priori constants): the constant c_* of the rate
proposition at the calibration of Section 6, and the number of orders of magnitude by which a 25 bp shock exceeds the
radius. Floating point and Arb; numerical.
Two readings of L_Theta:
  (i)  L_Theta = |u''|_max (R + abar + e_max + M_inf)
  (ii) L_Theta <= gamma c_lo^{-gamma-1} (R + abar + e_max + beta R M_inf) + beta c_lo^{-gamma}
c_* := max{(C1 + lambda)/c0, L_Theta (C1 + 2)/(R kappa_u)}; an older form
c_* := (C1 + 1)/min{c0/(lambda + M_inf), R kappa_u/(2 L_Theta)} is printed for comparison.

Run from the repository root:  python3 -I -B code/rate_constants/validity_radius.py
Needs: numpy, python-flint.  Run time: under a second.  Saved output: code/outputs/validity_radius.txt.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _HERE)   # python3 -I does not put the program's folder on sys.path
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os
for v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]: os.environ[v] = "1"
import numpy as np
from flint import arb, ctx
ctx.prec = 120

def iv(lo, hi):
    lo, hi = arb(str(lo)), arb(str(hi))
    return (lo + hi)/2 + arb(0, 1)*((hi - lo)/2)

R = 0.99/0.96; beta = 0.96; theta = 0.99
# gate printed constants (and the more precise ā, e used to build them)
rows = {
    2: dict(lam=0.99490, c0=0.0472, Minf=110.11, C1=2.159e4,
            clo=0.534, chi=91.29, kap=2.629e-6, upp=13.14, Lgate=2.623e3,
            abar=86.81, emax=1.7728839873184175, e1=0.5339823953721331,
            d=1.21e-4, ninf=0.0677, Ceta=1.77e21, Ktriv=3.273e5,
            Fcoef=1.62e15, CF=6.01, dr1pct=9.61e-4),
    5: dict(lam=0.99797, c0=0.0614, Minf=474.75, C1=2.341e5,
            clo=0.534, chi=280.70, kap=1.022e-14, upp=215.7, Lgate=1.613e5,
            abar=270.47, emax=1.7728839873184175, e1=0.5339823953721331,
            d=7.48e-4, ninf=0.0177, Ceta=4.69e33, Ktriv=9.784e7,
            Fcoef=3.93e26, CF=0.34, dr1pct=1.00e-3),
}

def cstar_branches(C1, lam, c0, Lth, R, kap):
    b_u = (C1 + lam)/c0
    b_c = Lth*(C1 + 2)/(R*kap)
    return b_u, b_c, max(b_u, b_c)

print("R =", R)
for g, k in rows.items():
    C1 = k["Minf"]/(1-k["lam"])  # recompute from printed M, λ (more precise than rounded C1)
    L_i = k["upp"]*(R + k["abar"] + k["emax"] + k["Minf"])          # reading (i), rebuilt
    L_ii = k["upp"]*(R + k["abar"] + k["emax"] + theta*k["Minf"]) + beta*(k["clo"]**(-g))
    # also (ii) with precise c_lo = e1
    upp_p = g*(k["e1"]**(-g-1)); L_ii_p = upp_p*(R + k["abar"] + k["emax"] + theta*k["Minf"]) + beta*(k["e1"]**(-g))
    bu, bc_i, cs_i = cstar_branches(C1, k["lam"], k["c0"], L_i, R, k["kap"])
    _, bc_ii, cs_ii = cstar_branches(C1, k["lam"], k["c0"], L_ii, R, k["kap"])
    csv1 = (C1+1) / min(k["c0"]/(k["lam"]+k["Minf"]), R*k["kap"]/(2*k["Lgate"]))
    # tight / c_lo / literal-1 κ_u, using L_i (reading (i)) and L_ii
    chi_t = (R-1)*k["abar"] + k["emax"]
    kap_t = g*(chi_t**(-g-1))
    kap_lo = g*(k["clo"]**(-g-1))
    kap_1 = g*(1.0**(-g-1))
    def pack(Lth, kap):
        return cstar_branches(C1, k["lam"], k["c0"], Lth, R, kap)[2]
    print(f"\n======== gamma={g}  C1={C1:.6e} (printed {k['C1']:.4e})  branch_u=(C1+lam)/c0={bu:.6e}")
    print(f"  L_Θ (i) rebuilt={L_i:.6e}  gate printed={k['Lgate']:.4e}  L_Θ (ii) clo=0.534: {L_ii:.6e}  (ii) precise e1: {L_ii_p:.6e}")
    print(f"  factor L_ii/L_i = {L_ii/L_i:.6f}")
    print(f"  c_* v1 (stale, gate L_Θ printed) = {csv1:.6e}")
    print(f"  c_* v3 (i)  L_Θ(i), crude c_hi: {cs_i:.6e}   active={'constrained' if bc_i>=bu else 'unconst'}  branch_c={bc_i:.6e}  v3/v1={cs_i/csv1:.6f}")
    print(f"  c_* v3 (ii) L_Θ(ii):           {cs_ii:.6e}   active={'constrained' if bc_ii>=bu else 'unconst'}  branch_c={bc_ii:.6e}  (ii)/(i)={cs_ii/cs_i:.6f}")
    for name, kap in [("tight (R-1)abar+emax", kap_t), ("c_hi=c_lo", kap_lo), ("literal c_hi=1", kap_1)]:
        a, b = pack(L_i, kap), pack(L_ii, kap)
        print(f"    c_hi={chi_t if 'tight' in name else (k['clo'] if 'c_lo' in name else 1.0):.4f}  κ_u={kap:.6e}  c_* v3 (i)={a:.6e}  (ii)={b:.6e}")
    # radii with v3 (i) crude and tight
    for label, cs in [("v3(i) crude", cs_i), ("v3(ii) crude", cs_ii), ("v3(i) tight", pack(L_i, kap_t))]:
        dlin = k["d"]/cs
        print(f"    {label}: δ_lin={dlin:.4e}  ={dlin*1e4:.4e} bp  %TFP={dlin/k['dr1pct']*0.01:.4e}  25bp/δ={2.5e-3/dlin:.4e} ({np.log10(2.5e-3/dlin):.2f} orders)  1%TFP/δ={k['dr1pct']/dlin:.4e} ({np.log10(k['dr1pct']/dlin):.2f})")
        print(f"             ā/c_*={k['abar']/cs:.4e}  1/C_η={1/k['Ceta']:.4e}  K_triv*1e-4={k['Ktriv']*1e-4:.2f}")
    # F-term constant in the code's units (η_K / r): Fcoef * C_F * c_*
    print(f"  F-term const (η_K/r units): v1 {k['Fcoef']*k['CF']*csv1:.4e}  v3(i) {k['Fcoef']*k['CF']*cs_i:.4e}")
    print(f"  K_loc part ‖DF^-1‖ C_η = {k['ninf']*k['Ceta']:.4e}")
    print(f"  F-term * ‖DF^-1‖ (same row units): v3(i) {k['ninf']*k['Fcoef']*k['CF']*cs_i:.4e}")

# --- 2b arb enclosure at γ=2, same plug-ins as cert_2b_L.py, both L_Θ readings, v3 formula ---
print("\n======== 2b arb (γ=2, 120 bits, H-pol plug-ins) ========")
abar = iv("86.80", "86.90"); clo = arb("0.5339823953721331"); emax = arb("1.7728839873184175")
R_a = arb("0.99")/arb("0.96"); gam = arb(2); beta_a = arb("0.96"); th = arb("0.99")
Minf = iv("110.0", "110.3"); lam = iv("0.9948", "0.9950"); c0 = iv("0.0470", "0.0474")
chi = R_a*abar + emax; kap = gam*chi**(-gam-1); uppmax = gam*clo**(-gam-1)
C1 = Minf/(1-lam)
L_i = uppmax*(R_a + abar + emax + Minf)
L_ii = uppmax*(R_a + abar + emax + th*Minf) + beta_a*clo**(-gam)
cs_v1 = (C1+1)*(2*L_i)/(R_a*kap)   # stale v1, active branch
bu = (C1+lam)/c0
cs_i = (L_i*(C1+2)/(R_a*kap)).max(bu)
cs_ii = (L_ii*(C1+2)/(R_a*kap)).max(bu)
print(f"  L_Θ (i) in {L_i.str(5)};  L_Θ (ii) in {L_ii.str(5)};  (C1+λ)/c0 in {bu.str(5)}")
print(f"  stale v1 c_* in {cs_v1.str(4)}   [was reported as [3.7e13, 4.3e13]]")
print(f"  v3 (i)  c_* in {cs_i.str(4)}")
print(f"  v3 (ii) c_* in {cs_ii.str(4)}")
# tight c_hi interval
chi_t = (R_a-1)*abar + emax; kap_t = gam*chi_t**(-gam-1)
print(f"  tight c_hi in {chi_t.str(5)}; v3 (i) tight c_* in {(L_i*(C1+2)/(R_a*kap_t)).max(bu).str(4)}")
print(f"  v3 (ii) tight c_* in {(L_ii*(C1+2)/(R_a*kap_t)).max(bu).str(4)}")
