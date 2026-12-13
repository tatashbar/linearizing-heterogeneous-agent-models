"""Closing on l^1 for DF of the fixed-cash-grid economy at P0 (theorem on invertibility on l^1, l^2 and
l-infinity, Step 2), at N = 300 and, as a cross-check, N = 500.

Reads W1J_DF.npz (data archive), W1J_band.npz, W1J_rho_eps.json and W1J_eta.json from code/data/grid_invertibility/
and uses closing_test.run_spec unchanged, which certifies every p = 1 quantity of the reference operator: gamma_T'
(all p), kappa_N^(1) = ||P_N K~ P_N||_1, nu_N^(1) = ||M_N^{-1}||_1 (verified inverse), rho_window^(1) (largest
column sum of |K| outside [0,N)^2 inside the 1000 x 1000 window). The program adds, with the radius convention of the
l-infinity closing:
  eta_N^(1) = ||Kwr[:N,:N]||_1 + sum_{|k|<=M} rad_k,
  rho_N^(1) = max(rho_window^(1) + rho_beyond_1, rho_N_1 of jacobian_enclosure.py)   (rho_beyond_1 = tau),
  closing beta_1 (rho_1 + eps_a + eta_1) <= 1/2, beta_1 = gT'(1 + gT' kappa_1 nu_1),
  ||DF^{-1}||_1 <= beta_1/(1 - lhs).
All final arithmetic in Arb (python-flint), upper endpoints reported.

Run from the repository root:  python3 -I -B code/grid_invertibility_l1_l2/l1_closing.py 300 l1_closing_N300.json
(output file relative to code/data/grid_invertibility_l1_l2/)
Needs: numpy, scipy, python-flint, and W1J_DF.npz from the data archive.  Run time: about 2 minutes.
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE] + [_os.path.join(_HERE, '..', _d) for _d in ('grid_invertibility',)]
_DATA = _os.path.normpath(_os.path.join(_HERE, '..', 'data', 'grid_invertibility_l1_l2'))
if __name__ == '__main__':
    _os.chdir(_DATA)   # file names below are relative to code/data/grid_invertibility_l1_l2/
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8')
import os, sys, json, time, hashlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
W1J = os.path.abspath(os.path.join(HERE, "..", "data", "grid_invertibility"))
G5 = os.path.abspath(os.path.join(HERE, "..", "grid_invertibility"))
sys.path.insert(0, G5)
import numpy as np
from flint import arb
import closing_test as SQ
from interval_linalg import norms_upper, fup

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
N = int(sys.argv[1]); out = sys.argv[2]
t0 = time.time()
f_df, f_band = os.path.join(W1J, "W1J_DF.npz"), os.path.join(W1J, "W1J_band.npz")
f_re, f_eta = os.path.join(W1J, "W1J_rho_eps.json"), os.path.join(W1J, "W1J_eta.json")
inputs = {p: md5(p) for p in (f_df, f_band, f_re, f_eta, os.path.join(G5, "closing_test.py"), os.path.join(G5, "closing_steps.py"),
                              os.path.join(G5, "interval_linalg.py"))}
J = SQ.load_w1j(f_df, f_band)
rho_eps = json.load(open(f_re))
R = SQ.run_spec(J, rho_eps, N, w1j=True)            # unmodified certified run (l^inf closing + all p=1 inputs)

# ---- eta_N^(1): identical construction to closing_test.run_spec (Kwr), column sums instead of row sums ----
ks, am, ar = np.asarray(J["k"]), np.asarray(J["a_mid"]), np.asarray(J["a_rad"])
M = int(R["M"]); sel = np.abs(ks) <= M; ks, am, ar = ks[sel], am[sel], ar[sel]
n = J["DFm"].shape[0]
idx = np.subtract.outer(np.arange(n), np.arange(n)); inband = np.abs(idx) <= M
Ta = np.where(inband, am[np.clip(idx + M, 0, 2 * M)], 0.0)
Tr = np.where(inband, ar[np.clip(idx + M, 0, 2 * M)], 0.0)
Kw = J["DFm"] - Ta
Kwr = (J["DFr"] + Tr + np.abs(Kw) * 2.0 ** -52) * SQ.PAD
Kri, Kr1 = norms_upper(Kwr[:N, :N])
sum_rad = arb(R["Q1"]["sum_a_rad_upper"])
eta_inf = arb(fup(Kri + sum_rad)); eta_1 = arb(fup(Kr1 + sum_rad))
assert fup(eta_inf) == R["Q4"]["eta_N_inf_upper"], "l^inf eta mismatch: construction not identical to spec_q"

# ---- rho_N^(1) ----
eta_json = json.load(open(f_eta))
rho1_sq = arb(R["Q5"]["rho_window_1_upper"]) + arb(rho_eps["rho_beyond_1"])
rho1_sb = arb(eta_json["rho_N"][str(N)]["rho_N_1"]) if str(N) in eta_json["rho_N"] else arb(0)
rho1 = arb(max(fup(rho1_sq), fup(rho1_sb)))

# ---- closing (p=1) ----
gTp = arb(R["Q3"]["gamma_T_prime_upper"]); k1 = arb(R["Q4"]["kappa_1_upper"]); nu1 = R["Q4"]["nu_1_upper"]
eps = arb(fup(arb(rho_eps["eps_a"])))
res = dict(N=N)
if nu1 is None:
    res["PASS_1"] = None; res["note"] = "nu_1 not certified"
else:
    nu1 = arb(nu1)
    beta1 = gTp * (1 + gTp * k1 * nu1)
    lhs = beta1 * (rho1 + eps + eta_1)
    res.update(beta_1_upper=fup(beta1), lhs_1_upper=fup(lhs), PASS_1=bool(lhs <= arb(0.5)),
               DFinv_1_upper=(fup(beta1 / (1 - lhs)) if lhs < 1 else None))
inp = dict(gamma_T_prime_upper=R["Q3"]["gamma_T_prime_upper"], kappa_1_upper=R["Q4"]["kappa_1_upper"],
           nu_1_upper=R["Q4"]["nu_1_upper"], R_1=R["Q4"]["R_1"], eps_a=rho_eps["eps_a"],
           eta_1_upper=fup(eta_1), eta_1_stageB=eta_json["eta_N"].get(str(N), {}).get("eta_N_1"),
           rho_window_1_upper=R["Q5"]["rho_window_1_upper"], rho_beyond_1=rho_eps["rho_beyond_1"],
           rho_1_specq_upper=fup(rho1_sq), rho_1_stageB=(fup(rho1_sb) if str(N) in eta_json["rho_N"] else None),
           rho_1_used=fup(rho1), K_rad_colsum_upper=fup(Kr1), sum_a_rad_upper=R["Q1"]["sum_a_rad_upper"])
linf = dict(beta_N_inf_upper=R["closing"].get("beta_N_inf_upper"), beta_times_sum_upper=R["closing"].get("beta_times_sum_upper"),
            PASS_inf=R["closing"].get("PASS"), DFinv_inf_upper=R["closing"].get("DFinv_inf_upper"),
            eta_inf_upper=R["Q4"]["eta_N_inf_upper"], rho_inf_upper=R["Q5"]["rho_N_inf_upper"],
            kappa_inf_upper=R["Q4"]["kappa_inf_upper"], nu_inf_upper=R["Q4"]["nu_inf_upper"],
            Re_a_lower_true=R["Q2"]["Re_a_lower_true"], winding=R["Q2"]["winding_true_a"], B5w_ok=R["Q3"]["B5w_ok"])
doc = dict(label="CERTIFIED (outward-rounded mid-rad enclosures; uses the fake-news lemma and the window and tail lemmas) l^1 closing, fixed-cash-grid economy at P0",
           method="closing inequality of the invertibility certificate with p=1 (the proofs for p in {1,inf} are identical, rows and columns exchanged)",
           l1_inputs=inp, l1_closing=res, linf_closing_rerun=linf, input_md5={os.path.basename(k): v for k, v in inputs.items()},
           script_md5=md5(os.path.abspath(__file__)), secs=round(time.time() - t0, 2))
js = json.dumps(doc, indent=1, default=str); print(js); open(out, "w", encoding="utf-8", newline="\n").write(js + "\n")
