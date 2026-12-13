# Programs

Every program is run from the repository root with Python 3.11 (the original runs used Python 3.13.5):

    python3 -I -B code/<folder>/<name>.py [arguments]

Requirements: `numpy`, `scipy`, `sympy`, `mpmath`, `python-flint` (`pip install python-flint`). The jobs are
single-threaded; set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` for the timings below.

**Where files go.** A program that reads or writes data changes directory to its data folder `code/data/<folder>/`
(the folder of the same name as the program's folder) when it starts. File arguments and environment variables that
name files (`CENTER`, `CENTRE`, `CERT_TABLE`, `J6OUT`, ...) are therefore relative to that folder. A few files cited
by name in the text sit directly in `code/data/` (for example `code/data/grid_invertibility_n300.json`); the commands
below reach them with `../`.

**Saved outputs.** The printed output of a program is saved as `code/outputs/<name>.txt` (LF line endings; on Windows
compare with `diff --strip-trailing-cr`). Certificates written as files (JSON, `.npz`) are in `code/data/`. Several
certificate files record the md5 of the programs and inputs of the run that produced them; these records are kept as
they were written, under the file names the programs had then (for example `hk_lib.py` for `box_tools.py`), and they
do not match the md5 of the files in this folder, whose comments and printed labels were edited without changing any
computed line. A program rerun records the current names and md5s.

**Arithmetic.** *Exact*: rational arithmetic (`fractions`, `sympy`, `python-flint` `fmpq`). *Interval*: binary64
interval arithmetic with outward widening (round to nearest, each elementwise result moved one ulp outward with
`numpy.nextafter`, a-priori error bounds for every library sum and product) together with Arb ball arithmetic
(`python-flint`), under the arithmetic model each statement names: the rounding model of Section 6 (overlap and mixing
constants), the rounding model of Appendix A (invertibility certificate of the grid economy), Hypothesis AM (box
certificate of the grid economy), Hypothesis F ((T) certificates). *Ball*: Arb ball arithmetic only. *Float*:
floating point, evidence only. Every certificate is for the binary64 data it uses (the exported income levels, the
stored grid nodes and the stored centres). The discount factors of the overlap propositions and of the mixing constants
at delta = 1e-3 are certified for every real beta in closed intervals with binary64 endpoints: [fl(d)^-, fl(d)^+]
around a window endpoint d (the binary64 numbers just below and above the binary64 number nearest d), for example
[0.9599999999999999, 0.9600000000000001], which contains 0.96 = 24/25 and fl(0.96). The (T) certificates use
beta = 24/25 and R = 33/32 exactly.

**Run times** were measured on a desktop PC (Windows 11, x86-64, Python 3.11.0, numpy 2.4.2, scipy 1.17.1, sympy 1.14.0,
mpmath 1.3.0, python-flint 0.9.0) with several programs running at once; they are indicative only.

**Data archive.** Programs marked "needs the data archive" read files that are not in the repository; `DATA.md` at the
repository root lists them, with their md5s, and says how to place them.

Statement numbers are those of the text (one counter for theorems, propositions, lemmas, corollaries and the
conjecture).

## laboratory (Theorem 7, Corollary 8)

- `exact_constants.py` (exact; sympy; about 70 s). Derives the closed forms of the laboratory (B*, the rate
  rho(B), the linear branch at B*, g_1, g_2, kappa_c, Lambda = 14440/3969, c, the thresholds of condition (D)) from
  the budget, Euler and market-clearing equations and compares them with the formulas of the text (each difference
  prints 0). Output `outputs/exact_constants.txt`.
- `verify_constants.py` (exact; sympy, python-flint; about 70 s). The 47 exact tests of the strict
  inequalities and identities used by the proof of Theorem 7: Part A symbolic in (beta, y_H, y_L), Part B an
  independent exact route at the laboratory values through the linearized complementarity problem of
  `linearized_lcp.py` (one test checks the md5 prefix of that module). Ends with `ALL CHECKS PASS`.
  Output `outputs/verify_constants.txt`.
- `linearized_lcp.py`: module imported by `verify_constants.py` (not run alone).
- `algebra_checks.py` (exact; sympy; about 8 s). Independent symbolic checks of the algebra of the proof in
  Appendix A (market clearing in Moebius form, h_B and its derivatives, steady-state identities, the H saving and the
  present-value budget, (U2), the root y_0(beta) of condition (D), the closed forms g_1, g_2, kappa_c): 21 tests, ends
  with `ALL CHECKS PASS`. Output `outputs/algebra_checks.txt`.
- `branch_float_check.py` (float; numpy, scipy; about 3 minutes). Sanity checks of the laboratory branch in
  floating point, including rho * sup err / eps^2 near the knife edge (the numbers in the scope note of Corollary 8)
  and the one-sided derivatives at B*. Numerical only. Output `outputs/branch_float_check.txt`.

## laboratory_uniqueness (Proposition 9)

- `explicit_windows.py` (exact; sympy; about 15 s). Every identity and inequality of the proof of
  Proposition 9, and the explicit windows at the laboratory values. Output `outputs/explicit_windows.txt`.

## knife_edge_uniqueness (Theorem 10, Corollary 11, Proposition 12, Conjecture 13)

- `linearized_condition_check.py` (exact; sympy; about 6 s; with the argument 40,
  about 2 minutes). Condition (Lin) at the laboratory values (Corollary 11); with an integer
  argument N, also at N random rational parameter points (seed 1), the only support of Conjecture 13, on which no
  stated result rests. Outputs `outputs/linearized_condition_check.txt` and `outputs/linearized_condition_check_40.txt`.
- `explicit_local_constants.py` (exact; sympy; about 5 s). The explicit local constants of
  Proposition 12; writes `outputs/explicit_local_constants.txt` itself.
- `local_radius_arb.py` (ball; sympy, python-flint; about 15 s). The constant of the remark on local results
  at the knife edge (Remark 4): ARITHMETIC ONLY. Given the formulas of the local argument, which the text states without
  proof, five rational inputs that the program takes as given and the maps it defines, the box suprema, the box
  invariance, the decay condition and the final combination are evaluated in 120-bit ball arithmetic; it prints the
  lower bound 5.3739e-7. The lemmas behind the formulas are not proved or checked here. Output
  `outputs/local_radius_arb.txt`.

## overlap_tauchen (Proposition 4: lumped Tauchen-7 chain)

The certificate has three steps: `overlap_thresholds.py` computes the evaluation points and thresholds from
floating-point EGM centres; `mixing_constants/policy_enclosure.py` encloses the true policy for every real beta in
[fl(d)^-, fl(d)^+] around each window endpoint d (sandwich certificate); `overlap_check.py` checks every one-sided
requirement of a window against the enclosures and prints the certified closed interval of discount factors, from
fl(d_1)^- to fl(d_2)^+ (for example [0.9299999999999999, 0.9690000000000001] for the window [0.93, 0.969]).

- `overlap_thresholds.py` (thresholds exact in binary64 and mpmath intervals; about 6 s). Writes
  `data/overlap_tauchen/oc_points.json`. Output `outputs/overlap_thresholds.txt`.
- `overlap_check.py` (interval; about 4 s per window). Writes `data/overlap_tauchen/rig/ocbint_lumped_window<W>.json`.
  Commands (enclosure files relative to `code/data/overlap_tauchen/`):

      python3 -I -B code/overlap_tauchen/overlap_check.py 0 ../mixing_constants/rig/rigbint_lumped_g2_b0.9599999999999999_0.9600000000000001_s0.001_M170_L100_H0_MS1e+300_Cpol_g2_st0123456.json
      python3 -I -B code/overlap_tauchen/overlap_check.py 1 ../mixing_constants/rig/rigbint_lumped_g2_b0.9598999999999999_0.9599000000000001_s0.001_M120_L100_H0_MS1e+300_Cpol_g2_st0123456.json ../mixing_constants/rig/rigbint_lumped_g2_b0.9600999999999998_0.9601000000000001_s0.001_M120_L100_H0_MS1e+300_Cpol_g2_st0123456.json
      python3 -I -B code/overlap_tauchen/overlap_check.py 2 ../mixing_constants/rig/rigbint_lumped_g2_b0.9499999999999998_0.9500000000000001_s0.001_M120_L100_H0_MS1e+300_Cpol_g2_st0123456.json ../mixing_constants/rig/rigbint_lumped_g2_b0.9649999999999999_0.9650000000000001_s0.001_M120_L100_H0_MS1e+300_Cpol_g2_st0123456.json
      python3 -I -B code/overlap_tauchen/overlap_check.py 3 ../mixing_constants/rig/rigbint_lumped_g2_b0.9299999999999999_0.9300000000000002_s0.001_M120_L100_H0_MS1e+300_Cpol_g2_st0123456.json ../mixing_constants/rig/rigbint_lumped_g2_b0.9689999999999999_0.9690000000000001_s0.05_M120_L100_H0_MS1e+300_Ccenter_st0123456.json
      python3 -I -B code/overlap_tauchen/overlap_check.py 4 ../mixing_constants/rig/rigbint_lumped_g5_b0.9599999999999999_0.9600000000000001_s0.01_M600_L300_H0_MS600_Cpol_g5_st0123456.json
      python3 -I -B code/overlap_tauchen/overlap_check.py 5 ../mixing_constants/rig/rigbint_lumped_g5_b0.9598999999999999_0.9599000000000001_s0.01_M600_L300_H0_MS600_Cpol_g5_st0123456.json ../mixing_constants/rig/rigbint_lumped_g5_b0.9600999999999998_0.9601000000000001_s0.01_M600_L300_H0_MS600_Cpol_g5_st0123456.json
      python3 -I -B code/overlap_tauchen/overlap_check.py 6 ../mixing_constants/rig/rigbint_lumped_g5_b0.9499999999999998_0.9500000000000001_s0.01_M600_L300_H0_MS600_Cpol_g5_st0123456.json ../mixing_constants/rig/rigbint_lumped_g5_b0.9649999999999999_0.9650000000000001_s0.01_M600_L300_H8.28_MS1e+300_Cpol_g5_st0123456.json

  Outputs `outputs/overlap_check_window0.txt` to
  `overlap_check_window6.txt`; all seven windows pass, and the certified intervals are
  [0.9599999999999999, 0.9600000000000001], [0.9598999999999999, 0.9601000000000001],
  [0.9499999999999998, 0.9650000000000001], [0.9299999999999999, 0.9690000000000001] (gamma = 2) and the same three
  intervals at 0.96, [0.9599, 0.9601] and [0.95, 0.965] for gamma = 5.
- `egm_centres.py` and `egm_centres_wide.py` (float). The floating-point EGM centres `pol_g<gamma>_b<beta>.npz` and
  `center_g2_b0.96900_A3000.npz` stored in `data/overlap_tauchen/`. Running them overwrites the stored centres; the
  certificates are for the stored centres. Not needed to check the proposition.

## overlap_renormalized (Proposition 5: row-renormalized Tauchen-7 chain, seven windows)

Same three steps as for the lumped chain, with the kernel of `renormalized_chain_core.py`.

- `chain_model.py` (Arb and float; about 8 s). The row-renormalized kernel, its stationary law, the income
  levels E_j = fl(e^{z_j}/m_7), and the change against the lumped chain (row-L1 distance, dropped tail mass).
  Writes `data/overlap_renormalized/x3_model.json` and `x3_model.npz`. Output `outputs/chain_model.txt`.
- `overlap_thresholds.py` (about 15 s). Writes `data/overlap_renormalized/oc_points_x3.json` and
  prints the table of Proposition 5. Output `outputs/overlap_thresholds_renormalized.txt`.
- `run_overlap_checks.py` (interval; about 40 s). Runs `overlap_check.py` for the seven windows; writes
  `data/overlap_renormalized/rig/ocbint_ren_window0.json` to `ocbint_ren_window6.json` and prints the certified
  closed interval of discount factors of each window (the same intervals as for the lumped chain; all pass). Output
  `outputs/run_overlap_checks.txt`.
- `policy_enclosure.py` (interval; 1 to 4 minutes per enclosure) and `run_policy_enclosures.py` (about 15 minutes for
  all). The sandwich certificates for every real beta in [fl(d)^-, fl(d)^+] around each window endpoint d, written to
  `data/overlap_renormalized/rig/rigbint_ren_*.json`; `run_policy_enclosures.py all` runs the twelve enclosures
  (M1 = 170 at gamma = 2, d = 0.96; M1 = 120 at the other gamma = 2 endpoints; M1 = 600 at gamma = 5), for example

      CENTER=center_x3_g2_b0.96000_ren.npz python3 -I -B code/overlap_renormalized/policy_enclosure.py 2 0.9599999999999999 0.9600000000000001 0.001 400:5e-4 170 100 0.999 0 1e300

- Earlier single-beta files. `data/overlap_renormalized/rig/rig_*_x3ren.json`, `rig_*_x3raw.json` and
  `oc_rig_x3_*.json` are the earlier certificates at the binary64 numbers nearest the decimal endpoints; they are
  the files summarized in `data/overlap_renormalized_results.json` and used by the robustness checks and the policy
  tables of this chain below. The program `policy_enclosure.py` with BETA_LO = BETA_HI = the stored endpoint performs
  the same computation (only the field names of the JSON differ); the raw-income variant used
  `CENTER=center_x3_g2_b0.96000_raw.npz`.
- `policy_tables_float.py` (float; about 4 s) and `policy_tables.py` (interval;
  about 4 s). The policy tables at gamma = 2, beta = 0.96 and their check against the
  enclosure, with the kink intervals of this chain (`data/overlap_renormalized/rig/tables_x3_g2_b0.96_s1e-3.json`).
  `policy_tables_float.py` overwrites the stored table; on another mathematical library its grid G can differ in the
  last bit, while the checked tables (iu, il, zero_up) are the same.

      python3 -I -B code/overlap_renormalized/policy_tables.py rig/rig_g2_b0.96000_s0.001_M170_L100_H0_MS1e+300_Ccenter_st0123456_x3ren.json rig/tables_x3_g2_b0.96_s1e-3.json hpol_x3_g2_n6000_b0.96_0.96_d0.001.npz

  Output `outputs/policy_tables_renormalized.txt`.
- `egm_centre.py`, `egm_centres.py` (float): the centres `center_x3_*.npz` (overwrite the stored ones if run).
- `renormalized_chain_core.py`: module (not run alone).
- `data/overlap_renormalized_results.json`: summary of Proposition 5 (seven windows, kernel change, robustness checks).
  The program that collected it is not in this folder (see "Not included"); every number in it is in the files
  above.

## mixing_constants (Proposition 14; policy enclosures of Proposition 4)

- `policy_core.py`: the interval core of all policy enclosures (module).
- `policy_enclosure.py` (interval; 1 to 4 minutes per enclosure). The sandwich certificate for every real beta in a
  closed interval [BETA_LO, BETA_HI] of binary64 numbers (supersolution test with the lower bound of BETA_LO R,
  subsolution test and kappa with BETA_HI; K_beta c is nonincreasing in beta); writes
  `data/mixing_constants/rig/rigbint_lumped_*.json` (with `KERNEL=ren` it uses the row-renormalized kernel). The
  twelve enclosures used by Propositions 4 and 14, each on [fl(d)^-, fl(d)^+] around a window endpoint d (arguments
  GAM BETA_LO BETA_HI S HSPEC M1 L KAP_FRAC H MS, with BETA_LO and BETA_HI in shortest decimal form; environment
  CENTER; `C=../overlap_tauchen`):

      CENTER=$C/pol_g2_b0.96000.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9599999999999999 0.9600000000000001 0.001 400:5e-4 170 100 0.999 0 1e300
      CENTER=$C/pol_g2_b0.93000.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9299999999999999 0.9300000000000002 0.001 400:5e-4 120 100 0.999 0 1e300
      CENTER=$C/pol_g2_b0.95000.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9499999999999998 0.9500000000000001 0.001 400:5e-4 120 100 0.999 0 1e300
      CENTER=$C/pol_g2_b0.95990.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9598999999999999 0.9599000000000001 0.001 400:5e-4 120 100 0.999 0 1e300
      CENTER=$C/pol_g2_b0.96010.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9600999999999998 0.9601000000000001 0.001 400:5e-4 120 100 0.999 0 1e300
      CENTER=$C/pol_g2_b0.96500.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9649999999999999 0.9650000000000001 0.001 400:5e-4 120 100 0.999 0 1e300
      CENTER=$C/center_g2_b0.96900_A3000.npz python3 -I -B code/mixing_constants/policy_enclosure.py 2 0.9689999999999999 0.9690000000000001 0.05 4000:2e-3 120 100 0.999 0 1e300
      CENTER=$C/pol_g5_b0.95000.npz python3 -I -B code/mixing_constants/policy_enclosure.py 5 0.9499999999999998 0.9500000000000001 0.01 2000:2e-3 600 300 0.999 0 600
      CENTER=$C/pol_g5_b0.95990.npz python3 -I -B code/mixing_constants/policy_enclosure.py 5 0.9598999999999999 0.9599000000000001 0.01 2000:2e-3 600 300 0.999 0 600
      CENTER=$C/pol_g5_b0.96000.npz python3 -I -B code/mixing_constants/policy_enclosure.py 5 0.9599999999999999 0.9600000000000001 0.01 2000:2e-3 600 300 0.999 0 600
      CENTER=$C/pol_g5_b0.96010.npz python3 -I -B code/mixing_constants/policy_enclosure.py 5 0.9600999999999998 0.9601000000000001 0.01 2000:2e-3 600 300 0.999 0 600
      CENTER=$C/pol_g5_b0.96500.npz python3 -I -B code/mixing_constants/policy_enclosure.py 5 0.9649999999999999 0.9650000000000001 0.01 2000:2e-3 600 300 0.999 8.28 1e300

  The parameters of each run are also recorded in its JSON file. At gamma = 2, d in {0.965, 0.969} the
  supersolution side does not close; only the subsolution side is used there. With BETA_LO = BETA_HI the program is
  the earlier single-beta certificate.
- `policy_tables.py` (interval; about 2 s). Certified kink intervals a*(e_j) and the check of the policy
  tables (H-pol), for every beta in [0.9599999999999999, 0.9600000000000001], at delta = 1e-3 (all pass):

      python3 -I -B code/mixing_constants/policy_tables.py rig/rigbint_lumped_g2_b0.9599999999999999_0.9600000000000001_s0.001_M170_L100_H0_MS1e+300_Cpol_g2_st0123456.json rig/tables_bint_g2_s1e-3.json hpol_g2_n6000_b0.96_0.96_d0.001.npz hpol_g2_n3000_b0.96_0.96_d0.001.npz

  Output `outputs/policy_tables.txt` (kink intervals in the JSON). The tables at delta = 1e-4 do not hold (the program
  reports violations when they are added to the command); their numbers are conditional on (H-pol).
- `doeblin_underflow_check.py` (float with exact comparison; under a minute). Checks that no underflow occurs in the
  floating-point lower bound of `doeblin_minorization.py`: every nonzero product is at least 4.1e-103:

      python3 -I -B code/mixing_constants/doeblin_underflow_check.py hpol_g2_n6000_b0.96_0.96_d0.001.npz 550

  Output `outputs/doeblin_underflow_check.txt`.
- `return_tail.py` (interval and Arb; about 2 minutes). Return tail rho_T, C_T, mu(z) and E_z tau_z:

      CERT_TABLE=hpol_g2_n6000_b0.96_0.96_d0.001.npz python3 -I -B code/mixing_constants/return_tail.py 2 6000 0.001

  writes `data/mixing_constants/result_g2_n6000_b0.96_0.96_d0.001_Z1.json`. Output `outputs/return_tail.txt`. The
  program recomputes the tables from a floating-point EGM policy; on this machine they differed from the certified
  tables in the last bit of G, and the program then uses the certified tables (it says so). The numbers of this
  rerun agree with the stored certificate to about 15 significant digits (the enclosures overlap); the stored file is
  the one the text quotes. This program, `doeblin_minorization.py` and `tv_coupling.py` use beta only to compute
  the tables in floating point and in file names; their rigorous checks read only the certified tables and the
  exact Tauchen matrix, so their delta = 1e-3 numbers hold for every beta for which `policy_tables.py` certifies the
  tables, here every beta in [0.9599999999999999, 0.9600000000000001]. The other result files (delta = 1e-4, gamma = 5, the beta-interval [0.9599, 0.9601], the
  atom sets K1, K3, Z2, Z3, Z123) are numerical results conditional on (H-pol) at delta = 1e-4 or are not cited; their
  arguments are in the file names (`KSET` is the sixth argument, `ZLIST` an environment variable).
- `doeblin_minorization.py` (float with a rigorous rounding factor, Arb; about 20 s). Doeblin
  minorization N = 495, mu_D and the three-atom constant:

      CERT_TABLE=hpol_g2_n6000_b0.96_0.96_d0.001.npz python3 -I -B code/mixing_constants/doeblin_minorization.py 2 6000 0.001 550

  writes `data/mixing_constants/eta_result_g2_n6000_d0.001.json`. Output `outputs/doeblin_minorization.txt`.
- `tv_coupling.py` (interval and Arb; about 3 minutes each). The two total-variation pairs:

      python3 -I -B code/mixing_constants/tv_coupling.py 2 3000 0.001 0.96 0.96 0.001
      python3 -I -B code/mixing_constants/tv_coupling.py 2 3000 0.001 0.96 0.96 0.003

  write `data/mixing_constants/tv_result_g2_n3000_b0.96_0.96_d0.001_res0.001.json` and `..._res0.003.json`. Outputs
  `outputs/tv_coupling_res0.001.txt` and `outputs/tv_coupling_res0.003.txt` (M_V agrees with the stored files to about
  14 digits).

## grid_invertibility (Proposition 23, Corollary 24)

The certificate chain for the fixed-cash-grid economy at P0. The economy is defined by the binary64 numbers stored in
`data/grid_invertibility/w1j_policy_P0.npz` (cash nodes `X`, asset nodes `Ag`, income `E`). `policy_certificate.py`,
`tight_steady_state.py` and `jacobian_enclosure.py` rewrite the stored files; a different mathematical library can
change a cash node in the last bit and so define a slightly different finite economy. A rerun of the chain on this
machine changed X by at most 5.7e-14, and its enclosures differ from the stored ones in the small error terms (for
example eta_N <= 4.994e-6 instead of 5.008e-6 at N = 300, rho_N the same to five digits); the text quotes the stored
run, whose files are in `code/data/`.

- `policy_certificate.py` (interval; about 65 s). Certified policy (item (i)); writes `w1j_policy_P0.npz`
  and `w1j_policy_P0_summary.json`. Output `outputs/policy_certificate.txt`.
- `tight_steady_state.py` (interval and Arb; about 3 minutes). Tightened enclosure, margins, stationary
  distribution, lambda_g, theta, m (items (i), (ii)); writes `w1j_tight_P0.npz` and `.json`. Output
  `outputs/tight_steady_state.txt` (the stored run). The regeneration loop runs exactly N = 26000 steps (the optional
  argument changes N), as in the stored run (tail <= 8.8e-19), whatever the speed of the machine.
- `steady_state_arrays.py` (about 7 s). Rebuilds `W1J_ss.npz` from the tight files in a temporary file
  and compares it with the stored one. Output `outputs/steady_state_arrays.txt`.
- `jacobian_enclosure.py` (interval; about 3 minutes; about 2 GB of memory). Enclosures of J, DF, the symbol
  band, eps_a, tau, rho_N and eta_N (items (ii), (iii)); writes `W1J_DF.npz`, `J.npz`, `W1J_band.npz`,
  `W1J_KJ.npz`, `W1J_F_blk*.npz`, `W1J_ell.npz`, `W1J_psi.npz`, `W1J_rho_eps.json`, `W1J_eta.json` and
  `w1j_stageB_log.json`. Output `outputs/jacobian_enclosure.txt`.
- `closing_test.py` (interval and Arb; about 15 s at N = 300; needs the data archive for `W1J_DF.npz`, or a
  rerun of `jacobian_enclosure.py`). Items (iv), (v) and Corollary 24:

      python3 -I -B code/grid_invertibility/closing_test.py --w1j W1J_DF.npz W1J_band.npz W1J_rho_eps.json 300 ../grid_invertibility_n300.json

  and the same with N = 148 (fails, as the text says), 200 and 500 and the outputs `W1J_specq_N148.json`,
  `W1J_specq_N200.json`, `W1J_specq_N500.json` (and `W1J_specq_N300.json`, the same closing at N = 300). Output
  `outputs/closing_test_N300.txt`. This program reproduces `data/grid_invertibility_n300.json`, the saved output the text
  cites (same window part 0.015422388615570808 of rho_N and the same closing; the fields that come from floating-point
  FFTs and factorizations, such as gamma_T, nu_N and the diagnostics, can differ in the last digits on another machine).
  The four files `W1J_specq_N<N>.json` were written by an earlier version of this program that differs only in
  bookkeeping and in one rounding factor: it bounds the window part by the row sums divided by (1 - gamma_W), without
  the extra factor (1 + 2u) for the entrywise addition |K| + rad, which gamma_W already covers (window part
  0.015422388615570805 at N = 300); a rerun of that version reproduces the window part of `W1J_specq_N300.json`. The
  closing test passes under both versions (beta_N (rho_N + eps_a + eta_N) <= 0.0112266 and ||DF^-1|| <= 0.73563).
- `closing_steps.py`, `symbol_enclosure.py`, `interval_linalg.py`, `smallest_singular_value.py`, `interval_tools.py`:
  modules.

## grid_invertibility_l1_l2 (Theorem 35, Corollary 37)

- `l1_closing.py` (interval and Arb; about 25 s; needs the data archive). The closing on l^1:

      python3 -I -B code/grid_invertibility_l1_l2/l1_closing.py 300 l1_closing_N300.json

  (and with 500 for the cross-check). Output `outputs/l1_closing.txt`.
- `adapted_norm_bound.py` (Arb; about 2 s; needs the data archive). ||Delta(DF)||_e1, ||DF^{-1}||_2 and
  V(DF^{-1}) <= 701:

      python3 -I -B code/grid_invertibility_l1_l2/adapted_norm_bound.py l1_closing_N300.json deltaDF_V.json

  Output `outputs/adapted_norm_bound.txt`.
- `adapted_norm_float.py` (float; about 9 s; needs the data archive). The floating-point V of the inverse
  of the 1000 x 1000 section (about 0.07), which shows that the bound 701 is far from sharp. Output
  `outputs/adapted_norm_float.txt`.

## grid_block_path (Proposition 31, conditional on Hypothesis AM)

- `box_enclosure.py` (interval; about 25 s). The box certificate:

      python3 -I -B code/grid_block_path/box_enclosure.py 1e-9 2.2727272727272728e-11 E1e-9

  writes `data/grid_block_path/hk_box_E1e-9.json` and `.npz` (rewriting the stored certificate; a rerun on this
  machine gave the same certified scalars, with enclosure arrays that differ in the last bits).
- `combine_constants.py` (Arb; about 20 s). The constants of (H-K_grid), C_eta <= 1.97e13 and the validity
  radius 3.46e-14, from the stored box certificate; writes `data/grid_block_path/hk_constants_E1e-9.json`. Output
  `outputs/combine_constants.txt`.
- `float_check.py` (float; about 10 s). The floating-point test of item (AM5). Output `outputs/float_check.txt`.
- `box_tools.py`: module.

## transversality (Propositions 44, 45: (T) at rho = 0.9; needs the data archive)

The stored certificate files are `data/transversality_residual_rho090.json` (global residual, Proposition 45) and
`data/transversality_elayer_rho090.json` (slope, Proposition 44). The kernel and sweep arrays are regenerated
(the kernel file is about 0.4 GB):

    python3 -I -B code/transversality/kernel_enclosure.py 4 4 0 1600 j4k_NS4_HZ4.npz
    python3 -I -B code/transversality/cell_sweep.py j4k_NS4_HZ4.npz 0 1350 j4s_A.npz
    python3 -I -B code/transversality/cell_sweep.py j4k_NS4_HZ4.npz 1350 2699 j4s_B.npz
    python3 -I -B code/transversality/combine_cells.py j4k_NS4_HZ4.npz ../transversality_residual_rho090 j4s_A.npz j4s_B.npz
    J6=1 EPS=8.438e-3 J6OUT=../transversality_elayer_rho090.json python3 -I -B code/transversality/cell_sweep.py j4k_NS4_HZ4.npz 0 0 x

The last two commands rewrite the stored certificate files. Times on this machine: about 12 minutes,
about 9 minutes and about 7 minutes, about 30 s, about 10 s. A rerun of these five
commands from the stored centre reproduced both certificate files exactly (every value; the combined cell bounds
array is equal).

- `model_constants.py`, `certificate_tools.py`: modules (model constants in Arb; interval arithmetic and the
  rigorous matrix-vector product of Hypothesis F).
- `centre_egm.py` (float): the centre `transversality_centre_rho090.npz` (401 z-nodes, 2700 knots; the run log is
  `outputs/centre_egm_rho090.txt`).
- `elayer_float.py` (float; about 15 s; needs the data archive for its centre). The floating-point (T)
  margins 0.075 (e-units) and 0.0524 (z-units):
  `python3 -I -B code/transversality/elayer_float.py centre_nz401_na2400_p3.npz 6000 2401 1e9`.
  Output `outputs/elayer_float_rho090.txt`.
- `float_spot_check.py` (float; about 2 minutes; needs the kernel file above and the data archive). The spot check
  of item (F5): the float value of D2 at 60 random points against the certified cell bound (no violation; largest
  ratio 0.57). Output `outputs/float_spot_check.txt`.

## transversality_rho (Propositions 46 to 51: (T) at rho = 0.92, ..., 0.97; needs the data archive)

Environment for every command: `RHO=<p/q>` and `CENTRE=../transversality_centre_rho0XX.npz`. The stored certificate
files are `data/transversality_residual_rho0XX.json` and `data/transversality_elayer_rho0XX.json`
(XX = 92, ..., 97). Each value of rho takes about 15 to 25 core-minutes, with kernel files of 0.2 to 0.7 GB in
`code/data/transversality_rho/`. Not rerun for this release (the stored certificates were compared with the text).

rho = 0.96 (401 z-nodes, 2800 knots):

    RHO=96/100 CENTRE=../transversality_centre_rho096.npz python3 -I -B code/transversality_rho/kernel_enclosure.py 4 8 0 3200 k96h.npz
    RHO=96/100 CENTRE=../transversality_centre_rho096.npz python3 -I -B code/transversality_rho/cell_sweep.py k96h.npz 0 900 s96h_0.npz
    RHO=96/100 CENTRE=../transversality_centre_rho096.npz python3 -I -B code/transversality_rho/cell_sweep.py k96h.npz 900 1850 s96h_900.npz
    RHO=96/100 CENTRE=../transversality_centre_rho096.npz python3 -I -B code/transversality_rho/cell_sweep.py k96h.npz 1850 2799 s96h_1850.npz
    RHO=96/100 CENTRE=../transversality_centre_rho096.npz python3 -I -B code/transversality_rho/combine_cells.py k96h.npz ../transversality_residual_rho096 s96h_0.npz s96h_900.npz s96h_1850.npz
    RHO=96/100 CENTRE=../transversality_centre_rho096.npz J6=1 SHARP=1 EPS=0.008958 J6OUT=../transversality_elayer_rho096.json python3 -I -B code/transversality_rho/cell_sweep_sharp_nested.py k96h.npz 0 0 x

rho = 0.97 (801 z-nodes, 4000 knots):

    RHO=97/100 CENTRE=../transversality_centre_rho097.npz python3 -I -B code/transversality_rho/kernel_enclosure.py 4 4 0 1600 kg_a.npz
    RHO=97/100 CENTRE=../transversality_centre_rho097.npz python3 -I -B code/transversality_rho/kernel_enclosure.py 4 4 1600 3200 kg_b.npz
    python3 -I -B code/transversality_rho/merge_kernel.py k97g.npz kg_a.npz kg_b.npz
    RHO=97/100 CENTRE=../transversality_centre_rho097.npz python3 -I -B code/transversality_rho/cell_sweep.py k97g.npz I0 I1 s97g_I0.npz
        for (I0, I1) = (0, 700), (700, 1525), (1525, 2350), (2350, 3175), (3175, 3999)
    RHO=97/100 CENTRE=../transversality_centre_rho097.npz python3 -I -B code/transversality_rho/combine_cells_offset.py k97g.npz ../transversality_residual_rho097 s97g_0.npz s97g_700.npz s97g_1525.npz s97g_2350.npz s97g_3175.npz
    RHO=97/100 CENTRE=../transversality_centre_rho097.npz J6=1 SHARP=1 EPS=0.005353 J6OUT=../transversality_elayer_rho097.json python3 -I -B code/transversality_rho/cell_sweep_sharp_nested.py k97g.npz 0 0 x

rho = 0.92 to 0.95: the same pattern with `kernel_enclosure.py 4 4 0 1600`, sweeps by `cell_sweep.py` in two a-cell
chunks, `combine_cells.py`, and the slope certificate by `cell_sweep_sharp.py` with `J6=1 SHARP=1`; the values of EPS
are recorded in `data/transversality_residual_rho0XX.json` and `data/transversality_elayer_rho0XX.json`.

- `elayer_float.py` (float): the floating-point sizing of the e-layer on the stored centres
  (`outputs/elayer_float_rho092.txt` to `elayer_float_rho097.txt`).
- `centre_egm.py` (float): the centres (run logs `outputs/centre_egm_nz401_na2700.txt`, `centre_egm_nz401_na2800.txt`,
  `centre_egm_nz801_na4000.txt`).
- `model_constants.py` (reads `RHO`), `certificate_tools.py`: modules.

## low_persistence (Lemma 42)

- `threshold_certificate.py` (ball; about 1.5 s per call). The criterion of Lemma 42 at one value of rho, or on an
  interval (arguments RHO_LO NC RHO_HI). The point checks at rho = 0.16, 0.165, 0.168, 0.1685 and 0.1688 (the last is
  not certified) are in `outputs/threshold_certificate_points.txt`.
- `threshold_cover.py` (ball; about 2 minutes). The cover of [0, 0.168] by 84 intervals; s_T >= 0.00897 on the last
  one. Output `outputs/threshold_cover.txt`.
- `threshold_float.py` (float; about 60 s). The floating-point threshold rho_T = 0.1688 and s_T = 0.228 at
  rho = 0.15. Output `outputs/threshold_float.txt`.

## ar1_constants (Section 9, Theorem 43)

- `text_constants.py` (interval, mpmath.iv; about a second). C_1, r_0, r_theta and c_* with the formulas of the
  text at the AR(1) calibration (m = S or m in [1.00, 1.04]; radius 1e-4 or 1e-12 in (A4)): C_1 = 1.8356e16 and
  r_theta = 1.4219e-17 at radius 1e-12, C_1 = 2.1461e16 and r_theta = 1.2160e-17 at radius 1e-4, which bound the
  radius delta_0 of Theorem 43. Output `outputs/text_constants.txt`.
- `margin_float.py` (float; 15 to 60 s per value). The table of floating-point (T) margins in Section 9, one value of
  rho per run (`python3 -I -B code/ar1_constants/margin_float.py 0.9`); `outputs/margin_float.txt` holds the runs at
  rho = 0, 0.1, ..., 0.9, 0.95, 0.97, 0.98. Uses the module `markov_continuous.py`.

## rate_constants (Remark 5)

- `doeblin_checks.py` (float; about 70 s). Doeblin constants over a compact beta-interval in a two-state test
  design and the sizes quoted in Remark 5. Output `outputs/doeblin_checks.txt`.
- `validity_radius.py` (float and Arb; about a second). The a-priori validity radius of Remark 5. Output
  `outputs/validity_radius.txt`.

## fake_news (Lemma 17)

- `recursion_check.py`, `index_check.py` (float; about 2 s, about a second). Sanity checks of the fake-news
  recursion and of the index identities on random toy blocks; numerical only. Outputs `outputs/recursion_check.txt`,
  `outputs/index_check.txt`.

## bridge_constants (Theorem 52, Steps 9 and 10)

- `cstar_bound.py` (interval, mpmath.iv; m_inf located in floating point; about 25 s). c_* <= 1.08e33 in (B4).
  Output `outputs/cstar_bound.txt`.
- `minf_bound.py` (interval; about a second). The bound m_inf <= 1.024679 of Step 9. Output `outputs/minf_bound.txt`.
- `n0_threshold.py` (ball, 200 bits; about 25 s). The explicit threshold n_0 (Step 10): the (B1) bound at n = 7,
  m_n in [1.00, 1.04] for every n >= 7 (second-moment bound from N1 = 65 on, enclosures of m_n for 7 <= n <= 64), and
  C_k^sharp <= 6.4410e7, so that n_0 = 7 if eta_T >= 5.153e7. Output `outputs/n0_threshold.txt`.

## Not included

- Programs that no statement of the text rests on or cites: the conditional overlap check and its variants used
  before the certificate, the regime maps and blow-up illustrations, side checks of the finite-grid section, the
  genericity sanity check, numerical checks and stress tests of the rate proposition, floating-point constants of
  the AR(1) theorem that follow a tracking of the constants not in the text, earlier versions of programs, trial
  programs and tests, and the export programs of the policy enclosures.
- Trial and sizing runs, runs at lower resolution that do not close, runs at delta = 1e-6 (the tables at that
  tolerance do not hold), and run logs.
- The program that collected `data/overlap_renormalized_results.json`, and a program for the policy difference of
  about 2.5e-3 between the two chains quoted in the scope note of Proposition 5 (the file records 2.41e-3 and
  2.68e-3 in states 1 and 7).
- The program that wrote Tables 1 and 2 of Section 9 (it needed a LaTeX source that is not part of this folder); the
  tables were typed from `data/transversality_residual_rho0XX.json` and `data/transversality_elayer_rho0XX.json`.
- The unit tests of item (F5) of Hypothesis F (1,250 cases against exact rational arithmetic), which the text names;
  and the floating-point spectral gap of about 0.974 quoted in the scope note of Proposition 14, whose run is not in
  this folder.
