# Linearizing Heterogeneous-Agent Models in Aggregate Shocks: Continuous Income, Finite Grids, and a Closed-Form Laboratory

Tohid Atashbar. Version v1.0, 13 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25167769 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25167770 .

## What this is

A text in macroeconomic theory (`paper/linearizing_ha_models.pdf`, 100 pages, with its LaTeX source
`paper/linearizing_ha_models.tex`) and the programs that check its computed statements, with their saved outputs.

- `paper/`: the text and its source.
- `code/`: Python programs grouped by the result they check, the small data and certificate files they read and
  write (`code/data/`), and `code/README.md`, which describes every program.
- `code/outputs/`: the saved output of each program.
- `DATA.md`: the large files (about 0.4 GB) that are not in this repository but in the data archive of the Zenodo
  record, and which programs need them.

## The question

Heterogeneous-agent models with aggregate shocks are usually solved by linearizing in the aggregate shock around the
stationary equilibrium (MIT shocks, sequence-space Jacobians). When is this first-order approximation valid, with a
second-order remainder, for the standard incomplete-markets household with a borrowing constraint? With finite income
grids the stationary distribution has atoms, and the borrowing constraint puts a kink in the policy; the question is
what happens when an atom sits on a kink, how often that happens, and what continuous income, a closed-form example,
general equilibrium and persistent income change.

## Results and their status

1. Base theorem (Theorem 1, Proposition 2). The household block is strictly Frechet differentiable at the steady
   state if and only if no atom of the stationary distribution lies on the backward kink set (condition (N)); under
   (N) the remainder has an explicit rate, on the stationary average, with a constant that depends on the
   calibration and is not locally bounded where the bad set is dense. Proved.
2. Finite income grids (Theorem 3). In partial equilibrium (prices at the steady state), with finite-state income the
   set of discount factors at which an atom sits on a kink is countable, its closure is an explicit overlap set and
   it is dense there; near each such discount factor beta', at every discount factor beta outside the set (on at
   least one side of beta'), the second-order remainder constant in the date-0 wage direction is at least
   c/|beta - beta'|, so on any interval of the overlap regime there is no locally uniform O(eps^2) bound. Proved.
   A standard (lumped) Tauchen-7 calibration and the row-renormalized Tauchen-7 chain lie in the overlap regime for
   every real beta in [0.93, 0.969] (gamma = 2) and in [0.95, 0.965] (gamma = 2 and 5), endpoints included; the
   certified intervals are closed intervals with binary64 endpoints just outside these decimals (Propositions 4
   and 5). Computer-assisted (binary64 interval arithmetic with outward widening, under the rounding model of
   Section 6.2).
3. Continuous i.i.d. income (Theorem 6). With an income density of bounded variation the household block has a
   sup-norm remainder O(||h||^2), uniform in time, with locally bounded constants. Proved.
4. Closed-form laboratory (Section 6). In a two-type Huggett economy the second-order error constant of the
   linearized equilibrium, on the constructed branch, diverges like 1/(1 - beta R), with the exact limit 14440/3969
   at the laboratory values (Theorem 7 and Corollary 8). Proved, with the inequalities (S1) to (S12) of the proof and
   the constants checked by programs in exact arithmetic. Global uniqueness in the laboratory on explicit ranges of
   the shock (Proposition 9): proved, exact, with no floating point. Uniform uniqueness near the knife edge
   (Theorem 10): conditional on (W0*) and (Lin). (Lin) holds at the laboratory values (Corollary 11), and an
   explicit local version holds there (Proposition 12): proved by finite computations checked in exact arithmetic.
   In general (Lin) is a conjecture (Conjecture 13), supported only by an exact check at 40 random parameter
   points; no stated result rests on it.
5. Mixing constants (Proposition 14). Return-tail, Doeblin and total-variation constants of the stationary chain at
   one calibration (gamma = 2, every real beta in [0.9599999999999999, 0.9600000000000001], a closed interval with
   binary64 endpoints that contains 0.96, policy tolerance delta = 10^-3). Computer-assisted (binary64 interval
   arithmetic with outward widening, rounding model of Section 6.2). The numbers at delta = 10^-4, at gamma = 5 and
   on the beta interval [0.9599, 0.9601] are floating-point evaluations only, also conditional on (H-pol).
6. General equilibrium (Section 7). The implicit-function statement (Theorem 15) is conditional on invertibility of
   the sequence-space Jacobian (H-DF) and a strict-differentiability modulus of the household block. The
   invertibility criterion on l-infinity (Proposition 22) and the lemmas behind it are proved. For an Aiyagari
   fixed-cash-grid economy at one calibration: the criterion holds and (H-DF) holds on l-infinity with
   ||DF^{-1}|| <= 0.7357 (Proposition 23, Corollary 24); DF is invertible on l^1, l^2 and l-infinity, with a bound
   on the inverse in an adapted norm (Theorem 35, Corollary 37). Computer-assisted, under the rounding model of
   Appendix A.10; the passage from l-infinity to l^2 (Proposition 36) is proved. Strict differentiability of the
   grid household block along price paths (Proposition 31): computer-assisted, conditional on Hypothesis AM. With
   these, Theorem 15 applies to the grid economy qualitatively only: the validity radius it gives is vacuous in
   size. The stochastic first-order statement is Conjecture 38, stated conditionally on (H-DF_V): no proof is
   given; its operator part is proved in Section 7.3. The continuous-income general-equilibrium bound
   (Proposition 39) is conditional on (H-DF) and (H-Gamma).
7. Genericity (Theorem 40). The parameters at which (N) fails form a null and meagre set, for the household problem,
   for Aiyagari economies and for Huggett economies with an exogenous bond supply that does not enter household
   budgets. Proved.
8. Persistent income (Section 9). A linearization theorem for truncated AR(1) income under a transversality
   condition (T) (Theorem 43 and Lemma 76: conditional on (T)), and a bridge from row-renormalized Tauchen grids to
   the truncated AR(1) limit (Theorem 52: (B1) proved; (B2) to (B5) conditional on (T) at the limit, for n >= n_0
   with n_0 explicit in Appendix A.13; the text's admissible value is n_0 = max{7, 1 + ceil(8 zbar C_k / eta_T)}
   with C_k = 6.4410e7, so n_0 = 7 when the margin eta_T of (T) is at least 5.153e7, and even then the constants
   are far from small at n = 7). A sufficient condition for (T) (Lemma 42: proved) holds at one calibration for
   every rho in [0, 0.168] (computer-assisted, ball arithmetic). (T) holds at the single values rho = 0.90, 0.92,
   0.93, 0.94, 0.95, 0.96 and 0.97, one calibration each (Propositions 44 to 51): computer-assisted, conditional on
   Hypothesis F. Not certified at rho = 0.91, at any other single value, on any interval of rho above 0.168, or
   above 0.97.

No numbered statement is computed in floating point only or quoted from earlier work without proof; the
floating-point numbers in the text are marked as such and lie outside the numbered statements.

The numbers of the statements are those of the text; "Status of the claims" in its last section places every
numbered statement in one class.

## What is known and is used as such

The household block is the incomplete-markets savings problem of Huggett (1993) and Aiyagari (1994); local solution
methods for aggregate shocks are due to Reiter (2009), Ahn et al. (2018), Winberry (2018), Boppart et al. (2018) and
Auclert et al. (2021), who compute sequence-space Jacobians with the fake-news algorithm. Auclert et al. (2026a)
observe that with discrete income the stationary distribution has countably many mass points and that a continuous
i.i.d. income component removes them; Bhandari et al. (2023) assume finitely many kink curves and mass points and
state that the non-differentiability set is then null, which requires that no mass point lie on a kink; Rion (2026)
assumes that the forward orbits of the atoms avoid the binding boundary and remarks that a violation takes one of
countably many knife-edge coincidences, removed by perturbing the calibration; Bayer et al. (2026b) state that with a
discrete income approximation the set of asset states with positive mass is dense.
First-order certainty equivalence has been obtained assuming a smooth stochastic solution (Schmitt-Grohe and Uribe
2004; Rion 2026) or a three times continuously differentiable equilibrium map (Childers 2018). Holden (2023) gives
conditions for a unique perfect-foresight solution of linearized models with occasionally binding constraints.
Toeplitz and winding-number criteria for the invertibility of sequence-space Jacobians are in Auclert et al.
(2026b), Rion (2026), Onatski (2006) and Gorokhovsky and Rubinchik (2022). Interval arithmetic and verification
methods go back to Moore (1966) and are surveyed by Rump (2010). This text adds, for the CRRA household block with
finite income, the converse of the no-mass-at-the-kink condition with an explicit derivative gap, the impossibility of
a locally uniform second-order bound in the overlap regime with overlap at Tauchen-7 calibrations established by
computer-assisted proofs, a uniform remainder bound for continuous i.i.d. income, a closed-form laboratory whose
divergence result is proved, and computer-assisted proofs of the invertibility and differentiability
hypotheses for one grid economy and of (T) at seven single values of the persistence.

## Limits

- The impossibility result is about the household block in partial equilibrium (prices at the steady state).
- Every computer-assisted statement is for one calibration and, where so stated, for single values of beta or rho;
  it is for the binary64 data stored in the programs and data files (the exported income levels, the stored grid
  nodes and centres), except that the discount factors of Propositions 4, 5 and 14 are certified for every real beta
  in closed intervals with binary64 endpoints that contain the stated decimal windows and 0.96, and the (T)
  certificates use beta = 24/25 and R = 33/32 exactly; and it rests on the arithmetic model it names
  (the rounding model of Section 6.2 or of Appendix A.10, Hypothesis AM, Hypothesis F). That the programs implement the
  enclosures as stated was checked by tests and by inspection of the code, not by formal verification.
- The laboratory results are for one closed-form economy; the stochastic first-order statement is a conjecture; the
  general-equilibrium results for the grid economy are qualitative (the validity radius is vacuous in size).
- (T) is not established at rho = 0.91, above 0.97, or at any value other than those listed; the constants of the
  bridge theorem are far from small at n = 7, so it gives no quantitative statement for the n = 7 chain.
- The programs check the computed statements; the proofs establish the results. The checks share the limits of
  AI-assisted checking. The results have not yet been peer reviewed.

## How to check

Run every command from the repository root on Python 3.11 (Python 3.13 was used for the original runs); the programs
need numpy, scipy, sympy, mpmath and python-flint. `code/README.md` gives the command, run time and required data of
each program. The saved outputs are in `code/outputs/` with LF line endings (on Windows compare with
`diff --strip-trailing-cr`). File arguments of programs that read or write certificate files are relative to the
program's data folder `code/data/<folder>/`, as stated in `code/README.md`.

Exact checks and floating-point evaluations (seconds to a few minutes each):

- Laboratory: `python3 -I -B code/laboratory/exact_constants.py`, `python3 -I -B code/laboratory/verify_constants.py`,
  `python3 -I -B code/laboratory_uniqueness/explicit_windows.py`,
  `python3 -I -B code/knife_edge_uniqueness/linearized_condition_check.py` (add the argument 40 for the 40 random
  parameter points) and `python3 -I -B code/knife_edge_uniqueness/explicit_local_constants.py`.
- Low persistence: `python3 -I -B code/low_persistence/threshold_cover.py` (ball arithmetic) and
  `python3 -I -B code/low_persistence/threshold_float.py`.
- Bridge constants: `python3 -I -B code/bridge_constants/cstar_bound.py`,
  `python3 -I -B code/bridge_constants/minf_bound.py` and `python3 -I -B code/bridge_constants/n0_threshold.py`.
- Constants of the AR(1) theorem: `python3 -I -B code/ar1_constants/text_constants.py`; the local constant of the
  knife-edge remark (arithmetic only): `python3 -I -B code/knife_edge_uniqueness/local_radius_arb.py`; algebra of the
  laboratory proof: `python3 -I -B code/laboratory/algebra_checks.py`.

Computer-assisted certificates that run from the files in this repository (seconds to minutes):

- Overlap, lumped Tauchen-7 chain: `python3 -I -B code/overlap_tauchen/overlap_check.py 3 ../mixing_constants/rig/rigbint_lumped_g2_b0.9299999999999999_0.9300000000000002_s0.001_M120_L100_H0_MS1e+300_Cpol_g2_st0123456.json ../mixing_constants/rig/rigbint_lumped_g2_b0.9689999999999999_0.9690000000000001_s0.05_M120_L100_H0_MS1e+300_Ccenter_st0123456.json`
  (window 3, the widest; the other windows are listed in `code/README.md`).
- Overlap, row-renormalized chain, all seven windows: `python3 -I -B code/overlap_renormalized/run_overlap_checks.py`.
- Mixing constants: `CERT_TABLE=hpol_g2_n6000_b0.96_0.96_d0.001.npz python3 -I -B code/mixing_constants/return_tail.py 2 6000 0.001`
  and `CERT_TABLE=hpol_g2_n6000_b0.96_0.96_d0.001.npz python3 -I -B code/mixing_constants/doeblin_minorization.py 2 6000 0.001 550`.
- Fixed-cash-grid economy, constants of (H-K_grid) from the stored box certificate:
  `python3 -I -B code/grid_block_path/combine_constants.py`.

The policy enclosures, the Jacobian enclosure of the grid economy and the (T) certificates take minutes to hours and,
for the closing tests and the (T) certificates, need files of the data archive (`DATA.md`); `code/README.md` gives
their commands.

To build the text, run `pdflatex linearizing_ha_models.tex` three times in `paper/`. The reference list is written
out in the source, so no bibliography program is needed.

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of Grok (SpaceXSI) inside his own AI
modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under
the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage,
decided which results to pursue and set the standards of verification. Under that direction the theorems, the
computer-assisted proofs, the programs and the first version of the text were obtained with Grok; separate checks,
made with Claude Fable 5.2 (Anthropic), covered the proofs, the programs, the agreement of the numbers with the
saved outputs and the credits to earlier work, and led to corrections (statements restated where the proofs give less,
among them the stochastic first-order statement, now a conjecture; certified intervals rounded outward and stated
for the stored binary64 values; the arithmetic labels and models of the computer-assisted results; the program
attributions; and the credits to earlier work). The author has read the statements of the results and followed the overall structure of the proofs, but has not
checked every argument line by line. The line-by-line verification was delegated to separate AI-assisted checks of
the arguments, with corrections where needed. The author is responsible for the content and for any errors. The
results have not yet been peer reviewed. See the section of that name in the paper.

## Licence

Text, saved outputs, data and documentation: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Linearizing Heterogeneous-Agent Models in Aggregate Shocks: Continuous Income, Finite Grids, and a Closed-Form Laboratory.* Version 1.0, 13 December 2026. https://doi.org/10.5281/zenodo.25167769 (all versions); https://github.com/tatashbar/linearizing-heterogeneous-agent-models.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
