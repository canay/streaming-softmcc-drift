Date/time: 2026-10-10 17:40 +03:00
Tool: not published
Model, if known: not published
Operation ID: OPTION-B-FINISH-20261010
Change ID: MCC-DRIFT-20261010-B6-REFINED-BOUND
Status: FINAL_PROSPECTIVE (frozen by SHA-256 in the run folder before the first canonical execution)
Authority: internal record, not published

# Prospective protocol B6 (final): refined finite-time tracking bound

## 1. Purpose

[Administrative approval and review references are omitted from this public copy.] The roadmap asked for an empirical-Bernstein tightening attempt and a
refinement of the Lipschitz constant C_delta, with the placement rule written before any
computation: the refined statement stays in the main text if its bound is below 1 at
w >= 200 after the window is uncontaminated; otherwise the theorem is demoted to the
supplement and only the exact old-mass laws remain in the main text.

## 2. Mathematical object (fixed before any computation)

Setting of Theorem 9 of the submitted manuscript: independent bounded pairs, deterministic
normalized memory weights a_s with ESS = 1/sum a_s^2, old- and new-regime moment vectors
theta_0, theta_1, expected weighted moments theta_bar_k = q_k theta_0 + (1-q_k) theta_1,
moment functional F(a,b,c) = (c-ab)/sqrt(a(1-a)b(1-b)).

Refined statement (Proposition B6). Let g = grad F(theta_1), u_s = g^T z_s with
z_s = (p_s, y_s, p_s y_s), and R_g = sup u - inf u over the support p in [0,1], y in {0,1}
(R_g = max S - min S with S = {0, g_1, g_2, g_1 + g_2 + g_3}). Let
eps = sqrt(log(8/alpha) / (2 ESS)). Let B_k be the coordinate box spanned by theta_bar_k and
theta_1, enlarged by eps in every coordinate and intersected with the margin region
a, b in [delta, 1-delta], and let H_k be an upper bound of the spectral norm of the Hessian
of F over B_k. On the event E'_alpha that every coordinate of theta_hat_k - theta_bar_k is
within eps and |g^T(theta_hat_k - theta_bar_k)| <= R_g eps (probability at least
1 - alpha by four weighted Hoeffding bounds at level alpha/4 each), intersected with the
margin event M_delta,

|F(theta_hat_k) - F(theta_1)| <= |q_k g^T(theta_0 - theta_1)| + R_g eps
                                 + (1/2) H_k ( q_k ||theta_0 - theta_1||_2 + sqrt(3) eps )^2.

Proof sketch (to be written in full for the manuscript): second-order Taylor expansion of F
around theta_1 along the segment to theta_hat_k with Lagrange remainder at a point of the
segment, which lies in B_k on E'_alpha; the first-order term splits into the deterministic
memory-bias part q_k g^T(theta_0 - theta_1) and the weighted sum of the centered bounded
scalars u_s, to which Hoeffding applies with range R_g; the remainder uses the spectral
norm of the Hessian and the Euclidean length of theta_hat_k - theta_1, which is bounded by
the triangle inequality. The original theorem is the special case that replaces the local
gradient by the global dual-norm constant C_delta and drops the second-order structure.

H_k is computed by interval arithmetic (mpmath intervals) on the closed-form Hessian
entries over B_k, subdivided into sub-boxes; the Frobenius norm of the entry-wise
suprema is an upper bound of the spectral norm. The closed-form Hessian is verified
symbolically (sympy) against the functional and numerically against central finite
differences before use.

Empirical-Bernstein attempt: for the window kernel (equal weights), the Hoeffding term
R_g eps for the linear form is compared with the empirical-Bernstein deviation
sqrt(2 V_hat log(8/alpha) / w) + 7 log(8/alpha) / (3 (w - 1)) (Maurer and Pontil 2009)
using the sample variance of u_s in the window; the smaller is reported, with the
expectation stated in advance that Bernstein does not improve on Hoeffding at w <= 500
for variances near the Bernoulli maximum.

## 3. Evaluation design (same as the submitted theorem check)

theta_0 = (0.5, 0.5, 0.375), theta_1 = (0.5, 0.5, 0.275) (the submitted verify_theory.py
design: prevalence 0.5, scores 0.75/0.25 before and 0.55/0.45 after the change), prefix
tau = 3000, delta = 0.10, alpha = 0.05, windows w in {20, 40, 100, 200, 500}, matched
lambda_w, post-change positions k in {w/2, w, 2w}, 400 independent replicates per cell,
new master seed 20261010. For every cell: the refined bound, the original bound, the
empirical maximum and median error over valid replicates, coverage of the refined bound,
and the fraction of replicates outside the margin region.

## 4. Decision rule (pre-declared)

- `main_text`: refined bound < 1 for both kernels at w in {200, 500} for every k >= w
  AND empirical coverage over valid replicates >= 1 - alpha in every cell.
- `supplement`: otherwise; the refined proposition and its table move to the supplement,
  the main text keeps the exact old-mass laws and a one-sentence pointer.
- Any coverage failure below 1 - alpha is a defect in the statement or the code and stops
  the integration until explained; it is never hidden.

## 5. Outputs

`studies/2026-10-10_local_option_b6_refined_bound/` with the frozen protocol,
`src/` (b6_hessian_bounds.py for the symbolic check and interval constants, run in the
system Python with sympy 1.14 / mpmath 1.3; b6_simulate.py for the simulation in the
dedicated Python 3.12.7 / NumPy 2.3.5 interpreter), `results/hessian_bounds.json`,
`results/bound_table.csv`, `results/analysis.json`, transcripts, hashes, freeze chain
and contract.

## 6. Scope limits

Independent bounded pairs and deterministic weights only; no extension to dependent or
learner-updated streams; the constants are design-specific and are reported with their
box; the proposition is a tightening of the published argument, not a new concentration
inequality.
