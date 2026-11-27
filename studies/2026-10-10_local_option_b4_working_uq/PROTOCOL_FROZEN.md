Date/time: 2026-10-10 17:55 +03:00
Tool: not published
Model, if known: not published
Operation ID: OPTION-B-FINISH-20261010
Change ID: MCC-DRIFT-20261010-B4-WORKING-UQ
Status: FINAL_PROSPECTIVE (frozen by SHA-256 in the run folder before the first canonical execution)
Authority: internal record, not published

# Prospective protocol B4 (final): working uncertainty quantification and bias correction under dependence

## 1. Purpose

[Administrative approval and review references are omitted from this public copy.] The roadmap asked for block-bootstrap intervals,
HAC with an automatic bandwidth, and a support-guarded bootstrap bias correction under a
pre-registered coverage target, with the explicit alternative that a negative outcome
stays a negative finding and removes the "correction" promise from the contribution list.

## 2. Design (fixed before any computation)

- Generator: the frozen retain-refresh six-state chain of the 2026-09-04/05 studies
  (`probe.py` of studies/2026-09-04_vps_dependence, imported read-only):
  prevalences {0.5, 0.2, 0.05} with middle masses {0.2, 0.2, 0.1}, scores {0.01, 0.25, 0.9},
  retention rho in {0, 0.3, 0.6, 0.9}, trajectories of 2500 observations, matched memories
  w in {20, 40, 100, 200, 500} x {window, fading}. New master seed 20261010; 8 blocks of 64
  trajectories per (prevalence, rho) cell, 6144 trajectories in total (coverage Monte Carlo
  standard error about 0.013 at 512 per cell). Predecessor outputs are not reused.
- Estimand: the population SoftMCC F(mu) of each prevalence cell (the stationary target,
  as in the predecessor); evaluation at the final position t = 2500 of each trajectory.
- Interval methods at every trajectory and memory (nominal 95 percent):
  (a) IID delta (predecessor control); (b) HAC-L1 delta with Bartlett bandwidth w^(1/3)
  (predecessor control); (c) HAC-Andrews delta: Bartlett kernel with the Andrews (1991)
  AR(1) plug-in bandwidth S = 1.1447 (alpha_hat n_eff)^(1/3), alpha_hat from an AR(1) fit
  of the scalar series u_s = g_hat^T z_s over the effective support, n_eff = ESS, S at least
  1, applied to the weighted centered series; (d) moving-block bootstrap (MBB) percentile
  interval with block length b_A = max(2, ceil(1.1447 (alpha_hat ESS)^(1/3))) (primary);
  (e) MBB with b = max(2, ceil(ESS^(1/3))); (f) stationary bootstrap (Politis-Romano) with
  geometric block lengths of mean b_A. Bootstrap resamples B = 200 per family; resampling is
  restricted to the effective support of the memory (the last L = min(2500, 8w)
  observations, where the fading weights beyond 8w carry relative mass below e^-16 and the
  window weights are exactly zero); the memory weights of those positions are applied
  unchanged and renormalized; a resample whose margins are degenerate is undefined and
  counted; percentile bounds use the defined resamples and the undefined fraction is
  reported. Bootstrap seeds derive from SeedSequence([20261010, prevalence index, rho
  index, block, trajectory]).
- Bias correction: for each bootstrap family the plug-in bootstrap bias estimate
  mean(F*) - F_hat; corrected estimate F_hat - bias; support guard as in the predecessor
  (both margins at least 0.025 and at least 5 minority-weighted observations, i.e.
  min(b, 1-b) ESS >= 5); unguarded and guarded versions reported with the predecessor's
  IID second-order correction as control.
- Coverage: joint (undefined outputs count as non-coverage) and conditional on defined
  outputs; mean conditional interval length; out-of-range fraction.

## 3. Pre-declared decisions

- Primary cell: prevalence 0.5, rho 0.6, w = 100, fading (the predecessor's primary cell,
  HAC-L1 joint coverage 0.793, exact-population covariance 0.962).
- Primary endpoint: joint coverage of the MBB(b_A) percentile interval at the primary cell.
  `supported` if the point estimate lies in [0.90, 0.97] and its Wilson 95 percent
  interval excludes 0.85; `partially_supported` if the point estimate is in the band but
  the Wilson interval reaches 0.85; `negative` otherwise. Secondary: the median joint
  coverage of MBB(b_A) over the mid-memory cells (w in {100, 200}, both kernels, all
  prevalence and rho values), reported with the same band; HAC-Andrews and the stationary
  bootstrap as alternatives, never promoted over the primary after results.
- Bias correction verdict: among cells with at most 1 percent undefined raw outputs, the
  guarded bootstrap correction (primary family) counts as `rmse_improving` if it lowers
  RMSE relative to raw in at least two thirds of those cells and does not raise RMSE at
  the predecessor stress cell (prevalence 0.5, rho 0.9, w = 20, fading) by more than 5
  percent; otherwise the correction promise is removed from the contribution list and the
  finding is reported as negative. Counts are descriptive; no multiplicity-adjusted
  superiority claim.
- Manuscript consequence: a `supported` primary replaces the "unreliable UQ" reading with
  a working dependence-aware interval under the stated model; `partially_supported` or
  `negative` keeps the negative-result framing with the new methods added to Table 8 and
  the correction promise removed from the contribution list.

## 4. Implementation checks that gate the run

Andrews bandwidth and AR(1) estimator reproduce closed-form values on synthetic AR(1)
series; the HAC sandwich equals the dense Bartlett matrix product on random data; MBB and
stationary bootstrap resamples have the right length, use only positions inside the
effective support and preserve the weight vector; at rho = 0 the MBB percentile interval
of the window mean matches the IID delta interval within Monte Carlo error on a long
window; the guard reproduces the predecessor's support flag on the predecessor's stored
unit (read-only); durability smoke with controlled interruption and resume; central
prelaunch receipts.

## 5. Outputs

`studies/2026-10-10_local_option_b4_working_uq/` with the frozen protocol,
`src/` (b4_unit.py, analyze_b4.py, durable_runner.py, memsoftmcc_matched.py not needed),
`raw/units/<unit>.npz` (per-trajectory estimates, intervals, flags), `units/<unit>.json`,
`results/analysis.json`, `results/coverage.csv`, `results/rmse.csv`, transcripts, hashes,
freeze chain and contract.

## 6. Scope limits

Stationary retain-refresh dependence only; no claim about arbitrary dependent streams,
learner adaptation or drift; block lengths and bandwidths are pre-declared rules, not
tuned; a working interval under this model is not a calibration guarantee for real
streams.
