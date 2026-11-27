Date/time: 2026-10-16 17:00 +03:00
Tool: not published
Model, if known: not published
Operation ID: SOFTMCC-ROUND-B-STAGE4-CONFIRMATION-20261016
Change ID: MCC-DRIFT-20261016-STAGE4-CONFIRMATION
Status: FINAL (frozen by SHA-256 in the run folder and locked with methodology_protocol_lock.py before any new unit is generated)
Authority: internal record, not published
Predecessors: locked addendum [internal project file] (SHA-256 3f25894e2c0d040e8a3b90557af0c2723c4884548bc506785d01a275adff5497); retrospective plan of MCC-DRIFT-20261016-STAGE4-COMBINED-INTERVALS (SHA-256 a248e5fecd6ea546caa47cfe1fd5983c556101a1b38e36f467a53283b46c0329)

# Confirmation protocol: plug-in bias correction of Stage 4 on new seeds

## 1. Trigger and boundary

The locked addendum named the 500 stationary units with seeds 2000-2499 as the
Stage 4 sample, stated H5 and K5, and named no larger sample and no sequential rule. On those 500
units the reduction in the magnitude of the mean bias was not credible (w=20 -0.005718
[-0.007296, +0.000322]; w=40 -0.002336 [-0.003323, +0.001848]; recompute run
2026-10-16_local_stage4_combined_interval_recompute, sample P500), so K5's condition was met.
2000 units with seeds 5000-6999 were then added and the same statistic was run on 2500 units, which
the manuscript reports without that history. The author decided: disclose the extension and
test H5 again on new disjoint seeds under a protocol locked before those units exist, reporting
whatever the result is.

The writer of this protocol knows the 500-unit and 2500-unit results; they are used below only as
planning values for the sample size. No unit of this confirmation exists when the protocol is locked,
and no value computed from a new unit can change any rule written here.

## 2. Hypothesis and statistic (unchanged from the locked addendum)

- H5: the corrected estimator has smaller absolute bias than the raw one at w = 20 and w = 40.
- K5: if the corrected estimator's residual bias is not credibly smaller than the raw bias, the
  correction is reported as not practically useful and only the theoretical observation stands.
- Unit quantities (unchanged unit code): for unit u and window w, dev_raw(u, w) and dev_corr(u, w) are
  the means over the unit's ten evaluation positions of the raw and plug-in corrected window
  estimates minus the unit's own 200,000-observation population SoftMCC; raw_sd and corr_sd are the
  trace standard deviations over the same positions.
- Primary statistic E3(w) = |mean_u dev_corr(u, w)| - |mean_u dev_raw(u, w)|, the addendum's
  "residual bias versus raw bias" and the statistic of the 500-unit and 2500-unit analyses.
  Hypothesised direction: negative.

## 3. Units

- 5000 new stationary units, seeds 7000-11999 inclusive, each computed by `stage4_unit(seed)` of a
  byte-identical copy of studies/2026-08-27_local_finite_ess_bias/src/run_stages_45.py
  (SHA-256 0f644c13182c11ad7c15efa665935777e09823e50a3cc5d7d80dbb598cab7180), which calls the frozen
  generator studies/2026-08-26_local_kais_memory_matched/src/memsoftmcc_matched.py
  (SHA-256 68490f4a6f6669e37acca132854ff3d04dcde046b69a78b2bb18b5276aff6d20):
  make_synthetic("stationary", seed, n_pre=3000, n_post=3000), population reference from
  default_rng(seed) for the weights and default_rng(seed + 1,000,000) for 200,000 observations,
  windows 20, 40, 100, 200, 500, sliding-window kernel, ten equally spaced evaluation positions in
  the 1000 positions after position 3000, plug-in correction raw - C_hat/w with C_hat =
  0.5 tr(H(m) Cov) from the window mean and the ddof=1 sample covariance of the four soft-count
  contributions and a central finite-difference Hessian. Nothing in this computation is changed.
- Seed disjointness: neither the new seeds nor their population seeds (1,007,000-1,011,999) occur
  among the integer seeds recorded for this generator in the project (1000-1029, 2000-2499,
  3000-3199, 4000-4029, 5000-6999, 6000-6229 and their population offsets). The pre-freeze seed
  inventory ([internal review file]) verifies this
  over the recorded run inputs.
- Atomic work unit: a block of 50 consecutive seeds; 100 blocks, b000 = 7000-7049 to
  b099 = 11950-11999. A block writes all 50 unit rows to raw/blocks/<block>.json and is accepted
  only after its hashes verify.
- Sample size, fixed now and never changed: n = 5000. Planning values from the 2500-unit sample at
  w = 40: E3 = -0.00256 with a BCa upper half-width of 0.00193, a per-unit scale of about 0.0493.
  The normal approximation gives power Phi(|E3| sqrt(n) / 0.0493 - 1.96) of about 0.96 at w = 40
  for n = 5000 (about 0.74 for n = 2500) and above 0.99 at w = 20; the computation is recorded in
  [internal review file]. There is no interim
  analysis, no extension, and no early stop for efficacy or futility.

## 4. Analysis (separate entry point, after all 100 blocks verify)

- Engine: `bca(x, nboot=20000, alpha=0.05, seed=20260827)` copied verbatim from
  studies/2026-08-27_local_finite_ess_bias/src/analyze_stage4.py (source compared with the
  archived file at run time) for mean-type estimands, and `bca_engine` copied verbatim from
  studies/2026-10-16_local_stage4_combined_interval_recompute/src/recompute_stage4_intervals.py
  (same draw, paired across the two columns, jackknife acceleration, chunked rows) for E3.
- Estimands for every window: E1 mean dev_raw; E2 mean dev_corr; E3 as above; E4 mean of
  |dev_corr| - |dev_raw|; E5 mean corr_sd divided by mean raw_sd (point value).
- Population contract: aggregation unit one seeded stationary stream; every unit of the 100 blocks
  enters window w when key str(w) is present; equal weights; units lacking a window are counted and
  reported per window; no unit is excluded for any other reason.
- Positive controls, run before any confirmation value is computed; any failure is a TOOL FAULT,
  the analysis stops and no confirmation value is reported:
  PC1 the same functions on the stored P2500 and P500 samples reproduce every E1-E4 point and
  endpoint of the recompute run's results/analysis.json within 1e-12;
  PC2 input identity: 100 verified blocks, 5000 unique seeds 7000-11999, windows 20-500, every
  block hash equal to its checkpoint, every historical input equal to its frozen hash;
  PC3 engine invariant: bca_engine with the plain mean reproduces bca for E1 of the new sample
  within 1e-12.
- Independent second method on the new sample: scipy.stats.bootstrap, method BCa, 20,000
  resamples, 95 percent, paired for E3, generator default_rng(20261016). Every endpoint must lie
  within five percent of the primary interval width of the primary endpoint, and every point
  estimate within 1e-12; otherwise TOOL FAULT as above.
- Monte Carlo sensitivity (descriptive, never used to choose a value): E3 intervals of the new sample
  with bootstrap seeds 20261016 to 20261019.

## 5. Decision rule (pre-declared, directional)

- Per window w in {20, 40}, criterion C-w: confirmed if the E3 upper endpoint is below zero; reverse
  if the E3 lower endpoint is above zero; not_confirmed otherwise. Expected sign negative; the
  observed sign of the point estimate is recorded beside the verdict.
- Overall H5 label: confirmed if both windows are confirmed; partially_confirmed if exactly one is
  confirmed and none is reverse; not_confirmed if none is confirmed and none is reverse; reverse if
  any window is reverse.
- K5 applied as written to this sample: a window that is not confirmed is reported as such; if
  neither window is confirmed, the correction is reported as not shown to be practically useful and
  only the theoretical expansion stands.
- Each window uses its own 95 percent interval as in the addendum; the overall confirmed label is an
  intersection-union test of the two windows and needs no multiplicity adjustment. Windows 100, 200
  and 500 are descriptive.

## 6. Manuscript integration rules (pre-declared)

- M1 Sections 4 and 5.4 state that the addendum named the 500 Stage 1 units for the correction,
  that the reduction was not credible on them (the P500 values above at four decimals), that 2000
  units (seeds 5000-6999) were added after that analysis, that the 2500-unit values are a post hoc
  extension, and that this confirmation followed under a protocol locked before its units existed.
- M2 Section 5.4 reports the confirmation's E3 at w = 20 and w = 40 (point and 95 percent BCa
  interval, four decimals) and the E1 and E2 points at w = 20 and w = 40 (four decimals), with the
  readings "raw interval excludes zero" and "corrected interval contains zero" restated as the new
  intervals fall, whatever their direction.
- M3 The per-unit absolute-deviation sentence and the trace standard deviation ratio report the
  confirmation sample's E4 at w = 20 and w = 40 (five decimals) and E5 range over the five windows
  (two decimals), restated as they fall.
- M4 The Discussion sentence on the second-order IID correction follows the overall H5 label.
- M5 The abstract, the introduction and the conclusion are re-read; a sentence that asserts the
  correction's effect beyond the label is restated, and sentences that describe only the expansion
  or the moments it needs are left unchanged.
- M6 Figure fig:ess-bias is not regenerated; Section 5.4 states that its panel (c) shows the
  2500-unit post hoc sample.
- M7 No other number, result or claim of the manuscript changes because of this run.

## 7. Execution and durability

- Interpreter <user-profile>/.local/share/softmcc-drift-envs/optionb-py3127 (Python 3.12.7,
  NumPy 2.3.5, SciPy 1.18.0), the environment of the B5c replay and of the recompute run; lineage
  preflight against those manifests before launch.
- Runner: durable_runner.py byte-identical to the frozen B3 runner (SHA-256
  e096f528b51b5af592b3854cbbf52a312fee29a27c08ae61182d1fe86aa18b23), four workers, one BLAS thread
  per worker, PYTHONHASHSEED=0, below-normal priority, per-block timeout 600 seconds, whole-run
  watchdog 21600 seconds in the launcher, worker heartbeats every two seconds.
- The canonical launch runs --interrupt-after 2 (controlled exit 75) and then resumes; the two
  completed blocks must be skipped after hash validation.

## 8. Hard stops

A failed pre-freeze check, a block that does not complete, a hash mismatch of a block or a frozen
input, a failed positive control or a failed independent check stops the run or the analysis, and no
confirmation value enters the manuscript. Post-gate continuation: confirmatory_on_primary_fail
forbidden; exploratory non-rescue authorization none.

## 9. Scope limits

The confirmation concerns the IID stationary regime of the synthetic generator, the window kernel and
the ten evaluation positions of Stage 4. It says nothing about dependent or real streams, where the
manuscript's other layers apply, and it does not change the stored outputs of the 2026-08-27 run or
of the 2026-10-16 recompute run.
