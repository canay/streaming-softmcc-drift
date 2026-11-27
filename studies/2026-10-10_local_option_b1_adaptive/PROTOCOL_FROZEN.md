Date/time: 2026-10-10 16:15 +03:00
Tool: not published
Model, if known: not published
Operation ID: B1B2-PROTOCOL-20261010
Change ID: MCC-DRIFT-20261010-B1B2-PROTOCOL (run lock: MCC-DRIFT-20261010-B1-ADAPTIVE)
Status: FINAL_PROSPECTIVE (frozen by SHA-256 in the run folder before the first canonical execution; supersedes PROTOCOL_B1_adaptive_window_comparators_DRAFT.md, which is retained unchanged)
Assessment: internal record, not published

# Prospective protocol B1 (final): adaptive-window and detector-reset comparators for MemSoftMCC

Amendment A1 (2026-10-10 16:50 +03:00, prelaunch, before any estimator was evaluated on a
protocol stream): the implementation-check criteria of section 8 for the ADWIN paper
example and for the detector step tests were first written with numbers that were not
taken from the cited papers ("width below 200 within 100 observations"; "no alarm before
the step"). The first same-algorithm check run showed the implementation agreeing with the
explicit-window reference on all 60 sequences while these two self-imposed numbers failed
(width 268 at t = 1100; a standard DDM small-n alarm before the step). The criteria were
replaced by the paper-consistent statements now in section 8; no scientific threshold,
comparator, seed, endpoint, margin or decision rule changed. The failed first check run is
retained as implementation_checks_first_run.json in the assessment folder.

## 1. Authorization and status

[Administrative approval and review references are omitted from this public copy.] Nothing in this document is selected from an observed effect direction
of the new estimators; every grid, seed, endpoint, margin and decision rule is fixed
before execution.

Corrections relative to the draft: (a) the kill-question branch "TOST rejects
equivalence with a positive median => adaptive better" is removed; a four-way rule on
one estimand replaces the three-way rule. (b) The verification plan no longer demands
identical cut positions between bucket-boundary ADWIN2 and an all-cut search, which
are different algorithms; a same-algorithm explicit-window reference replaces it.
(c) The synthetic streams are the B2 stream set (abrupt identical to the historical
units; other regimes on new disjoint seeds), so the identity check is against the
historical hashes for abrupt and against B2's recorded hashes for the other regimes.

## 2. Questions (unchanged)

- **RQ-B1a (kill question).** Does an adaptive-memory MemSoftMCC, whose window is
  chosen online by ADWIN, reach a tracking error at least as low as the best fixed
  matched memory of the submitted study, with comparable trace variability?
- **RQ-B1b.** Do detector-reset cumulative estimators (DDM, Page-Hinkley) match fixed
  local memory after an abrupt change, and at what false-alarm cost under stationarity?
- **RQ-B1c.** Does the local-versus-cumulative advantage hold against the adaptive
  alternatives, not only against cumulative memory?

## 3. Estimators under comparison

All estimators consume the same prequential pairs (p_t, y_t) and the same soft count
increments c_t = (p_t y_t, p_t(1-y_t), (1-p_t)y_t, (1-p_t)(1-y_t)); the strict
undefined-margin rule applies to every estimator (NaN at a zero margin, no epsilon).

| Family | Estimator | Memory rule | Parameters (fixed) |
|---|---|---|---|
| fixed (existing) | cumulative | all history | none |
| fixed (existing) | window w | last w observations | w in {20, 40, 100, 200, 500} |
| fixed (existing) | fading lambda_w | geometric | lambda_w = (w-1)/(w+1) |
| adaptive (new) | ADWIN-SoftMCC | the four counts are kept per ADWIN bucket; the value at t is the MCC of the counts summed over the retained buckets | delta in {0.002 (primary), 0.02, 0.2}; ADWIN2 specification in section 4 |
| detector reset (new) | DDM-reset cumulative SoftMCC | cumulative counts restarted (set to zero) at a DDM drift alarm | DDM on e_t = 1{(p_t >= 0.5) != y_t}; drift level 3 sigma; warning level 2 sigma ignored; minimum 30 observations before alarms |
| detector reset (new) | PH-reset cumulative SoftMCC | cumulative counts restarted at a Page-Hinkley alarm; PH state reset at the same time | PH on s_t, decrease direction, delta_PH = 0.005, lambda_PH = 50, alpha = 0.9999, minimum 30 observations |

The primary fixed comparator is **fading at w = 100 (lambda = 0.980198)**,
pre-declared because it had the lowest median first-1000-position MATE in the frozen
submitted results (window medians 0.127, 0.092, 0.079, 0.095, 0.168 at w = 20...500,
fading lower at each w; Table 3 and line 1219 of main.tex 415B8111). The primary
adaptive comparator is **ADWIN-SoftMCC with delta = 0.002**. All other pairs are secondary.

## 4. ADWIN2, DDM and Page-Hinkley specifications (fixed before any result)

- ADWIN input: s_t = p_t y_t + (1-p_t)(1-y_t) in [0,1].
- Variant: ADWIN2 of Bifet and Gavalda (2007; author-hosted 2006 extended text, SHA-256
  3cee0ab3882a72e7f17750dbfeb7ba5db6e0b81b46e5576d6b4c499a04f45bd3): exponential
  histogram, M = 5 buckets per capacity row (capacities 1, 2, 4, ...); each bucket stores
  count, sum, centered second moment (exact pooled variance by Chan's merge) and the four
  soft counts; a row overflow merges the two oldest buckets of that row into the next row.
- Cut test at every observation (clock = 1), after insertion and compression: scan the
  bucket boundaries from the oldest bucket; for the split W0 (oldest n0 observations)
  and W1 (newest n1), with m = 1/(1/n0 + 1/n1), delta' = delta / ln(n), n = current width,
  sigma2_W = population variance of the whole window,
  eps_cut = sqrt((2/m) sigma2_W ln(2/delta')) + (2/(3m)) ln(2/delta');
  drop the oldest bucket when |mean(W0) - mean(W1)| >= eps_cut and restart the scan;
  stop when no boundary triggers. Minimum subwindow length 1 (every boundary is a
  candidate): for data in [0,1], delta <= 0.2 and n >= 3 the second term alone exceeds
  2.8, so a single-element subwindow can never trigger. No grace period. The retained
  width is recorded at every t. The MOA/river defaults (clock 32, grace 10,
  min_window_length 5 with an offset in m) are deliberately not used: the published
  algorithm checks at every observation, and a 32-observation clock would add an
  artificial reaction delay to a monitoring estimator.
- DDM (Gama et al. 2004; MOA/river parameterization): n <- n+1, p <- p + (e_t - p)/n,
  s = sqrt(p(1-p)/n); after n >= 30: if p + s <= p_min + s_min then (p_min, s_min) <- (p, s);
  drift alarm when p + s > p_min + 3 s_min. On alarm the DDM state and the cumulative
  soft counts are reset to zero (the estimator is undefined until margins are positive).
- Page-Hinkley on s_t, decrease direction: n <- n+1, xbar <- xbar + (s_t - xbar)/n,
  m <- max(0, alpha m + (xbar - s_t - delta_PH)); alarm when n >= 30 and m > lambda_PH.
  On alarm the PH state and the cumulative soft counts are reset.
- Descriptive detector outputs per stream: alarm count; first alarm delay after t0
  (abrupt); alarms before t0 and all alarms in stationary streams (false alarms).

## 5. Streams and replication units

- Synthetic: the B2 stream set, regenerated from the same frozen generator code
  (`make_synthetic`, SHA-256 68490f4a...): abrupt 1000-1029 (primary; byte-identical to
  the historical units), gradual 2000-2029, recurring 3000-3029, stationary 4000-4029;
  6000 positions each, 30 seeds per regime. Identity check before any new estimator is
  evaluated: every regenerated p/y pair must hash to the value recorded by the B2 run
  (and, for abrupt, to the historical NPZ arrays); a mismatch stops the run.
- Ordered streams: the eight historical dataset-learner units (Electricity, Ozone,
  INSECTS abrupt-balanced, INSECTS incremental-gradual-balanced; Gaussian naive Bayes
  and logistic SGD), consumed as the stored prequential (p, y) arrays of
  `studies/2026-08-26_local_kais_memory_matched/raw/ordered_units/*.npz`
  (SHA-256: electricity_gaussian_nb d93abfdcba1aa3c5417dc6938964f56d4e3fa30d90c52fc9ac6ac9492bd90e00;
  electricity_sgd_logistic eff0bdfc5725c3b9dbdfd3cc99e672faa93aa03307fdbfc0f1e5f01c2f66a7ca;
  insects_abrupt_balanced_gaussian_nb c779c50254c81877dca229e371d099080959218c8fabfcb2568f010d2c6f82f0;
  insects_abrupt_balanced_sgd_logistic 32f288b748548d6fe8814f82516c662b7b71788d837e8be15feffee5a9731eed;
  insects_gradual_balanced_gaussian_nb 5bf74900546ef5dc61be01a941f5a58273c8de221980ce764b34e5e7fb61cb86;
  insects_gradual_balanced_sgd_logistic 99225f422b8795ce2d33385081415ab577e41f00cf7b770c7e9595f15da2d128;
  ozone_level_gaussian_nb 2db9a4999da9a5ecc667a889c01ea43b4508f0767762be65752e27746419d2de;
  ozone_level_sgd_logistic 11e25b914b3e67aafa9f9c74ad06ad14fc3e4789250ef2831b8b010d471bf475),
  the warm-up already excluded; anchors every 500 observations from 500 (future-500
  SoftMCC reference), exactly as the fixed estimators were evaluated. Eligibility rule
  carried over unchanged (at least two anchors and at least half of the declared anchors
  non-degenerate) and applied per estimator BEFORE any result is read; every stratum is
  reported with its eligibility flag; no stratum is excluded after the fact.

## 6. Endpoints

- **Primary:** MATE over the first 1000 positions after abrupt drift (positions
  3001-4000; M* = batch SoftMCC over positions 3001-6000; defined positions only),
  seed-paired difference D_s = MATE(fading lambda_100) - MATE(ADWIN delta 0.002).
  Positive differences favor the adaptive estimator.
- **Secondary (synthetic):** the same contrast for every fixed memory (ten local
  memories and cumulative) against every adaptive and reset estimator; the delta
  sensitivity (0.02, 0.2) of the primary pair; tail gap (final 1000 positions); trace SD
  on the stationary regime; for ADWIN, the distribution of the retained width at
  k = 250, 500, 1000 after the change; for DDM and PH, alarm counts and delays,
  descriptive; the local-versus-adaptive contrast on gradual and recurring regimes
  with their own evaluation windows.
- **Secondary (ordered):** per dataset-learner-estimator stratum, the own-valid-anchor
  mean future gap and the common-valid-anchor paired form against each fixed estimator,
  counts of "adaptive better" versus "fixed better" per stratum; both forms pre-declared.

## 7. Analysis and decision rule (pre-declared)

- Estimand of every paired contrast: the seed-paired median of the within-unit
  difference over 30 units. BCa intervals, 20,000 resamples; bootstrap seed 20261009 +
  memory index for the fixed-memory families (1..5 windows, 6..10 fadings, 11 cumulative)
  and 20261009 + 100 for the primary pair; a recorded SHA-256-derived stable seed for
  every other contrast. Two-sided Wilcoxon signed-rank tests reported beside every
  contrast.
- Equivalence margin: +/- 0.005 MATE (about 6 percent of the fading lambda_100
  median MATE 0.079). TOST = the 90% BCa interval of the same median lies inside
  (-0.005, +0.005) (two one-sided tests at alpha = 0.05 each).
- **Kill-question decision on the primary pair (four-way, exhaustive, mutually
  exclusive):**
  1. **adaptive better**: the 95% BCa interval of the median of D_s lies entirely
     above +0.005. Consequence (unchanged from the draft): the fixed-memory calibration
     claim is demoted to a diagnostic statement; the manuscript's primary contrast
     becomes local-versus-adaptive and Option C is placed before the author.
  2. **equivalent**: the 90% BCa interval lies inside (-0.005, +0.005). Consequence:
     fixed matched memory is reported as equivalent to ADWIN selection on this suite,
     with the ADWIN width distribution as the explanation to test.
  3. **fixed better**: the 95% BCa interval lies entirely below -0.005. Consequence:
     reported as such, with the delta sensitivity (0.02, 0.2) shown so the result is not
     a single-parameter artifact.
  4. **inconclusive**: none of the above. Consequence: none; the estimate and both
     intervals are reported; no manuscript claim, including "not shown to improve",
     follows from this label.
  The Wilcoxon p of the primary pair is reported beside the decision and does not
  enter it; a non-rejected TOST never implies a difference. Any outcome is publishable;
  none is suppressed.
- Holm families: the primary pair is a single comparison (no adjustment). For each
  new estimator, the ten local fixed memories form one family (Holm over 10); the
  cumulative-versus-new contrast is a separate unadjusted comparison, labeled; the delta
  sensitivity is unadjusted and labeled sensitivity. Ordered-stream summaries are
  descriptive counts and gaps, as in the submitted study.
- Pre-declared labels: the primary pair receives exactly one of adaptive_better,
  equivalent, fixed_better, inconclusive. Secondary results never change that label.

## 8. Implementation and verification (gates the canonical run)

- ADWIN2: own implementation in NumPy/Python per section 4. Required before use:
  (i) a same-algorithm explicit-window reference implementation (all retained
  observations kept, same bucket-size sequence, means and variances recomputed from
  raw values, same boundary rule) produces identical cut times and identical retained
  widths on 60 test sequences (stationary Bernoulli, abrupt shifts, gradual ramps,
  real-valued beta streams, three deltas); (ii) bucket aggregates equal raw
  recomputation to 1e-9; (iii) on a stream with no cut the ADWIN-SoftMCC trace equals
  the cumulative trace to 1e-12; (iv) the paper's abrupt example (mean 0.8 -> 0.4 at
  t = 1000, delta 0.002): the retained width falls below the pre-change width within 100
  observations and the window at t = 2000 covers approximately the post-change segment
  (width 900-1100);
  (v) a stationary Bernoulli(0.5) stream of 10,000 observations ends with width >= 5,000
  and its cut count is recorded. river is not installed in the frozen environment and is
  not used: installing it would alter the frozen environment and its cut rule differs
  from the published algorithm.
- DDM and Page-Hinkley: own implementations per section 4; required, with reset-on-alarm
  emulation: an error-rate step 0.1 -> 0.4 at t = 2000 (DDM) and a soft-correctness step
  0.9 -> 0.6 at t = 2000 (PH) each trigger an alarm within 300 observations after the step;
  alarms before the step and on stationary streams are counted and reported, not forbidden
  (the small-n minimum sensitivity of standard DDM with warm start 30 is a known property
  of the parameterization); after an alarm the estimator counts restart.
- Estimators share the frozen MemSoftMCC count code (`memsoftmcc_matched.py`); only
  the memory rule differs.
- Full text of the ADWIN paper was read (ADWIN_READING_NOTE.md); the published six-page
  proceedings PDF was not obtained and the reading note says so.

## 9. Outputs and provenance

`studies/2026-10-10_local_option_b1_adaptive/` with `PROTOCOL_FROZEN.md`
(this file, byte-identical), `config.json`, frozen `src/` with hashes (including the
verification tests and their results), `raw/units/<unit>.npz` (new-estimator traces and
widths), `units/<unit>.json`, `checkpoints/`, heartbeats, `transcript.log`,
`results/identity_checks.json`, `results/units.csv`, `results/ordered_anchors.csv`,
`results/analysis.json`, `results/*.csv`, `SHA256SUMS.txt`, freeze lineage,
`RUN_MANIFEST.json`, `terminal_status.json`.

## 10. Preconditions to measure before freezing

Dedicated interpreter Python 3.12.7 / NumPy 2.3.5 / pandas 2.3.3 / SciPy 1.18.0 /
scikit-learn 1.9.0; B2 run complete and verified (stream hashes available); ordered
NPZ hashes as listed; verification tests of section 8 PASS; durability smoke PASS;
protocol lock recorded; experiment_freeze prelaunch PASS; durability plan-check with a
measured resource snapshot; registry row before execution. A smoke run precedes the
canonical run and is excluded from evidence.

## 11. Scope limits

Binary tabular streams only; ADWIN is applied to a univariate summary of the soft
counts, not to the four-dimensional count vector; detector-reset estimators are
evaluated as monitoring baselines, not as drift detectors with calibrated false-alarm
guarantees; the ADWIN guarantees for independent observations are not transferred to
the dependent ordered streams. These limits are stated in the manuscript.
