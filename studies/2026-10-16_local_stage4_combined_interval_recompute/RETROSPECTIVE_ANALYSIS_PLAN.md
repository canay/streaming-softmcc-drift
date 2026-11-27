# Retrospective analysis plan: combined 2500-unit Stage 4 intervals

Change ID: `MCC-DRIFT-20261016-STAGE4-COMBINED-INTERVALS`
Operation ID: `SOFTMCC-ROUND-B-INTERVAL-RECOMPUTE-20261016`
Author decision: internal record, not published
Written: 2026-10-16, host <workstation>
Status: LOCKED BEFORE ANY RECOMPUTED VALUE EXISTS (hash recorded by
`methodology_protocol_lock.py record` in `[internal project file]`).

## 1. What this plan is and is not

This is a retrospective recomputation of results that already exist. The
archived values in `stage4_combined_k5.json` and the manuscript numerals are
known to the writer of this plan, so the plan is not blind and is not a
prospective test. Its purpose is to give the manuscript's 2500-unit Stage 4
inference an executable, hash-bound producer whose settings are fixed here
before computation and are never adjusted to approach the archived values. No
simulation is run; the raw unit outputs are read only.

## 2. Inputs (read only, verified by SHA-256 before use)

Run folder `studies/2026-08-27_local_finite_ess_bias/`:

| File | SHA-256 | Role |
|---|---|---|
| `evidence/stage4_raw.json` | `da1b421df46c9f4b46d26bd076ca97834f355ddd9a68bef9976ce1c3ce8a7e34` | 500 units, seeds 2000-2499 |
| `evidence/stage4b_raw.json` | `661ca8c3a1d88a6c58a70f65fe15443d882ff195a97f611934783035d9f1f53b` | 2000 units, seeds 5000-6999 |
| `evidence/stage4_summary.json` | `94b5c9607949592469ea31124f06bf17e2398161e75a4ced3594f0841da44b40` | positive-control target (500 units) |
| `evidence/stage4_combined_k5.json` | `7b98ac497692075c8228725e652ea047c39e9642d3165a239f237e7e0bd79d68` | archived values, compared after computation |
| `src/analyze_stage4.py` | `20db1f44190b506ed4ff461869239c6c34d9f357ddfb04e75aab4c56408fd521` | source of the BCa routine (never imported: it writes a file at import) |

The first four hashes equal the `outputs` of that run's `RUN_MANIFEST.json`.

## 3. Population contract (Akis2 number-tracing rule)

- aggregation_unit: one seeded stationary stream (one row of the raw files).
  For window w, the unit contributes `dev_raw` and `dev_corr`, the mean over its
  ten evaluation positions minus its own 200,000-observation reference, and
  `raw_sd`, `corr_sd`, the trace standard deviations over those positions.
- population_rule: every row of both raw files; a unit enters the analysis of
  window w if and only if key `str(w)` is present in its `w` dictionary, the
  rule of `analyze_stage4.py`.
- included_population: primary sample P2500 = both files (expected 2500
  units); secondary sample P500 = `stage4_raw.json` only (expected 500 units,
  the seeds named by the locked addendum). Seeds must be unique, and the two
  files' seed sets disjoint.
- excluded_population: none expected; any unit lacking a window is counted
  and reported per window.
- weighting_and_denominator: equal weight per unit; the denominator is the
  number of units with that window.
- recomputed_value: the estimands of section 4 with their intervals.

## 4. Estimands (each w in 20, 40, 100, 200, 500; each sample)

- E1 raw aggregate bias: mean of `dev_raw`.
- E2 corrected aggregate bias: mean of `dev_corr`.
- E3 reduction in the magnitude of the mean bias (primary statistic of the
  correction claim): |E2| - |E1|.
- E4 per-unit absolute-deviation change: mean of |`dev_corr`| - |`dev_raw`|.
- E5 trace SD ratio: mean of `corr_sd` divided by mean of `raw_sd` (point
  value only, as `analyze_stage4.py` computes it).

## 5. Inference (fixed now)

- Primary engine: 95% bias-corrected and accelerated (BCa) bootstrap with
  20,000 unit-level resamples, the setting named by the locked addendum and
  the manuscript.
- E1, E2 and E4 use the function `bca(x, nboot=20000, alpha=0.05,
  seed=20260827)` copied verbatim from `analyze_stage4.py` (its source text is
  hashed and compared with the archived file at run time).
- E3 uses the same draw, `numpy.random.default_rng(20260827).integers(0, n,
  size=(20000, n))`, which is exactly the index matrix `bca` draws for a vector
  of length n, applied jointly to both columns so the resampling is paired. On
  each resample the statistic is |mean of resampled dev_corr| - |mean of
  resampled dev_raw|. The bias correction is z0 = Phi^-1 of the share of
  replicates strictly below the observed statistic (zero when that share is 0
  or 1), the acceleration is the jackknife of the statistic with
  leave-one-unit-out means and the same formula as `bca`, and the endpoints are
  `numpy.percentile` (default linear method) at the BCa-adjusted levels. Row
  chunking may be used for memory; it does not change any replicate.
- Internal invariant of the generalized engine: with the statistic set to the
  plain mean of one column it must reproduce `bca` for E1 to 1e-12.
- Directional reading rule (fixed now, reported for both samples): the
  reduction is credible at w when the E3 upper endpoint is below zero; a raw
  interval excludes zero when both E1 endpoints share a sign; a corrected
  interval contains zero when its endpoints straddle or touch zero.

## 6. Positive controls (run before any reported value)

- PC1 implementation identity: `bca` applied to P500 reproduces all 45
  numeric fields of `stage4_summary.json` within 1e-12.
- PC2 point estimates: E1, E2 and E3 on P2500 equal the `raw`, `cor` and `obs`
  fields of `stage4_combined_k5.json` within 1e-12 for all five windows.
- PC3 input identity: the five input hashes of section 2, unit counts 500 and
  2000, unique and disjoint seeds.
- PC4 historical stdout: E4 on P500 at w = 20 and 40 equals, at the printed six
  decimals, the per-unit paired values printed by the unchanged
  `analyze_stage4.py` in the B5c replay
  (`studies/2026-10-09_local_option_b5c/analysis/stage4_new/stdout.log`).
- Any failure is a TOOL FAULT: the run stops and no value is reported.

## 7. Independent second method and sensitivity

- Second implementation: `scipy.stats.bootstrap(method="BCa",
  n_resamples=20000, confidence_level=0.95)` with `paired=True` for E3 and
  single samples for E1, E2 and E4, generator `numpy.random.default_rng(20261016)`.
  Acceptance: for every interval of P2500, each endpoint differs from the
  primary endpoint by at most five percent of the primary interval width, and
  the point estimates agree within 1e-12. Failure is a TOOL FAULT.
- Monte Carlo sensitivity (descriptive, never used to choose a value): the
  primary E3 interval of P2500 recomputed with seeds 20261016 to 20261019; the
  per-endpoint standard deviation over the five seeds is reported.

## 8. Decision rules (fixed now)

- R1 The recomputed primary values on P2500 are the producer-backed values;
  `stage4_combined_k5.json` is kept unchanged as historical evidence.
- R2 Each archived E3 endpoint is classified EXACT (difference at most
  1e-12), SAME_AT_REPORTED_PRECISION (equal after rounding to four decimals,
  the manuscript precision) or DIFFERENT. No seed, resample count, BCa variant
  or population is changed to approach the archived values.
- R3 Every 2500-unit numeral of manuscript Section 5.4 is set to the recomputed
  primary value at its existing precision: four decimals for E1, E2 and E3 and
  their intervals, five decimals for E4 and its intervals, two decimals for
  the E5 range. A numeral that is unchanged at that precision is not edited.
- R4 Each interval reading in Section 5.4 (raw excludes zero, corrected
  contains zero, reduction excludes zero, per-unit change at w = 40 contains
  zero) is restated as the recomputed intervals fall. A reading that changes
  is recorded as a claim-strength change and named for the independent
  closure.
- R5 The Section 4 sentence that names the post-result operations gains this
  recomputation, and the Section 5.4 interval sentence identifies the intervals
  as recomputed after the results from the stored unit outputs.
- R6 The P500 results are recorded in the run outputs and the audit records
  only; this plan does not integrate them into the manuscript.

## 9. Known provenance facts stated, not decided, here

The locked addendum names the 500 seeds 2000-2499 for Stage 4. The 2000
further units (seeds 5000-6999) were generated after the first Stage 4
analysis: `FINDINGS.md` records that the addendum's statistic on 500 units was
underpowered and that the same statistic was then run on 2500 units, and the
backup archive time stamps (stage4_raw 14:14, analysis script 14:15,
stage4b_raw 14:23, combined file 14:24 on 2026-08-27) agree. Whether the
manuscript must disclose this extension is a separate decision for the
author; this plan reports both samples and changes no disclosure.

## 10. Outputs

`results/analysis.json` (all values, controls, comparisons, the
recomputation binding `verified_artifacts` and `raw_input_digest`),
`results/intervals.csv`, `transcript.log` (stdout and stderr of the run),
`RUN_MANIFEST.json`, `commands.md`, `terminal_status.json`,
`RETROSPECTIVE_RECOMPUTE.json` (declaration in the central schema, kept in
this folder because the single canonical slot holds the verified Bernstein
declaration) and `SHA256SUMS.txt`.
