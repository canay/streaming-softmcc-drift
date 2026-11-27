Date/time: 2026-10-10 18:05 +03:00
Tool: not published
Model, if known: not published
Operation ID: OPTION-B-FINISH-20261010
Change ID: MCC-DRIFT-20261010-B3-ORDERED-EXPANSION
Status: FINAL_PROSPECTIVE (frozen by SHA-256 in the run folder before the first canonical execution)
Authority: internal record, not published

# Prospective protocol B3 (final): ordered-stream layer with more learners and datasets

## 1. Purpose

[Administrative approval and review references are omitted from this public copy.] The layer is widened
to nine ordered datasets and four probability-producing online learners with eligibility
and support rules fixed here; every stratum is reported, none is excluded after results.

## 2. Streams (source order, fixed before any run)

| Dataset | Source | n used | Positive class | Notes |
|---|---|---|---|---|
| Electricity | historical hash-recorded cache (2026-08-26 loader) | 45,312 | UP | as submitted |
| Ozone level | historical cache | 2,536 | ozone day | as submitted (sparse positives 2.9%) |
| INSECTS abrupt-balanced | historical cache | 52,848 | class code 2 | as submitted |
| INSECTS incremental-gradual-balanced | historical cache | 24,150 | class code 2 | as submitted |
| NOAA weather (Ditzler and Polikar) | vlosing/driftDatasets mirror, hash-recorded | 18,159 | rain | 8 features |
| Covertype | same mirror (covType.arff) | first 250,000 of 581,012 | cover type 2 vs rest | 54 features; cap pre-declared for cost |
| Airlines | same mirror (airlines.arff) | first 250,000 of 539,383 | Delay = 1 | 7 features; Airline/AirportFrom/AirportTo as ordinal codes (documented limitation) |
| Poker hand (lsn) | same mirror (poker-lsn.arff) | first 250,000 of 829,201 | class 0 (no hand) vs rest | 10 features |
| Spam (Katakis) | same mirror (spam.libsvm) | 9,324 | spam | 500 most frequent binary features within the first 2,000 records |

Acquisition receipts with URL, size and SHA-256: the cache's ACQUISITION_RECEIPT.json;
raw files stay outside the project and the public repository (data governance decision).

## 3. Learners (fixed)

All learners receive a 500-observation warm-up prefix (median imputation, standardization,
learner initialization) and are strictly predict-then-update afterwards, exactly as the
submitted study: (1) Gaussian naive Bayes (one warm-up pass); (2) averaged logistic SGD,
constant learning rate 0.001, ten warm-up passes; (3) averaged modified-Huber SGD, same
schedule (new); (4) online MLP, one hidden layer of 32 ReLU units, Adam, learning rate
0.001, ten warm-up epochs, one partial_fit per observation (new). All use scikit-learn
1.9.0 and seed 20260826. The two historical learners must reproduce the stored prequential
probabilities of the eight historical strata byte-for-byte (identity check); a mismatch
stops the run.

## 4. Estimators and anchors

The eleven fixed estimators (cumulative, windows 20-500, matched fading) and the five B1
estimators (ADWIN-SoftMCC delta 0.002/0.02/0.2, DDM-reset, PH-reset) on the same
prequential pairs; anchors every 500 observations from 500 with the future-500 SoftMCC
target; strict undefined-margin masking.

## 5. Pre-declared eligibility, support and endpoints

- Per-estimator eligibility (submitted rule): at least two and at least half of the
  declared anchors non-degenerate. Support label: `adequate` when the estimator has at
  least 10 valid anchors, otherwise `insufficient_support`; both labels are reported for
  every stratum and no stratum is dropped.
- Primary endpoint: across all eligible dataset-learner strata, the count of strata in
  which the fading matched memory at w = 100 has a lower mean future gap than the window at
  w = 100 on common valid anchors (kernel question), and the count in which the fading
  memory at w = 100 has a lower mean future gap than ADWIN delta 0.002 (adaptive question);
  both reported with the number of eligible strata, heterogeneity across learners and
  datasets, and no universal-winner claim. A paired contrast is eligible when its common
  valid anchors satisfy the per-estimator rule.
- Secondary: per-stratum mean future gaps of every estimator; direction counts for every
  local memory versus cumulative, every fixed memory versus every adaptive estimator;
  ADWIN width medians; alarm counts; undefined rates; positive rates.
- Decision labels: `kernel_heterogeneous` unless at least 75 percent of eligible strata
  agree in direction; `adaptive_heterogeneous` likewise; these labels replace any claim of
  general superiority in the manuscript.

## 6. Outputs

`studies/2026-10-10_local_option_b3_ordered_expansion/` with the frozen
protocol, `src/` (b3_data.py, b3_unit.py, b1b2_estimators.py, memsoftmcc_matched.py,
analyze_b3.py, durable_runner.py), `raw/units/<dataset>_<learner>.npz`, `units/*.json`,
`results/strata.csv`, `results/anchors.csv`, `results/paired_common_valid.csv`,
`results/analysis.json`, transcripts, hashes, freeze chain and contract; 36 units.

## 7. Scope limits

Binary tabular streams in distributed source order; the three capped streams use their
first 250,000 observations; ordinal encoding of airline and airport codes is a documented
simplification; the learners are standard online learners, not tuned; eligibility and
support rules were fixed before the run.
