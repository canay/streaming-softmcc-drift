Date/time: 2026-10-10 16:15 +03:00
Tool: not published
Model, if known: not published
Operation ID: B1B2-PROTOCOL-20261010
Change ID: MCC-DRIFT-20261010-B1B2-PROTOCOL (run lock: MCC-DRIFT-20261010-B2-SYNTHETIC)
Status: FINAL_PROSPECTIVE (frozen by SHA-256 in the run folder before the first canonical execution; supersedes PROTOCOL_B2_independent_drift_suite_DRAFT.md, which is retained unchanged)
Assessment: internal record, not published

# Prospective protocol B2 (final): independently seeded drift suite replacing the dependent 25-unit layer

## 1. Authorization and purpose

[Administrative approval and review references are omitted from this public copy.] Nothing below is selected from an
observed effect direction of the new units; every seed, endpoint, family and
decision rule is fixed before execution.

Corrections relative to the draft: (a) the draft's seed allocation was internally
contradictory (30 seeds per regime, 1000-1029 for every regime, each seed in one
regime) because the generator draws concept vectors and pre-drift observations from
one seeded stream; disjoint seed ranges per regime replace it. (b) The draft assigned
4000-4029 to the cache streams and the correction assigned the same range to the
stationary regime; cache seeds are moved to a reserved 5000 series. (c) The joint
concept-calibration probe receives its own seed series so that its 90 units are
independent.

## 2. Design

### 2.1 Generator and stream set

Generator: `make_synthetic` of `memsoftmcc_matched.py` (SHA-256
68490f4a6f6669e37acca132854ff3d04dcde046b69a78b2bb18b5276aff6d20), copied
byte-identically into the run folder and unchanged; n_pre = 3000, n_post = 3000,
gradual = 1000, period = 1000, d = 10; one `numpy.random.default_rng(seed)` per unit.

| Arm | Seeds | Units | t0 | Evaluation start | MATE positions | Target M* |
|---|---|---|---|---|---|---|
| abrupt | 1000-1029 (historical; byte-identical to the verified 2026-08-26 units) | 30 | 3000 | 3000 | 3001-4000 | batch over 3001-6000 |
| gradual | 2000-2029 (new) | 30 | 3000 | 4000 | 4001-5000 | batch over 4001-6000 |
| recurring | 3000-3029 (new) | 30 | 1000 | 5000 | 5001-6000 | batch over 5001-6000 |
| stationary | 4000-4029 (new) | 30 | 3000 | 3000 | 3001-4000 | batch over 3001-6000 |
| joint-under, g = 0.45, b0 = 0 | 6000-6029 (new) | 30 | 3000 | 3000 | 3001-4000 | batch over distorted 3001-6000 |
| joint-over, g = 2.20, b0 = 0 | 6100-6129 (new) | 30 | 3000 | 3000 | 3001-4000 | batch over distorted 3001-6000 |
| joint-shift, g = 1.00, b0 = 1.1 | 6200-6229 (new) | 30 | 3000 | 3000 | 3001-4000 | batch over distorted 3001-6000 |
| cache streams (credit-card, IoTID20) | 5000-5029 / 5100-5129, RESERVED | not run in this operation (depends on B5(a) and its own freeze) | | | | |

Evaluation start, MATE positions, targets, tail gap and trace SD (final 1000
positions) are exactly those computed by the historical `run_experiments.py`
(`iae1000`, `tail_gap`, `trace_sd`). The joint maps apply the historical monotone map
p' = sigmoid(g (logit p + b0)) to p[t0:] only (as in `joint_drift_calibration.py`),
now on the memory-matched abrupt generator and the matched memory grid; the target is
the batch SoftMCC of the distorted post-drift segment.

Independence and identity checks, executed before any estimator is evaluated and
recorded in the run folder: every seed appears in exactly one unit; no two units
share the concept vector w_a, the flip set or the first observation row; the 30
abrupt p/y arrays are byte-equal to the historical NPZ arrays; each unit's p and y
SHA-256 are recorded and are the identity reference for B1.

### 2.2 Estimators

Cumulative; windows w in {20, 40, 100, 200, 500}; matched fading lambda_w = (w-1)/(w+1)
(0.904762, 0.951220, 0.980198, 0.990050, 0.996008). Existing tracker code, unchanged.
No memory is called illustrative; every memory in the grid is reported.

### 2.3 Metric families

SoftMCC (soft counts); hard MCC at threshold 0.5 (indicator counts through the same
trackers); weighted AP (`sklearn.metrics.average_precision_score`): cumulative AP over
the prefix 1..t, windowed AP over the last w observations; AP has no fading form and is
reported for cumulative and windows only. AP is evaluated at positions k in
{10, 20, ..., 1000} after the evaluation start (100 positions) because it has no O(1)
update; SoftMCC and hard MCC use all 1000 positions; the different temporal sample is
disclosed. Strict undefined-margin masking for MCC families (`mcc_from_counts` returns
NaN at a zero margin); AP undefined when the evaluated set has one class; undefined
fractions are reported; no epsilon denominator anywhere.

## 3. Endpoints

- **Primary:** local-versus-cumulative MATE over the first 1000 positions after
  abrupt drift, SoftMCC family, seed-paired within each unit (cumulative minus local;
  positive favors local), for the ten local memories (five windows, five fadings):
  one family of ten contrasts, Holm-corrected.
- **Secondary (abrupt):** the same contrast per family: hard MCC (ten contrasts) and
  AP (five window contrasts); closure percentages; kernel-shape contrast (window
  minus fading MATE, five memories) in equivalence framing with TOST at +/- 0.005.
- **Secondary (other regimes):** the same local-versus-cumulative families for
  gradual and recurring (their own evaluation windows); tail gap and trace SD
  descriptive; stationary deviation from same-stream batch SoftMCC (|mean of the
  final 1000 trace positions minus batch SoftMCC of the whole 6000-observation
  stream|) and trace SD per estimator, replacing Table 6.
- **Joint concept-calibration probe (replaces Table 10):** per map, MATE, tail gap
  and trace SD per estimator; cumulative-minus-local seed-paired medians with BCa
  intervals; descriptive (Online Resource unless the author asks otherwise).

## 4. Analysis and decision rules (pre-declared)

- Estimand of every paired contrast: the seed-paired median of the within-unit
  difference over 30 units. BCa 95% intervals, 20,000 resamples; bootstrap seed
  20261009 + memory index (1..5 windows, 6..10 fadings) for the primary family;
  a recorded SHA-256-derived stable seed for every other contrast.
- Superiority rule (directional): BCa 95% lower bound > 0 in the declared direction
  AND Holm-adjusted two-sided Wilcoxon signed-rank p < 0.05 within the family. A
  significant effect in the opposite direction is persisted as `reverse`.
- Effect sizes: paired rank-biserial correlation; unpaired Cliff's delta between the
  local and cumulative MATE samples (descriptive); closure percentage
  1 - mean(local MATE)/mean(cumulative MATE) from unrounded means (historical definition).
- Equivalence (kernel shape): the 90% BCa interval of the seed-paired median
  (window minus fading) lies inside (-0.005, +0.005); reported per memory; a claim of
  equivalence at all five memories is an intersection-union statement and needs no
  adjustment; no "at least one memory" claim is made. Wilcoxon/Holm for the same
  family are reported beside the TOST and do not enter it.
- Pre-declared primary labels: `supported` if all ten contrasts meet the superiority
  rule; `partially_supported` if some do (listed per memory); `negative` if none;
  `reverse` if any contrast is significant in the opposite direction. Secondary
  families carry their own labels and never upgrade the primary label.
- Disclosure: the abrupt streams and estimators are those of the submitted Table 3,
  so the kernel-shape medians are expected to reproduce Table 3 exactly; that part is
  a reproduction check with a margin chosen in knowledge of those point estimates.
  The local-versus-cumulative direction is anticipated from the published trace
  figure; the inferential content on independent units is new.

## 5. Outputs and provenance

`studies/2026-10-10_local_option_b2_synthetic/` with `PROTOCOL_FROZEN.md`
(this file, byte-identical), `config.json` (every job, immutable input hashes),
`src/` (frozen code snapshot with hashes), `raw/units/<unit>.npz` (p, y, traces for
all estimators and families, metadata), `units/<unit>.json` (per-unit endpoint rows),
`checkpoints/`, `attempts/<attempt>/heartbeats`, `transcript.log` (captured by the
runner, not reconstructed), `results/independence_checks.json`,
`results/units.csv`, `results/analysis.json`, `results/*.csv`, `SHA256SUMS.txt`,
freeze lineage, `RUN_MANIFEST.json`, `terminal_status.json`. Manuscript targets (B7,
later): one main table (cumulative versus local per family with intervals), one
multi-panel trace figure; figure generation is not part of this run.

## 6. Preconditions and implementation checks

Dedicated interpreter Python 3.12.7 / NumPy 2.3.5 / pandas 2.3.3 / SciPy 1.18.0 /
scikit-learn 1.9.0 verified at launch; core module hash 68490f4a... verified;
independence and identity checks of 2.1; hard-MCC tracker reductions (cumulative
tracker equals batch hard MCC at sampled positions; window tracker equals batch hard
MCC over the last w observations); windowed AP equals `average_precision_score` on the
explicit window; durability smoke (two units, controlled interruption, resume skips
the verified units, third unit completes, hashes equal to a clean reference;
heartbeat advancement observed); protocol lock recorded; experiment_freeze prelaunch
PASS; durability plan-check with a measured resource snapshot; registry row before
execution. Any failure stops the launch and is recorded. A smoke run precedes the
canonical run and is excluded from evidence.

## 7. Scope limits

Binary tabular synthetic streams of the memory-matched generator; the cache-stream
arm is not run here and keeps its reserved seeds; no manuscript claim is derived from
descriptive secondary tables; every outcome is retained.
