Date/time: 2026-10-15 18:38 +03:00
Tool: not published
Model, if known: not published
Operation ID: SOFTMCC-ROUND-B-APPLY-A-20261015
Change ID: MCC-DRIFT-20261015-B3-SPAM-CAUSAL-VOCABULARY
Status: FINAL (frozen by SHA-256 in the run folder before the first canonical execution of the repaired units)
Authority: internal record, not published
Predecessor: MCC-DRIFT-20261010-B3-ORDERED-EXPANSION, protocol sha256 06def35faf3a7e28b07bb4aae981dfd732ef1a3e9f9a65a4eaa6e8d30c5a9290

# Repair protocol: Spam vocabulary ranked on the warm-up prefix

## 1. Trigger and boundary

An internal audit showed that the frozen B3 Spam loader ranks its
500-feature vocabulary on the first 2000 records while imputation, standardization and learner
warm-up end after 500 records, so the representation used information from records 501-2000 that a
strictly prequential pipeline would not have. No label after the warm-up enters the ranking. The author decided: rank the vocabulary on the warm-up prefix, recompute the four Spam strata and
the aggregates that contain them, keep every existing output, audit the Airlines dictionary
separately (no Airlines recompute), and send the result to an independent verification.

This repair is decided after the original results were known. It is not a new hypothesis test; it
removes a temporal-information defect from one of nine streams and reports whatever the corrected
analysis gives.

## 2. The only change

`b3_data.load_spam` keeps the 500 most frequent binary features within the first 500 records (the
learner warm-up prefix, `b3_unit.WARMUP`), ties broken by ascending feature index, column order by
ascending feature index. Every other element of the frozen B3 protocol is unchanged and its code is
byte-identical: the four learners, seed 20260826, the 500-observation warm-up with ten passes for the
SGD and perceptron learners and one for naive Bayes, strict predict-then-update afterwards, the eleven
fixed and five adaptive estimators, anchors every 500 observations with the future-500 SoftMCC
target, strict undefined-margin masking, the eligibility rule (at least two and at least half of the
declared anchors non-degenerate), the support label (at least ten valid anchors), the paired
common-valid-anchor rule and the 75 percent consistency rule.

## 3. Pre-freeze implementation evidence ([internal review file])

1. With the prefix set to 2000 the repaired loader reproduces the frozen Spam matrix and labels byte
   for byte, so the code change is isolated to the prefix.
2. With the frozen representation all four learners reproduce the stored probabilities of the frozen
   Spam units byte for byte in this environment, so every difference between the frozen and the
   repaired Spam units is attributable to the vocabulary.
3. The repaired vocabulary computed from the full file equals the one computed from a file holding
   only the first 500 records.
4. An independent parser reproduces the audit measurement: 393 of 500 features are shared between
   the first-500 and the first-2000 vocabularies, 107 differ in each direction.

## 4. Units and execution

Four units, `spam_<learner>` for gaussian_nb, sgd_logistic, sgd_modified_huber and mlp_online,
computed by the frozen `b3_unit.compute_unit` through the frozen checkpointed `durable_runner.py`,
dedicated interpreter Python 3.12.7 (NumPy 2.3.5, pandas 2.3.3, SciPy 1.18.0, scikit-learn 1.9.0),
one BLAS thread per worker, PYTHONHASHSEED=0. A controlled interruption after two units (exit 75)
followed by a resume is part of the canonical launch, as in the frozen B3 run.

## 5. Analysis

The 32 non-Spam unit records of the frozen B3 run are copied unchanged into
`combined/units/` after their SHA-256 values are verified against the frozen run's SHA256SUMS.txt;
the four repaired Spam unit records join them. The byte-identical frozen `analyze_b3.py` runs on
`combined/`, and the frozen amendment A1 orientation rule for the adaptive endpoint (stored pair
fad100 versus adwin0.002, reference_better meaning fading better) is applied to its output exactly as
in `results/analysis_amendment_a1.json` of the frozen run.

Reported regardless of direction: per-stratum summaries of the repaired Spam units; eligibility and
support counts; the kernel endpoint (fad100 versus win100) and the adaptive endpoint (fad100 versus
adwin0.002) with eligible strata, counts, agreement fraction and label; the local-versus-cumulative
counts and labels for all ten local memories; the counts for every adaptive estimator against every
fixed memory and cumulative memory; and a frozen-versus-repaired difference table for every count.

## 6. Decision rule (pre-declared)

The repaired 36-stratum analysis replaces the frozen one as the manuscript's ordered-layer evidence,
with the frozen run retained as superseded provenance. The manuscript reports the repaired counts and
the labels given by the unchanged 75 percent rule, including any change of label in either direction.
No threshold, learner, estimator, anchor, eligibility or support rule may change after the repaired
results are seen. A failure of any pre-freeze check, a unit that does not complete, or a frozen
non-Spam unit whose hash does not match stops the analysis.

## 7. Scope limits

Spam only; the other eight streams and their 32 units are not recomputed. The Airlines category
encoding is audited separately ([internal review file]) and
is not part of this run. The documented limitations of the frozen B3 protocol (untuned learners,
capped streams, ordinal airline and airport codes) are unchanged.
