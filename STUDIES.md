# Study layers and reproduction

The saved results are organized by their original study identifiers. These
identifiers describe provenance, not independent samples to pool across studies.
Run all commands from the repository root unless a command changes directory.

| Layer | Saved evidence | Replication units |
|---|---|---|
| Earlier tail-gap diagnostics | `results/` | Synthetic drift, constructed cache shifts, stability and joint concept-calibration controls |
| `studies/2026-08-26_local_kais_memory_matched/` | `raw/*.csv` contains replication-unit metrics; `evidence/` contains summaries | 30 seeds per synthetic regime; eight ordered dataset-learner units, with eligibility applied before the 33 reported contrasts |
| `studies/2026-08-27_local_finite_ess_bias/` | `evidence/stage*.json` contains replication-unit summaries | 500 initial stationary units; 800 imbalance conditions; 2500 correction units, including the initial 500; eight fixed ordered pools with 20 permutations each |
| `studies/2026-09-04_vps_dependence/` | Complete `results/analysis.json` | 384 blocks, 49152 trajectories, 120 kernel-specific conditions |
| `studies/2026-09-05_vps_support_covariance/` | Complete `results/analysis.json` | 192 blocks, 12288 trajectories, 1320 score rows and 600 interval rows |
| `studies/2026-10-10_local_option_b2_synthetic/` | `units/*.json` (one record per stream) and `results/` | 210 streams, 30 in each of seven arms: abrupt, gradual, recurring, stationary and three joint concept-calibration arms |
| `studies/2026-10-10_local_option_b1_adaptive/` | `units/*.json` and `results/` | 120 synthetic streams of the synthetic suite and the 8 ordered strata of the August study |
| `studies/2026-10-10_local_option_b3_ordered_expansion/` | `units/*.json` (one record per stratum) and `results/` | 36 strata, nine ordered datasets by four online learners |
| `studies/2026-10-15_local_b3_spam_causal_vocabulary/` | four repaired Spam units; the combined analysis in `combined/results/` | 4 repaired strata; the combined analysis covers all 36 |
| `studies/2026-10-10_local_option_b4_working_uq/` | `units/*.json` (one record per block) and `results/` | 96 blocks of 64 retain-refresh trajectories, 6144 in total |
| `studies/2026-10-10_local_option_b6_refined_bound_v3/` | `results/`: interval constants, bound table and simulation summary | 400 independent replicates per cell |
| `studies/2026-10-15_local_b6_bernstein_range_correction/` | `results/` | Retrospective recompute of the empirical Bernstein comparison from stored results |
| `studies/2026-10-16_local_stage4_combined_interval_recompute/` | `results/` | Retrospective recompute of the 2500-unit Stage 4 intervals from stored unit outputs |
| `studies/2026-10-16_local_stage4_correction_confirmation/` | `raw/blocks/*.json`, `units/` receipts and `results/` | 5000 new stationary units in 100 blocks of 50 |

The historical implementation in `code/streaming_mcc.py` uses an epsilon-
regularized denominator. The later studies use explicit undefined-value masks.
The historical layer is descriptive and must not be pooled with the later
layers as a single admissibility analysis. Kernel comparisons, oracle controls,
negative findings and excluded ordered-stream strata remain in the saved output.

## Inspect saved results without running experiments

```text
python verify_saved_results.py
```

This read-only command checks the five paired tracking-error medians and their
sign counts, ordered-stream directions, a finite-bias summary, both September
primary endpoints, the nonuniform correction results, the September configuration
bindings, the October unit counts and Stage 4 block receipts, the synthetic
primary family and kernel-equivalence labels, the ordered-layer adaptive count
and the shipped-file checksums. It does not download data, simulate
trajectories, train learners or write results. It is a bounded consistency check,
not a claim that all original computations were rerun.

## Environments

Use a separate environment for each stack. The repository-root requirements
belong to the earlier diagnostics. The memory-matched run recorded Python
3.12.7, NumPy 2.3.5, pandas 2.3.3, SciPy 1.18.0 and scikit-learn 1.9.0 on
Windows; the finite-bias extension reused that frozen numerical implementation.
The September programs used Python 3.12.3 and NumPy 2.4.6 on Linux aarch64,
with one worker and one numerical thread. They use Linux `resource` and alarm
facilities; run them on Linux rather than assuming native Windows compatibility.
Set `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for
the September runs. Platform and library differences can affect floating-point
results. Execution timestamps and timing arrays are not reproducible byte for byte.

## Reproduce the memory-matched and finite-bias studies

```text
python studies/2026-08-26_local_kais_memory_matched/src/run_experiments.py
python studies/2026-08-26_local_kais_memory_matched/src/verify_theory.py
python studies/2026-08-26_local_kais_memory_matched/src/analyze_results.py
```

The full matched run downloads the documented ordered benchmarks into a private
cache. Set `SOFTMCC_DATA_CACHE` to a directory outside the repository. Its first
120 units are synthetic; `--max-units 120` runs only that portion. Full analysis
and ordered-pool permutation require the complete ordered outputs. Keep a copy
of the shipped snapshots before running the producers, which write their own
results under the study directory.

```text
python studies/2026-08-27_local_finite_ess_bias/src/run_bias_probe.py --stage 1
python studies/2026-08-27_local_finite_ess_bias/src/run_bias_probe.py --stage 2
python studies/2026-08-27_local_finite_ess_bias/src/stage3_theory.py
python studies/2026-08-27_local_finite_ess_bias/src/run_stages_45.py --stage 4
python studies/2026-08-27_local_finite_ess_bias/src/run_stages_45.py --stage 4 --seed-lo 5000 --seed-hi 7000 --tag b
python studies/2026-08-27_local_finite_ess_bias/src/run_stages_45.py --stage 5
python studies/2026-08-27_local_finite_ess_bias/src/analyze_stage1.py
python studies/2026-08-27_local_finite_ess_bias/src/analyze_stage2.py
python studies/2026-08-27_local_finite_ess_bias/src/analyze_stage4.py
```

The `protocols/` files preserve prospective choices, with public-safe path
substitutions. The correction extension reuses the initial 500 seeds; do not
count them twice as independent evidence. Permuting a fixed empirical pool is
sampling without replacement, not IID sampling. The original finite-bias CLI
transcript was unavailable; it was not reconstructed. Original artifact hashes
and later independent provenance checks provide the recorded evidence boundary.

## Reproduce the September studies on Linux

```text
python studies/2026-09-04_vps_dependence/probe.py run
python studies/2026-09-04_vps_dependence/probe.py analyze
cd studies/2026-09-05_vps_support_covariance
python run_support.py run --output results
python analyze.py
```

Run the full frozen configurations for the reported cardinalities. Smoke and
interruption options test infrastructure and must not be used as manuscript
evidence. The support study imports the adjacent predecessor code but uses its
own seeds and configuration. The original generated-trajectory identities are
listed separately from the shipped-file manifest; those sample-level NPZ files
are intentionally not distributed in this update. Reproduction generates new
receipts bound to the included public adapters. `PUBLIC_COPY_PROVENANCE.json`
records the original and adapted code hashes. Adaptations change paths, not
scientific function bodies or frozen configuration values.

The observed coverage increase remains below nominal coverage. Exact covariance
can produce unstable empirical-Hessian corrections, and the support guard does
not uniformly improve RMSE. These are part of the results, not failed runs to omit.

## October layers

Each October run folder under `studies/` holds a public-safe copy of its frozen
protocol (`PROTOCOL_FROZEN.md`), the frozen configuration and freeze contract, the
environment record, the code under `src/`, one record per replication unit under
`units/` and the aggregate results under `results/`. The two recomputes hold a
recomputation note, and the Stage 4 recompute its locked analysis plan, instead
of a prospective protocol and freeze contract. The Stage 4 confirmation keeps
the rows of its 5000 units in 100 seed blocks under `raw/blocks/`, each bound by
the SHA-256 in its `units/` receipt. `execution_provenance.json` in each folder
summarizes the run status, the environment and what is not shipped.
Sample-level trajectory NPZs, checkpoints, heartbeats, attempt records and
transcripts stay with the original runs; the unit records carry the SHA-256 of
the trajectory files they summarize.

The synthetic, adaptive, ordered, working-uncertainty and refined-bound runs
used Python 3.12.7, NumPy 2.3.5, pandas 2.3.3, SciPy 1.18.0 and scikit-learn
1.9.0 on Windows 11, with SymPy 1.14 and mpmath 1.3 for the interval constants of
the refined bound. The runners fix one numerical thread. A run is repeated from
the repository root with its runner and its analysis entry point, for example:

```text
python studies/2026-10-10_local_option_b2_synthetic/src/durable_runner.py --run studies/2026-10-10_local_option_b2_synthetic
python studies/2026-10-10_local_option_b2_synthetic/src/analyze_b2.py --run studies/2026-10-10_local_option_b2_synthetic
```

The producers write into the run folder they are given, so run them on a copy.
The adaptive analysis also reads the synthetic run
(`analyze_b1.py --run <adaptive run> --b2-run <synthetic run>`). The ordered
layer reads two private caches; set `HIST_CACHE` and `NEW_CACHE` in its
`src/b3_data.py` to the folders described in `docs/DATA_SOURCES.md`. The Stage 4
recompute and the Stage 4 confirmation analysis verify their locked plan with an
internal protocol-lock tool that is not distributed, and the recompute names its
project root explicitly; adapt those lines before running them.

The Spam stream of the ordered layer was repaired after the original run. Its
500-feature vocabulary is now ranked on the 500-record warm-up prefix instead of
the first 2,000 records. The original run keeps its four Spam units and its
analysis, and `2026-10-15_local_b3_spam_causal_vocabulary/` holds the four
repaired units and, under `combined/results/`, the 36-stratum analysis produced
by `analysis_scripts/spam_repair/combine_and_analyze_spam.py`.
`analysis_scripts/optionb_b3_amendment.py` recounts the pre-declared adaptive
endpoint of the ordered layer from its paired outputs (analysis amendment A1).
The folders `2026-10-10_local_option_b6_refined_bound/` and
`2026-10-10_local_option_b6_refined_bound_v2/` are two aborted attempts that
stopped in stage A (symbolic verification) before any simulation; `_v3` is the
completed run.

## Data and release boundaries

Raw third-party datasets, prepared private caches, sample-level trajectory NPZ
files from the new studies, manuscript sources, publisher PDFs and internal
review records are excluded. Replication-unit metric CSVs and JSON summaries
are derived results, not raw feature matrices. The earlier released trace NPZs
contain aggregate monitoring curves and are retained. See
[`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) for source access and the unresolved
original IoTID20 cache selection. Original artifact hashes identify analyzed
snapshots; they do not promise that an unavailable cache-selection procedure or
runtime timing metadata can be reconstructed.
