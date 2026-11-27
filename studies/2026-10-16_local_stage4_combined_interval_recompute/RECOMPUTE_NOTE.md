# Post-result recomputation note

Operation SOFTMCC-ROUND-B-INTERVAL-RECOMPUTE-20261016; change MCC-DRIFT-20261016-STAGE4-COMBINED-INTERVALS.

This run is a retrospective recompute, not a prospective test. No producer of
`stage4_combined_k5.json` exists in the project tree, the two backup archives,
the local session transcripts or the Syncthing version store
([internal review file]). The plan
`RETROSPECTIVE_ANALYSIS_PLAN.md` was hash-locked before any value existed.

Positive controls passed before any reported value: the verbatim `bca` reproduced
all 45 fields of `stage4_summary.json` with maximum difference 0.0, the
2500-unit point estimates equal the archived ones with maximum difference
0.0, the B5c stdout lines of the unchanged script were reproduced, and the
generalized engine equals `bca` for the mean. The independent SciPy BCa check
passed for every interval (largest endpoint difference
0.0251 of the interval width).

Primary results on the 2500 units (95% BCa, 20,000 unit-level resamples, seed 20260827):

- w=20: raw bias -0.006608 [-0.007979, -0.005207]; corrected +0.000646 [-0.000734, +0.002056]; reduction |E2|-|E1| -0.005962 [-0.007263, -0.003154]; per-unit change -0.000357 [-0.000633, -0.000074].
- w=40: raw bias -0.002935 [-0.003884, -0.001969]; corrected +0.000372 [-0.000582, +0.001339]; reduction -0.002563 [-0.003309, -0.000631]; per-unit change -0.000061 [-0.000187, +0.000070].
- Trace SD ratio over the five memories: 1.0002 to 1.0052.

Comparison with the archived reduction intervals: point estimates EXACT; lower
endpoints within 9.5e-07 (w=20) and 1.2e-08 (w=40); upper endpoints differ
by 5.4e-05 (w=20) and 2.0e-05 (w=40). Over five resampling seeds the
upper endpoint spans -0.003231 to -0.003153 at w=20 and
-0.000661 to -0.000631 at w=40, and both archived upper endpoints lie inside
these ranges, so the archived intervals are reproduced up to Monte Carlo error. At
the manuscript's four decimals one numeral changes under rule R3: the w=40 upper
endpoint of the reduction, -0.0007 to -0.0006. Every interval reading of Section 5.4
is unchanged.

Secondary sample (the 500 units named by the locked addendum): reduction
-0.005718 [-0.007296, +0.000322] at w=20 and -0.002336 [-0.003323, +0.001848] at w=40; both
intervals include zero. The reduction is therefore not established on the locked
sample, and the 2500-unit result rests on 2000 units added after that analysis
(FINDINGS.md process note; backup time stamps). This plan reports it and changes
no disclosure; the disclosure is a separate author decision.
