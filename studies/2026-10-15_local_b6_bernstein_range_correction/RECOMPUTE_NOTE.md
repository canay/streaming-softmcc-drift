# Post-result recomputation note

Operation SOFTMCC-ROUND-B-APPLY-A-20261015; change MCC-DRIFT-20261015-B6-BERNSTEIN-RANGE.

This run is a retrospective recompute, not a prospective test. It corrects the ancillary empirical Bernstein comparison of studies/2026-10-10_local_option_b6_refined_bound_v3: the additive term now carries the range R_g of u_s = g^T z_s, and the two-sided use at total probability alpha/4 takes log(16/alpha). In the B6 design u_s is constant within each regime (-0.5 before, -0.9 after the change), so the window sample variance is deterministic; the closed form reproduced the stored simulated maxima of all 15 window cells to 1e-12 before any corrected value was computed. The corrected values were analytically predictable before the run; no decision rule depends on them. Reported refined and original bounds, coverage, Hessian constants and the placement decision are unchanged.
