"""B6 stage A (system Python, sympy + mpmath): symbolic verification of the closed-form
gradient and Hessian of F(a,b,c) = (c-ab)/sqrt(a(1-a)b(1-b)) and rigorous interval
enclosures of the Hessian spectral norm over the boxes of the B6 design.
Writes results/hessian_bounds.json. Operation OPTION-B-FINISH-20261010."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import mpmath
import sympy as sp

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RUN = HERE.parent

DELTA = 0.10
ALPHA = 0.05
WINDOWS = (20, 40, 100, 200, 500)
TAU = 3000
THETA0 = (0.5, 0.5, 0.375)
THETA1 = (0.5, 0.5, 0.275)
SUBDIVISIONS = 12


def symbolic():
    a, b, c = sp.symbols("a b c", positive=True)
    F = (c - a * b) / sp.sqrt(a * (1 - a) * b * (1 - b))
    grad = [sp.simplify(sp.diff(F, v)) for v in (a, b, c)]
    hess = [[sp.simplify(sp.diff(F, u, v)) for v in (a, b, c)] for u in (a, b, c)]
    # closed form used by the project (probe.py / verify_theory.py), re-derived here
    A, B = a * (1 - a), b * (1 - b)
    g, n = 1 / sp.sqrt(A * B), c - a * b
    ra, rb = (2 * a - 1) / (2 * A), (2 * b - 1) / (2 * B)
    da, db = sp.Rational(1, 2) / a**2 + sp.Rational(1, 2) / (1 - a) ** 2, sp.Rational(1, 2) / b**2 + sp.Rational(1, 2) / (1 - b) ** 2
    closed = [[g * (n * (ra**2 + da) - 2 * b * ra), g * (n * ra * rb - b * rb - a * ra - 1), g * ra],
              [g * (n * ra * rb - b * rb - a * ra - 1), g * (n * (rb**2 + db) - 2 * a * rb), g * rb],
              [g * ra, g * rb, 0]]
    closed_grad = [(-b + n * (2 * a - 1) / (2 * A)) * g, (-a + n * (2 * b - 1) / (2 * B)) * g, g]
    # numeric equality of symbolic and closed-form derivatives at 500 random interior points
    import random
    rnd = random.Random(20261010)
    hess_fn = sp.lambdify((a, b, c), hess, "mpmath")
    closed_fn = sp.lambdify((a, b, c), closed, "mpmath")
    grad_fn = sp.lambdify((a, b, c), grad, "mpmath")
    cgrad_fn = sp.lambdify((a, b, c), closed_grad, "mpmath")
    mpmath.mp.prec = 100
    worst_h = worst_g = mpmath.mpf(0)
    for _ in range(500):
        av, bv = rnd.uniform(0.05, 0.95), rnd.uniform(0.05, 0.95)
        lo, hi = max(0.0, av + bv - 1.0), min(av, bv)
        cv = rnd.uniform(lo + 1e-9, hi - 1e-9)
        av, bv, cv = mpmath.mpf(av), mpmath.mpf(bv), mpmath.mpf(cv)
        hs, hc = hess_fn(av, bv, cv), closed_fn(av, bv, cv)
        gs, gc = grad_fn(av, bv, cv), cgrad_fn(av, bv, cv)
        for i in range(3):
            worst_g = max(worst_g, abs(mpmath.mpf(gs[i]) - mpmath.mpf(gc[i])))
            for j in range(3):
                worst_h = max(worst_h, abs(mpmath.mpf(hs[i][j]) - mpmath.mpf(hc[i][j])))
    hess_ok = worst_h < mpmath.mpf(10) ** -20
    grad_ok = worst_g < mpmath.mpf(10) ** -20
    return (a, b, c), F, closed_grad, closed, hess_ok, grad_ok


def interval_hessian_sup(box, subdivisions=SUBDIVISIONS):
    """Upper bound of the Frobenius norm of the Hessian over the box by interval arithmetic
    on the closed-form entries, maximized over a grid of sub-boxes (each enclosure is valid
    for its sub-box, so the maximum over all sub-boxes encloses the supremum over the box)."""
    iv = mpmath.iv
    iv.prec = 80
    (a_lo, a_hi), (b_lo, b_hi), (c_lo, c_hi) = box
    edges = lambda lo, hi: [lo + (hi - lo) * i / subdivisions for i in range(subdivisions + 1)]
    ea, eb, ec = edges(a_lo, a_hi), edges(b_lo, b_hi), edges(c_lo, c_hi)
    worst = mpmath.mpf(0)
    worst_cell = None
    for i, j, k in itertools.product(range(subdivisions), repeat=3):
        a = iv.mpf([ea[i], ea[i + 1]])
        b = iv.mpf([eb[j], eb[j + 1]])
        c = iv.mpf([ec[k], ec[k + 1]])
        A, B = a * (1 - a), b * (1 - b)
        g = 1 / iv.sqrt(A * B)
        n = c - a * b
        ra, rb = (2 * a - 1) / (2 * A), (2 * b - 1) / (2 * B)
        da = 1 / (2 * a**2) + 1 / (2 * (1 - a) ** 2)
        db = 1 / (2 * b**2) + 1 / (2 * (1 - b) ** 2)
        h00 = g * (n * (ra**2 + da) - 2 * b * ra)
        h11 = g * (n * (rb**2 + db) - 2 * a * rb)
        h01 = g * (n * ra * rb - b * rb - a * ra - 1)
        h02 = g * ra
        h12 = g * rb
        sup_abs = lambda x: max(abs(x.a), abs(x.b))  # zero-width interval endpoints (ivmpf)
        frob_sq = sup_abs(h00) ** 2 + sup_abs(h11) ** 2 + 2 * sup_abs(h01) ** 2 + 2 * sup_abs(h02) ** 2 + 2 * sup_abs(h12) ** 2
        frob = mpmath.mpf(iv.sqrt(frob_sq).b)  # upper endpoint of the interval square root (rigorous)
        if frob > worst:
            worst, worst_cell = frob, (float(ea[i]), float(eb[j]), float(ec[k]))
    return float(worst), worst_cell


def old_mass(kernel, w, k):
    if kernel == "window":
        return max(1.0 - k / w, 0.0)
    lam = (w - 1.0) / (w + 1.0)
    return (lam**k) * (1.0 - lam**TAU) / (1.0 - lam ** (TAU + k))


def ess(kernel, w, k):
    if kernel == "window":
        return float(w)
    lam = (w - 1.0) / (w + 1.0)
    t = TAU + k
    return ((1.0 + lam) / (1.0 - lam)) * ((1.0 - lam**t) / (1.0 + lam**t))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(RUN / "results" / "hessian_bounds.json"))
    args = parser.parse_args()
    syms, F, grad_closed, hess_closed, hess_ok, grad_ok = symbolic()
    assert hess_ok and grad_ok, "closed-form derivatives do not match the symbolic derivatives"
    a, b, c = syms
    grad_fn = sp.lambdify((a, b, c), grad_closed, "math")
    F_fn = sp.lambdify((a, b, c), F, "math")
    # finite-difference check of the closed forms at theta_1
    h = 1e-6
    fd_grad = [(F_fn(*[t + (h if i == j else 0) for j, t in enumerate(THETA1)]) - F_fn(*[t - (h if i == j else 0) for j, t in enumerate(THETA1)])) / (2 * h) for i in range(3)]
    g1 = [float(x) for x in grad_fn(*THETA1)]
    assert max(abs(x - y) for x, y in zip(fd_grad, g1)) < 1e-6, (fd_grad, g1)
    S = [0.0, g1[0], g1[1], g1[0] + g1[1] + g1[2]]
    R_g = max(S) - min(S)
    rows = []
    for w in WINDOWS:
        for k in sorted({max(1, w // 2), w, 2 * w}):
            for kernel in ("window", "fading"):
                q = old_mass(kernel, w, k)
                e = ess(kernel, w, k)
                eps = math.sqrt(math.log(8.0 / ALPHA) / (2.0 * e))
                bar = [q * t0 + (1 - q) * t1 for t0, t1 in zip(THETA0, THETA1)]
                box = []
                for i in range(3):
                    lo, hi = min(bar[i], THETA1[i]) - eps, max(bar[i], THETA1[i]) + eps
                    if i < 2:
                        lo, hi = max(lo, DELTA), min(hi, 1 - DELTA)
                    box.append((lo, hi))
                H, cell = interval_hessian_sup(box)
                rows.append({"w": w, "k": k, "kernel": kernel, "q_k": q, "ess": e, "eps": eps, "box": box,
                             "hessian_frobenius_sup": H, "worst_subbox_origin": cell})
    out = {"theta0": THETA0, "theta1": THETA1, "delta": DELTA, "alpha": ALPHA, "tau": TAU, "subdivisions": SUBDIVISIONS,
           "symbolic_hessian_matches_closed_form": hess_ok, "symbolic_gradient_matches_closed_form": grad_ok,
           "gradient_at_theta1": g1, "finite_difference_gradient_at_theta1": fd_grad, "F_theta1": F_fn(*THETA1), "F_theta0": F_fn(*THETA0),
           "R_g": R_g, "support_values_S": S, "C_delta_original": 3.0 / (2 * DELTA * (1 - DELTA)),
           "interval_library": f"mpmath {mpmath.__version__} iv, precision 80 bits", "sympy": sp.__version__, "cells": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "cells"}, indent=2))
    print("cells:", len(rows), "max H:", max(r["hessian_frobenius_sup"] for r in rows), "min H:", min(r["hessian_frobenius_sup"] for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
