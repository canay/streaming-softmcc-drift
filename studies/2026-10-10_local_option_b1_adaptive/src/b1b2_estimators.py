"""New estimators and helpers for the B1/B2 runs.

Operation B1B2-PROTOCOL-20261010. Everything here is specified in the FINAL
protocols (B2 section 2-3, B1 section 4) and in ASSESSMENT_B1B2.md; the memory rules are
new, the count code is the frozen MemSoftMCC core (memsoftmcc_matched.py, unchanged).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from memsoftmcc_matched import (  # noqa: F401  (re-exported for the unit scripts)
    WINDOWS, Cumulative, Fading, Window, contribution, hard_mcc, matched_lambda,
    mcc_from_counts, run_traces, soft_mcc, weighted_ap,
)

ADWIN_DELTAS = (0.002, 0.02, 0.2)
ADWIN_MAX_BUCKETS = 5
DDM_WARM = 30
DDM_WARNING = 2.0
DDM_DRIFT = 3.0
PH_MIN_INSTANCES = 30
PH_DELTA = 0.005
PH_THRESHOLD = 50.0
PH_ALPHA = 0.9999
JOINT_MAPS = {
    "joint_under": {"g": 0.45, "b0": 0.0},
    "joint_over": {"g": 2.20, "b0": 0.0},
    "joint_shift": {"g": 1.00, "b0": 1.1},
}
LOGIT_EPS = 1e-9


# --------------------------------------------------------------------------- helpers
def soft_correctness(p: float, y: float) -> float:
    """s_t = p y + (1-p)(1-y), the univariate ADWIN / Page-Hinkley input."""
    p, y = float(p), float(y)
    return p * y + (1.0 - p) * (1.0 - y)


def hard_error(p: float, y: float) -> float:
    """e_t = 1{(p >= 0.5) != y}, the DDM input."""
    return 1.0 if ((float(p) >= 0.5) != (float(y) >= 0.5)) else 0.0


def apply_calibration_map(p, t0: int, g: float, b0: float):
    """Historical monotone map p' = sigmoid(g (logit p + b0)) on p[t0:] only."""
    p = np.asarray(p, dtype=float).copy()
    q = np.clip(p[t0:], LOGIT_EPS, 1.0 - LOGIT_EPS)
    z = np.log(q / (1.0 - q))
    p[t0:] = 1.0 / (1.0 + np.exp(-(g * (z + b0))))
    return p


def hard_probabilities(p):
    return (np.asarray(p, dtype=float) >= 0.5).astype(float)


def ap_positions(eval_start: int, horizon: int = 1000, step: int = 10):
    """Prefix lengths at which AP is evaluated: eval_start + k, k = step, 2 step, ..., horizon."""
    return [int(eval_start + k) for k in range(step, horizon + 1, step)]


def ap_cumulative(p, y, t: int) -> float:
    return weighted_ap(np.asarray(y[:t], dtype=int), np.asarray(p[:t], dtype=float))


def ap_window(p, y, t: int, w: int) -> float:
    start = max(0, t - int(w))
    return weighted_ap(np.asarray(y[start:t], dtype=int), np.asarray(p[start:t], dtype=float))


# --------------------------------------------------------------------------- ADWIN2
class _Bucket:
    __slots__ = ("n", "s", "m2", "c")

    def __init__(self, n: int, s: float, m2: float, c):
        self.n = int(n)
        self.s = float(s)
        self.m2 = float(m2)
        self.c = np.asarray(c, dtype=float)


def _merge(old: _Bucket, new: _Bucket) -> _Bucket:
    """Chan's parallel merge of (count, sum, centered second moment); counts add."""
    n = old.n + new.n
    d = new.s / new.n - old.s / old.n
    m2 = old.m2 + new.m2 + d * d * old.n * new.n / n
    return _Bucket(n, old.s + new.s, m2, old.c + new.c)


def eps_cut(delta: float, n0: int, n1: int, variance: float, n: int) -> float:
    """Bifet and Gavalda (2007) eq. 3.1 with delta' = delta / ln(n)."""
    m = 1.0 / (1.0 / n0 + 1.0 / n1)
    d_prime = delta / math.log(n)
    log_term = math.log(2.0 / d_prime)
    return math.sqrt(2.0 / m * variance * log_term) + 2.0 / (3.0 * m) * log_term


class ADWIN2:
    """Exponential-histogram ADWIN2: M buckets per capacity row, bucket-boundary cuts,
    variance-sensitive eps_cut, check at every observation (clock 1), no grace period,
    minimum subwindow 1. Rows: rows[i] holds buckets of capacity 2**i, oldest at the left;
    row 0 holds the newest observations."""

    def __init__(self, delta: float, max_buckets: int = ADWIN_MAX_BUCKETS):
        self.delta = float(delta)
        self.max_buckets = int(max_buckets)
        self.rows: list[deque] = []
        self.width = 0
        self.t = 0
        self.n_cuts = 0
        self.last_cut_t = -1

    # ---- structure
    def buckets_oldest_first(self):
        for i in range(len(self.rows) - 1, -1, -1):
            for bucket in self.rows[i]:
                yield bucket

    def _insert(self, x: float, c) -> None:
        if not self.rows:
            self.rows.append(deque())
        self.rows[0].append(_Bucket(1, x, 0.0, c))
        self.width += 1
        i = 0
        while len(self.rows[i]) > self.max_buckets:
            old = self.rows[i].popleft()
            new = self.rows[i].popleft()
            if i + 1 == len(self.rows):
                self.rows.append(deque())
            self.rows[i + 1].append(_merge(old, new))
            i += 1

    def _delete_oldest(self) -> _Bucket:
        i = len(self.rows) - 1
        while i >= 0 and not self.rows[i]:
            i -= 1
        bucket = self.rows[i].popleft()
        self.width -= bucket.n
        while self.rows and not self.rows[-1]:
            self.rows.pop()
        return bucket

    # ---- statistics
    def window_stats(self):
        """(n, sum, centered second moment) of the whole window by ordered Chan merges."""
        n, s, m2 = 0, 0.0, 0.0
        for bucket in self.buckets_oldest_first():
            if n == 0:
                n, s, m2 = bucket.n, bucket.s, bucket.m2
            else:
                d = bucket.s / bucket.n - s / n
                m2 = m2 + bucket.m2 + d * d * n * bucket.n / (n + bucket.n)
                n += bucket.n
                s += bucket.s
        return n, s, m2

    def counts(self):
        total = np.zeros(4, dtype=float)
        for bucket in self.buckets_oldest_first():
            total += bucket.c
        return total

    # ---- cut rule
    def _check(self) -> list:
        dropped = []
        while self.width >= 2:
            n, total, m2 = self.window_stats()
            variance = m2 / n
            n0, s0, cut = 0, 0.0, False
            for bucket in self.buckets_oldest_first():
                n0 += bucket.n
                s0 += bucket.s
                n1 = n - n0
                if n1 <= 0:
                    break
                diff = abs(s0 / n0 - (total - s0) / n1)
                if diff >= eps_cut(self.delta, n0, n1, variance, n):
                    cut = True
                    break
            if not cut:
                break
            dropped.append(self._delete_oldest())
            self.n_cuts += 1
        return dropped

    def update(self, x: float, c) -> list:
        self.t += 1
        self._insert(float(x), c)
        dropped = self._check()
        if dropped:
            self.last_cut_t = self.t
        return dropped


class ADWIN2Explicit:
    """Same-algorithm reference: every retained observation is kept explicitly, the bucket
    partition is maintained as a size list (oldest first), means and variances are
    recomputed from raw values with numpy, and the same boundary rule is applied."""

    def __init__(self, delta: float, max_buckets: int = ADWIN_MAX_BUCKETS):
        self.delta = float(delta)
        self.max_buckets = int(max_buckets)
        self.values: list[float] = []
        self.cvecs: list[np.ndarray] = []
        self.sizes: list[int] = []
        self.t = 0
        self.n_cuts = 0

    @property
    def width(self) -> int:
        return len(self.values)

    def _compress(self) -> None:
        """Merge the two oldest buckets of an overflowing capacity level into the next level.
        Sizes are non-increasing from oldest to newest, so same-size buckets are contiguous
        and the two oldest of a level are adjacent at the start of its block."""
        size = 1
        while True:
            idx = [k for k, s in enumerate(self.sizes) if s == size]
            if len(idx) <= self.max_buckets:
                break
            j = idx[0]
            assert self.sizes[j + 1] == size
            self.sizes[j:j + 2] = [2 * size]
            size *= 2

    def counts(self):
        if not self.cvecs:
            return np.zeros(4, dtype=float)
        return np.sum(np.vstack(self.cvecs), axis=0)

    def update(self, x: float, c) -> int:
        self.t += 1
        self.values.append(float(x))
        self.cvecs.append(np.asarray(c, dtype=float))
        self.sizes.append(1)
        self._compress()
        dropped = 0
        while len(self.values) >= 2:
            vals = np.asarray(self.values, dtype=float)
            n = len(vals)
            variance = float(vals.var())
            cut = False
            k = 0
            for size in self.sizes:
                k += size
                if k >= n:
                    break
                diff = abs(float(vals[:k].mean()) - float(vals[k:].mean()))
                if diff >= eps_cut(self.delta, k, n - k, variance, n):
                    cut = True
                    break
            if not cut:
                break
            drop = self.sizes.pop(0)
            del self.values[:drop]
            del self.cvecs[:drop]
            self.n_cuts += 1
            dropped += 1
        return dropped


class AdwinSoftMCC:
    """MemSoftMCC whose memory is the retained ADWIN2 window on s_t; the four soft counts
    are kept per bucket and summed over the retained buckets."""

    def __init__(self, delta: float, max_buckets: int = ADWIN_MAX_BUCKETS):
        self.adwin = ADWIN2(delta, max_buckets)

    def update(self, p: float, y: float):
        c = contribution(p, y)
        self.adwin.update(soft_correctness(p, y), c)
        return mcc_from_counts(*self.adwin.counts()), self.adwin.width


# --------------------------------------------------------------------------- detectors
class DDM:
    def __init__(self, warm: int = DDM_WARM, warning: float = DDM_WARNING, drift: float = DDM_DRIFT):
        self.warm, self.warning, self.drift = int(warm), float(warning), float(drift)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.p = 0.0
        self.s = 0.0
        self.p_min = math.inf
        self.s_min = math.inf
        self.ps_min = math.inf

    def update(self, e: float) -> bool:
        self.n += 1
        self.p += (float(e) - self.p) / self.n
        self.s = math.sqrt(max(self.p * (1.0 - self.p), 0.0) / self.n)
        if self.n < self.warm:
            return False
        if self.p + self.s <= self.ps_min:
            self.p_min, self.s_min, self.ps_min = self.p, self.s, self.p + self.s
        return self.p + self.s > self.p_min + self.drift * self.s_min


class PageHinkley:
    def __init__(self, min_instances: int = PH_MIN_INSTANCES, delta: float = PH_DELTA,
                 threshold: float = PH_THRESHOLD, alpha: float = PH_ALPHA):
        self.min_instances, self.delta = int(min_instances), float(delta)
        self.threshold, self.alpha = float(threshold), float(alpha)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.x_mean = 0.0
        self.m = 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.x_mean += (float(x) - self.x_mean) / self.n
        self.m = max(0.0, self.alpha * self.m + (self.x_mean - float(x) - self.delta))
        return self.n >= self.min_instances and self.m > self.threshold


class DetectorResetSoftMCC:
    """Cumulative SoftMCC whose counts restart at a detector alarm. At the alarm observation
    t the detector state is reset and the counts are set to c_t (the alarm observation
    starts the new window); the estimate at t is then undefined until margins are positive."""

    def __init__(self, kind: str):
        if kind == "ddm":
            self.detector = DDM()
        elif kind == "ph":
            self.detector = PageHinkley()
        else:
            raise ValueError(kind)
        self.kind = kind
        self.s = np.zeros(4, dtype=float)
        self.alarms: list[int] = []
        self.t = 0

    def update(self, p: float, y: float):
        self.t += 1
        c = contribution(p, y)
        signal = hard_error(p, y) if self.kind == "ddm" else soft_correctness(p, y)
        alarm = self.detector.update(signal)
        if alarm:
            self.alarms.append(self.t)
            self.detector.reset()
            self.s = c.copy()
        else:
            self.s += c
        return mcc_from_counts(*self.s), alarm


# --------------------------------------------------------------------------- batch helpers
def new_estimator_specs():
    """Names and constructors of the B1 estimators, in reporting order."""
    specs = []
    for delta in ADWIN_DELTAS:
        specs.append((f"adwin{delta:g}", "adwin", delta))
    specs.append(("ddm_reset", "ddm", None))
    specs.append(("ph_reset", "ph", None))
    return specs


def run_new_traces(p, y):
    """Traces of the B1 estimators plus ADWIN widths and detector alarm times."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(p)
    traces, widths, alarms = {}, {}, {}
    for name, kind, delta in new_estimator_specs():
        trace = np.empty(n, dtype=float)
        if kind == "adwin":
            est = AdwinSoftMCC(delta)
            width = np.empty(n, dtype=np.int64)
            for i in range(n):
                trace[i], width[i] = est.update(p[i], y[i])
            widths[name] = width
            alarms[name] = np.asarray([], dtype=np.int64)
        else:
            est = DetectorResetSoftMCC(kind)
            for i in range(n):
                trace[i], _ = est.update(p[i], y[i])
            alarms[name] = np.asarray(est.alarms, dtype=np.int64)
        traces[name] = trace
    return traces, widths, alarms
