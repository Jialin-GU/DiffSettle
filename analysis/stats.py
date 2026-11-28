"""Exact binomial confidence bounds, bootstrap over jobs, quantiles and multiplicity helpers.

numpy only (no scipy). Binomial tails are summed term by term in log space (log-factorials from
math.lgamma, log-sum-exp), so Clopper-Pearson bounds stay accurate for n up to several thousand
(tested to n = 5000). Bounds are found by bisection on the exact tail probability.

Conventions
- One-sided upper bound at level alpha: p_U = sup{p : P(X <= x | n, p) >= alpha}.
- One-sided lower bound at level alpha: p_L = inf{p : P(X >= x | n, p) >= alpha}.
- Two-sided (1 - alpha) interval: (p_L at alpha/2, p_U at alpha/2).
- Bisection returns the conservative end of the final bracket (upper: hi, lower: lo).
"""
from __future__ import annotations

import functools
import math
from typing import Callable

import numpy as np

__all__ = [
    "binom_cdf", "binom_sf", "cp_upper", "cp_lower", "cp_two_sided", "rate_summary",
    "bonferroni", "bonferroni_levels", "quantile_type1", "safe_quantile", "describe",
    "resample_indices", "bootstrap", "bootstrap_fn", "finite_or_inf",
]


# ----------------------------------------------------------------------------------------------
# Exact binomial tails
# ----------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _log_factorials(n: int) -> np.ndarray:
    return np.array([math.lgamma(k + 1.0) for k in range(n + 1)], dtype=np.float64)


def _logsumexp(a: np.ndarray) -> float:
    m = float(a.max())
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.exp(a - m).sum()))


def _log_terms(i: np.ndarray, n: int, p: float) -> np.ndarray:
    """log[C(n, i) p^i (1 - p)^(n - i)] for an integer array i, with 0 < p < 1."""
    lf = _log_factorials(n)
    return lf[n] - lf[i] - lf[n - i] + i * math.log(p) + (n - i) * math.log1p(-p)


def _check_xn(x, n) -> tuple[int, int]:
    if isinstance(x, bool) or isinstance(n, bool):
        raise TypeError("x and n must be integers, not bool")
    if int(x) != x or int(n) != n:
        raise TypeError(f"x and n must be integers, got x={x!r}, n={n!r}")
    x, n = int(x), int(n)
    if n < 0 or x < 0 or x > n:
        raise ValueError(f"need 0 <= x <= n, got x={x}, n={n}")
    return x, n


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return alpha


def binom_cdf(x: int, n: int, p: float) -> float:
    """P(X <= x) for X ~ Binomial(n, p), exact summation in log space."""
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return min(1.0, math.exp(_logsumexp(_log_terms(np.arange(0, x + 1), n, p))))


def binom_sf(x: int, n: int, p: float) -> float:
    """P(X >= x) for X ~ Binomial(n, p), summed directly over the upper tail (no 1 - cdf)."""
    if x <= 0:
        return 1.0
    if x > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return min(1.0, math.exp(_logsumexp(_log_terms(np.arange(x, n + 1), n, p))))


def _bisect(pred: Callable[[float], bool], lo: float, hi: float, iters: int = 200) -> tuple[float, float]:
    """Shrink [lo, hi] keeping pred(lo) True and pred(hi) False (pred monotone True -> False)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if pred(mid):
            lo = mid
        else:
            hi = mid
    return lo, hi


def cp_upper(x: int, n: int, alpha: float = 0.05) -> float:
    """Exact (Clopper-Pearson) one-sided upper confidence bound of level 1 - alpha."""
    x, n = _check_xn(x, n)
    alpha = _check_alpha(alpha)
    if n == 0 or x == n:
        return 1.0
    if x == 0:  # closed form: (1 - p)^n = alpha
        return -math.expm1(math.log(alpha) / n)
    _, hi = _bisect(lambda p: binom_cdf(x, n, p) >= alpha, 0.0, 1.0)
    return hi


def cp_lower(x: int, n: int, alpha: float = 0.05) -> float:
    """Exact (Clopper-Pearson) one-sided lower confidence bound of level 1 - alpha."""
    x, n = _check_xn(x, n)
    alpha = _check_alpha(alpha)
    if n == 0 or x == 0:
        return 0.0
    if x == n:  # closed form: p^n = alpha
        return math.exp(math.log(alpha) / n)
    lo, _ = _bisect(lambda p: binom_sf(x, n, p) < alpha, 0.0, 1.0)
    return lo


def cp_two_sided(x: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson interval."""
    alpha = _check_alpha(alpha)
    return cp_lower(x, n, alpha / 2.0), cp_upper(x, n, alpha / 2.0)


def rate_summary(x: int, n: int, alpha: float = 0.05) -> dict:
    """Count, rate, one-sided upper bound and two-sided interval for x events in n trials."""
    x, n = _check_xn(x, n)
    lo, hi = cp_two_sided(x, n, alpha) if n > 0 else (0.0, 1.0)
    return {"x": x, "n": n, "rate": (x / n) if n > 0 else None, "upper": cp_upper(x, n, alpha),
            "ci_lo": lo, "ci_hi": hi, "alpha": alpha}


# ----------------------------------------------------------------------------------------------
# Multiplicity
# ----------------------------------------------------------------------------------------------
def bonferroni(alpha: float, m: int) -> float:
    """Per-statement level so that m one-sided statements hold jointly with prob >= 1 - alpha."""
    alpha = _check_alpha(alpha)
    if int(m) != m or m < 1:
        raise ValueError(f"family size must be a positive integer, got {m}")
    return alpha / int(m)


def bonferroni_levels(alpha: float, labels) -> dict:
    labels = list(labels)
    each = bonferroni(alpha, len(labels))
    return {lab: each for lab in labels}


# ----------------------------------------------------------------------------------------------
# Quantiles and descriptive statistics (inf-safe; NaN means "missing" and is dropped)
# ----------------------------------------------------------------------------------------------
def finite_or_inf(values) -> np.ndarray:
    """float array where every non-finite entry (NaN, +-inf) becomes +inf (GATE.md section 6)."""
    a = np.asarray(values, dtype=np.float64).copy()
    a[~np.isfinite(a)] = np.inf
    return a


def quantile_type1(values, q: float) -> float:
    """Inverted-CDF (type 1) quantile: smallest sample value v with F_n(v) >= q. No interpolation,
    so fewer than a fraction q of the samples lie strictly below the result. NaN entries dropped."""
    a = np.asarray(values, dtype=np.float64)
    a = np.sort(a[~np.isnan(a)])
    n = len(a)
    if n == 0:
        return float("nan")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    j = max(1, math.ceil(n * q - 1e-9))  # guard against 300 * 0.05 = 15.000000000000002
    return float(a[min(j, n) - 1])


def safe_quantile(values, q: float) -> float:
    """numpy's default (linear) quantile, made safe for +inf entries. NaN entries dropped."""
    a = np.asarray(values, dtype=np.float64)
    a = np.sort(a[~np.isnan(a)])
    n = len(a)
    if n == 0:
        return float("nan")
    h = (n - 1) * float(q)
    lo, hi = int(math.floor(h)), int(math.ceil(h))
    t = h - lo
    xl, xh = a[lo], a[hi]
    if xl == xh or t == 0.0:
        return float(xl)
    if math.isinf(xh):
        return float("inf")
    return float(xl + t * (xh - xl))


def describe(values) -> dict:
    """max / p99 / median / min and counts. Non-finite values count as +inf; NaN = missing."""
    a = np.asarray(values, dtype=np.float64)
    n_missing = int(np.isnan(a).sum())
    a = a[~np.isnan(a)]
    n_inf = int(np.isinf(a).sum())
    if a.size == 0:
        return {"n": 0, "n_missing": n_missing, "n_inf": 0, "max": None, "p99": None, "median": None, "min": None}
    return {"n": int(a.size), "n_missing": n_missing, "n_inf": n_inf, "max": float(a.max()),
            "p99": safe_quantile(a, 0.99), "median": safe_quantile(a, 0.5), "min": float(a.min())}


# ----------------------------------------------------------------------------------------------
# Bootstrap over jobs (the independent unit is one prompt x seed job)
# ----------------------------------------------------------------------------------------------
def resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) matrix of job indices drawn with replacement; deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(int(n_boot), int(n)))


_STATS = {"mean": lambda a: np.mean(a, axis=-1), "median": lambda a: np.median(a, axis=-1)}


def bootstrap(values, stat="median", n_boot: int = 10000, alpha: float = 0.05, seed: int = 20261120) -> dict:
    """Percentile bootstrap CI over jobs for a statistic of a 1-D per-job array.

    stat: "mean", "median" or a callable mapping a (B, n) array to a length-B vector.
    NaN entries (missing jobs) are dropped before resampling; +inf is kept.
    """
    alpha = _check_alpha(alpha)
    a = np.asarray(values, dtype=np.float64)
    a = a[~np.isnan(a)]
    fn = _STATS[stat] if isinstance(stat, str) else stat
    n = int(a.size)
    if n == 0:
        return {"point": None, "lo": None, "hi": None, "n": 0, "n_boot": int(n_boot), "alpha": alpha,
                "method": "percentile"}
    point = float(fn(a[None, :])[0])
    if n == 1:
        return {"point": point, "lo": point, "hi": point, "n": 1, "n_boot": int(n_boot), "alpha": alpha,
                "method": "percentile"}
    boot = np.asarray(fn(a[resample_indices(n, n_boot, seed)]), dtype=np.float64)
    return {"point": point, "lo": safe_quantile(boot, alpha / 2.0), "hi": safe_quantile(boot, 1.0 - alpha / 2.0),
            "n": n, "n_boot": int(n_boot), "alpha": alpha, "method": "percentile"}


def bootstrap_fn(fn: Callable[[np.ndarray], float], n_jobs: int, n_boot: int = 10000, alpha: float = 0.05,
                 seed: int = 20261120, one_sided: str | None = None) -> dict:
    """Bootstrap of an arbitrary statistic fn(idx) of resampled job indices idx (1-D int array).

    one_sided: None -> two-sided percentile interval; "upper" -> (1 - alpha) upper percentile;
    "lower" -> alpha lower percentile (reported in "lo"/"hi" respectively).
    """
    alpha = _check_alpha(alpha)
    if n_jobs <= 0:
        return {"point": None, "lo": None, "hi": None, "n": 0, "n_boot": int(n_boot), "alpha": alpha}
    point = float(fn(np.arange(n_jobs)))
    idx = resample_indices(n_jobs, n_boot, seed)
    boot = np.array([fn(row) for row in idx], dtype=np.float64)
    if one_sided == "upper":
        lo, hi = None, safe_quantile(boot, 1.0 - alpha)
    elif one_sided == "lower":
        lo, hi = safe_quantile(boot, alpha), None
    else:
        lo, hi = safe_quantile(boot, alpha / 2.0), safe_quantile(boot, 1.0 - alpha / 2.0)
    return {"point": point, "lo": lo, "hi": hi, "n": int(n_jobs), "n_boot": int(n_boot), "alpha": alpha}
