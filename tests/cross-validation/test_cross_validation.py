"""Cross-validation: JS binding vs Python binding vs scipy ground truth.

This suite is the credibility anchor for the whole library. It proves three
things on every run:

1. **Behavior parity.** Given the same inputs, both bindings produce outputs
   with the same shape, the same sentinels, and the same semantic decisions
   (null for empty input, Glass's delta = 99 when baseline std = 0, etc.).

2. **Numeric parity.** Every numeric field must agree to 1e-9: descriptive
   stats, Welch and paired t-test outputs, required-N, and the p-values and
   t-critical values that JS computes itself (incomplete beta function,
   zero dependencies) and Python takes from scipy.

3. **Scipy ground truth.** The Python binding is a thin wrapper over scipy.
   These tests assert that our wrapper doesn't corrupt the underlying scipy
   values -- if scipy says the two-tailed p-value of t=2.5 on df=20 is X,
   p_value(2.5, 20) must return X.

Run (from repo root):
    cd python && .venv/bin/pytest ../tests/cross-validation/ -v
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
from scipy import stats as sp

from eval_kit.stats import (
    approx_p_value,
    descriptive_stats,
    exact_sum,
    p_value,
    paired_t_test,
    required_n,
    required_n_paired,
    t_critical,
    verdict,
    welch_t_test,
)

BRIDGE = Path(__file__).parent / "bridge.mjs"

# Tolerance: every field must match to floating-point precision. The JS
# incomplete-beta implementation measures ~1e-12 or better against scipy.
EXACT = 1e-9


# ---------------------------------------------------------------------------
# Bridge helper
# ---------------------------------------------------------------------------


def _decode(obj: Any) -> Any:
    """Reverse the bridge's sentinel encoding for non-finite floats."""
    if obj == "__inf__":
        return math.inf
    if obj == "__neginf__":
        return -math.inf
    if obj == "__nan__":
        return math.nan
    if isinstance(obj, dict):
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


def _encode(obj: Any) -> Any:
    """The bridge's sentinel encoding, for non-finite arguments."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return "__nan__" if math.isnan(obj) else ("__inf__" if obj > 0 else "__neginf__")
    if isinstance(obj, dict):
        return {k: _encode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_encode(v) for v in obj]
    return obj


def run_js(fn: str, *args: Any) -> Any:
    """Invoke the JS bridge and return the decoded result."""
    payload = json.dumps({"fn": fn, "args": _encode(list(args))})
    proc = subprocess.run(
        ["node", str(BRIDGE)],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
    )
    return _decode(json.loads(proc.stdout))


# ---------------------------------------------------------------------------
# descriptive_stats / stats parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        [42],
        [1, 2, 3, 4, 5],
        [-10, -12, -8, -11, -9],
        [82, 85, 79, 88, 81, 84, 86, 80, 83, 87],
        [0, 0, 0, 0, 0],
        [100, 0, 100, 0, 100, 0],
    ],
)
def test_descriptive_stats_parity(values):
    """Both bindings must produce identical descriptive stats."""
    js = run_js("stats", values)
    py = descriptive_stats(values)

    assert js["n"] == py.n
    assert js["mean"] == pytest.approx(py.mean, abs=EXACT)
    assert js["std"] == pytest.approx(py.std, abs=EXACT)
    assert js["cv"] == pytest.approx(py.cv, abs=EXACT)
    assert js["min"] == pytest.approx(py.min, abs=EXACT)
    assert js["max"] == pytest.approx(py.max, abs=EXACT)
    assert js["range"] == pytest.approx(py.range, abs=EXACT)
    assert js["se"] == pytest.approx(py.se, abs=EXACT)

    assert js["ciLo"] == pytest.approx(py.ci_lo, abs=EXACT)
    assert js["ciMargin"] == pytest.approx(py.ci_margin, abs=EXACT)
    assert js["ciHi"] == pytest.approx(py.ci_hi, abs=EXACT)


@pytest.mark.parametrize(
    "values",
    [
        [0.1, 0.9],
        [1, 2, 3, 4, 5],
        [-10, -12, -8, -11, -9],
        [82, 85, 79, 88, 81, 84, 86, 80, 83, 87],
        [100, 0, 100, 0, 100, 0],
    ],
)
def test_descriptive_stats_ci_matches_scipy(values):
    """The parity test above passes if both bindings take the same wrong
    quantile, z for t say. This one holds each CI to scipy's."""
    ci = sp.ttest_1samp(values, 0).confidence_interval(0.95)
    js = run_js("stats", values)
    py = descriptive_stats(values)
    assert (js["ciLo"], js["ciHi"]) == pytest.approx((ci.low, ci.high), abs=EXACT)
    assert (py.ci_lo, py.ci_hi) == pytest.approx((ci.low, ci.high), abs=EXACT)


def test_descriptive_stats_empty_returns_null():
    """Empty input must produce null/None in both bindings."""
    assert run_js("stats", []) is None
    assert descriptive_stats([]) is None


NON_FINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("bad", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_non_finite_scores_are_null_in_both(bad):
    """A NaN or infinite score has no mean or spread to test. Both bindings
    return null/None from every function that takes scores, instead of NaN
    fields (JS) or a ZeroDivisionError (Python)."""
    assert run_js("stats", [1, 2, bad, 4]) is None
    assert descriptive_stats([1, 2, bad, 4]) is None
    assert run_js("welchTTest", [1, bad, 3], [0.5, 0.7]) is None
    assert welch_t_test([1, bad, 3], [0.5, 0.7]) is None
    assert run_js("welchTTest", [1, 2, 3], [1, bad]) is None
    assert welch_t_test([1, 2, 3], [1, bad]) is None
    assert run_js("pairedTTest", [1, 2, 3], [1, bad, 3]) is None
    assert paired_t_test([1, 2, 3], [1, bad, 3]) is None


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_scores_more_than_dbl_max_apart_take_the_plain_mean_in_both():
    """Finite scores more than DBL_MAX apart overflow the deviations from the
    first score. Both bindings fall back to the plain mean, as 0.2.0 took it,
    instead of a mean of -inf and, from Python's Welch, a ZeroDivisionError
    that depended on the argument order."""
    a, b = [1.5e308, -1.5e308, 1e308], [1.0, 2.0, 3.0]
    js_stats, py_stats = run_js("stats", a), descriptive_stats(a)
    assert py_stats is not None
    assert js_stats["mean"] == py_stats.mean == 1e308 / 3
    assert js_stats["std"] == py_stats.std == math.inf
    for x, y in [(a, b), (b, a)]:
        js, py = run_js("welchTTest", x, y), welch_t_test(x, y)
        assert py is not None
        assert js["diff"] == py.diff and math.isfinite(py.diff)
        assert js["glassD"] == py.glass_d
        assert math.isnan(js["t"]) and math.isnan(py.t)
        assert math.isnan(js["p"]) and math.isnan(py.p)


# ---------------------------------------------------------------------------
# exact sums: the same float in both bindings
# ---------------------------------------------------------------------------

BIG = 1.7976931348623157e308

# Hard sums, including the ones where math.fsum raises and exact_sum falls back.
HARD_SUMS = [
    [],
    [-0.0],
    [0.1, 0.2, 0.3],
    [0.1] * 10,
    [1, 1e100, 1, -1e100],
    [1e-16, 1, 1e16],
    [1e308, -1e308, 1e308],
    [1e308, 1e308, -1e308, -1e308],
    [BIG, BIG, -BIG],
    [1e308, 1e308],
    [-1e308, -1e308],
    [1e308, 1e308, -1e308, -1e308, 5e-324],
    [-1e308, -1e308, 1e308, 1e308, -5e-324],
    [BIG, 2.0**970],
    [BIG, 2.0**970, -BIG],
    [BIG, BIG, -BIG, -BIG, 1, 2.0**-53],
    [BIG, BIG, -BIG, -BIG, 1 + 2.0**-52, 2.0**-53],
    [1e308, 1e308, -math.inf],
    [1e308, 1e308, math.nan],
    [5e-324, 5e-324, 5e-324],
    [1, 1e-320, -1],
    [2.2250738585072014e-308, -5e-324],
    [math.inf, 1],
    [math.inf, -math.inf],
    [1, math.nan],
]


def _same_float(x: float, y: float) -> bool:
    """Bit for bit: equal with the same sign of zero, or both NaN. JSON from
    the bridge prints an integral float under 1e21 as digits, read back as an
    int, so take both as floats first."""
    x, y = float(x), float(y)
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    return x == y and math.copysign(1, x) == math.copysign(1, y)


@pytest.mark.parametrize("values", HARD_SUMS, ids=[str(v) for v in HARD_SUMS])
def test_exact_sum_is_the_same_float_in_both(values):
    js, py = run_js("exactSum", values), exact_sum(values)
    assert _same_float(js, py), (js, py)
    # Where fsum raises, exact_sum's fallback is pinned in the unit tests.
    with contextlib.suppress(OverflowError, ValueError):
        assert _same_float(py, math.fsum(values))


def test_exact_sum_matches_math_fsum_on_random_hard_sums():
    """Mixed magnitudes with cancellation, where a running or pairwise sum
    loses digits: the JS port gives math.fsum's float on every one."""
    rng = random.Random(20261202)
    cases = []
    for _ in range(40):
        values = [rng.choice([-1, 1]) * rng.random() * 10.0 ** rng.randint(-20, 20) for _ in range(rng.randint(2, 60))]
        values += [-v for v in rng.sample(values, len(values) // 3)]
        rng.shuffle(values)
        cases.append(values)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda v: run_js("exactSum", v), cases))
    for values, js in zip(cases, got, strict=True):
        assert _same_float(js, math.fsum(values)), values


def _rounded_exact_sum(values: list[float]) -> float:
    total = sum(map(Fraction, values), Fraction(0))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def test_exact_sum_is_correctly_rounded_where_a_partial_sum_overflows():
    """Regression: where a partial sum passed DBL_MAX, both bindings halved
    every value and doubled the sum, which lost subnormals:
    [1e308, 1e308, -1e308, -1e308, 5e-324] summed to 0. Huge terms near
    DBL_MAX, mostly cancelling, with small and subnormal ones: both bindings
    give the exact sum rounded once."""
    rng = random.Random(20261203)
    cases = []
    for _ in range(80):
        big = [rng.choice([-1, 1]) * math.ldexp(rng.randrange(2**52, 2**53), 971) for _ in range(rng.randint(2, 6))]
        small = [rng.choice([-1, 1]) * math.ldexp(rng.randrange(1, 2**53), rng.randint(-1126, -1000)) for _ in range(5)]
        values = big + [-v for v in big[: rng.randint(len(big) - 1, len(big))]] + small
        rng.shuffle(values)
        cases.append(values)
    overflowed = 0
    for values in cases:
        try:
            math.fsum(values)
        except OverflowError:
            overflowed += 1
    assert overflowed >= 20, overflowed  # the sweep must reach the fallback
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda v: run_js("exactSum", v), cases))
    for values, js in zip(cases, got, strict=True):
        expected = _rounded_exact_sum(values)
        assert _same_float(exact_sum(values), expected), values
        assert _same_float(js, expected), values


def _large_arm(rng: random.Random, scale: float, n: int) -> list[float]:
    return [round(scale * (1 + 0.1 * rng.gauss(0, 1)), 2) for _ in range(n)]


def test_means_spreads_and_paired_t_are_the_same_float_on_large_scores():
    """Regression: from scores near 4e6 with 8 or more per arm, numpy's
    pairwise sum and JS's running sum differed in the last bit, and so did the
    printed mean, shift and spread. Every sum is now exact in both, and every
    square a product, so these fields match to the bit. A seeded sweep of 1e3
    to 1e12, bounded in time."""
    rng = random.Random(4276460)
    cases = []
    for k in range(3, 13):
        for n in (8, 9, 17, 64, 129, 200):
            a, b = _large_arm(rng, 10.0**k, n), _large_arm(rng, 10.0**k * 1.01, n)
            cases.append((a, b))

    # Short arms where ** 2 (C pow) and x * x round apart in Welch's df.
    cases.append(([88, 55, 82], [65, 63, 30]))

    def both(case: tuple[list[float], list[float]]) -> tuple[Any, ...]:
        a, b = case
        js = ("stats", [a]), ("welchTTest", [a, b]), ("verdict", [a, b, {"target": 1}]), ("pairedTTest", [a, b])
        return tuple(run_js(fn, *args) for fn, args in js)

    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(both, cases))
    for (a, b), (js_stats, js_welch, js_verdict, js_paired) in zip(cases, got, strict=True):
        py_stats, py_welch = descriptive_stats(a), welch_t_test(a, b)
        py_verdict, py_paired = verdict(a, b, 1), paired_t_test(a, b)
        assert py_stats is not None and py_welch is not None
        assert py_verdict is not None and py_paired is not None
        pairs = [
            (js_welch["se"], py_welch.se),
            (js_welch["df"], py_welch.df),
            (js_welch["t"], py_welch.t),
            (js_stats["mean"], py_stats.mean),
            (js_stats["std"], py_stats.std),
            (js_verdict["shift"], py_verdict.shift),
            (js_verdict["spread"], py_verdict.spread),
            (js_paired["diff"], py_paired.diff),
            (js_paired["sdDiff"], py_paired.sd_diff),
            (js_paired["t"], py_paired.t),
        ]
        assert all(_same_float(js, py) for js, py in pairs), (a, b, pairs)


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
@pytest.mark.parametrize(
    "values",
    [[1e308, 1e308, -1e308, -1e308], [-1e308, -1e308, 1e308, 1e308], [0, 1e308, 1e308], [0, BIG, BIG], [1e308, 1e308]],
)
def test_mean_is_the_same_finite_float_when_the_sums_overflow(values):
    """A partial sum of the deviations, and of the scores, passes DBL_MAX, so
    both bindings take the mean as the exact sum of score / n."""
    js, py = run_js("stats", values), descriptive_stats(values)
    assert py is not None
    assert _same_float(js["mean"], py.mean) and math.isfinite(py.mean)


# ---------------------------------------------------------------------------
# welch_t_test / welchTTest parity
# ---------------------------------------------------------------------------


WELCH_VECTORS = [
    # (baseline, variant, label)
    (
        [82, 85, 79, 88, 81, 84, 86, 80, 83, 87],
        [75, 78, 72, 80, 74, 77, 79, 73, 76, 81],
        "10v10 moderate diff",
    ),
    (
        [82, 85, 79, 88, 81, 84, 86, 80, 83, 87],
        [65, 68, 62, 70, 64, 67, 69, 63, 66, 71],
        "10v10 large diff",
    ),
    (
        [80, 81, 82, 83, 84],
        [70, 60, 80, 50, 90],
        "5v5 unequal variance",
    ),
    (
        list(range(30)),
        list(range(5, 35)),
        "30v30 linear shift",
    ),
    (
        [80.1, 82.4, 79.0, 83.5, 81.2, 80.6, 82.9, 79.8, 81.7, 80.9, 82.2, 81.4],
        [70, 60, 80, 50],
        "12v4 unequal n and variance",
    ),
]


@pytest.mark.parametrize("baseline,variant", [v[:2] for v in WELCH_VECTORS], ids=[v[2] for v in WELCH_VECTORS])
def test_welch_parity(baseline, variant):
    """Both bindings must agree on Welch's t-test outputs.

    Exact match required on every field.
    """
    js = run_js("welchTTest", baseline, variant)
    py = welch_t_test(baseline, variant)

    assert js["diff"] == pytest.approx(py.diff, abs=EXACT)
    assert js["se"] == pytest.approx(py.se, abs=EXACT)
    assert js["glassD"] == pytest.approx(py.glass_d, abs=EXACT)
    assert js["baselineStd"] == pytest.approx(py.baseline_std, abs=EXACT)
    assert js["df"] == pytest.approx(py.df, abs=EXACT)
    # t is diff/se in both -- exact.
    assert js["t"] == pytest.approx(py.t, abs=EXACT)
    assert js["p"] == pytest.approx(py.p, abs=EXACT)


def test_welch_glass_sentinel_parity():
    """Zero-variance baseline returns glassD=99 in both bindings."""
    js = run_js("welchTTest", [80, 80, 80], [70, 70, 70])
    py = welch_t_test([80, 80, 80], [70, 70, 70])

    assert js["glassD"] == 99
    assert py.glass_d == 99
    assert js["glassD"] == py.glass_d


def test_welch_identical_distributions_parity():
    """Identical groups return glassD=0, p=1 in both bindings."""
    js = run_js("welchTTest", [80, 80, 80], [80, 80, 80])
    py = welch_t_test([80, 80, 80], [80, 80, 80])

    assert js["glassD"] == 0
    assert py.glass_d == 0
    assert js["diff"] == 0
    assert py.diff == 0
    assert js["p"] == 1
    assert py.p == 1


@pytest.mark.parametrize(
    "value,n_a,n_b", [(0.1, 10, 3), (0.95, 10, 7), (0.9, 10, 3), (0.1, 2, 8), (1e-12, 17, 50), (85.3, 30, 7)]
)
def test_welch_same_constant_decimal_in_both_arms_is_no_difference(value, n_a, n_b):
    """Two arms holding the same constant decimal score have no difference:
    t 0, p 1, glassD 0, diff 0, in both bindings. A sum / n mean drifts by an
    ulp with n, which made these t Infinity, p 0 and glassD 99, and split the
    bindings when only one drifted."""
    js = run_js("welchTTest", [value] * n_a, [value] * n_b)
    py = welch_t_test([value] * n_a, [value] * n_b)
    assert (js["t"], js["p"], js["glassD"], js["diff"]) == (0, 1, 0, 0)
    assert (py.t, py.p, py.glass_d, py.diff) == (0, 1, 0, 0)


@pytest.mark.parametrize("fn", ["welchTTest", "pairedTTest"])
def test_zero_spread_t_takes_the_sign_of_diff_in_both(fn):
    """With no spread, t is infinite with the sign of diff, as scipy's is.
    It was +Infinity even when the baseline was lower."""
    base, var = ([50, 50, 50], [60, 60, 60]) if fn == "welchTTest" else ([4, 5, 6], [5, 6, 7])
    py_fn = welch_t_test if fn == "welchTTest" else paired_t_test
    assert run_js(fn, base, var)["t"] == py_fn(base, var).t == -math.inf
    assert run_js(fn, var, base)["t"] == py_fn(var, base).t == math.inf


def test_welch_returns_null_for_undersized_groups():
    """Both bindings return null/None when either group has fewer than 2."""
    assert run_js("welchTTest", [1], [1, 2, 3]) is None
    assert welch_t_test([1], [1, 2, 3]) is None


# ---------------------------------------------------------------------------
# required_n parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "std,delta,expected",
    [
        (8, 5, 42),  # canonical: z-approximation says 41, exact is 42
        (16, 5, 162),
        (8, 2, 253),
        (8, 10, 12),
        (0, 5, 2),
        (14, 5, None),
        (1, 0.2, 394),  # Cohen's tables
        (1, 0.5, 64),
        (1, 0.8, 26),
        (1, 100, 2),
        (8, -5, 42),
        (10, 0.3, None),  # n in the tens of thousands
        (2.5, 1.7, None),
        (16, 0.25, 64299),  # z seed overshoots, so the search steps down
        (0.03, 0.01, None),
        (6.491892124788057, 0.028290668449373238, 826596),  # the bisection raises lo
        # Millions of runs: JS power drifted by up to 4e-9 near df 1e8, one off.
        (1, 0.0031293263670743973, 1603006),
        (1, 0.002406579227202222, 2710419),
        (1, 0.0006020988607437198, 43301307),
        (1, 0.0004934995186935081, 64455970),
        (1, 0.00048578976816799485, 66518108),
        (1, 0.00043318213387067334, 83655701),
        (1, 0.0004122125925037545, 92383435),
        (1, 0.00040778829023173325, 94398939),
        # Extreme spread-to-target ratios: JS returned Infinity, Python divided by zero.
        (2e-300, 1e10, 2),
        (1e-160, 1, 2),
        (1, 1e200, 2),
        (5e-324, 5e-324, 17),
    ],
)
def test_required_n_parity(std, delta, expected):
    """JS computes power with its own noncentral t (AS 243); Python uses
    scipy.stats.nct. Two independent implementations must return the same n."""
    js = run_js("requiredN", std, delta)
    py = required_n(std, delta)
    assert js == py, f"JS={js} Python={py}"
    if expected is not None:
        assert py == expected


def test_required_n_zero_delta_is_infinity_in_both():
    """delta=0 returns Infinity/inf in both bindings."""
    assert run_js("requiredN", 8, 0) == math.inf
    assert required_n(8, 0) == math.inf


# ---------------------------------------------------------------------------
# paired t-test parity
# ---------------------------------------------------------------------------


PAIRED_VECTORS = [
    # (baseline, variant, label)
    ([80, 72, 91, 65, 77], [78, 70, 90, 62, 76], "5 items small shift"),
    (
        [40, 55, 62, 70, 78, 85, 91, 48, 66, 73],
        [42, 57, 63, 72, 80, 88, 92, 50, 69, 75],
        "10 items varied difficulty",
    ),
    ([0.2, 0.9, 0.5, 0.7], [0.4, 0.8, 0.6, 0.9], "4 items fractional scores"),
    (list(range(40)), [x + (x % 3) for x in range(40)], "40 items df>=30"),
]


@pytest.mark.parametrize("baseline,variant", [v[:2] for v in PAIRED_VECTORS], ids=[v[2] for v in PAIRED_VECTORS])
def test_paired_parity(baseline, variant):
    """Both bindings must agree on every paired t-test field."""
    js = run_js("pairedTTest", baseline, variant)
    py = paired_t_test(baseline, variant)

    for js_key, py_key in [
        ("t", "t"),
        ("df", "df"),
        ("p", "p"),
        ("diff", "diff"),
        ("se", "se"),
        ("dz", "dz"),
        ("sdDiff", "sd_diff"),
        ("n", "n"),
    ]:
        assert js[js_key] == pytest.approx(getattr(py, py_key), abs=EXACT), js_key


def test_paired_sentinels_parity():
    """Identical nonzero differences give dz=99; identical arms give dz=0."""
    js = run_js("pairedTTest", [5, 6, 7], [4, 5, 6])
    py = paired_t_test([5, 6, 7], [4, 5, 6])
    assert js["dz"] == py.dz == 99
    assert js["t"] == py.t == math.inf

    js = run_js("pairedTTest", [5, 6, 7], [5, 6, 7])
    py = paired_t_test([5, 6, 7], [5, 6, 7])
    assert js["dz"] == py.dz == 0
    assert js["p"] == py.p == 1


@pytest.mark.parametrize(
    "baseline,variant",
    [
        ([0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5]),
        ([0.3, 0.7, 0.1], [0.4, 0.8, 0.2]),
        ([812.4, 790.1, 805.7], [812.5, 790.2, 805.8]),
    ],
)
def test_paired_sentinel_survives_floating_point_rounding(baseline, variant):
    """A constant shift on decimal scores leaves differences like 0.05 and
    0.04999999999999993. That is still every item moving by the same amount,
    so both bindings must return the sentinel, not t ~ 1e15."""
    js = run_js("pairedTTest", baseline, variant)
    py = paired_t_test(baseline, variant)
    assert js["dz"] == py.dz == 99
    assert js["sdDiff"] == py.sd_diff == 0


@pytest.mark.parametrize(
    "baseline,variant",
    [
        ([1, 1.0000000000000022], [-1, -1]),
        ([0.5, 0.5000000000000011], [-0.5, -0.5]),
        ([60, 60.000000000000085, 60.00000000000017], [-40, -40, -40]),
        ([0.3, 0.3, 0.3000000000000005], [-0.3, -0.3, -0.3]),
        ([0, 1e-170], [0, 0]),
        ([0, 0, 0, 0], [1e-170, 2e-170, 1e-170, 3e-170]),
    ],
)
def test_paired_spread_that_rounds_to_zero_is_the_sentinel_in_both(baseline, variant):
    """Differences whose spread stats() rounds to 0 without the paired flat
    check seeing it: arms on opposite sides of 0 (the differences reach twice
    the scores) or differences near 1e-170. Python raised ZeroDivisionError and
    JS gave dz Infinity; both must return the sentinel."""
    js = run_js("pairedTTest", baseline, variant)
    py = paired_t_test(baseline, variant)
    assert js["dz"] == py.dz == 99
    assert js["sdDiff"] == py.sd_diff == 0
    assert js["se"] == py.se == 0


@pytest.mark.parametrize("ulps,flat", [(6, True), (9, False)])
def test_paired_flat_check_ends_at_8_ulps_of_the_largest_score(ulps, flat):
    """At a power of 2 the paired flat check's edge is exactly 8 ulps: four
    items whose differences span 6 ulps of 64 are no spread, 9 ulps a real one.
    The other paired sentinel tests sit far from the edge on either side."""
    ulp = math.ulp(64)
    baseline = [64.0] * 4
    variant = [64 + i * (ulps // 3) * ulp for i in range(4)]
    js = run_js("pairedTTest", baseline, variant)
    py = paired_t_test(baseline, variant)
    if flat:
        assert js["dz"] == py.dz == 99
        assert js["sdDiff"] == py.sd_diff == 0
    else:
        # Differences 0, 3, 6 and 9 ulps: sample std sqrt(15) ulps.
        assert js["sdDiff"] == pytest.approx(math.sqrt(15) * ulp, rel=1e-12)
        assert py.sd_diff == pytest.approx(math.sqrt(15) * ulp, rel=1e-12)
        t = sp.ttest_rel(baseline, variant).statistic
        assert js["t"] == pytest.approx(t, rel=1e-9)
        assert py.t == pytest.approx(t, rel=1e-9)


def test_tiny_but_real_spread_is_not_flattened():
    """The zero-spread tolerance is floating-point dust (8 ulps of scale),
    not a loose threshold that would swallow a real 1e-7 difference."""
    js = run_js("pairedTTest", [1, 2, 3, 4], [1.0000001, 2, 3, 4])
    py = paired_t_test([1, 2, 3, 4], [1.0000001, 2, 3, 4])
    assert js["sdDiff"] > 0 and py.sd_diff > 0
    assert js["dz"] != 99 and py.dz != 99
    assert run_js("stats", [80, 80, 80.00000001])["std"] > 0
    assert descriptive_stats([80, 80, 80.00000001]).std > 0


def test_constant_decimal_scores_have_zero_std():
    """mean([0.1, 0.1, 0.1]) is not exactly 0.1 in floating point; std must
    still be 0 so glassD hits its sentinel."""
    assert run_js("stats", [0.1, 0.1, 0.1])["std"] == 0
    assert descriptive_stats([0.1, 0.1, 0.1]).std == 0
    js = run_js("welchTTest", [0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
    py = welch_t_test([0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
    assert js["glassD"] == py.glass_d == 99


def test_paired_returns_null_for_mismatched_or_undersized_input():
    assert run_js("pairedTTest", [1, 2], [1]) is None
    assert paired_t_test([1, 2], [1]) is None
    assert run_js("pairedTTest", [1], [2]) is None
    assert paired_t_test([1], [2]) is None


@pytest.mark.parametrize(
    "sd_diff,delta,expected",
    [
        (8, 5, 23),
        (8, 8, 10),
        (8, 15, 5),
        (3, 1, 73),
        (10, 2, 199),
        (1, 0.5, 34),  # Cohen's tables
        (7.07, 2, None),
        (8, 0, math.inf),
        (0, 5, 2),
        (8, -5, 23),
        (10, 0.3, None),
        (5e-324, 5e-324, 10),
        (1e-320, 1, 2),
        # Millions of items: JS was one off.
        (1, 0.0008603777463324598, 10602991),
        (6.2405075662553875, 0.007377923430113166, 5615370),
        (1, 0.00028149365199168943, 99053405),
    ],
)
def test_required_n_paired_parity(sd_diff, delta, expected):
    js = run_js("requiredNPaired", sd_diff, delta)
    py = required_n_paired(sd_diff, delta)
    assert js == py, f"JS={js} Python={py}"
    if expected is not None:
        assert py == expected


@pytest.mark.parametrize("delta", [11.75, 12, 12.08])
def test_required_n_paired_takes_the_exact_noncentral_t_at_df_1(delta):
    """Both bindings switch to a normal shortcut past |nc| 37. At two items
    (df 1, nc up to 17.08) scipy's power just clears 0.80, so 2 is the answer;
    the shortcut is far off at df 1 and, switched on below nc 17.08, gives 3."""
    nc = delta * math.sqrt(2)
    tc = sp.t.ppf(0.975, 1)
    assert sp.nct.sf(tc, 1, nc) + sp.nct.sf(tc, 1, -nc) >= 0.80
    assert run_js("requiredNPaired", 1, delta) == required_n_paired(1, delta) == 2


# ---------------------------------------------------------------------------
# p-value: JS incomplete beta vs Python vs scipy ground truth
# ---------------------------------------------------------------------------


P_VALUE_DFS = [1, 1.5, 2, 2.7, 3, 5, 7.3, 10, 15, 29, 30, 45, 100, 1000, 1e4, 1e6, 1e7]
P_VALUE_TS = [0, 1e-4, 0.1, 0.5, 1, 1.5, 1.96, 2.5, 3, 5, 10, 30, 100]


@pytest.mark.parametrize("df", P_VALUE_DFS)
def test_p_value_parity_across_t_grid(df):
    """JS, Python, and scipy agree on the two-tailed p-value across small,
    fractional, and large df. Relative tolerance with no absolute floor, so
    tail p-values far below 1e-9 are held to their own digits."""
    for abs_t in P_VALUE_TS:
        scipy_exact = 2.0 * sp.t.sf(abs_t, df)
        assert p_value(abs_t, df) == pytest.approx(scipy_exact, rel=EXACT, abs=0)
        assert run_js("pValue", abs_t, df) == pytest.approx(scipy_exact, rel=EXACT, abs=0), f"t={abs_t} df={df}"


@pytest.mark.parametrize("df", [1, 2.7, 30, 1e4])
def test_p_value_ignores_the_sign_of_t_in_both(df):
    """The two-tailed p-value of -t is that of t. Python used to return a
    value above 1 for a negative t."""
    for abs_t in P_VALUE_TS:
        expected = p_value(abs_t, df)
        assert p_value(-abs_t, df) == expected
        assert run_js("pValue", -abs_t, df) == pytest.approx(expected, rel=EXACT, abs=0)


@pytest.mark.parametrize("df", [3e7, 1e8])
def test_p_value_at_huge_df_holds_absolute_precision(df):
    """Past df = 1e7 the incomplete beta's continued fraction loses relative
    digits roughly in proportion to df; the absolute error stays under 1e-9."""
    for abs_t in P_VALUE_TS:
        scipy_exact = 2.0 * sp.t.sf(abs_t, df)
        assert run_js("pValue", abs_t, df) == pytest.approx(scipy_exact, abs=EXACT)


@pytest.mark.parametrize("abs_t", [1e-8, 1e-12, 0.3, 4.0])
def test_js_p_value_matches_closed_forms_at_df_1_and_2(abs_t):
    """df = 1 (Cauchy) and df = 2 have closed forms, a ground truth that does
    not depend on scipy. At t = 1e-8, df = 1, scipy's t.sf is itself off by
    3e-9; the JS incomplete beta matches the closed form."""
    cauchy = 1 - 2 * math.atan(abs_t) / math.pi
    df2 = 1 - abs_t / math.sqrt(2 + abs_t * abs_t)
    assert run_js("pValue", abs_t, 1) == pytest.approx(cauchy, rel=1e-12)
    assert run_js("pValue", abs_t, 2) == pytest.approx(df2, rel=1e-12)


def test_p_value_and_t_critical_at_infinite_df():
    """At infinite df both bindings fall back to the normal distribution.
    JSON has no Infinity, so the payload spells df as 1e999, which JSON.parse
    reads as Infinity."""

    def js_at_infinite_df(fn: str, *args: float) -> Any:
        payload = json.dumps({"fn": fn, "args": [*args, "DF"]}).replace('"DF"', "1e999")
        proc = subprocess.run(["node", str(BRIDGE)], input=payload, capture_output=True, text=True, check=True)
        return _decode(json.loads(proc.stdout))

    p_exact = 2.0 * sp.norm.sf(1)
    t_exact = sp.norm.ppf(0.975)
    assert p_value(1, math.inf) == pytest.approx(p_exact, abs=EXACT)
    assert js_at_infinite_df("pValue", 1) == pytest.approx(p_exact, abs=EXACT)
    assert t_critical(math.inf) == pytest.approx(t_exact, abs=EXACT)
    assert js_at_infinite_df("tCritical") == pytest.approx(t_exact, abs=EXACT)


def test_approx_p_value_alias_parity():
    assert run_js("approxPValue", 2.5, 7.3) == pytest.approx(approx_p_value(2.5, 7.3), abs=EXACT)


# ---------------------------------------------------------------------------
# t_critical parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "df",
    [
        0.5,
        1,
        1.5,
        2,
        2.25,
        3,
        3.7,
        5,
        7,
        12,
        22,
        29.4,
        30,
        35,
        99,
        100,
        250,
        251,
        500,
        501,
        550,
        551,
        624,
        1000,
        1e4,
        1e5,
        100001,
        1e6,
        1e300,
    ],
)
def test_t_critical_parity(df):
    """JS inverts its own t CDF; Python uses scipy ppf. Both must match."""
    scipy_exact = sp.t.ppf(0.975, df)
    assert t_critical(df) == pytest.approx(scipy_exact, abs=EXACT)
    assert run_js("tCritical", df) == pytest.approx(scipy_exact, abs=EXACT)


@pytest.mark.parametrize("df", [0.5, 0.1, 0.05, 0.02])
def test_t_critical_below_df_1_holds_scipy(df):
    """From df 0.02 to 1 both bindings agree with scipy; its values grow past 1e63."""
    scipy_exact = sp.t.ppf(0.975, df)
    assert t_critical(df) == pytest.approx(scipy_exact, rel=EXACT)
    assert run_js("tCritical", df) == pytest.approx(scipy_exact, rel=EXACT)


def test_t_critical_below_df_0_02_is_the_same_in_both_bindings():
    """scipy's inverse fails at small df (1e100 below about df 0.013 on scipy 1.13, near
    1e152 below df 0.0085 on 1.18), so below df 0.02 both bindings invert the t tail's
    leading term the same way. They differ by at most a rounding of ln t, about 1e-13,
    and agree on where the quantile passes the largest double."""
    for df in [0.019999999999999997, 0.015, 0.01, 0.008, 0.005, 0.0043, 0.004200348367595724]:
        assert run_js("tCritical", df) == pytest.approx(t_critical(df), rel=1e-12)
    for df in [0.004200348367595723, 1e-320, 5e-324]:
        assert run_js("tCritical", df) == math.inf
        assert t_critical(df) == math.inf


@pytest.mark.parametrize("df", [100001, 3206010, 1e7, 1e8, 2e8, 1e9, 1e12, 1e16, 1e20])
def test_t_critical_at_large_df_holds_scipy_to_1e_15(df):
    """Past df 250 JS sums the t quantile's expansion in 1/df. Bisection on
    pValue, which loses about df * eps, was off by 1e-9 at df 1e8, 1e-5 at
    df 1e12, 0.013 at df 1e15 and up to 0.44 between df 4.18e15 and 4.21e15."""
    assert run_js("tCritical", df) == pytest.approx(sp.t.ppf(0.975, df), abs=1e-15)


def test_t_critical_nonpositive_df_returns_zero():
    """Both bindings return 0 for df <= 0."""
    assert run_js("tCritical", 0) == 0
    assert t_critical(0) == 0
    assert run_js("tCritical", -5) == 0
    assert t_critical(-5) == 0


# ---------------------------------------------------------------------------
# Scipy ground-truth sanity: Python bindings correctly wrap scipy
# ---------------------------------------------------------------------------


def test_welch_t_test_matches_scipy_ttest_ind_directly():
    """welch_t_test(a, b) must produce the same t and p as
    scipy.stats.ttest_ind(a, b, equal_var=False) -- no corruption
    in the wrapper.
    """
    baseline = [82, 85, 79, 88, 81, 84, 86, 80, 83, 87]
    variant = [75, 78, 72, 80, 74, 77, 79, 73, 76, 81]

    result = welch_t_test(baseline, variant)
    scipy_result = sp.ttest_ind(baseline, variant, equal_var=False)

    assert result.t == pytest.approx(scipy_result.statistic, abs=EXACT)
    assert result.p == pytest.approx(scipy_result.pvalue, abs=EXACT)


@pytest.mark.parametrize(
    "std,delta,paired",
    [
        (8, 5, False),
        (16, 5, False),
        (8, 2, False),
        (1, 0.2, False),
        (8, 5, True),
        (3, 1, True),
        (10, 2, True),
        (1, 0.5, True),
        (16, 0.25, False),
    ],
)
def test_required_n_is_the_power_boundary(std, delta, paired):
    """At the returned n, power under the noncentral t (scipy) reaches 0.80;
    at n - 1 it does not. Checks the search, not just the sample values."""

    def power(n):
        df = n - 1 if paired else 2 * n - 2
        nc = delta / (std / math.sqrt(n)) if paired else delta / (std * math.sqrt(2 / n))
        tc = sp.t.ppf(0.975, df)
        return sp.nct.sf(tc, df, nc) + sp.nct.sf(tc, df, -nc)

    n = required_n_paired(std, delta) if paired else required_n(std, delta)
    assert power(n) >= 0.80
    assert power(n - 1) < 0.80


def test_paired_t_test_matches_scipy_ttest_rel_directly():
    """paired_t_test(a, b) must produce the same t and p as
    scipy.stats.ttest_rel(a, b)."""
    baseline = [40, 55, 62, 70, 78, 85, 91, 48, 66, 73]
    variant = [42, 57, 63, 72, 80, 88, 92, 50, 69, 75]

    result = paired_t_test(baseline, variant)
    scipy_result = sp.ttest_rel(baseline, variant)

    assert result.t == pytest.approx(scipy_result.statistic, abs=EXACT)
    assert result.p == pytest.approx(scipy_result.pvalue, abs=EXACT)


# statsmodels 0.15 TTestIndPower / TTestPower .solve_power(effect_size=d,
# alpha=0.05, power=0.8), rounded up. Pinned here instead of installed:
# statsmodels is a heavy dependency for ten numbers.
STATSMODELS_N = [
    (0.1, 1571, 787),
    (0.2, 394, 199),
    (0.3, 176, 90),
    (0.5, 64, 34),
    (0.625, 42, 23),
    (0.8, 26, 15),
    (1.0, 17, 10),
    (1.5, 9, 6),
    (2.0, 6, 5),
    (3.0, 4, 4),
]


@pytest.mark.parametrize(("d", "welch", "paired"), STATSMODELS_N)
def test_required_n_matches_statsmodels(d, welch, paired):
    assert required_n(1, d) == welch == run_js("requiredN", 1, d)
    assert required_n_paired(1, d) == paired == run_js("requiredNPaired", 1, d)
