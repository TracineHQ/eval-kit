"""Tests for eval_kit.stats.

Mirrors js/test/stats.test.mjs one-for-one. Same test cases, same regression
coverage, same edge-case guards. The pair exists so cross-validation CI can
run both bindings against identical vectors and assert agreement.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
from dataclasses import asdict
from fractions import Fraction

import numpy as np
import pytest

from eval_kit.cli import JSON_KEYS, main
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

# ---------------------------------------------------------------------------
# descriptive_stats()
# ---------------------------------------------------------------------------


def test_descriptive_stats_returns_none_for_empty_input():
    assert descriptive_stats([]) is None


def test_descriptive_stats_handles_single_value_input_without_divide_by_zero():
    s = descriptive_stats([42])
    assert s.n == 1
    assert s.mean == 42
    assert s.std == 0
    assert s.se == 0
    assert s.ci_margin == 0


def test_descriptive_stats_uses_bessel_corrected_sample_variance_n_minus_1():
    # For [1, 2, 3, 4, 5]: mean=3, sum((x-mean)^2)=10, var=10/4=2.5
    s = descriptive_stats([1, 2, 3, 4, 5])
    assert s.mean == 3
    assert s.std == math.sqrt(2.5)


def test_descriptive_stats_ci_uses_the_t_quantile_at_n_minus_1():
    # scipy.stats.ttest_1samp(x, 0).confidence_interval(0.95). The z quantile
    # would give margins of 1.386 and 0.784.
    s = descriptive_stats([1, 2, 3, 4, 5])
    assert s.ci_margin == pytest.approx(1.963243161477557, abs=1e-9)
    assert s.ci_lo == pytest.approx(1.0367568385224428, abs=1e-9)
    assert s.ci_hi == pytest.approx(4.963243161477557, abs=1e-9)
    assert descriptive_stats([0.1, 0.9]).ci_margin == pytest.approx(5.082481894469878, abs=1e-9)


def test_descriptive_stats_cv_uses_abs_mean_to_avoid_sign_errors_near_zero():
    # Regression: pre-fix, a negative mean produced a negative CV.
    s = descriptive_stats([-10, -12, -8, -11, -9])
    assert s.cv > 0, f"CV should be positive for negative-mean data, got {s.cv}"


def test_descriptive_stats_iterative_min_max_handles_large_arrays_without_stack_overflow():
    # JS regression: spread-operator min/max blows the call stack around
    # 100k elements. Python doesn't have that problem, but we keep the
    # test for parity with the JS suite.
    large = list(range(1_000_000))
    s = descriptive_stats(large)
    assert s.min == 0
    assert s.max == 999_999


def test_descriptive_stats_returns_none_when_a_value_is_nan_or_infinite():
    assert descriptive_stats([1, 2, math.nan, 4]) is None
    assert descriptive_stats([1, math.inf]) is None
    assert descriptive_stats([-math.inf, 1]) is None


# ---------------------------------------------------------------------------
# welch_t_test()
# ---------------------------------------------------------------------------


def test_welch_t_test_returns_none_when_either_group_has_fewer_than_2_samples():
    assert welch_t_test([1], [1, 2, 3]) is None
    assert welch_t_test([1, 2, 3], [1]) is None
    assert welch_t_test([], [1, 2, 3]) is None


def test_welch_t_test_returns_none_when_a_score_is_nan_or_infinite():
    # Regression: NaN raised ZeroDivisionError; inf gave t inf, p 0.
    assert welch_t_test([1, math.nan, 3], [0.5, 0.7]) is None
    assert welch_t_test([1, 2, 3], [1, math.inf]) is None


def test_welch_t_test_detects_a_meaningful_difference_between_groups():
    baseline = [82, 85, 79, 88, 81, 84, 86, 80, 83, 87]
    variant = [65, 68, 62, 70, 64, 67, 69, 63, 66, 71]
    result = welch_t_test(baseline, variant)
    assert result.diff > 0, "baseline mean should exceed variant mean"
    assert result.p < 0.05, f"p-value should flag real shift, got {result.p}"
    assert result.glass_d > 0.8, f"Glass's delta should indicate large effect, got {result.glass_d}"


def test_welch_t_test_uses_glass_delta_baseline_std_not_pooled_cohen_d():
    # Regression: Cohen's d pools std across groups, assuming equal variance.
    # Glass's delta divides by baseline std only, consistent with Welch's
    # unequal-variance assumption. This test pins the denominator.
    baseline = [80, 81, 82, 83, 84]  # std ~1.58
    variant = [70, 60, 80, 50, 90]  # std much larger
    result = welch_t_test(baseline, variant)
    expected_glass_d = abs(result.diff) / result.baseline_std
    assert abs(result.glass_d - expected_glass_d) < 1e-9, "Glass's delta must equal |diff| / baseline_std"


def test_welch_t_test_handles_zero_variance_groups_without_nan():
    # Regression: se==0 previously produced NaN for t and p.
    result = welch_t_test([50, 50, 50, 50], [60, 60, 60, 60])
    assert math.isfinite(result.diff)
    assert result.p == 0


def test_welch_t_test_returns_glass_d_99_sentinel_when_baseline_std_is_0_and_diff_nonzero():
    # inf breaks JSON serialization and comparison thresholds. 99 signals
    # "off-scale because baseline has no variance."
    result = welch_t_test([80, 80, 80], [70, 70, 70])
    assert result.glass_d == 99
    assert math.isfinite(result.glass_d), "glass_d must be JSON-serializable"


def test_welch_t_test_returns_glass_d_0_when_both_groups_have_zero_variance_and_identical_means():
    result = welch_t_test([80, 80, 80], [80, 80, 80])
    assert result.glass_d == 0
    assert result.diff == 0


def test_welch_t_test_returns_near_zero_t_when_groups_have_identical_distribution():
    a = [80, 82, 84, 86, 88, 90, 78, 81, 83, 85]
    b = [80, 82, 84, 86, 88, 90, 78, 81, 83, 85]
    result = welch_t_test(a, b)
    assert result.diff == 0
    assert result.t == 0


def test_welch_t_test_with_two_constant_arms_and_different_means():
    r = welch_t_test([50, 50, 50], [60, 60, 60])
    assert r is not None
    # t takes the sign of diff, -10 here, as scipy's does; se == 0 is the check.
    assert r.t == -math.inf
    assert r.df == 4
    assert r.se == 0
    assert r.glass_d == 99


def test_welch_t_test_reads_two_arms_at_the_same_constant_decimal_as_identical():
    # Regression: a plain mean drifts by an ulp with n, so these gave t inf,
    # p 0 and glass_d 99 instead of no difference at all.
    for c, na, nb in [(0.1, 10, 3), (0.95, 10, 7), (0.9, 10, 3), (1e-12, 17, 50)]:
        r = welch_t_test([c] * na, [c] * nb)
        assert r is not None
        assert (r.t, r.p, r.glass_d, r.diff) == (0, 1, 0, 0), (c, na, nb)
    assert descriptive_stats([0.1] * 10).mean == 0.1


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_descriptive_stats_and_welch_t_test_take_the_plain_mean_when_scores_are_more_than_dbl_max_apart():
    # Regression: the deviations from the first score overflowed, so the mean
    # came out -inf, std nan, and welch_t_test(a, b) raised ZeroDivisionError.
    # 0.2.0's plain mean is finite here; the std still overflows, as it did.
    a, b = [1.5e308, -1.5e308, 1e308], [1.0, 2.0, 3.0]
    s = descriptive_stats(a)
    assert s is not None
    assert s.mean == 1e308 / 3
    assert s.std == math.inf
    for x, y, sign in [(a, b, 1), (b, a, -1)]:
        r = welch_t_test(x, y)
        assert r is not None
        assert math.isfinite(r.diff) and math.copysign(1, r.diff) == sign, r.diff
        assert math.isnan(r.t) and math.isnan(r.p)


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_descriptive_stats_takes_the_mean_as_the_sum_of_score_over_n_when_the_sums_overflow():
    # Regression: a partial sum of the deviations, and of the scores, passes
    # DBL_MAX here (math.fsum raises), though the mean is in range, and the
    # first four came out infinite. [1e308, 1e308] has been exact since the
    # mean was centered on the first score; 0.2.0's plain mean overflowed there.
    big = sys.float_info.max
    for values, mean in [
        ([1e308, 1e308, -1e308, -1e308], 0.0),
        ([-1e308, -1e308, 1e308, 1e308], 0.0),
        ([0, 1e308, 1e308], 2 * (1e308 / 3)),
        ([0, big, big], 2 * (big / 3)),
        ([1e308, 1e308], 1e308),
    ]:
        s = descriptive_stats(values)
        assert s is not None
        assert s.mean == mean, values


# Hard sums and the float exact_sum (math.fsum) gives for each. The
# cross-validation suite holds the JS sum to this one on the same inputs.
EXACT_SUMS = [
    ("empty", [], 0.0),
    ("negative zero", [-0.0], 0.0),
    ("0.1 + 0.2 + 0.3, 0.6000000000000001 summed left to right", [0.1, 0.2, 0.3], 0.6),
    ("ten tenths", [0.1] * 10, 1.0),
    ("cancellation", [1, 1e100, 1, -1e100], 2.0),
    ("cancellation at 1e16", [1e16, 1, -1e16], 1.0),
    ("half to even across partials", [1e-16, 1, 1e16], 1e16 + 2),
    ("1e308 mix", [1e308, -1e308, 1e308], 1e308),
    ("1e308 mix whose partial sum overflows", [1e308, 1e308, -1e308, -1e308], 0.0),
    (
        "DBL_MAX mix whose partial sum overflows",
        [sys.float_info.max, sys.float_info.max, -sys.float_info.max],
        sys.float_info.max,
    ),
    ("overflow", [1e308, 1e308], math.inf),
    ("negative overflow", [-1e308, -1e308], -math.inf),
    ("a subnormal left once overflowing terms cancel", [1e308, 1e308, -1e308, -1e308, 5e-324], 5e-324),
    ("a negative subnormal left once overflowing terms cancel", [-1e308, -1e308, 1e308, 1e308, -5e-324], -5e-324),
    ("DBL_MAX plus half its ulp, which ties to infinity", [sys.float_info.max, 2.0**970], math.inf),
    ("DBL_MAX plus half its ulp, less DBL_MAX", [sys.float_info.max, 2.0**970, -sys.float_info.max], 2.0**970),
    (
        "a tie after an overflow, rounded down to even",
        [*([sys.float_info.max] * 2), *([-sys.float_info.max] * 2), 1, 2.0**-53],
        1.0,
    ),
    (
        "a tie after an overflow, rounded up to even",
        [*([sys.float_info.max] * 2), *([-sys.float_info.max] * 2), 1 + 2.0**-52, 2.0**-53],
        1 + 2.0**-51,
    ),
    ("an infinity after an overflowing partial sum", [1e308, 1e308, -math.inf], -math.inf),
    ("NaN after an overflowing partial sum", [1e308, 1e308, math.nan], math.nan),
    ("subnormals", [5e-324, 5e-324, 5e-324], 1.5e-323),
    ("a subnormal left by cancellation", [1, 1e-320, -1], 1e-320),
    ("the smallest normal less a subnormal", [2.2250738585072014e-308, -5e-324], 2.225073858507201e-308),
    ("an infinity", [math.inf, 1], math.inf),
    ("infinities of both signs", [math.inf, -math.inf], math.nan),
    ("NaN", [1, math.nan], math.nan),
]


def test_exact_sum_gives_the_correctly_rounded_sum_on_hard_cases():
    for label, values, expected in EXACT_SUMS:
        got = exact_sum(values)
        assert got == expected or (math.isnan(got) and math.isnan(expected)), label
        assert math.copysign(1, got) == math.copysign(1, expected) or math.isnan(got), label


def test_exact_sum_matches_an_exact_fraction_sum_on_random_mixed_magnitudes():
    # Each value is m * 2^k with |m| < 2^53, so Fraction sums it exactly and
    # float() of that rounds once, half to even.
    rng = random.Random(12345)
    for _ in range(500):
        terms = [(rng.randrange(-(2**53) + 1, 2**53), rng.randrange(-100, 100)) for _ in range(rng.randint(1, 40))]
        # Some cancellation: half the time, repeat a term with the opposite sign.
        if rng.random() < 0.5:
            terms.append((-terms[0][0], terms[0][1]))
        values = [math.ldexp(m, k) for m, k in terms]
        assert exact_sum(values) == float(sum(Fraction(v) for v in values)), values


def test_welch_t_test_pins_t_df_and_p_at_unequal_variances():
    # scipy.stats.ttest_ind([80,81,82,83,84], [70,60,80,50,90], equal_var=False)
    r = welch_t_test([80, 81, 82, 83, 84], [70, 60, 80, 50, 90])
    assert r is not None
    assert r.t == pytest.approx(1.6886341073527005, abs=1e-12)
    assert r.df == pytest.approx(4.07999200079992, abs=1e-12)
    assert r.p == pytest.approx(0.16515649717911493, abs=1e-12)


def test_welch_t_test_squares_by_multiplying_as_js_does():
    # Regression: ** 2 goes through C pow, which gave df 3.951127071973703
    # here; x * x gives the ...704 both bindings now share.
    r = welch_t_test([88, 55, 82], [65, 63, 30])
    assert r is not None
    assert r.df == 3.951127071973704


# ---------------------------------------------------------------------------
# required_n()
# ---------------------------------------------------------------------------


def test_required_n_is_the_exact_noncentral_t_answer_per_arm():
    # Regression: an early formula omitted the factor of 2 and returned 21.
    # The z-approximation gives 41; the exact answer (statsmodels TTestIndPower) is 42.
    assert required_n(8, 5) == 42
    assert required_n(16, 5) == 162
    assert required_n(8, 10) == 12


def test_required_n_matches_cohen_power_tables():
    # alpha 0.05 two-sided, power 0.80: d = 0.2 / 0.5 / 0.8 -> 394 / 64 / 26 per group
    assert required_n(1, 0.2) == 394
    assert required_n(1, 0.5) == 64
    assert required_n(1, 0.8) == 26


def test_required_n_ignores_the_sign_of_delta_and_never_returns_below_2():
    assert required_n(8, -5) == required_n(8, 5)
    assert required_n(0, 5) == 2
    assert required_n(1, 100) == 2


def test_required_n_scales_with_variance():
    assert required_n(16, 5) > required_n(8, 5)


def test_required_n_scales_inversely_with_effect_size():
    assert required_n(8, 2) > required_n(8, 10)


def test_required_n_returns_inf_for_zero_delta():
    assert required_n(8, 0) == math.inf


def test_required_n_at_std_1_sits_on_the_exact_welch_boundary_for_mid_size_d():
    # required_n's power at these n clears 0.80 by under 0.004, so a df off by
    # one (2n - 3 for 2n - 2) moves the answer up by one. Paired counts ride along.
    for d, welch, paired in [(1.06, 15, 10), (1.41, 9, 7), (1.64, 7, 6), (1.8, 6, 5)]:
        assert required_n(1, d) == welch, f"d={d}"
        assert required_n_paired(1, d) == paired, f"d={d}"


def test_required_n_takes_the_bisection_branch_at_large_n():
    # scipy power is 0.80000002 at 826596 and 0.79999954 at 826595. Only an n
    # this large sends the search through the bisection step that raises lo.
    assert required_n(6.491892124788057, 0.028290668449373238) == 826596


def test_required_n_returns_the_z_value_past_the_exact_limit():
    # Past EXACT_N_LIMIT (1e8) the z guess comes back unsearched. Just past the
    # limit, a search would still move it, so a higher limit fails the second pin.
    assert required_n(2.1, 1e-5) == 692271192570
    assert required_n(1, 3.2e-4) == 153298433


# ---------------------------------------------------------------------------
# paired_t_test()
# ---------------------------------------------------------------------------


def test_paired_t_test_returns_none_for_mismatched_lengths_or_fewer_than_2_items():
    assert paired_t_test([1, 2], [1]) is None
    assert paired_t_test([1], [2]) is None


def test_paired_t_test_returns_none_when_a_score_is_nan_or_infinite():
    assert paired_t_test([1, 2, 3], [1, math.nan, 3]) is None
    assert paired_t_test([1, 2, 3], [1, 2, -math.inf]) is None
    assert paired_t_test([math.inf, 2], [math.inf, 3]) is None


def test_paired_t_test_matches_scipy_ttest_rel():
    # scipy.stats.ttest_rel([80,72,91,65,77], [78,70,90,62,76])
    r = paired_t_test([80, 72, 91, 65, 77], [78, 70, 90, 62, 76])
    assert r is not None
    assert r.t == pytest.approx(4.810702354423639, abs=1e-9)
    assert r.p == pytest.approx(0.008580918721924785, abs=1e-9)
    assert r.df == 4
    assert r.n == 5
    assert r.diff == pytest.approx(1.8, abs=1e-12)


def test_paired_t_test_finds_a_shift_that_item_difficulty_hides_from_welch_t_test():
    # Items vary widely in difficulty; the variant adds ~2 points to each.
    base = [40, 55, 62, 70, 78, 85, 91, 48, 66, 73]
    vari = [42, 57, 63, 72, 80, 88, 92, 50, 69, 75]
    welch = welch_t_test(base, vari)
    paired = paired_t_test(base, vari)
    assert welch is not None and paired is not None
    assert welch.p > 0.5
    assert paired.p < 0.001


def test_paired_t_test_returns_dz_99_sentinel_when_every_difference_is_identical_and_nonzero():
    r = paired_t_test([5, 6, 7], [4, 5, 6])
    assert r is not None
    assert r.dz == 99
    assert r.p == 0
    assert r.se == 0


def test_paired_t_test_returns_the_sentinel_when_the_differences_spread_rounds_to_0():
    # Regression: arms on opposite sides of 0 whose differences agree to a few
    # ulps, or differences near 1e-170, raised ZeroDivisionError here.
    for a, b in [
        ([1, 1.0000000000000022], [-1, -1]),
        ([0.5, 0.5000000000000011], [-0.5, -0.5]),
        ([60, 60.000000000000085, 60.00000000000017], [-40, -40, -40]),
        ([0.3, 0.3, 0.3000000000000005], [-0.3, -0.3, -0.3]),
        ([0, 1e-170], [0, 0]),
    ]:
        r = paired_t_test(a, b)
        assert r is not None
        assert (r.dz, r.sd_diff, r.se, r.p) == (99, 0, 0, 0), (a, b)


def test_paired_t_test_calls_differences_flat_up_to_8_ulps_of_the_largest_score():
    # 64 is a power of 2, so its ulp is 64 * eps and the edge is exactly 8
    # ulps: differences spanning 6 ulps are no spread, 9 ulps a real one.
    ulp = math.ulp(64)
    base = [64.0] * 4
    flat = paired_t_test(base, [v + i * 2 * ulp for i, v in enumerate(base)])
    assert [flat.dz, flat.sd_diff, flat.se, flat.p] == [99, 0, 0, 0]
    # Differences 0, 3, 6 and 9 ulps: sample std sqrt(15) ulps, |dz| 4.5 / sqrt(15).
    real = paired_t_test(base, [v + i * 3 * ulp for i, v in enumerate(base)])
    assert real.sd_diff == pytest.approx(math.sqrt(15) * ulp, rel=1e-12)
    assert abs(real.dz) == pytest.approx(4.5 / math.sqrt(15), abs=1e-9)


def test_paired_t_test_gives_t_the_sign_of_diff_when_every_difference_is_the_same():
    assert paired_t_test([5, 6, 7], [4, 5, 6]).t == math.inf
    assert paired_t_test([4, 5, 6], [5, 6, 7]).t == -math.inf


def test_paired_t_test_returns_dz_0_and_p_1_when_arms_are_identical():
    r = paired_t_test([5, 6, 7], [5, 6, 7])
    assert r is not None
    assert r.dz == 0
    assert r.p == 1


# ---------------------------------------------------------------------------
# required_n_paired()
# ---------------------------------------------------------------------------


def test_required_n_paired_is_the_exact_noncentral_t_answer():
    # No factor of 2, but the paired test has half the degrees of freedom, so it is
    # not exactly half of required_n. statsmodels TTestPower gives 23 and 34.
    assert required_n_paired(8, 5) == 23
    assert required_n_paired(1, 0.5) == 34
    assert required_n_paired(8, 15) == 5


def test_required_n_paired_ignores_the_sign_of_delta_and_never_returns_below_2():
    assert required_n_paired(8, -5) == required_n_paired(8, 5)
    assert required_n_paired(0, 5) == 2


def test_required_n_paired_returns_inf_for_zero_delta():
    assert required_n_paired(8, 0) == math.inf


def test_required_n_paired_takes_the_exact_noncentral_t_at_df_1():
    # At two items nc reaches 17.08 and scipy's power just clears 0.80 (0.808 to
    # 0.820), so 2 is the answer. The normal shortcut past |nc| 37 is far off at
    # df 1: switched on below nc 17.08, it gives 3 here.
    for d in [11.75, 12, 12.08]:
        assert required_n_paired(1, d) == 2, d


def test_required_n_required_n_paired_and_needed_are_exact_at_millions_of_runs():
    # The JS binding was one off on each of these; Python matched the exact answer.
    assert required_n(1, 0.0031293263670743973) == 1603006
    assert required_n(1, 0.002406579227202222) == 2710419
    assert required_n(1, 0.0006020988607437198) == 43301307
    assert required_n(1, 0.0004934995186935081) == 64455970
    assert required_n(1, 0.00043318213387067334) == 83655701
    assert required_n_paired(1, 0.0008603777463324598) == 10602991
    assert required_n_paired(6.2405075662553875, 0.007377923430113166) == 5615370
    v = verdict([0, 0], [1, 0], 0.0003149497482671578, paired=True)
    assert v is not None
    assert v.needed == 77453966


def test_required_n_and_required_n_paired_answer_at_extreme_spread_to_target_ratios():
    # Regression: Python divided by zero on subnormal spreads, and JS returned
    # Infinity past a ratio of about 1e154, where these are the answers.
    assert required_n(2e-300, 1e10) == 2
    assert required_n(1e-160, 1) == 2
    assert required_n(1, 1e200) == 2
    assert required_n(5e-324, 5e-324) == 17
    assert required_n_paired(5e-324, 5e-324) == 10
    assert required_n_paired(1e-320, 1) == 2


# ---------------------------------------------------------------------------
# p_value()
# ---------------------------------------------------------------------------


# References are 2 * scipy.stats.t.sf(t, df).
def test_p_value_matches_scipy_at_small_and_fractional_df():
    assert p_value(11, 1) == pytest.approx(0.057715876752608954, abs=1e-9)
    assert p_value(20, 1) == pytest.approx(0.03180450251235275, abs=1e-9)
    assert p_value(5, 1.5) == pytest.approx(0.06537576762115618, abs=1e-9)
    assert p_value(3.0, 10) == pytest.approx(0.013343655022569572, abs=1e-9)


def test_p_value_uses_the_t_distribution_not_the_normal_at_df_30():
    # The normal approximation would report ~0.050 here.
    assert p_value(1.96, 30) == pytest.approx(0.05934231289605049, abs=1e-9)


def test_p_value_handles_t_0_and_t_inf():
    assert p_value(0, 10) == 1
    assert p_value(math.inf, 10) == 0


def test_p_value_ignores_the_sign_of_t():
    # Regression: a negative t returned 2 * sf(t), a value above 1.
    assert p_value(-2.5, 20) == p_value(2.5, 20)
    assert p_value(-math.inf, 10) == 0


def test_p_value_and_t_critical_at_infinite_df():
    # The normal limit: 2 * scipy.stats.norm.sf(1) and scipy.stats.norm.ppf(0.975).
    assert p_value(1, math.inf) == pytest.approx(0.31731050786291415, abs=1e-12)
    assert t_critical(math.inf) == pytest.approx(1.959963984540054, abs=1e-12)


def test_approx_p_value_is_an_alias_of_p_value():
    # approx_p_value is a wrapper function here, not the same object as in JS,
    # so there is no identity check to mirror; the value check is shared.
    assert approx_p_value(2.5, 7.3) == p_value(2.5, 7.3)


# ---------------------------------------------------------------------------
# t_critical()
# ---------------------------------------------------------------------------


# References are scipy.stats.t.ppf(0.975, df).
def test_t_critical_matches_scipy_at_integer_fractional_and_large_df():
    assert t_critical(1) == pytest.approx(12.706204736174694, abs=1e-9)
    assert t_critical(1.5) == pytest.approx(6.016663104427927, abs=1e-9)
    assert t_critical(12) == pytest.approx(2.1788128296672284, abs=1e-9)
    assert t_critical(100) == pytest.approx(1.983971518523552, abs=1e-9)
    assert t_critical(1000) == pytest.approx(1.9623390808264078, abs=1e-9)


def test_t_critical_finds_the_quantile_below_df_0_02():
    # Two independently built Decimal references agree on these; scipy's inverse fails below about
    # df 0.013. Holding the value just below the switch to 1e-13 pins the series through
    # its a^8 term.
    assert t_critical(0.019999999999999997) == pytest.approx(8.026113906397507e63, rel=1e-13)
    assert t_critical(0.008) == pytest.approx(1.9084681959631213e161, rel=1e-13)
    assert t_critical(0.005) == pytest.approx(5.6930352325670096e258, rel=1e-13)
    assert t_critical(0.0043) == pytest.approx(1.2066604060334155e301, rel=1e-13)


def test_t_critical_meets_scipy_where_it_switches_to_the_small_df_expansion():
    assert t_critical(0.019999999999999997) == pytest.approx(t_critical(0.02), rel=1e-12)


def test_t_critical_returns_inf_where_the_quantile_passes_the_largest_double():
    assert t_critical(0.004200348367595723) == math.inf
    assert math.isfinite(t_critical(0.004200348367595724))
    assert t_critical(1e-320) == math.inf
    assert t_critical(5e-324) == math.inf


def test_t_critical_holds_scipy_to_1e_15_past_df_1e5():
    assert t_critical(3206010) == pytest.approx(1.9599647244853784, abs=1e-15)
    assert t_critical(1e8) == pytest.approx(1.9599640082627663, abs=1e-15)
    assert t_critical(1e12) == pytest.approx(1.9599639845424262, abs=1e-15)
    assert t_critical(1e20) == pytest.approx(1.9599639845400538, abs=1e-15)


def test_t_critical_returns_0_for_df_le_0():
    assert t_critical(0) == 0


# ---------------------------------------------------------------------------
# verdict()
# ---------------------------------------------------------------------------

BASE = [80.1, 82.4, 79.0, 83.5, 81.2, 80.6, 82.9, 79.8]


def test_verdict_says_cant_tell_when_the_interval_spans_no_change_and_the_target():
    v = verdict(BASE[:4], [83.9, 81.2, 86.0, 84.7], 3)
    assert v.verdict == "cant_tell"
    assert v.reason == "underpowered"
    assert v.needed == 16


def test_verdict_calls_a_significant_shift_by_direction_and_flips_it_for_lower_is_better():
    down = [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2]
    assert verdict(BASE, down, 3).verdict == "regressed"
    assert verdict(BASE, down, 3, lower_is_better=True).verdict == "improved"


LONG = [80 + ((i * 7) % 11) / 5 for i in range(60)]


def test_verdict_says_no_change_only_when_the_ci_rules_out_the_target():
    v = verdict(LONG, LONG[::-1], 1)
    assert v.verdict == "no_change"
    assert v.reason == "within_target"


def test_verdict_calls_a_significant_shift_inside_the_target_no_change():
    v = verdict(LONG, [x - 0.3 for x in LONG], 3)
    assert v.p < 0.05
    assert v.verdict == "no_change"
    assert v.reason == "below_target"


def test_verdict_refuses_when_both_arms_have_zero_spread():
    for a, b in [
        ([0.1, 0.1, 0.1], [0.2, 0.2, 0.2]),
        ([0.3, 0.3, 0.1 + 0.2], [0.4, 0.4, 0.4]),
    ]:
        v = verdict(a, b, 0.05)
        assert (v.verdict, v.reason, v.needed, v.constant_arm) == ("cant_tell", "zero_spread", None, None)


def test_verdict_tests_one_constant_arm_and_names_it():
    up = verdict([0.1, 0.1, 0.1], [0.2, 0.25, 0.3], 0.05)
    assert (up.verdict, up.constant_arm) == ("improved", "baseline")
    down = verdict([0.2, 0.25, 0.3], [0.1, 0.1, 0.1], 0.05)
    assert (down.verdict, down.constant_arm) == ("regressed", "variant")
    assert verdict(BASE, [x + 1 for x in BASE], 3).constant_arm is None


def test_verdict_names_a_constant_paired_arm_and_keeps_dz():
    # Paired differences still have spread when just one arm is constant.
    base = [0.5] * 5
    vari = [0.78, 0.81, 0.73, 0.79, 0.76]
    up = verdict(base, vari, 0.05, paired=True)
    assert (up.verdict, up.constant_arm, up.effect_name) == ("improved", "baseline", "dz")
    assert up.effect is not None and math.isfinite(up.effect) and up.effect > 0
    down = verdict(vari, base, 0.05, paired=True)
    assert (down.verdict, down.constant_arm, down.effect_name) == ("regressed", "variant", "dz")
    assert down.effect is not None and math.isfinite(down.effect) and down.effect > 0
    flat = verdict(base, [0.75] * 5, 0.05, paired=True)
    assert (flat.verdict, flat.reason, flat.constant_arm, flat.effect) == ("cant_tell", "zero_spread", None, None)
    assert verdict([0.3, 0.3, 0.1 + 0.2], [0.4, 0.5, 0.6], 0.05, paired=True).constant_arm == "baseline"
    # Both arms constant up to rounding: the differences keep a rounding-sized
    # spread, which is no spread either.
    dust = verdict([1, 1.0000000000000011], [1.0000000000000011, 1], 1e-13, paired=True)
    assert (dust.verdict, dust.reason, dust.constant_arm, dust.spread, dust.effect) == (
        "cant_tell",
        "zero_spread",
        None,
        0,
        None,
    )


def test_verdict_reports_the_effect_as_none_when_there_is_no_spread_to_scale_it_by():
    # Regression: 0.1.x reported Glass's delta sentinel, 99 (or 0), as the effect.
    base = verdict([0.8, 0.8, 0.8, 0.8, 0.8], [0.84, 0.79, 0.86, 0.83, 0.81], 0.03)
    assert base.constant_arm == "baseline"
    assert base.effect is None
    assert all(isinstance(x, float) and math.isfinite(x) for x in [base.ci_lo, base.ci_hi, base.p])
    # Equal means gave the 0 sentinel, which is no more an effect size than 99.
    assert verdict([5, 5, 5], [4, 5, 6], 1).effect is None
    # A constant variant leaves the baseline std as the scale, so the effect stays a number.
    vari = verdict([0.84, 0.79, 0.86, 0.83, 0.81], [0.8, 0.8, 0.8, 0.8, 0.8], 0.03)
    assert vari.constant_arm == "variant"
    assert vari.effect is not None and math.isfinite(vari.effect) and vari.effect > 0


def test_verdict_reports_the_ci_p_and_effect_as_none_with_no_spread_at_all():
    # Regression: 0.1.x reported placeholders: ci_lo = ci_hi = shift, p 0 or 1, effect 99 or 0.
    for a, b, paired in [
        ([80, 80, 80], [85, 85, 85], False),
        ([5, 5, 5], [5, 5, 5], False),
        ([0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5], True),
        ([1, 2, 3], [1, 2, 3], True),
    ]:
        v = verdict(a, b, 1, paired=paired)
        assert v.reason == "zero_spread"
        assert [v.ci_lo, v.ci_hi, v.p, v.effect, v.needed] == [None, None, None, None, None]
        assert math.isfinite(v.shift)


def test_verdict_refuses_on_zero_spread_instead_of_calling_it():
    v = verdict([0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5], 0.1, paired=True)
    assert v.verdict == "cant_tell"
    assert v.reason == "zero_spread"


def test_verdict_reports_shift_as_variant_minus_baseline():
    v = verdict(BASE[:4], [83.9, 81.2, 86.0, 84.7], 3)
    assert abs(v.shift - 2.7) < 1e-9
    assert v.ci_lo < v.shift < v.ci_hi


def test_verdict_reports_the_spread_it_sized_from():
    # power --sd-diff or --std takes it to size the next run.
    a = [40, 55, 62, 70, 78, 85, 91, 48, 66, 73]
    b = [42, 57, 63, 72, 80, 88, 92, 50, 69, 75]
    paired = verdict(a, b, 1, paired=True)
    assert paired.spread == paired_t_test(a, b).sd_diff
    assert list(asdict(paired))[-3:] == ["needed", "spread", "constant_arm"]
    # Welch: the pooled std of both arms, which power sizes a two-array pilot from.
    vari = [83.9, 81.2, 86.0, 84.7]
    pooled = math.sqrt((descriptive_stats(BASE[:4]).std ** 2 + descriptive_stats(vari).std ** 2) / 2)
    assert verdict(BASE[:4], vari, 3).spread == pytest.approx(pooled, abs=1e-12)
    # The same float steps as JS and the CLI's pooled std. Regression: from
    # math.hypot(3, 3) / sqrt(2) this was 2.9999999999999996, and from JS's
    # Math.hypot 3.
    assert verdict([47, 50, 53], [49, 52, 55], 1).spread == 3
    # No spread is measured, not undefined: 0, not None.
    assert verdict([80, 80, 80], [85, 85, 85], 3).spread == 0
    assert verdict([0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5], 0.1, paired=True).spread == 0


def test_verdict_returns_none_for_invalid_input():
    assert verdict([1], [1, 2], 1) is None
    assert verdict([1, 2, 3], [1, 2], 1, paired=True) is None
    assert verdict([1, 2, 3], [4, 5, 6], 0) is None
    assert verdict([1, 2, 3], [4, 5, 6], float("nan")) is None
    # No missing-target case: target is a required positional argument here,
    # so omitting it is a TypeError, not None. The JS options bag can omit it.
    assert verdict([1, 2, math.nan], [4, 5, 6], 1) is None
    assert verdict([1, 2, 3], [4, 5, math.inf], 1, paired=True) is None


def test_verdict_returns_none_when_lower_is_better_is_not_true_or_false():
    # Regression: None or a string made every significant result improved, a
    # regression included. This one drops 3.25 points: regressed, or improved
    # with lower_is_better True.
    drop = [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2]
    for lower_is_better in [0, 1, None, "false"]:
        assert verdict(BASE, drop, 1, lower_is_better=lower_is_better) is None, lower_is_better
    assert verdict(BASE, drop, 1, lower_is_better=False).verdict == "regressed"
    assert verdict(BASE, drop, 1, lower_is_better=True).verdict == "improved"


def test_verdict_takes_a_numpy_bool_for_lower_is_better():
    # Regression: the True-or-False check refused numpy bools, which 0.2.0 read
    # correctly, so a flag read from numpy or pandas gave None.
    drop = [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2]
    for flag, expected in [(np.False_, "regressed"), (np.True_, "improved"), (np.array([False, True])[1], "improved")]:
        v = verdict(BASE, drop, 1, lower_is_better=flag)
        assert v is not None and v.verdict == expected, flag
        assert type(v.lower_is_better) is bool


def test_verdict_calls_a_paired_improvement_significant():
    v = verdict([40, 55, 62, 70, 78, 85, 91, 48, 66, 73], [42, 57, 63, 72, 80, 88, 92, 50, 69, 75], 1, paired=True)
    assert (v.verdict, v.reason, v.needed) == ("improved", "significant", 10)
    assert v.effect == pytest.approx(3, abs=1e-12)


def test_verdict_counts_the_paired_items_needed_at_df_n_minus_1():
    # At df n the search would stop one item early, at 5.
    v = verdict([40, 55, 62, 70, 78], [41, 58, 64, 74, 80], 2.75, paired=True)
    assert v.needed == 6


def test_verdict_sizes_a_welch_run_when_one_spread_is_under_1e_154_of_the_other():
    # The variance ratio underflows to 0, so df is n - 1. This divided by zero.
    v = verdict([0, 1000, 2000], [0, 1e-160, 2e-160], 100)
    assert v is not None
    assert (v.verdict, v.reason, v.needed, v.constant_arm) == ("cant_tell", "underpowered", 1540, None)


# ---------------------------------------------------------------------------
# CLI (eval_kit.cli). Mirrors the CLI tests in js/test/stats.test.mjs;
# tests/cross-validation/ holds the two CLIs to the same bytes.
# ---------------------------------------------------------------------------


@pytest.fixture
def score_file(tmp_path):
    count = iter(range(1000))

    def write(data) -> str:
        path = tmp_path / f"scores-{next(count)}.json"
        path.write_text(json.dumps(data))
        return str(path)

    return write


@pytest.fixture
def cli(capsys):
    def run(*args: str) -> tuple[int, str, str]:
        code = main(list(args))
        out, err = capsys.readouterr()
        return code, out, err

    return run


def test_cli_unexpected_exception_exits_2_with_one_line(monkeypatch, capsys):
    # Regression: it escaped main(), so Python printed a traceback and exited 1,
    # which --gate reads as regressed.
    import eval_kit.cli

    real_say = eval_kit.cli._say

    def broken(text: str, stream: object = None) -> None:
        if stream is None:
            raise RuntimeError("injected")
        real_say(text, stream)

    monkeypatch.setattr(eval_kit.cli, "_say", broken)
    assert main(["power", "--std", "8", "--target", "5"]) == 2
    assert capsys.readouterr() == (
        "",
        "eval-kit: internal error, a bug in eval-kit and not in your input. "
        "Please report it: https://github.com/TracineHQ/eval-kit/issues\n",
    )


def test_cli_reads_a_closed_stdin_as_empty(cli, score_file, monkeypatch):
    # Regression: a closed fd 0 leaves sys.stdin as None, and reading it raised
    # (a traceback and exit 1 in 0.2.0). Node reopens fd 0 on /dev/null, so the
    # JS CLI reads it as empty.
    monkeypatch.setattr(sys, "stdin", None)
    r = cli("compare", "--baseline", "-", "--variant", score_file([1.5, 2.5]), "--target", "1", "--gate")
    assert r == (2, "", "eval-kit: stdin is not valid JSON\n")


def test_cli_drops_an_error_when_stderr_is_closed(cli, monkeypatch):
    # Regression: with sys.stderr None the error went to stdout, where a --json
    # reader expects JSON. Node reopens a closed fd 2 on /dev/null.
    monkeypatch.setattr(sys, "stderr", None)
    assert cli("compare", "--baseline", "missing.json", "--variant", "missing.json", "--target", "1") == (2, "", "")


GATE_LOW = [70.1, 71.4, 69.0, 72.5, 70.3, 71.1]
GATE_HIGH = [80.1, 81.4, 79.0, 82.5, 80.3, 81.1]


@pytest.mark.parametrize(("base", "var", "code"), [(GATE_LOW, GATE_HIGH, 0), (GATE_HIGH, GATE_LOW, 1)])
def test_cli_keeps_the_gate_code_when_the_reader_leaves(score_file, base, var, code):
    # Regression: writing to a pipe whose reader had left raised BrokenPipeError,
    # and the CLI exited 120 with a traceback. Node drops the write and keeps
    # the exit code.
    args = ["compare", "--baseline", score_file(base), "--variant", score_file(var), "--target", "3", "--gate"]
    for extra in ([], ["--json"]):
        read, write = os.pipe()
        os.close(read)
        try:
            r = subprocess.run([sys.executable, "-m", "eval_kit", *args, *extra], stdout=write, stderr=subprocess.PIPE)
        finally:
            os.close(write)
        assert (r.returncode, r.stderr) == (code, b"")


def test_cli_exits_2_with_one_line_when_stdout_cannot_be_written(score_file):
    # Regression: a failed write was dropped, so --gate exited with the
    # verdict's code (0 here, improved) and left the output empty. A write to
    # a read-only fd fails with EBADF.
    base, vari, sink = score_file(GATE_LOW), score_file(GATE_HIGH), score_file([])
    for args in (["compare", "--baseline", base, "--variant", vari, "--target", "3", "--gate"], ["--version"]):
        with open(sink, "rb") as stdout:
            r = subprocess.run([sys.executable, "-m", "eval_kit", *args], stdout=stdout, stderr=subprocess.PIPE)
        assert (r.returncode, r.stderr) == (2, b"eval-kit: cannot write stdout: Bad file descriptor\n"), args


@pytest.fixture
def cli_json(cli):
    def run(*args: str) -> dict:
        code, out, err = cli(*args, "--json")
        assert code == 0, err
        return json.loads(out)

    return run


PILOT_BASE = [80.1, 82.4, 79.0, 83.5]
PILOT_VARI = [83.9, 81.2, 86.0, 84.7]


def test_cli_small_nonzero_paired_spread_stays_visible(cli, score_file):
    # Mirrored in js/test/stats.test.mjs.
    base = score_file({"a": 0.70, "b": 0.75, "c": 0.80, "d": 0.72, "e": 0.78})
    vari = score_file({"a": 0.73, "b": 0.78, "c": 0.84, "d": 0.75, "e": 0.81})
    for command in ("compare", "power"):
        code, out, err = cli(command, "--baseline", base, "--variant", vari, "--target", "0.03")
        assert code == 0, err
        assert "4.5e-3" in out


def test_cli_power_sizes_two_arrays_as_independent_runs_from_the_pooled_std(cli, cli_json, score_file):
    # Regression: 0.1.0 paired two arrays by index, answered in items, and
    # refused unequal lengths with a --paired error nobody had asked for.
    base, vari = score_file(PILOT_BASE), score_file(PILOT_VARI)
    pooled = math.sqrt((descriptive_stats(PILOT_BASE).std ** 2 + descriptive_stats(PILOT_VARI).std ** 2) / 2)
    r = cli_json("power", "--baseline", base, "--variant", vari, "--target", "3")
    assert r["design"] == "welch"
    assert r["spread"] == pytest.approx(pooled, abs=1e-12)
    assert r["needed"] == required_n(pooled, 3)
    _, out, _ = cli("power", "--baseline", base, "--variant", vari, "--target", "3")
    assert out.startswith("9 runs per arm ") and "(pooled std 2.05 from 4 and 4 runs," in out

    code, out, err = cli("power", "--baseline", base, "--variant", score_file([*PILOT_VARI, 85.1]), "--target", "3")
    assert code == 0, err
    assert "runs per arm" in out
    # A lone baseline array still sizes runs from its std.
    assert cli("power", "--baseline", base, "--target", "3")[1] == (
        "9 runs per arm to detect a 3-point shift (baseline std 2.06 from 4 runs, 80% power, alpha 0.05)\n"
    )


def test_cli_power_pairs_a_pilot_only_when_compare_would(cli, cli_json, score_file):
    base, vari = score_file(PILOT_BASE), score_file(PILOT_VARI)
    by_index = cli_json("power", "--baseline", base, "--variant", vari, "--target", "3", "--paired")
    assert by_index["design"] == "paired"
    assert by_index["spread"] == paired_t_test(PILOT_BASE, PILOT_VARI).sd_diff
    assert by_index["needed"] == required_n_paired(by_index["spread"], 3)

    obj_base, obj_vari = score_file({"a": 40, "b": 55, "c": 62}), score_file({"c": 65, "a": 42, "b": 56})
    for args in [
        ["--baseline", base, "--variant", vari, "--target", "3"],
        ["--baseline", base, "--variant", vari, "--target", "3", "--paired"],
        ["--baseline", obj_base, "--variant", obj_vari, "--target", "1"],
    ]:
        assert cli_json("power", *args)["design"] == cli_json("compare", *args)["design"], args

    code, _, err = cli("power", "--baseline", base, "--variant", score_file([1, 2, 3]), "--target", "3", "--paired")
    assert code == 2
    assert err == "eval-kit: --paired needs equal lengths (baseline 4, variant 3)\n"


def test_cli_power_warns_when_there_is_no_spread_to_size_from(cli, cli_json, score_file):
    minimum = "With no spread to size from, 2 is the minimum, not a plan."
    flat = score_file([0.8, 0.8, 0.8, 0.8, 0.8])
    cases = [
        (["--std", "0"], "A std of 0 means every run scores the same. That is a ceiling or a broken harness;"),
        (["--baseline", flat], "Every baseline run scored the same (0.80). That is a ceiling or a broken harness;"),
        (
            ["--baseline", flat, "--variant", flat],
            "Every run in both arms scored the same. That is a ceiling or a broken harness;",
        ),
        (["--sd-diff", "0"], "An sd of 0 means every item moves by the same amount. That is usually a broken harness;"),
        (
            ["--baseline", score_file({"a": 1, "b": 2}), "--variant", score_file({"a": 2, "b": 3})],
            "Every item moved by exactly the same amount. That is usually a broken harness;",
        ),
    ]
    for args, cause in cases:
        code, out, err = cli("power", *args, "--target", "3")
        assert code == 0, err
        lines = out.rstrip().split("\n")
        assert re.fullmatch(
            r"2 (runs per arm|items) to detect a 3-point shift \(.* 0\.00( from \d+( and \d+)? (runs|items))?, "
            r"80% power, alpha 0\.05\)",
            lines[0],
        ), lines[0]
        assert lines[1] == cause
        assert lines[2].endswith(minimum), lines[2]

    # One constant arm in a two-arm pilot: sized from the other arm, with compare's warning.
    _, out, _ = cli(
        "power", "--baseline", flat, "--variant", score_file([0.84, 0.79, 0.86, 0.83, 0.81]), "--target", "0.03"
    )
    assert out.rstrip().split("\n")[1:] == [
        "Every baseline run scored the same (0.80). That is a ceiling or a broken harness;",
        "check which before trusting this number.",
    ]
    _, out, _ = cli(
        "power",
        "--baseline",
        score_file([0.5] * 5),
        "--variant",
        score_file([0.78, 0.81, 0.73, 0.79, 0.76]),
        "--target",
        "0.05",
        "--paired",
    )
    assert out.rstrip().split("\n")[1:] == [
        "Every baseline item scored the same (0.50). That is a ceiling or a broken harness;",
        "check which before trusting this number.",
    ]
    # --json prints no warning; spread 0 is the signal there.
    assert cli_json("power", "--std", "0", "--target", "3") == {
        "design": "welch",
        "target": 3,
        "spread": 0,
        "needed": 2,
        "nBaseline": None,
        "nVariant": None,
        "constantArm": None,
    }
    assert (
        cli_json(
            "power",
            "--baseline",
            score_file([0.5] * 5),
            "--variant",
            score_file([0.78, 0.81, 0.73, 0.79, 0.76]),
            "--target",
            "0.05",
            "--paired",
        )["constantArm"]
        == "baseline"
    )
    # Constant up to rounding counts as constant, as in verdict().
    near = cli_json(
        "power",
        "--baseline",
        score_file([0.3, 0.3, 0.1 + 0.2]),
        "--variant",
        score_file([0.78, 0.81, 0.73]),
        "--target",
        "0.05",
        "--paired",
    )
    assert near["constantArm"] == "baseline"
    dust = cli_json(
        "power",
        "--baseline",
        score_file([1, 1.0000000000000011]),
        "--variant",
        score_file([1.0000000000000011, 1]),
        "--target",
        "1e-13",
        "--paired",
    )
    assert (dust["spread"], dust["needed"], dust["constantArm"]) == (0, 2, None)


def test_cli_power_refuses_a_lone_object_pilot(cli, cli_json, score_file):
    # Regression: 0.2.0 sized per-item scores keyed by id as independent runs,
    # which asks for the wrong design and the wrong n.
    items = {"a": 2.0, "b": 3.0, "c": 2.5, "d": 4.0, "e": 3.5, "f": 3.0}
    base = score_file(items)
    code, out, err = cli("power", "--baseline", base, "--target", "1")
    assert code == 2
    assert out == ""
    assert err == (
        f"eval-kit: {base} is keyed by item id, so it sizes paired items: add --variant from the same items, "
        "or give --sd-diff\n"
    )
    # The same items in both arms size the paired design, and the line names the pilot size.
    vari = score_file({"a": 0.5, "b": 0.5, "c": 0.5, "d": 5, "e": 4.5, "f": 7})
    assert cli("power", "--baseline", base, "--variant", vari, "--target", "1")[1] == (
        "50 items to detect a 1-point shift (sd of differences 2.47 from 6 items, 80% power, alpha 0.05)\n"
    )
    assert cli_json("power", "--baseline", base, "--variant", vari, "--target", "1") == {
        "design": "paired",
        "target": 1,
        "spread": paired_t_test(list(items.values()), [0.5, 0.5, 0.5, 5, 4.5, 7]).sd_diff,
        "needed": 50,
        "nBaseline": 6,
        "nVariant": 6,
        "constantArm": None,
    }


def test_cli_refuses_a_repeated_value_flag(cli, score_file):
    # Regression: 0.2.0 silently used the last value, so --target 100 --target 3 tested at 3.
    base, vari = score_file(PILOT_BASE), score_file(PILOT_VARI)
    for args, flag in [
        (["compare", "--baseline", base, "--variant", vari, "--target", "100", "--target", "3"], "--target"),
        (["compare", "--baseline", base, "--variant", vari, "--target=100", "--target", "3"], "--target"),
        (["compare", "--baseline", base, "--variant", vari, "--variant", base, "--target", "3"], "--variant"),
        (["power", "--std", "2", "--std=1", "--target", "3"], "--std"),
        (["power", "--std", "1", "--target", "1", "--target", "2", "--std", "2"], "--target"),
    ]:
        code, out, err = cli(*args)
        assert code == 2, args
        assert out == ""
        assert err == f"eval-kit: {flag} given more than once\nRun eval-kit --help for usage.\n", args
    # Boolean flags may repeat.
    assert cli("power", "--std", "2", "--target", "3", "--json", "--json")[0] == 0


def test_cli_names_a_bad_flag_the_way_parse_args_does(cli):
    # Regression: the JS CLI passed parseArgs' own text through for --help=1, and
    # this one said "unknown option: --" for --=x, where parseArgs names "=x".
    # A token is flag=value only when an = comes after its first letter.
    for token, message in [
        ("--help=1", "--help takes no value"),
        ("--=x", "unknown option: --=x"),
        ("--=", "unknown option: --="),
        ("--=x=y", "unknown option: --"),
    ]:
        assert cli("power", token) == (2, "", f"eval-kit: {message}\nRun eval-kit --help for usage.\n"), token


def test_cli_counts_the_smaller_welch_arm_as_the_runs_you_have(cli, score_file):
    # Welch adds runs to both arms, so with 12 and 4 the count to beat is 4, in
    # either order. Counting 12 would drop the line at target 4 and misstate it at 2.5.
    twelve = score_file([*PILOT_BASE, 81.2, 80.6, 82.9, 79.8, 81.7, 80.9, 82.2, 81.4])
    four = score_file(PILOT_VARI)
    for base, vari in [(twelve, four), (four, twelve)]:
        for target, needed in [("4", 8), ("2.5", 16)]:
            code, out, err = cli("compare", "--baseline", base, "--variant", vari, "--target", target)
            assert code == 0, err
            line = f"Resolving it takes {needed} runs per arm at the spread seen so far; you have 4."
            assert line in out.splitlines(), f"target {target}:\n{out}"


def test_cli_compare_prints_the_ci_p_and_effect_as_undefined_when_neither_arm_has_spread(cli, cli_json, score_file):
    # Regression: 0.1.0 printed glassD 99.00, p < 0.001 and a zero-width CI here.
    at80, at85 = score_file([80, 80, 80, 80, 80]), score_file([85, 85, 85, 85, 85])
    for vari, shift in [(at85, "+5.00"), (at80, "+0.00")]:
        code, out, _ = cli("compare", "--baseline", at80, "--variant", vari, "--target", "3", "--gate")
        assert code == 3
        assert f"  shift     {shift}  95% CI undefined\n  p         undefined\n" in out, out
        assert "  glassD    undefined (no spread in either arm)\n" in out, out
        assert "CAN'T TELL. Every run in both arms scored the same." in out, out
    _, out, _ = cli("compare", "--baseline", at80, "--variant", at85, "--target", "3", "--paired")
    assert "  dz        undefined (no spread in the item differences)\n" in out, out

    # --json keeps its shape and reports what the data cannot define as null.
    v = cli_json("compare", "--baseline", at80, "--variant", at85, "--target", "3")
    assert list(v) == [JSON_KEYS.get(k, k) for k in asdict(verdict([1, 2], [3, 4], 1))]
    fields = ["verdict", "reason", "shift", "ciLo", "ciHi", "p", "effect", "needed", "constantArm"]
    assert [v[k] for k in fields] == ["cant_tell", "zero_spread", 5, None, None, None, None, None, None]
    paired_json = cli_json("compare", "--baseline", at80, "--variant", at85, "--target", "3", "--paired")
    assert [paired_json[k] for k in ["ciLo", "ciHi", "p", "effect"]] == [None, None, None, None]
    # One constant baseline: a real CI and p; the effect is off-scale in text and null in --json.
    one_args = [
        "compare",
        "--baseline",
        score_file([0.8, 0.8, 0.8, 0.8, 0.8]),
        "--variant",
        score_file([0.84, 0.79, 0.86, 0.83, 0.81]),
        "--target",
        "0.03",
    ]
    _, out, _ = cli(*one_args)
    assert "95% CI [-0.01, +0.06]\n  p         0.098\n  glassD    off-scale (the baseline has no spread)\n" in out, out
    one_json = cli_json(*one_args)
    assert one_json["effect"] is None
    assert all(isinstance(one_json[k], float) for k in ["ciLo", "ciHi", "p"])


def test_cli_compare_prints_the_spread_line(cli, score_file):
    base, vari = score_file(PILOT_BASE), score_file(PILOT_VARI)
    _, out, _ = cli("compare", "--baseline", base, "--variant", vari, "--target", "3")
    assert out.split("\n")[6] == "  spread    2.05 (pooled std)"
    _, out, _ = cli(
        "compare",
        "--baseline",
        score_file({"a": 40, "b": 55, "c": 62}),
        "--variant",
        score_file({"a": 42, "b": 56, "c": 65}),
        "--target",
        "1",
    )
    assert out.split("\n")[6] == "  spread    1.00 (sd of differences)"


def test_cli_refuses_scores_that_are_all_0_or_1(cli, score_file):
    # Regression: before the refusal, 40 pass/fail items (29 and 33 passes) printed
    # IMPROVED, p 0.044, from a paired t-test; the exact sign test gives 0.125.
    base, vari = score_file([1, 0, 1, 1]), score_file([1, 1, 1, 0])
    for extra in [[], ["--gate"], ["--json"]]:
        code, out, err = cli("compare", "--baseline", base, "--variant", vari, "--target", "0.05", *extra)
        assert (code, out) == (2, "")
        assert err == (
            "eval-kit: every score in both arms is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail "
            "data, so compare refuses it; use an exact binomial or Bayesian method instead.\n"
        )
    code, out, err = cli("power", "--baseline", base, "--target", "0.05")
    assert (code, out) == (2, "")
    assert err == (
        "eval-kit: every pilot score is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, "
        "so power refuses it; use an exact binomial or Bayesian method instead.\n"
    )
    # One score that is not 0 or 1 runs the test.
    code, _, _ = cli("compare", "--baseline", base, "--variant", score_file([1, 1, 1, 0.5]), "--target", "0.05")
    assert code == 0


def test_cli_gate_holds_on_a_constant_arm_unless_the_verdict_is_regressed(cli, score_file):
    # Regression: 0.1.x exited 0 on an improved verdict over a constant baseline,
    # while the text said to check the harness before trusting it.
    flat = score_file([0.8, 0.8, 0.8, 0.8, 0.8])
    up = score_file([0.86, 0.84, 0.88, 0.85, 0.87])
    down = score_file([0.74, 0.76, 0.72, 0.75, 0.73])
    near = score_file([0.8, 0.81, 0.79, 0.8, 0.8])
    cases = [
        ("constant baseline, improved", flat, up, "IMPROVED.", 3),
        ("constant baseline, no change", flat, near, "NO CHANGE.", 3),
        ("constant baseline, regressed", flat, down, "REGRESSED.", 1),
        ("constant variant, improved", down, flat, "IMPROVED.", 3),
        ("constant variant, regressed", up, flat, "REGRESSED.", 1),
    ]
    for label, base, vari, call, code in cases:
        args = ["compare", "--baseline", base, "--variant", vari, "--target", "0.05"]
        gated_code, gated_out, _ = cli(*args, "--gate")
        assert gated_code == code, label
        assert f"\n{call} " in gated_out, f"{label}: {gated_out}"
        # Only the exit code changes: the verdict and the text are the same as without --gate.
        plain_code, plain_out, _ = cli(*args)
        assert plain_code == 0, label
        assert plain_out == gated_out, label


def test_cli_refuses_a_repeated_item_id(cli, tmp_path):
    # Regression: 0.2.0 kept the last score for a repeated id, so this baseline
    # compared as n=3, mean 2.20, and 3 of its 6 scores vanished. json.dumps
    # cannot write a repeated key, so the files are raw text.
    count = iter(range(1000))

    def raw(text: str) -> str:
        path = tmp_path / f"raw-{next(count)}.json"
        path.write_text(text)
        return str(path)

    base = raw('{"r1":1.9,"r1":2.4,"r1":2.1,"r2":3.0,"r2":3.3,"r3":1.2}')
    vari = raw('{"r1":1.6,"r2":2.9,"r3":1.0}')
    hint = "give each item one score (average repeated calls first; not for pass/fail calls)"
    r = cli("compare", "--baseline", base, "--variant", vari, "--target", "1", "--lower-is-better")
    assert r == (2, "", f'eval-kit: {base} repeats item id "r1"; {hint}\n')
    # The first id whose second occurrence comes first, decoded and quoted.
    order = raw('{"a\\n": 1, "b": 2, "b": 3, "a\\u000a": 4}')
    assert cli("power", "--baseline", order, "--target", "1")[2] == f'eval-kit: {order} repeats item id "b"; {hint}\n'
    # Only the top-level object holds item ids; a nested repeat is the wrong shape.
    nested = raw('{"a": {"x": 1, "x": 2}, "b": 1}')
    assert cli("compare", "--baseline", nested, "--variant", vari, "--target", "1")[2] == (
        f'eval-kit: {nested} must be a JSON array of numbers or an object of {{"item id": number}}\n'
    )
