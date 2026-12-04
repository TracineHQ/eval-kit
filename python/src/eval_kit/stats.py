"""eval_kit.stats -- Statistical confidence for LLM evaluation.

LLM scores are non-deterministic. The same prompt, same model, same input
produces different scores every run. This module tells you whether a change
is real or noise.

Built for rubric-based LLM evals where you're comparing baseline vs variant
runs and need to know: did this actually help?

What's in here:
  - Descriptive stats with 95% CI (t-distribution, Bessel's correction)
  - Welch's t-test (independent runs, unequal variance)
  - Paired t-test (same items scored in both arms)
  - Glass's delta and Cohen's dz effect sizes
  - Power analysis (how many runs or items do you need?)
  - Exact p-values and critical values via scipy.stats.t
  - verdict(): improved / regressed / no_change / cant_tell

This is the Python binding. The JS binding at ../../../js/ implements the
same function surface without scipy. CI cross-validates the two against
the reference implementation (scipy) to 1e-9.

Author: Anthony Ledesma
Copyright 2026 TracineHQ
Licensed under the Apache License, Version 2.0.
See LICENSE and NOTICE files at repository root.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, copysign, exp, fsum, inf, isfinite, log, nan, sqrt
from typing import Literal

import numpy as np
from scipy import stats as sp

# z-critical values, used only to seed the exact sample-size search.
Z_95 = 1.959963984540054  # two-tailed, alpha = 0.05
Z_POWER_80 = 0.8416212335729143  # one-tailed, power = 0.80
EXACT_N_LIMIT = 1e8
TARGET_POWER = 0.8


@dataclass
class Stats:
    """Descriptive statistics with 95% CI."""

    n: int
    mean: float
    std: float
    cv: float
    min: float
    max: float
    range: float
    se: float
    ci_lo: float
    ci_hi: float
    ci_margin: float


@dataclass
class WelchResult:
    """Welch's t-test result with Glass's delta effect size."""

    t: float
    df: float
    p: float
    diff: float
    se: float
    glass_d: float
    baseline_std: float


@dataclass
class VerdictResult:
    """The decision from verdict(). shift is variant minus baseline. None
    marks what the data cannot define; see verdict()."""

    verdict: Literal["improved", "regressed", "no_change", "cant_tell"]
    reason: Literal["significant", "below_target", "within_target", "underpowered", "zero_spread"]
    design: Literal["welch", "paired"]
    target: float
    lower_is_better: bool
    shift: float
    ci_lo: float | None
    ci_hi: float | None
    p: float | None
    effect: float | None
    effect_name: Literal["glassD", "dz"]
    n_baseline: int
    n_variant: int
    needed: float | None
    spread: float
    constant_arm: Literal["baseline", "variant"] | None = None


@dataclass
class PairedResult:
    """Paired t-test result with Cohen's dz effect size."""

    t: float
    df: float
    p: float
    diff: float
    se: float
    dz: float
    sd_diff: float
    n: int


# Below this df, t_critical inverts the leading term of the t tail, as JS's tCritical does.
SMALL_DF = 0.02
# zeta(n) for n = 2..9, and ln 20 = -ln(0.05), for _small_df_t_critical.
_ZETA = (
    0.0, 0.0, 1.6449340668482264, 1.2020569031595942, 1.0823232337111381, 1.03692775514337,
    1.0173430619844492, 1.008349277381923, 1.0040773561979444, 1.0020083928260821,
)  # fmt: skip
_LN_2 = 0.6931471805599453
_LN_20 = 2.995732273553991


def _small_df_t_critical(df: float) -> float:
    """Below df 0.02, the same inversion of the t tail's leading term as JS's
    smallDfTCritical, whose comment derives it. scipy's inverse fails further down: it
    stops at 1e100 below about df 0.013 (scipy 1.13) or near 1e152 below df 0.0085 (1.18)."""
    # The exact quantile passes the largest double between this df and the double below it.
    if df < 0.004200348367595724:
        return inf
    a = df / 2
    terms = 0.0
    for n in range(9, 1, -1):
        terms = (terms + (-1 if n % 2 else 1) * (2 - 2**n) * _ZETA[n] / n) * a
    log_a_beta = 2 * a * _LN_2 + terms * a
    try:
        return exp((_LN_20 - log_a_beta) / df + log(df) / 2)
    except OverflowError:  # math.exp raises where JS's Math.exp gives Infinity
        return inf


def t_critical(df: float) -> float:
    """t-critical value for 95% CI (two-tailed, alpha=0.05).

    Below df 0.02 it inverts the t tail's leading term, as JS does; elsewhere it is
    scipy's inverse t-CDF, whose precision varies by scipy version.
    """
    if df <= 0:
        return 0.0
    if df < SMALL_DF:
        return _small_df_t_critical(df)
    return float(sp.t.ppf(0.975, df))


def exact_sum(values: Sequence[float]) -> float:
    """The sum of values, correctly rounded: math.fsum. The JS binding's
    exactSum ports the same algorithm, so both give the same float. A pairwise
    or running sum can differ from it in the last bit, which at scores near
    4e6 is the last digit the CLI prints.

    NaN in, NaN out; infinities of both signs give NaN (fsum raises there).
    Where a partial sum passes DBL_MAX (fsum raises there too), it sums the
    values again as fractions, which is exact, and rounds once: the sum, or
    the infinity it rounds to.
    """
    try:
        return fsum(values)
    except OverflowError:
        special = [v for v in values if not isfinite(v)]
        if special:
            return float(sum(special))  # as IEEE adds them: NaN, or an infinity
        total = sum(map(Fraction, values), Fraction(0))
        try:
            return float(total)  # int / int, correctly rounded
        except OverflowError:
            return inf if total > 0 else -inf
    except ValueError:
        return nan


def descriptive_stats(values: Sequence[float]) -> Stats | None:
    """Descriptive statistics with 95% confidence interval.

    Uses Bessel-corrected sample variance (ddof=1). At n = 1, std, se and
    ci_margin are 0 by construction (no spread estimate), not a claim of
    precision; the t-tests refuse n < 2 for this reason. Returns None for
    empty input, or when a value is NaN or infinite.
    """
    n = len(values)
    if n == 0:
        return None
    arr = np.asarray(values, dtype=float)
    if not np.isfinite(arr).all():
        return None
    # Sum deviations from the first value: a constant array's mean is then that
    # value exactly, whatever n. A plain mean drifts by an ulp with n, so two
    # arms at the same 0.1 would differ by 1e-17 and read as significant.
    # Scores more than DBL_MAX apart overflow those deviations, and huge ones
    # their sum; take the mean there as the sum of each score / n, which cannot
    # overflow, and deviations from it. Every sum is exact_sum, as in JS.
    v0 = float(arr[0])
    with np.errstate(over="ignore", invalid="ignore"):
        offset = exact_sum((arr - v0).tolist()) / n
        if not isfinite(v0 + offset):
            v0 = 0.0
            offset = exact_sum((arr / n).tolist())
        dev = arr - v0 - offset
        squares = (dev * dev).tolist()
    mean = v0 + offset
    # Identical values have zero spread, up to floating-point dust (0.1 + 0.2
    # vs 0.3); don't let rounding say otherwise.
    lo, hi = float(arr.min()), float(arr.max())
    flat = hi - lo <= 8 * np.finfo(float).eps * max(abs(lo), abs(hi))
    std = sqrt(exact_sum(squares) / (n - 1)) if n > 1 and not flat else 0.0
    cv = (std / abs(mean)) * 100 if mean != 0 else 0.0
    se = std / sqrt(n) if n > 1 else 0.0
    t = t_critical(n - 1) if n > 1 else 0.0
    margin = t * se
    return Stats(
        n=n,
        mean=mean,
        std=std,
        cv=cv,
        min=float(arr.min()),
        max=float(arr.max()),
        range=float(arr.max() - arr.min()),
        se=se,
        ci_lo=mean - margin,
        ci_hi=mean + margin,
        ci_margin=margin,
    )


def p_value(abs_t: float, df: float) -> float:
    """Two-tailed p-value from a t-statistic. Exact via scipy. The sign of t
    is ignored, as in the JS binding."""
    return float(2.0 * sp.t.sf(abs(abs_t), df))


def approx_p_value(abs_t: float, df: float) -> float:
    """Alias of p_value, kept for compatibility with 0.0.x."""
    return p_value(abs_t, df)


def welch_t_test(a: Sequence[float], b: Sequence[float]) -> WelchResult | None:
    """Welch's t-test (unequal variance, two-sample).

    t is diff / se at the Welch-Satterthwaite df, and p comes from scipy's
    t distribution; the cross-validation suite holds both to
    scipy.stats.ttest_ind(equal_var=False). Effect size is Glass's delta
    (baseline std as denominator), consistent with the unequal-variance
    assumption. With no spread in either group, t is 0 when the means match
    and infinite with the sign of diff otherwise.

    Glass's delta sentinel when baseline std is 0: 99 (not inf) so the
    result is JSON-serializable. 0 when both groups are identical.
    verdict() reports None instead of either sentinel, and instead of p
    when neither group has spread. Returns None when either group holds
    fewer than 2 scores, or a score is NaN or infinite.
    """
    sa = descriptive_stats(a)
    sb = descriptive_stats(b)
    if sa is None or sb is None or sa.n < 2 or sb.n < 2:
        return None

    diff = sa.mean - sb.mean

    if sa.std > 0:
        glass_d = abs(diff) / sa.std
    else:
        glass_d = 0.0 if diff == 0 else 99.0

    # Squared standard errors in units of the larger std, so spreads near
    # 1e-100 or 1e+100 don't underflow or overflow when squared again for df.
    # Squares multiply: ** 2 goes through C pow, which can round differently
    # from JS.
    scale = max(sa.std, sb.std)
    r_a = sa.std / scale if scale > 0 else 0.0
    r_b = sb.std / scale if scale > 0 else 0.0
    u_a, u_b = r_a * r_a / sa.n, r_b * r_b / sb.n
    se = scale * sqrt(u_a + u_b)

    # Zero-variance short circuit. scipy gives t = +-inf with the sign of diff
    # and p 0 here, or nan for both when the means are equal, and rounding can
    # leave it a huge finite t instead. Return the exact limits.
    if se == 0:
        return WelchResult(
            t=0.0 if diff == 0 else copysign(inf, diff),
            df=sa.n + sb.n - 2,
            p=1.0 if diff == 0 else 0.0,
            diff=diff,
            se=0.0,
            glass_d=glass_d,
            baseline_std=sa.std,
        )

    # t and p from the scaled standard errors and scipy's t distribution.
    # scipy.stats.ttest_ind squares variances directly, and near 1e-100 that
    # underflows to a silent df = 1; the cross-validation suite still holds
    # this to ttest_ind on ordinary data.
    df = (u_a + u_b) * (u_a + u_b) / (u_a * u_a / (sa.n - 1) + u_b * u_b / (sb.n - 1))
    t = diff / se
    p = p_value(abs(t), df)
    return WelchResult(
        t=t,
        df=df,
        p=p,
        diff=diff,
        se=se,
        glass_d=glass_d,
        baseline_std=sa.std,
    )


def paired_t_test(a: Sequence[float], b: Sequence[float]) -> PairedResult | None:
    """Paired t-test on per-item differences.

    Use when the same eval items are scored in both arms. Pairing cancels
    item difficulty, so it detects a shift with far fewer items than an
    unpaired test. For independent full runs, use welch_t_test.

    t is the mean difference over its standard error, both from exact sums
    as in JS, and p comes from scipy's t distribution; the cross-validation
    suite holds both to scipy.stats.ttest_rel. Effect size is Cohen's dz
    (|mean difference| / std of differences), with sentinel 99 when every
    difference is identical and nonzero (0 when the arms are identical),
    with p 0 (or 1). verdict() reports dz, p and the CI as None there
    instead. diff is mean(a - b), so positive means the variant scored
    lower. Returns None when the sequences differ in length, hold fewer
    than 2 items, or a score is NaN or infinite.
    """
    if len(a) != len(b) or len(a) < 2:
        return None
    d = descriptive_stats([x - y for x, y in zip(a, b, strict=True)])
    if d is None:
        return None
    df = d.n - 1

    # Every item moved by the same amount, up to floating-point rounding in
    # a - b. scipy gives t = +-inf and p 0 here (nan when every difference is
    # 0), or ~1e15 with a cancellation warning when rounding leaves a sliver.
    # descriptive_stats can also flatten the differences on its own: its
    # rounding scale is the largest difference, up to twice the largest score
    # when the arms have opposite signs, and a spread near 1e-170 squares to 0.
    scale = max(max(abs(x) for x in a), max(abs(y) for y in b))
    if d.std == 0 or d.range <= 8 * np.finfo(float).eps * scale:
        return PairedResult(
            t=0.0 if d.mean == 0 else copysign(inf, d.mean),
            df=df,
            p=1.0 if d.mean == 0 else 0.0,
            diff=d.mean,
            se=0.0,
            dz=0.0 if d.mean == 0 else 99.0,
            sd_diff=0.0,
            n=d.n,
        )

    t = d.mean / d.se
    return PairedResult(
        t=t,
        df=df,
        p=p_value(abs(t), df),
        diff=d.mean,
        se=d.se,
        dz=abs(d.mean) / d.std,
        sd_diff=d.std,
        n=d.n,
    )


def _t_test_power(df: float, nc: float) -> float:
    """Power of a two-sided t-test at alpha = 0.05 with noncentrality nc.

    The lower tail uses nct.sf(tc, df, -nc), which equals nct.cdf(-tc, df, nc)
    but stays finite where scipy's direct cdf returns nan (large nc).
    """
    tc = t_critical(df)
    if abs(nc) > 37:
        # scipy's nct returns nan out here; use the normal approximation
        # (Abramowitz & Stegun 26.7.10), as the JS binding does. Power is ~1.
        def cdf(t: float) -> float:
            return float(sp.norm.cdf((t * (1 - 1 / (4 * df)) - nc) / sqrt(1 + t * t / (2 * df))))

        return 1 - cdf(tc) + cdf(-tc)
    # scipy 1.13's nct warns "divide by zero" on stderr for a subnormal nc; the
    # clipped result is right, and the JS binding prints nothing.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return float(sp.nct.sf(tc, df, nc) + sp.nct.sf(tc, df, -nc))


def _smallest_n(guess_raw: float, test: Callable[[int], bool]) -> float:
    """Smallest n >= 2 that passes a test that stays passed as n grows (power
    reaching 0.80, a CI narrowing). Start from a z-based guess, gallop to
    bracket the exact boundary, then bisect: a few
    dozen power evaluations. Past EXACT_N_LIMIT the z guess is returned as is:
    its relative error there is under 1e-5, and the t distribution's precision
    at df ~ 1e9 and up is not worth searching on."""
    if not guess_raw <= EXACT_N_LIMIT:
        return guess_raw
    n = max(2, ceil(guess_raw))

    def passes(m: int) -> bool:
        return m >= 2 and test(m)

    step = 1
    if passes(n):
        hi = n
        while True:
            m = n - step
            if m < 2:
                lo = 1
                break
            if not passes(m):
                lo = m
                break
            hi = m
            step *= 2
    else:
        lo = n
        while True:
            m = n + step
            if m > EXACT_N_LIMIT:
                return inf  # never passes in range (nan input)
            if passes(m):
                hi = m
                break
            lo = m
            step *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if passes(mid):
            hi = mid
        else:
            lo = mid
    return hi


def required_n(std: float, delta: float) -> float:
    """Required runs per arm to detect a given difference in means.

    Two-sample t-test, alpha=0.05 (two-tailed), power=0.80, exact: the
    smallest n whose power under the noncentral t-distribution reaches 0.80.
    Matches statsmodels TTestIndPower and Cohen's tables (d=0.5 needs 64).

    Assumes both arms share the baseline's spread. If the variant's variance
    is r times the baseline's, the true answer is roughly (1 + r) / 2 times
    this: 1.5x for double the variance, 2.5x for double the standard
    deviation. Treat it as a floor when variants drift. Returns at least 2,
    and inf when delta is 0.
    """
    if delta == 0:
        return inf
    if std == 0:
        return 2
    d = abs(delta)
    # Ratios and plain products, not **, so tiny or huge inputs give inf
    # instead of raising.
    guess = 2 * (Z_95 + Z_POWER_80) ** 2 * (std / d) * (std / d)
    return _smallest_n(
        float(ceil(guess)) if isfinite(guess) else guess,
        # d / std first: a tiny std times sqrt(2 / n) would underflow to 0.
        lambda n: _t_test_power(2 * n - 2, d / std * sqrt(n / 2)) >= TARGET_POWER,
    )


def required_n_paired(sd_diff: float, delta: float) -> float:
    """Required number of paired items to detect a given mean difference.

    Paired t-test, alpha=0.05 (two-tailed), power=0.80, exact under the
    noncentral t-distribution. Matches statsmodels TTestPower. sd_diff is
    the standard deviation of per-item differences from a pilot. No factor
    of 2: each item already contributes both arms. Returns at least 2, and
    inf when delta is 0.
    """
    if delta == 0:
        return inf
    if sd_diff == 0:
        return 2
    d = abs(delta)
    guess = (Z_95 + Z_POWER_80) ** 2 * (sd_diff / d) * (sd_diff / d)
    return _smallest_n(
        float(ceil(guess)) if isfinite(guess) else guess,
        lambda n: _t_test_power(n - 1, d / sd_diff * sqrt(n)) >= TARGET_POWER,
    )


def _root_sum_squares(a: float, b: float, k: float = 1.0) -> float:
    """sqrt((a^2 + b^2) / k) for spreads a, b >= 0, scaled by the larger so
    tiny or huge spreads neither underflow nor overflow when squared. Not
    math.hypot: it and JS's Math.hypot can differ in the last bit, where these
    steps are the same in both bindings. k = 2 is the CLI's pooled std, to
    the bit."""
    scale = max(a, b)
    if scale == 0 or scale == inf:
        return scale
    x, y = a / scale, b / scale
    return scale * sqrt((x * x + y * y) / k)


def _resolving_n(se1: float, df_of: Callable[[int], float], target: float) -> float:
    """Smallest n (runs per arm, or items) at which the 95% CI half-width, at
    the spread seen so far, is under half the target. A CI that narrow cannot
    hold both 0 and a shift of target, so the verdict has to be a call. se1 is
    the standard error at n = 1; df_of gives the degrees of freedom at n."""
    q = 2 * Z_95 * se1 / target
    guess = q * q
    return _smallest_n(
        float(ceil(guess)) if isfinite(guess) else guess,
        lambda n: t_critical(df_of(n)) * (se1 / sqrt(n)) < target / 2,
    )


def verdict(
    baseline: Sequence[float],
    variant: Sequence[float],
    target: float,
    paired: bool = False,
    lower_is_better: bool = False,
) -> VerdictResult | None:
    """The decision: did the variant move the score, and can this data say so?

    target is the smallest shift worth acting on, in score units, picked
    before looking at results. Rules, in order:
      - no spread in either arm (or in the paired differences): cant_tell,
        check the harness
      - 95% CI of the shift inside (-target, +target): no_change, even when
        p < 0.05 (reason below_target: real, but smaller than worth acting on)
      - p < 0.05: improved or regressed, by the sign of the shift
    "p < 0.05" is read off the 95% CI (it excludes 0), so the rules and the
    reported CI can never disagree at the rounding edge.
      - otherwise: cant_tell

    shift is variant minus baseline (the opposite sign of welch_t_test's
    diff). needed is the runs per arm (Welch) or items (paired) at which, at
    the spread seen so far, the 95% CI is narrower than half the target on
    each side, so it cannot span both no change and the target: every verdict
    at that n is a call. It sizes from both arms' spread and is None when
    there is no spread to size from. Past 1e8 it is the z-approximation
    (slightly low, by about 1e-8 relative); inf when the target is too small
    for the spread to size at all. For planning a run before collecting
    data, use required_n (80% power to detect a target-sized shift), which is
    smaller.

    spread is the spread the comparison sized from: the sd of the per-item
    differences (paired) or the pooled std of both arms,
    sqrt((sdA^2 + sdB^2) / 2) (Welch). Pass it to power --sd-diff or --std to
    size the next run. It is 0, not None, with no spread: zero spread is
    measured, not undefined.

    What the data cannot define is None, not a placeholder. effect is None
    with no spread to scale it by: reason zero_spread (either design), or a
    constant baseline under Glass's delta (Welch only). In a paired design,
    dz still has the differences as its scale when one arm is constant.
    constant_arm names either constant arm when the comparison has spread;
    it stays None for zero_spread. ci_lo, ci_hi and p are None for reason
    zero_spread. The low-level welch_t_test and
    paired_t_test keep their 99 / 0 sentinels.

    Returns None for invalid input: fewer than 2 values per arm, mismatched
    lengths when paired, a score that is NaN or infinite, a target that is
    not a positive number, or a lower_is_better that is not True or False
    (a numpy bool counts as one).
    """
    if not (isfinite(target) and target > 0):
        return None
    # Any other value would compare unequal in the direction rule below (None,
    # a string) and call every significant result improved, regressions included.
    if not isinstance(lower_is_better, (bool, np.bool_)):
        return None
    lower_is_better = bool(lower_is_better)
    r: WelchResult | PairedResult | None = (
        paired_t_test(baseline, variant) if paired else welch_t_test(baseline, variant)
    )
    if r is None:
        return None

    shift = -r.diff
    margin = 0.0 if r.se == 0 else t_critical(r.df) * r.se
    needed: float | None
    constant_arm: Literal["baseline", "variant"] | None = None
    if isinstance(r, PairedResult):
        baseline_stats = descriptive_stats(baseline)
        variant_stats = descriptive_stats(variant)
        assert baseline_stats is not None and variant_stats is not None
        # Two arms constant only up to rounding can leave the differences a
        # rounding-sized spread; that is no spread either.
        both_flat = baseline_stats.std == 0 and variant_stats.std == 0
        effect, effect_name, flat = r.dz, "dz", r.sd_diff == 0 or both_flat
        spread = 0.0 if flat else r.sd_diff
        if not flat:
            if baseline_stats.std == 0:
                constant_arm = "baseline"
            elif variant_stats.std == 0:
                constant_arm = "variant"
        needed = None if flat else _resolving_n(r.sd_diff, lambda n: n - 1, target)
    else:
        variant_stats = descriptive_stats(variant)
        assert variant_stats is not None
        effect, effect_name = r.glass_d, "glassD"
        spread = _root_sum_squares(r.baseline_std, variant_stats.std, 2)
        # No spread anywhere to test against: almost always a broken harness.
        # One constant arm is fine for Welch (a ceiling, or a harness to
        # check), so the verdict stands and constant_arm names it.
        flat = r.baseline_std == 0 and variant_stats.std == 0
        if not flat and r.baseline_std == 0:
            constant_arm = "baseline"
        elif not flat and variant_stats.std == 0:
            constant_arm = "variant"
        # Welch at equal n per arm: se^2 = (vA + vB) / n, Welch-Satterthwaite df.
        # (1 + r)^2 / (1 + r^2) with r the variance ratio, written as
        # 1 + 2 / (r + 1/r) so no spread, however tiny or huge, gives 0/0.
        needed = None
        if not flat:
            se1 = _root_sum_squares(r.baseline_std, variant_stats.std)
            if constant_arm:
                # One constant arm: the ratio is 0 or inf, and df is n - 1.
                needed = _resolving_n(se1, lambda n: n - 1, target)
            else:
                sd_ratio = variant_stats.std / r.baseline_std
                ratio = sd_ratio * sd_ratio
                # A ratio that underflows to 0 (spreads over 1e154 apart) is
                # df n - 1, as JS gets from 1 / 0 = Infinity.
                factor = 1.0 if ratio == 0 else 1 + 2 / (ratio + 1 / ratio)
                needed = _resolving_n(se1, lambda n: (n - 1) * factor, target)

    significant = shift - margin > 0 or shift + margin < 0
    if flat:
        result, reason = "cant_tell", "zero_spread"
    elif shift - margin > -target and shift + margin < target:
        result = "no_change"
        reason = "below_target" if significant else "within_target"
    elif significant:
        result = "improved" if (shift > 0) != lower_is_better else "regressed"
        reason = "significant"
    else:
        result, reason = "cant_tell", "underpowered"

    # None, not the t-tests' sentinels, for what this data cannot define.
    no_effect = flat or (not paired and constant_arm == "baseline")
    return VerdictResult(
        verdict=result,  # type: ignore[arg-type]
        reason=reason,  # type: ignore[arg-type]
        design="paired" if paired else "welch",
        target=target,
        lower_is_better=lower_is_better,
        shift=shift,
        ci_lo=None if flat else shift - margin,
        ci_hi=None if flat else shift + margin,
        p=None if flat else r.p,
        effect=None if no_effect else effect,
        effect_name=effect_name,  # type: ignore[arg-type]
        n_baseline=len(baseline),
        n_variant=len(variant),
        needed=needed,
        spread=spread,
        constant_arm=constant_arm,
    )
