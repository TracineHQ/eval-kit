/**
 * eval-kit -- Statistical confidence for LLM evaluation
 *
 * LLM scores are non-deterministic. The same prompt, same model, same input
 * produces different scores every run. This library tells you whether a
 * change is real or noise.
 *
 * Built for rubric-based LLM evals where you're comparing baseline vs
 * variant runs and need to know: did this actually help?
 *
 * What's in here:
 *   - Descriptive stats with 95% CI (t-distribution, Bessel's correction)
 *   - Welch's t-test (independent runs, unequal variance)
 *   - Paired t-test (same items scored in both arms)
 *   - Glass's delta and Cohen's dz effect sizes
 *   - Power analysis (how many runs or items do you need?)
 *   - Exact t-distribution p-values and critical values, zero dependencies
 *
 * Quick start:
 *   import { stats, welchTTest, requiredN } from './stats.mjs';
 *
 *   const baselineScores = [82, 85, 79, 88, 81, 84, 86, 80, 83, 87];
 *   const variantScores  = [75, 78, 72, 80, 74, 77, 79, 73, 76, 81];
 *
 *   console.log(welchTTest(baselineScores, variantScores));
 *   // => { t, df, p, diff, se, glassD, baselineStd }
 *
 *   console.log(requiredN(8, 5));
 *   // => 42 (runs per group to detect a 5-point shift)
 *
 * Author: Anthony Ledesma
 * Copyright 2026 TracineHQ
 * Licensed under the Apache License, Version 2.0.
 * See LICENSE and NOTICE files in the repository root.
 */

// z-critical values, used only to seed the exact sample-size search.
const Z_95 = 1.959963984540054;        // two-tailed, alpha = 0.05
const Z_POWER_80 = 0.8416212335729143; // one-tailed, power = 0.80
const TARGET_POWER = 0.8;
const EXACT_N_LIMIT = 1e8;

// Lanczos coefficients (g=7, n=9) for log-gamma, accurate to ~1e-15.
const LANCZOS = [
  0.99999999999980993, 676.5203681218851, -1259.1392167224028,
  771.32342877765313, -176.61502916214059, 12.507343278686905,
  -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
];

function logGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - logGamma(1 - x);
  x -= 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

// Continued fraction for the incomplete beta function (modified Lentz).
function betaContinuedFraction(a, b, x, y = 1 - x) {
  const EPS = 1e-15;
  const TINY = 1e-300;
  let c = 1;
  // 1 - (a + b) x / (a + 1), rewritten in y = 1 - x so that x near 1 with
  // large a (huge df) does not cancel away the leading digits.
  let d = x < 0.5 ? 1 - ((a + b) * x) / (a + 1) : (1 - b + (a + b) * y) / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 300; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < EPS) break;
  }
  return h;
}

// log B(a, b). With b = 1/2 and large a (every t-distribution call), the
// difference logGamma(a + 1/2) - logGamma(a) cancels most of its digits, so
// use its asymptotic series instead: error below 1e-14 from a = 20 up.
function logBeta(a, b) {
  const big = Math.max(a, b);
  if (Math.min(a, b) === 0.5 && big >= 20) {
    const ratio = 0.5 * Math.log(big) - 1 / (8 * big) + 1 / (192 * big ** 3)
      - 1 / (640 * big ** 5) + 17 / (14336 * big ** 7);
    return 0.5 * Math.log(Math.PI) - ratio;
  }
  return logGamma(a) + logGamma(b) - logGamma(a + b);
}

// Regularized incomplete beta function I_x(a, b). Pass y = 1 - x when it
// is known more precisely than 1 - x can be computed (x close to 1).
function regIncompleteBeta(a, b, x, y = 1 - x) {
  if (x <= 0) return 0;
  if (y <= 0) return 1;
  const logX = x < 0.5 ? Math.log(x) : Math.log1p(-y);
  const logY = y < 0.5 ? Math.log(y) : Math.log1p(-x);
  const front = Math.exp(a * logX + b * logY - logBeta(a, b));
  return x < (a + 1) / (a + b + 2)
    ? (front * betaContinuedFraction(a, b, x, y)) / a
    : 1 - (front * betaContinuedFraction(b, a, y, x)) / b;
}

/**
 * Exact two-tailed p-value from a t-statistic, for any df > 0 including
 * Welch's fractional df. Computed from the regularized incomplete beta
 * function; cross-validation holds it to scipy.stats.t.sf within 1e-9
 * relative through df = 1e7 (tail p-values keep their digits) and 1e-9
 * absolute through df = 1e8. df = Infinity gives the normal limit; df <= 0 gives NaN.
 *
 * @param {number} absT - Absolute value of the t-statistic
 * @param {number} df - Degrees of freedom
 * @returns {number} Two-tailed p-value
 */
export function pValue(absT, df) {
  if (!(df > 0) || Number.isNaN(absT)) return NaN;
  if (df === Infinity) return 2 * normalUpperTail(Math.abs(absT));
  const t2 = absT * absT;
  const denom = df + t2;
  return regIncompleteBeta(df / 2, 0.5, df / denom, t2 / denom);
}

/**
 * Alias of pValue, kept for compatibility with 0.0.x. Earlier versions
 * approximated; this one is exact.
 */
export const approxPValue = pValue;

// Below this df, tCritical inverts the leading term of the t tail, as Python's t_critical does.
const SMALL_DF = 0.02;
// zeta(n) for n = 2..9, and ln 20 = -ln(0.05), for smallDfTCritical.
const ZETA = [
  0, 0, 1.6449340668482264, 1.2020569031595942, 1.0823232337111381, 1.03692775514337,
  1.0173430619844492, 1.008349277381923, 1.0040773561979444, 1.0020083928260821,
];
const LN_20 = 2.995732273553991;

// Below df 0.02 the 95% t quantile is past 1e63, so the t tail
// I_{df/(df+t^2)}(df/2, 1/2) equals its leading term, x^a / (a B(a, 1/2)), to far
// below double precision. Inverting it gives ln t = (ln 20 - ln(a B)) / df + ln(df) / 2,
// with ln(a B(a, 1/2)) from its series in a = df/2, which logGamma would lose to
// cancellation. It holds a high-precision reference to 3e-14 at df 0.008, 0.005 and 0.0043;
// rounding ln t, which reaches about 710, limits it to about 1e-13 anywhere.
function smallDfTCritical(df) {
  // The exact quantile passes Number.MAX_VALUE between this df and the double below it.
  if (df < 0.004200348367595724) return Infinity;
  const a = df / 2;
  let terms = 0;
  for (let n = 9; n >= 2; n--) {
    terms = (terms + ((n % 2 ? -1 : 1) * (2 - 2 ** n) * ZETA[n]) / n) * a;
  }
  const logABeta = 2 * a * Math.LN2 + terms * a;
  return Math.exp((LN_20 - logABeta) / df + Math.log(df) / 2);
}

/**
 * t-critical value for a 95% CI (two-tailed, alpha=0.05), for any df > 0.
 * Below df 0.02 it inverts the leading term of the t tail (see smallDfTCritical),
 * the same way Python does, and returns Infinity below df 0.0042, where the
 * quantile passes the largest double. From there through df 250 it
 * inverts pValue by bisection to adjacent doubles, within a few 1e-14 of the
 * exact value for df >= 1. Past that it sums the t quantile's
 * expansion in powers of 1/df: Abramowitz & Stegun 26.7.5 through 1/df^4, plus
 * the next term, g5, within about 3e-15. g5 was checked against a high-precision
 * reference: with it the remaining error falls as 1/df^6, as the next term should.
 * It never rises from one whole-number df to the next, nor anywhere past df 250,
 * where every term is positive. Below that, pValue's rounding can make it rise
 * between adjacent doubles: by a few 1e-14 for df >= 1, and below df 1, where the
 * bisection magnifies that rounding by about 1/df, by up to about 1e-13 of its value
 * just above df 0.02. The step where it switches to the expansion is no larger.
 * Returns 0 for df <= 0 and NaN for NaN df.
 *
 * @param {number} df - Degrees of freedom
 * @returns {number} t-critical value
 */
export function tCritical(df) {
  if (Number.isNaN(df)) return NaN;
  if (df === Infinity) return Z_95;
  if (df <= 0) return 0;
  if (df < SMALL_DF) return smallDfTCritical(df);
  if (df > 250) {
    const z = Z_95;
    const z2 = z * z;
    const g1 = ((z2 + 1) * z) / 4;
    const g2 = (((5 * z2 + 16) * z2 + 3) * z) / 96;
    const g3 = ((((3 * z2 + 19) * z2 + 17) * z2 - 15) * z) / 384;
    const g4 = (((((79 * z2 + 776) * z2 + 1482) * z2 - 1920) * z2 - 945) * z) / 92160;
    const g5 = ((((((27 * z2 + 339) * z2 + 930) * z2 - 1782) * z2 - 765) * z2 + 17955) * z) / 368640;
    return z + (g1 + (g2 + (g3 + (g4 + g5 / df) / df) / df) / df) / df;
  }
  let lo = 0;
  let hi = 1;
  while (pValue(hi, df) > 0.05) hi *= 2;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    if (mid === lo || mid === hi) break;
    if (pValue(mid, df) > 0.05) lo = mid;
    else hi = mid;
  }
  return (lo + hi) / 2;
}

// Regularized upper incomplete gamma Q(a, x): series below a + 1,
// continued fraction above.
function gammaQ(a, x) {
  if (x <= 0) return 1;
  const logFront = -x + a * Math.log(x) - logGamma(a);
  if (x < a + 1) {
    let term = 1 / a;
    let sum = term;
    for (let n = 1; n < 1000; n++) {
      term *= x / (a + n);
      sum += term;
      if (Math.abs(term) < Math.abs(sum) * 1e-16) break;
    }
    return 1 - sum * Math.exp(logFront);
  }
  const TINY = 1e-300;
  let b = x + 1 - a;
  let c = 1 / TINY;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 1000; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < TINY) d = TINY;
    c = b + an / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  return Math.exp(logFront) * h;
}

// P(Z > x) for a standard normal, via erfc(x / sqrt 2) = Q(1/2, x^2 / 2).
// Past |x| = 40 the tail is below the smallest double; return it before
// squaring, so a huge or infinite x does not overflow to NaN.
function normalUpperTail(x) {
  if (x > 40) return 0;
  if (x < -40) return 1;
  const q = 0.5 * gammaQ(0.5, (x * x) / 2);
  return x >= 0 ? q : 1 - q;
}

// Noncentral t CDF, P(T <= t), after Lenth (1989), Applied Statistics AS 243.
// Poisson weights are carried in log space so large noncentrality does not
// underflow. Used for power only, at t = +-tCritical(df), where its absolute
// error against scipy.stats.nct is under 1e-12 for |nc| <= 37 and df up to
// 1e9. Off that t, at large df, both drift: scipy by up to about 4e-9 near
// t = 3, and this code by up to about 3e-11 at df 1e9 just past t = sqrt(10),
// where x * b passes 5 and regIncompleteBeta takes over, falling to about
// 2e-12 by t = 3.5, whatever nc. Do not test it against scipy off the
// critical value. Past |nc| ~ 38 the recurrences lose everything, so switch
// to the normal approximation (Abramowitz & Stegun 26.7.10), where power is
// ~1 anyway.
function noncentralTCdf(t, df, nc) {
  if (Math.abs(nc) > 37) {
    const z = (t * (1 - 1 / (4 * df)) - nc) / Math.sqrt(1 + (t * t) / (2 * df));
    return 1 - normalUpperTail(z);
  }
  const negate = t < 0;
  const tt = negate ? -t : t;
  const del = negate ? -nc : nc;
  let cdf = 0;
  const x = (tt * tt) / (tt * tt + df);
  if (x > 0) {
    const lambda = del * del;
    const sign = del < 0 ? -1 : 1;
    let logP = Math.log(0.5) - 0.5 * lambda;
    let logQ = Math.log(0.5 * Math.sqrt(2 / Math.PI)) - 0.5 * lambda + Math.log(Math.abs(del));
    let pSum = Math.exp(logP);
    let a = 0.5;
    const b = 0.5 * df;
    // (1 - x)^b in log space: Math.pow rounds 1 - x first, an error b times larger.
    const rxb = Math.exp(b * Math.log1p(-x));
    const logB = logBeta(0.5, b);
    let gOdd = 2 * rxb * Math.exp(a * Math.log(x) - logB);
    // I_x(1/2, b). At large b, regIncompleteBeta switches to the symmetric
    // fraction from x ~ 1.5 / b, which drifts by up to 2e-9 at df 1e8. The
    // direct fraction holds 1e-14 out to x * b = 5, and gOdd is its front factor.
    let xOdd = b > 1e4 && x * b < 5 ? gOdd * betaContinuedFraction(a, b, x) : regIncompleteBeta(a, b, x);
    let xEven = 1 - rxb;
    let gEven = b * x * rxb;
    cdf = pSum * xOdd + sign * Math.exp(logQ) * xEven;
    for (let n = 1; n <= 100000; n++) {
      a += 1;
      xOdd -= gOdd;
      xEven -= gEven;
      gOdd *= (x * (a + b - 1)) / a;
      gEven *= (x * (a + b - 0.5)) / (a + 0.5);
      logP += Math.log(lambda / (2 * n));
      logQ += Math.log(lambda / (2 * n + 1));
      const p = Math.exp(logP);
      pSum += p;
      cdf += p * xOdd + sign * Math.exp(logQ) * xEven;
      const errorBound = 2 * (0.5 - pSum) * (xOdd - gOdd);
      if (Math.abs(errorBound) < 1e-14 && n > lambda / 2) break;
    }
  }
  cdf += normalUpperTail(del);
  if (negate) cdf = 1 - cdf;
  return Math.min(1, Math.max(0, cdf));
}

// Power of a two-sided t-test at alpha = 0.05 with noncentrality nc.
function tTestPower(df, nc) {
  const tc = tCritical(df);
  return 1 - noncentralTCdf(tc, df, nc) + noncentralTCdf(-tc, df, nc);
}

// Smallest n >= 2 that passes a test that stays passed as n grows (power
// reaching 0.80, a CI narrowing). Start from a z-based guess, gallop to
// bracket the exact boundary, then bisect: a few
// dozen power evaluations. Past EXACT_N_LIMIT the z guess is returned as is:
// its relative error there is under 1e-5, and the t distribution's precision
// at df ~ 1e9 and up is not worth searching on.
function smallestN(guess, test) {
  if (!(guess <= EXACT_N_LIMIT)) return guess;
  const n = Math.max(2, guess);
  const passes = (m) => m >= 2 && test(m);
  let lo; // fails (or is below 2)
  let hi; // passes
  let step = 1;
  if (passes(n)) {
    hi = n;
    for (;;) {
      const m = n - step;
      if (m < 2) { lo = 1; break; }
      if (!passes(m)) { lo = m; break; }
      hi = m;
      step *= 2;
    }
  } else {
    lo = n;
    for (;;) {
      const m = n + step;
      if (m > EXACT_N_LIMIT) return Infinity; // never passes in range (NaN input)
      if (passes(m)) { hi = m; break; }
      lo = m;
      step *= 2;
    }
  }
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (passes(mid)) hi = mid;
    else lo = mid;
  }
  return hi;
}

/**
 * The sum of values, correctly rounded: the same float as Python's math.fsum,
 * so both bindings agree. A running sum can differ from it in the last bit,
 * which at scores near 4e6 is the last digit the CLI prints.
 *
 * A port of CPython's math.fsum (math_fsum in Modules/mathmodule.c), which is
 * Hettinger's msum recipe after Shewchuk, "Adaptive Precision Floating-Point
 * Arithmetic and Fast Robust Geometric Predicates" (1997). The running sum is
 * a list of non-overlapping partials, smallest first; each value goes in
 * exactly with a two-sum, and the sum is rounded once, half to even.
 *
 * NaN in, NaN out; infinities of both signs give NaN (fsum raises there).
 * Where a partial sum passes DBL_MAX (fsum raises there too), it sums the
 * values again as whole BigInt counts of 2^-1074 and rounds once: the sum, or
 * the infinity it rounds to.
 *
 * @param {number[]} values
 * @returns {number} The correctly rounded sum; 0 for an empty array
 */
export function exactSum(values) {
  const partials = [];
  let special = 0; // NaNs and infinities, added as IEEE adds them
  for (const value of values) {
    let x = value;
    let i = 0;
    for (let j = 0; j < partials.length; j++) {
      let y = partials[j];
      if (Math.abs(x) < Math.abs(y)) {
        const t = x;
        x = y;
        y = t;
      }
      const hi = x + y;
      const lo = y - (hi - x);
      if (lo !== 0) partials[i++] = lo;
      x = hi;
    }
    partials.length = i;
    if (x === 0) continue;
    if (Number.isFinite(x)) {
      partials.push(x);
    } else if (Number.isFinite(value)) {
      return overflowedSum(values);
    } else {
      special += value;
      partials.length = 0;
    }
  }
  if (special !== 0) return special;
  let n = partials.length;
  if (n === 0) return 0;
  let hi = partials[--n];
  let lo = 0;
  while (n > 0) {
    const x = hi;
    const y = partials[--n];
    hi = x + y;
    lo = y - (hi - x);
    if (lo !== 0) break;
  }
  // Half-even rounding across partials: [1e-16, 1, 1e16] rounds up to
  // 1e16 + 2, since the 1e-16 puts the 1 past the halfway point.
  if (n > 0 && ((lo < 0 && partials[n - 1] < 0) || (lo > 0 && partials[n - 1] > 0))) {
    const y = lo * 2;
    const x = hi + y;
    if (y === x - hi) hi = x;
  }
  return hi;
}

// A finite double times 2^1074, as a BigInt: every finite double is a whole
// multiple of 2^-1074, the smallest subnormal.
const F64 = new Float64Array(1);
const U64 = new BigUint64Array(F64.buffer);
function unitsOf(x) {
  F64[0] = x;
  const bits = U64[0];
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & 0xfffffffffffffn;
  const units = exponent === 0 ? fraction : (fraction | (1n << 52n)) << BigInt(exponent - 1);
  return bits >> 63n ? -units : units;
}

// exactSum where a partial sum passes DBL_MAX: the values summed exactly as
// counts of 2^-1074, then rounded once, half to even, as math.fsum would.
function overflowedSum(values) {
  let special = 0; // NaNs and infinities, added as IEEE adds them
  let units = 0n;
  for (const v of values) {
    if (Number.isFinite(v)) units += unitsOf(v);
    else special += v;
  }
  if (special !== 0) return special;
  const negative = units < 0n;
  let m = negative ? -units : units;
  const shift = Math.max(0, m.toString(2).length - 53);
  if (shift > 0) {
    const q = m >> BigInt(shift);
    const rest = m - (q << BigInt(shift));
    const half = 1n << BigInt(shift - 1);
    m = rest > half || (rest === half && (q & 1n) === 1n) ? q + 1n : q;
  }
  // m now fits in 53 bits (or is 2^53), so the product is exact, or is the
  // infinity the sum rounds to.
  const x = Number(m) * 2 ** (shift - 1074);
  return negative ? -x : x;
}

/**
 * Descriptive statistics with 95% confidence interval.
 * Uses Bessel's correction (n-1) for sample variance.
 * At n = 1, std, se and ciMargin are 0 by construction (no spread estimate),
 * not a claim of precision; the t-tests refuse n < 2 for this reason.
 * Returns null for empty input, or when a value is NaN or infinite.
 *
 * @param {number[]} values - Array of numeric observations
 * @returns {{ n, mean, std, cv, min, max, range, se, ciLo, ciHi, ciMargin } | null}
 */
export function stats(values) {
  const n = values.length;
  if (n === 0 || !values.every(Number.isFinite)) return null;
  // Sum deviations from the first value: a constant array's mean is then that
  // value exactly, whatever n. A plain sum / n drifts by an ulp with n, so two
  // arms at the same 0.1 would differ by 1e-17 and read as significant.
  // Scores more than DBL_MAX apart overflow those deviations, and huge ones
  // their sum; take the mean there as the sum of each score / n, which cannot
  // overflow, and deviations from it. Every sum is exactSum, as in Python.
  let v0 = values[0];
  let offset = exactSum(values.map((v) => v - v0)) / n;
  if (!Number.isFinite(v0 + offset)) {
    v0 = 0;
    offset = exactSum(values.map((v) => v / n));
  }
  const mean = v0 + offset;
  let min = values[0], max = values[0];
  for (let i = 1; i < n; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  // Identical values have zero spread, up to floating-point dust (0.1 + 0.2
  // vs 0.3); don't let rounding say otherwise.
  const flat = max - min <= 8 * Number.EPSILON * Math.max(Math.abs(min), Math.abs(max));
  const square = (v) => (v - v0 - offset) * (v - v0 - offset);
  const variance = n > 1 && !flat ? exactSum(values.map(square)) / (n - 1) : 0;
  const std = Math.sqrt(variance);
  const cv = mean !== 0 ? (std / Math.abs(mean)) * 100 : 0;
  const se = n > 1 ? std / Math.sqrt(n) : 0;
  const df = n - 1;
  const t = df > 0 ? tCritical(df) : 0;
  const ciLo = mean - t * se;
  const ciHi = mean + t * se;
  const ciMargin = t * se;
  return { n, mean, std, cv, min, max, range: max - min, se, ciLo, ciHi, ciMargin };
}

/**
 * Welch's t-test (unequal variance, two-sample).
 *
 * Use this instead of Student's t-test when comparing LLM eval runs --
 * different models/prompts produce different variance, not just different means.
 *
 * Effect size is Glass's delta (uses baseline SD as denominator), which is
 * consistent with the unequal-variance assumption. The usual anchors are
 * Cohen's: small ~0.2, medium ~0.5, large ~0.8. Read them loosely; delta
 * runs larger than pooled d whenever the variant is noisier than baseline.
 *
 * diff is a.mean - b.mean, so positive means the variant scored lower.
 * glassD is unsigned (|diff| / std(a)); take direction from diff. When the
 * baseline std is 0, glassD is the sentinel 99 (0 when diff is 0 too);
 * verdict() reports that effect as null instead.
 *
 * @param {number[]} a - Baseline scores (the reference group)
 * @param {number[]} b - Variant scores (the thing you're testing)
 * @returns {{ t, df, p, diff, se, glassD, baselineStd } | null} null when
 *   either arm holds fewer than 2 scores, or a score is NaN or infinite
 */
export function welchTTest(a, b) {
  const sA = stats(a);
  const sB = stats(b);
  if (!sA || !sB || sA.n < 2 || sB.n < 2) return null;

  const diff = sA.mean - sB.mean;
  // Squared standard errors in units of the larger std, so spreads near
  // 1e-100 or 1e+100 don't underflow or overflow when squared again for df.
  // Squares multiply, as in Python, whose ** 2 goes through C pow and can
  // round differently.
  const scale = Math.max(sA.std, sB.std);
  const rA = scale > 0 ? sA.std / scale : 0;
  const rB = scale > 0 ? sB.std / scale : 0;
  const uA = (rA * rA) / sA.n;
  const uB = (rB * rB) / sB.n;
  const se = scale * Math.sqrt(uA + uB);

  // Glass's delta when baseline std is 0: sentinel 99 instead of Infinity.
  // Infinity breaks JSON.stringify (becomes null) and comparison thresholds.
  // 99 means "effect size is off-scale because baseline has zero variance";
  // 0 means "no difference" (both groups identical). verdict() reports null
  // instead of either sentinel, and instead of p in the se === 0 branch below.
  const glassDZeroStd = diff === 0 ? 0 : 99;

  if (se === 0) {
    return {
      t: diff === 0 ? 0 : Math.sign(diff) * Infinity,
      df: sA.n + sB.n - 2, // nominal; Welch df is undefined at zero variance
      p: diff === 0 ? 1 : 0,
      diff,
      se: 0,
      glassD: glassDZeroStd,
      baselineStd: 0,
    };
  }

  const t = diff / se;
  // Welch-Satterthwaite degrees of freedom approximation
  const df = ((uA + uB) * (uA + uB)) / ((uA * uA) / (sA.n - 1) + (uB * uB) / (sB.n - 1));

  const p = pValue(Math.abs(t), df);

  // Glass's delta -- uses baseline (a) std as denominator, consistent
  // with Welch's unequal-variance assumption
  const glassD = sA.std > 0 ? Math.abs(diff) / sA.std : glassDZeroStd;

  return { t, df, p, diff, se, glassD, baselineStd: sA.std };
}

/**
 * Paired t-test on per-item differences.
 *
 * Use this when the same eval items are scored in both arms (one run per
 * arm, or per-item means over several runs). Pairing cancels item
 * difficulty, which usually dwarfs run-to-run noise, so it detects a shift
 * with far fewer items than an unpaired test would. For independent full
 * runs, use welchTTest.
 *
 * Effect size is Cohen's dz: |mean difference| / std of the differences.
 * The usual ~0.2 / ~0.5 / ~0.8 anchors apply loosely; dz runs larger than a
 * between-group d when items are strongly correlated across arms.
 *
 * diff is mean(a - b), so positive means the variant scored lower.
 * dz uses sentinel 99 when every difference is identical and nonzero (0 when
 * the arms are identical), with p 0 (or 1). verdict() reports dz, p and the
 * CI as null there instead.
 *
 * @param {number[]} a - Baseline scores, one per item
 * @param {number[]} b - Variant scores for the same items, same order
 * @returns {{ t, df, p, diff, se, dz, sdDiff, n } | null} null when the
 *   arrays differ in length, hold fewer than 2 items, or a score is NaN or
 *   infinite
 */
export function pairedTTest(a, b) {
  if (a.length !== b.length || a.length < 2) return null;
  const d = stats(a.map((v, i) => v - b[i]));
  if (!d) return null;
  const diff = d.mean;
  const df = d.n - 1;

  // Every item moved by the same amount, up to floating-point rounding in a - b.
  // stats() can also flatten the differences on its own: its rounding scale is
  // the largest difference, up to twice the largest score when the arms have
  // opposite signs, and a spread near 1e-170 squares to 0.
  let scale = 0;
  for (let i = 0; i < a.length; i++) scale = Math.max(scale, Math.abs(a[i]), Math.abs(b[i]));
  if (d.std === 0 || d.range <= 8 * Number.EPSILON * scale) {
    return {
      t: diff === 0 ? 0 : Math.sign(diff) * Infinity,
      df,
      p: diff === 0 ? 1 : 0,
      diff,
      se: 0,
      dz: diff === 0 ? 0 : 99,
      sdDiff: 0,
      n: d.n,
    };
  }

  const t = diff / d.se;
  return {
    t,
    df,
    p: pValue(Math.abs(t), df),
    diff,
    se: d.se,
    dz: Math.abs(diff) / d.std,
    sdDiff: d.std,
    n: d.n,
  };
}

/**
 * Required runs per arm to detect a given difference in means.
 * Two-sample t-test, alpha=0.05 (two-tailed), power=0.80, exact: the
 * smallest n whose power under the noncentral t-distribution reaches 0.80.
 * Matches statsmodels TTestIndPower and Cohen's tables (d=0.5 needs 64).
 *
 * Use this to right-size your eval budget:
 *   requiredN(observed_std, 5)   // detect a 5-point shift
 *   requiredN(observed_std, 10)  // detect a 10-point shift
 *
 * Assumes both arms share the baseline's spread. If the variant's variance
 * is r times the baseline's, the true answer is roughly (1 + r) / 2 times
 * this: 1.5x for double the variance, 2.5x for double the standard
 * deviation. Treat it as a floor when variants drift.
 *
 * @param {number} std - Observed standard deviation from baseline runs
 * @param {number} delta - Minimum difference in means to detect
 * @returns {number} Runs per arm (at least 2); Infinity when delta is 0
 */
export function requiredN(std, delta) {
  if (delta === 0) return Infinity;
  if (std === 0) return 2; // no spread: any real difference is visible at the minimum n
  const d = Math.abs(delta);
  // Ratios, not squares, so tiny or huge inputs overflow to Infinity cleanly.
  const guess = Math.ceil(2 * (Z_95 + Z_POWER_80) ** 2 * (std / d) * (std / d));
  // d / std first: a tiny std times sqrt(2 / n) would underflow to 0.
  return smallestN(guess, (n) => tTestPower(2 * n - 2, (d / std) * Math.sqrt(n / 2)) >= TARGET_POWER);
}

/**
 * Required number of paired items to detect a given mean difference.
 * Paired t-test, alpha=0.05 (two-tailed), power=0.80, exact under the
 * noncentral t-distribution. Matches statsmodels TTestPower.
 *
 * sdDiff is the standard deviation of per-item differences, from a pilot
 * (pairedTTest(...).sdDiff). There is no factor of 2: each item already
 * contributes both arms.
 *
 * @param {number} sdDiff - Standard deviation of per-item differences
 * @param {number} delta - Minimum mean difference to detect
 * @returns {number} Items (at least 2); Infinity when delta is 0
 */
export function requiredNPaired(sdDiff, delta) {
  if (delta === 0) return Infinity;
  if (sdDiff === 0) return 2;
  const d = Math.abs(delta);
  const guess = Math.ceil((Z_95 + Z_POWER_80) ** 2 * (sdDiff / d) * (sdDiff / d));
  return smallestN(guess, (n) => tTestPower(n - 1, (d / sdDiff) * Math.sqrt(n)) >= TARGET_POWER);
}

// sqrt((a^2 + b^2) / k) for spreads a, b >= 0, scaled by the larger so tiny
// or huge spreads neither underflow nor overflow when squared. Not Math.hypot:
// it and Python's math.hypot can differ in the last bit, where these steps are
// the same in both bindings. k = 2 is the CLI's pooled std, to the bit.
function rootSumSquares(a, b, k = 1) {
  const scale = Math.max(a, b);
  if (scale === 0 || scale === Infinity) return scale;
  const x = a / scale;
  const y = b / scale;
  return scale * Math.sqrt((x * x + y * y) / k);
}

// Smallest n (runs per arm, or items) at which the 95% CI half-width, at the
// spread seen so far, is under half the target. A CI that narrow cannot hold
// both 0 and a shift of target, so the verdict has to be a call. se1 is the
// standard error at n = 1; dfOf gives the degrees of freedom at n.
function resolvingN(se1, dfOf, target) {
  const q = (2 * Z_95 * se1) / target;
  const guess = Math.ceil(q * q);
  return smallestN(guess, (n) => tCritical(dfOf(n)) * (se1 / Math.sqrt(n)) < target / 2);
}

/**
 * The decision: did the variant move the score, and can this data say so?
 *
 * target is the smallest shift worth acting on, in score units, picked
 * before looking at results. Rules, in order:
 *   - no spread in either arm (or in the paired differences): cant_tell,
 *     check the harness
 *   - 95% CI of the shift inside (-target, +target): no_change, even when
 *     p < 0.05 (reason below_target: real, but smaller than worth acting on)
 *   - p < 0.05: improved or regressed, by the sign of the shift
 * "p < 0.05" is read off the 95% CI (it excludes 0), so the rules and the
 * reported CI can never disagree at the rounding edge.
 *   - otherwise: cant_tell
 *
 * shift is variant minus baseline (the opposite sign of welchTTest's diff).
 * needed is the runs per arm (Welch) or items (paired) at which, at the
 * spread seen so far, the 95% CI is narrower than half the target on each
 * side, so it cannot span both no change and the target: every verdict at
 * that n is a call. It sizes from both arms' spread and is null when there
 * is no spread to size from. Past 1e8 it is the z-approximation (slightly
 * low, by about 1e-8 relative); Infinity when the target is too small for
 * the spread to size at all. For planning a run before collecting data, use
 * requiredN (80% power to detect a target-sized shift), which is smaller.
 *
 * spread is the spread the comparison sized from: the sd of the per-item
 * differences (paired) or the pooled std of both arms,
 * sqrt((sdA^2 + sdB^2) / 2) (Welch). Pass it to power --sd-diff or --std to
 * size the next run. It is 0, not null, with no spread: zero spread is
 * measured, not undefined.
 *
 * What the data cannot define is null, not a placeholder. effect is null
 * with no spread to scale it by: reason zero_spread (either design), or a
 * constant baseline under Glass's delta (Welch only). In a paired design,
 * dz still has the differences as its scale when one arm is constant.
 * constantArm names either constant arm when the comparison has spread;
 * it stays null for zero_spread. ciLo, ciHi and p are null for reason
 * zero_spread. The low-level welchTTest and
 * pairedTTest keep their 99 / 0 sentinels.
 *
 * Returns null for invalid input: fewer than 2 values per arm, mismatched
 * lengths when paired, a score that is NaN or infinite, a target that is not
 * a positive number, or a lowerIsBetter that is not true or false.
 *
 * @param {number[]} baseline
 * @param {number[]} variant
 * @param {{ target: number, paired?: boolean, lowerIsBetter?: boolean }} options
 * @returns {{ verdict, reason, design, target, lowerIsBetter, shift, ciLo, ciHi,
 *   p, effect, effectName, nBaseline, nVariant, needed, spread, constantArm } | null}
 */
export function verdict(baseline, variant, { target, paired = false, lowerIsBetter = false } = {}) {
  if (!(target > 0) || !Number.isFinite(target)) return null;
  // Any other value would read as "not equal" in the direction rule below and
  // call every significant result improved, regressions included.
  if (typeof lowerIsBetter !== 'boolean') return null;
  const r = paired ? pairedTTest(baseline, variant) : welchTTest(baseline, variant);
  if (!r) return null;

  const shift = -r.diff;
  const margin = r.se === 0 ? 0 : tCritical(r.df) * r.se;
  const effect = paired ? r.dz : r.glassD;
  const baselineStd = paired ? stats(baseline).std : r.baselineStd;
  const variantStd = stats(variant).std;
  // No spread to test against: both arms are constant, or (paired) every item
  // difference is identical. Two arms constant only up to rounding can leave
  // the differences a rounding-sized spread; that is no spread either.
  // Otherwise name a constant arm while keeping the verdict from the spread.
  const flat = (baselineStd === 0 && variantStd === 0) || (paired && r.sdDiff === 0);
  let constantArm = null;
  if (!flat) constantArm = baselineStd === 0 ? 'baseline' : variantStd === 0 ? 'variant' : null;
  let needed = null;
  if (!flat && paired) {
    needed = resolvingN(r.sdDiff, (n) => n - 1, target);
  } else if (!flat) {
    // Welch at equal n per arm: se^2 = (vA + vB) / n, Welch-Satterthwaite df.
    // (1 + r)^2 / (1 + r^2) with r the variance ratio, written as
    // 1 + 2 / (r + 1/r) so no spread, however tiny or huge, gives 0/0. With
    // one constant arm r is 0 or Infinity and df is n - 1, as it should be.
    const sdRatio = variantStd / r.baselineStd;
    const ratio = sdRatio * sdRatio;
    const se1 = rootSumSquares(r.baselineStd, variantStd);
    needed = resolvingN(se1, (n) => (n - 1) * (1 + 2 / (ratio + 1 / ratio)), target);
  }

  const significant = shift - margin > 0 || shift + margin < 0;
  let result;
  let reason;
  if (flat) {
    result = 'cant_tell';
    reason = 'zero_spread';
  } else if (shift - margin > -target && shift + margin < target) {
    result = 'no_change';
    reason = significant ? 'below_target' : 'within_target';
  } else if (significant) {
    result = (shift > 0) !== lowerIsBetter ? 'improved' : 'regressed';
    reason = 'significant';
  } else {
    result = 'cant_tell';
    reason = 'underpowered';
  }

  // null, not the t-tests' sentinels, for what this data cannot define.
  const noEffect = flat || (!paired && constantArm === 'baseline');
  return {
    verdict: result,
    reason,
    design: paired ? 'paired' : 'welch',
    target,
    lowerIsBetter,
    shift,
    ciLo: flat ? null : shift - margin,
    ciHi: flat ? null : shift + margin,
    p: flat ? null : r.p,
    effect: noEffect ? null : effect,
    effectName: paired ? 'dz' : 'glassD',
    nBaseline: baseline.length,
    nVariant: variant.length,
    needed,
    spread: flat ? 0 : paired ? r.sdDiff : rootSumSquares(r.baselineStd, variantStd, 2),
    constantArm,
  };
}
