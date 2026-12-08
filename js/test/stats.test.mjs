import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { closeSync, mkdtempSync, openSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  stats,
  welchTTest,
  requiredN,
  pairedTTest,
  requiredNPaired,
  pValue,
  approxPValue,
  tCritical,
  verdict,
  exactSum,
} from '../lib/stats.mjs';

// ---------------------------------------------------------------------------
// stats()
// ---------------------------------------------------------------------------

test('stats() returns null for empty input', () => {
  assert.equal(stats([]), null);
});

test('stats() handles single-value input without divide-by-zero', () => {
  const s = stats([42]);
  assert.equal(s.n, 1);
  assert.equal(s.mean, 42);
  assert.equal(s.std, 0);
  assert.equal(s.se, 0);
  assert.equal(s.ciMargin, 0);
});

test('stats() uses Bessel-corrected sample variance (n-1)', () => {
  // For [1, 2, 3, 4, 5]: mean=3, sum((x-mean)^2) = 10, var = 10/4 = 2.5
  const s = stats([1, 2, 3, 4, 5]);
  assert.equal(s.mean, 3);
  assert.equal(s.std, Math.sqrt(2.5));
});

test('stats() CI uses the t quantile at n - 1', () => {
  // scipy.stats.ttest_1samp(x, 0).confidence_interval(0.95). The z quantile
  // would give margins of 1.386 and 0.784.
  const s = stats([1, 2, 3, 4, 5]);
  assert.ok(Math.abs(s.ciMargin - 1.963243161477557) < 1e-9, String(s.ciMargin));
  assert.ok(Math.abs(s.ciLo - 1.0367568385224428) < 1e-9, String(s.ciLo));
  assert.ok(Math.abs(s.ciHi - 4.963243161477557) < 1e-9, String(s.ciHi));
  const m = stats([0.1, 0.9]).ciMargin;
  assert.ok(Math.abs(m - 5.082481894469878) < 1e-9, String(m));
});

test('stats() CV uses Math.abs(mean) to avoid sign errors near zero', () => {
  // Regression: pre-fix, a negative mean produced a negative CV.
  const s = stats([-10, -12, -8, -11, -9]);
  assert.ok(s.cv > 0, `CV should be positive for negative-mean data, got ${s.cv}`);
});

test('stats() iterative min/max handles large arrays without stack overflow', () => {
  // Regression: spread operator (Math.min(...arr)) blows the call stack
  // around 100k elements. Iterative scan must handle a million.
  const large = new Array(1_000_000).fill(0).map((_, i) => i);
  const s = stats(large);
  assert.equal(s.min, 0);
  assert.equal(s.max, 999_999);
});

test('stats() returns null when a value is NaN or infinite', () => {
  assert.equal(stats([1, 2, NaN, 4]), null);
  assert.equal(stats([1, Infinity]), null);
  assert.equal(stats([-Infinity, 1]), null);
});

// ---------------------------------------------------------------------------
// welchTTest()
// ---------------------------------------------------------------------------

test('welchTTest() returns null when either group has fewer than 2 samples', () => {
  assert.equal(welchTTest([1], [1, 2, 3]), null);
  assert.equal(welchTTest([1, 2, 3], [1]), null);
  assert.equal(welchTTest([], [1, 2, 3]), null);
});

test('welchTTest() returns null when a score is NaN or infinite', () => {
  // Regression: NaN gave NaN fields with glassD 99; Infinity gave t Infinity, p 0.
  assert.equal(welchTTest([1, NaN, 3], [0.5, 0.7]), null);
  assert.equal(welchTTest([1, 2, 3], [1, Infinity]), null);
});

test('welchTTest() detects a meaningful difference between groups', () => {
  const baseline = [82, 85, 79, 88, 81, 84, 86, 80, 83, 87];
  const variant  = [65, 68, 62, 70, 64, 67, 69, 63, 66, 71];
  const result = welchTTest(baseline, variant);
  assert.ok(result.diff > 0, 'baseline mean should exceed variant mean');
  assert.ok(result.p < 0.05, `p-value should flag real shift, got ${result.p}`);
  assert.ok(result.glassD > 0.8, `Glass's delta should indicate large effect, got ${result.glassD}`);
});

test('welchTTest() uses Glass\'s delta (baseline std), not pooled Cohen\'s d', () => {
  // Regression: Cohen's d pools std across groups, assuming equal variance.
  // Glass's delta divides by baseline std only, consistent with Welch's
  // unequal-variance assumption. This test pins the denominator.
  const baseline = [80, 81, 82, 83, 84]; // std ~1.58
  const variant  = [70, 60, 80, 50, 90]; // std much larger
  const result = welchTTest(baseline, variant);
  const expectedGlassD = Math.abs(result.diff) / result.baselineStd;
  assert.ok(
    Math.abs(result.glassD - expectedGlassD) < 1e-9,
    `Glass's delta must equal |diff| / baselineStd`
  );
});

test('welchTTest() handles zero-variance groups without NaN', () => {
  // Regression: se === 0 previously produced NaN for t and p.
  const result = welchTTest([50, 50, 50, 50], [60, 60, 60, 60]);
  assert.ok(Number.isFinite(result.diff));
  assert.equal(result.p, 0);
});

test('welchTTest() returns glassD=99 sentinel when baseline std is 0 and diff != 0', () => {
  // Infinity breaks JSON.stringify (serializes as null) and comparison
  // thresholds. 99 signals "off-scale because baseline has no variance."
  const result = welchTTest([80, 80, 80], [70, 70, 70]);
  assert.equal(result.glassD, 99);
  assert.ok(Number.isFinite(result.glassD), 'glassD must be JSON-serializable');
});

test('welchTTest() returns glassD=0 when both groups have zero variance and identical means', () => {
  const result = welchTTest([80, 80, 80], [80, 80, 80]);
  assert.equal(result.glassD, 0);
  assert.equal(result.diff, 0);
});

test('welchTTest() returns near-zero t when groups have identical distribution', () => {
  const a = [80, 82, 84, 86, 88, 90, 78, 81, 83, 85];
  const b = [80, 82, 84, 86, 88, 90, 78, 81, 83, 85];
  const result = welchTTest(a, b);
  assert.equal(result.diff, 0);
  assert.equal(result.t, 0);
});

test('welchTTest() with two constant arms and different means', () => {
  const r = welchTTest([50, 50, 50], [60, 60, 60]);
  // t takes the sign of diff, -10 here, as scipy's does; se === 0 is the check.
  assert.equal(r.t, -Infinity);
  assert.equal(r.df, 4);
  assert.equal(r.se, 0);
  assert.equal(r.glassD, 99);
});

test('welchTTest() reads two arms at the same constant decimal as identical', () => {
  // Regression: a sum / n mean drifts by an ulp with n, so these gave t
  // Infinity, p 0 and glassD 99 instead of no difference at all.
  for (const [c, na, nb] of [[0.1, 10, 3], [0.95, 10, 7], [0.9, 10, 3], [1e-12, 17, 50]]) {
    const r = welchTTest(Array(na).fill(c), Array(nb).fill(c));
    assert.deepEqual([r.t, r.p, r.glassD, r.diff], [0, 1, 0, 0], `${c} x${na} vs x${nb}`);
  }
  assert.equal(stats(Array(10).fill(0.1)).mean, 0.1);
});

test('stats() and welchTTest() take the plain mean when scores are more than DBL_MAX apart', () => {
  // Regression: the deviations from the first score overflowed, so the mean
  // came out -Infinity and std NaN. 0.2.0's plain mean is finite here.
  const a = [1.5e308, -1.5e308, 1e308];
  const b = [1, 2, 3];
  const s = stats(a);
  assert.equal(s.mean, 1e308 / 3);
  assert.equal(s.std, Infinity);
  for (const [x, y, sign] of [[a, b, 1], [b, a, -1]]) {
    const r = welchTTest(x, y);
    assert.ok(Number.isFinite(r.diff) && Math.sign(r.diff) === sign, String(r.diff));
    assert.ok(Number.isNaN(r.t) && Number.isNaN(r.p));
  }
});

test('stats() takes the mean as the sum of score / n when the sums overflow', () => {
  // Regression: a partial sum of the deviations, and of the scores, passes
  // DBL_MAX here (math.fsum raises), though the mean is in range, and the
  // first four came out infinite. [1e308, 1e308] has been exact since the
  // mean was centered on the first score; 0.2.0's plain mean overflowed there.
  assert.equal(stats([1e308, 1e308, -1e308, -1e308]).mean, 0);
  assert.equal(stats([-1e308, -1e308, 1e308, 1e308]).mean, 0);
  assert.equal(stats([0, 1e308, 1e308]).mean, 2 * (1e308 / 3));
  assert.equal(stats([0, Number.MAX_VALUE, Number.MAX_VALUE]).mean, 2 * (Number.MAX_VALUE / 3));
  assert.equal(stats([1e308, 1e308]).mean, 1e308);
});

// Hard sums and the float Python's exact_sum (math.fsum) gives for each. The
// cross-validation suite holds the JS sum to Python's on the same inputs.
const EXACT_SUMS = [
  ['empty', [], 0],
  ['negative zero', [-0], 0],
  ['0.1 + 0.2 + 0.3, 0.6000000000000001 summed left to right', [0.1, 0.2, 0.3], 0.6],
  ['ten tenths', Array(10).fill(0.1), 1],
  ['cancellation', [1, 1e100, 1, -1e100], 2],
  ['cancellation at 1e16', [1e16, 1, -1e16], 1],
  ['half to even across partials', [1e-16, 1, 1e16], 1e16 + 2],
  ['1e308 mix', [1e308, -1e308, 1e308], 1e308],
  ['1e308 mix whose partial sum overflows', [1e308, 1e308, -1e308, -1e308], 0],
  ['DBL_MAX mix whose partial sum overflows', [Number.MAX_VALUE, Number.MAX_VALUE, -Number.MAX_VALUE], Number.MAX_VALUE],
  ['overflow', [1e308, 1e308], Infinity],
  ['negative overflow', [-1e308, -1e308], -Infinity],
  ['a subnormal left once overflowing terms cancel', [1e308, 1e308, -1e308, -1e308, 5e-324], 5e-324],
  ['a negative subnormal left once overflowing terms cancel', [-1e308, -1e308, 1e308, 1e308, -5e-324], -5e-324],
  ['DBL_MAX plus half its ulp, which ties to infinity', [Number.MAX_VALUE, 2 ** 970], Infinity],
  ['DBL_MAX plus half its ulp, less DBL_MAX', [Number.MAX_VALUE, 2 ** 970, -Number.MAX_VALUE], 2 ** 970],
  ['a tie after an overflow, rounded down to even', [Number.MAX_VALUE, Number.MAX_VALUE, -Number.MAX_VALUE, -Number.MAX_VALUE, 1, 2 ** -53], 1],
  ['a tie after an overflow, rounded up to even', [Number.MAX_VALUE, Number.MAX_VALUE, -Number.MAX_VALUE, -Number.MAX_VALUE, 1 + 2 ** -52, 2 ** -53], 1 + 2 ** -51],
  ['an infinity after an overflowing partial sum', [1e308, 1e308, -Infinity], -Infinity],
  ['NaN after an overflowing partial sum', [1e308, 1e308, NaN], NaN],
  ['subnormals', [5e-324, 5e-324, 5e-324], 1.5e-323],
  ['a subnormal left by cancellation', [1, 1e-320, -1], 1e-320],
  ['the smallest normal less a subnormal', [2.2250738585072014e-308, -5e-324], 2.225073858507201e-308],
  ['an infinity', [Infinity, 1], Infinity],
  ['infinities of both signs', [Infinity, -Infinity], NaN],
  ['NaN', [1, NaN], NaN],
];

test('exactSum() gives the correctly rounded sum on hard cases', () => {
  for (const [label, values, expected] of EXACT_SUMS) assert.equal(exactSum(values), expected, label);
});

test('exactSum() matches an exact BigInt sum on random mixed magnitudes', () => {
  // Each value is m * 2^k with |m| < 2^53, so the true sum is an exact BigInt
  // in units of 2^kMin, and Number() of it rounds once, half to even.
  let seed = 12345;
  const rand = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
  for (let trial = 0; trial < 500; trial++) {
    const terms = Array.from({ length: 1 + Math.floor(rand() * 40) }, () => {
      const m = Math.floor(rand() * 2 ** 26) * 2 ** 27 + Math.floor(rand() * 2 ** 27);
      return { m: rand() < 0.5 ? -m : m, k: Math.floor(rand() * 200) - 100 };
    });
    // Some cancellation: half the time, repeat a term with the opposite sign.
    if (rand() < 0.5) terms.push({ m: -terms[0].m, k: terms[0].k });
    const kMin = Math.min(...terms.map((t) => t.k));
    const exact = terms.reduce((s, t) => s + BigInt(t.m) * 2n ** BigInt(t.k - kMin), 0n);
    const values = terms.map((t) => t.m * 2 ** t.k);
    assert.equal(exactSum(values), Number(exact) * 2 ** kMin, JSON.stringify(values));
  }
});

test('welchTTest() pins t, df and p at unequal variances', () => {
  // scipy.stats.ttest_ind([80,81,82,83,84], [70,60,80,50,90], equal_var=False)
  const r = welchTTest([80, 81, 82, 83, 84], [70, 60, 80, 50, 90]);
  assert.ok(Math.abs(r.t - 1.6886341073527005) < 1e-12);
  assert.ok(Math.abs(r.df - 4.07999200079992) < 1e-12);
  assert.ok(Math.abs(r.p - 0.16515649717911493) < 1e-12);
});

test('welchTTest() squares by multiplying, as Python does', () => {
  // Regression: Python squared with ** 2, which goes through C pow, and got
  // df 3.951127071973703 here; x * x gives the ...704 both bindings now share.
  assert.equal(welchTTest([88, 55, 82], [65, 63, 30]).df, 3.951127071973704);
});

// ---------------------------------------------------------------------------
// requiredN()
// ---------------------------------------------------------------------------

test('requiredN() is the exact noncentral-t answer, per arm', () => {
  // Regression: an early formula omitted the factor of 2 and returned 21.
  // The z-approximation gives 41; the exact answer (statsmodels TTestIndPower) is 42.
  assert.equal(requiredN(8, 5), 42);
  assert.equal(requiredN(16, 5), 162);
  assert.equal(requiredN(8, 10), 12);
});

test("requiredN() matches Cohen's power tables", () => {
  // alpha 0.05 two-sided, power 0.80: d = 0.2 / 0.5 / 0.8 -> 394 / 64 / 26 per group
  assert.equal(requiredN(1, 0.2), 394);
  assert.equal(requiredN(1, 0.5), 64);
  assert.equal(requiredN(1, 0.8), 26);
});

test('requiredN() ignores the sign of delta and never returns below 2', () => {
  assert.equal(requiredN(8, -5), requiredN(8, 5));
  assert.equal(requiredN(0, 5), 2);
  assert.equal(requiredN(1, 100), 2);
});

test('requiredN() scales with variance', () => {
  assert.ok(requiredN(16, 5) > requiredN(8, 5));
});

test('requiredN() scales inversely with effect size', () => {
  assert.ok(requiredN(8, 2) > requiredN(8, 10));
});

test('requiredN() returns Infinity for zero delta', () => {
  assert.equal(requiredN(8, 0), Infinity);
});

test('requiredN() at std 1 sits on the exact Welch boundary for mid-size d', () => {
  // requiredN's power at these n clears 0.80 by under 0.004, so a df off by
  // one (2n - 3 for 2n - 2) moves the answer up by one. Paired counts ride along.
  for (const [d, welch, paired] of [[1.06, 15, 10], [1.41, 9, 7], [1.64, 7, 6], [1.8, 6, 5]]) {
    assert.equal(requiredN(1, d), welch, `d=${d}`);
    assert.equal(requiredNPaired(1, d), paired, `d=${d}`);
  }
});

test('requiredN() takes the bisection branch at large n', () => {
  // scipy power is 0.80000002 at 826596 and 0.79999954 at 826595. Only an n
  // this large sends the search through the bisection step that raises lo.
  assert.equal(requiredN(6.491892124788057, 0.028290668449373238), 826596);
});

test('requiredN() returns the z value past the exact limit', () => {
  // Past EXACT_N_LIMIT (1e8) the z guess comes back unsearched. Just past the
  // limit, a search would still move it, so a higher limit fails the second pin.
  assert.equal(requiredN(2.1, 1e-5), 692271192570);
  assert.equal(requiredN(1, 3.2e-4), 153298433);
});

// ---------------------------------------------------------------------------
// pairedTTest()
// ---------------------------------------------------------------------------

test('pairedTTest() returns null for mismatched lengths or fewer than 2 items', () => {
  assert.equal(pairedTTest([1, 2], [1]), null);
  assert.equal(pairedTTest([1], [2]), null);
});

test('pairedTTest() returns null when a score is NaN or infinite', () => {
  assert.equal(pairedTTest([1, 2, 3], [1, NaN, 3]), null);
  assert.equal(pairedTTest([1, 2, 3], [1, 2, -Infinity]), null);
  assert.equal(pairedTTest([Infinity, 2], [Infinity, 3]), null);
});

test('pairedTTest() matches scipy ttest_rel', () => {
  // scipy.stats.ttest_rel([80,72,91,65,77], [78,70,90,62,76])
  const r = pairedTTest([80, 72, 91, 65, 77], [78, 70, 90, 62, 76]);
  assert.ok(Math.abs(r.t - 4.810702354423639) < 1e-9);
  assert.ok(Math.abs(r.p - 0.008580918721924785) < 1e-9);
  assert.equal(r.df, 4);
  assert.equal(r.n, 5);
  assert.ok(Math.abs(r.diff - 1.8) < 1e-12);
});

test('pairedTTest() finds a shift that item difficulty hides from welchTTest', () => {
  // Items vary widely in difficulty; the variant adds ~2 points to each.
  const base = [40, 55, 62, 70, 78, 85, 91, 48, 66, 73];
  const vari = [42, 57, 63, 72, 80, 88, 92, 50, 69, 75];
  assert.ok(welchTTest(base, vari).p > 0.5);
  assert.ok(pairedTTest(base, vari).p < 0.001);
});

test('pairedTTest() returns dz=99 sentinel when every difference is identical and nonzero', () => {
  const r = pairedTTest([5, 6, 7], [4, 5, 6]);
  assert.equal(r.dz, 99);
  assert.equal(r.p, 0);
  assert.equal(r.se, 0);
});

test("pairedTTest() returns the sentinel when the differences' spread rounds to 0", () => {
  // Regression: arms on opposite sides of 0 whose differences agree to a few
  // ulps, or differences near 1e-170, gave dz Infinity here and crashed Python.
  for (const [a, b] of [
    [[1, 1.0000000000000022], [-1, -1]],
    [[0.5, 0.5000000000000011], [-0.5, -0.5]],
    [[60, 60.000000000000085, 60.00000000000017], [-40, -40, -40]],
    [[0.3, 0.3, 0.3000000000000005], [-0.3, -0.3, -0.3]],
    [[0, 1e-170], [0, 0]],
  ]) {
    const r = pairedTTest(a, b);
    assert.deepEqual([r.dz, r.sdDiff, r.se, r.p], [99, 0, 0, 0], JSON.stringify([a, b]));
  }
});

test('pairedTTest() calls differences flat up to 8 ulps of the largest score', () => {
  // 64 is a power of 2, so its ulp is 64 * EPSILON and the edge is exactly 8
  // ulps: differences spanning 6 ulps are no spread, 9 ulps a real one.
  const ulp = 64 * Number.EPSILON;
  const base = [64, 64, 64, 64];
  const flat = pairedTTest(base, base.map((v, i) => v + i * 2 * ulp));
  assert.deepEqual([flat.dz, flat.sdDiff, flat.se, flat.p], [99, 0, 0, 0]);
  // Differences 0, 3, 6 and 9 ulps: sample std sqrt(15) ulps, |dz| 4.5 / sqrt(15).
  const real = pairedTTest(base, base.map((v, i) => v + i * 3 * ulp));
  assert.ok(Math.abs(real.sdDiff / (Math.sqrt(15) * ulp) - 1) < 1e-12, String(real.sdDiff));
  assert.ok(Math.abs(Math.abs(real.dz) - 4.5 / Math.sqrt(15)) < 1e-9, String(real.dz));
});

test('pairedTTest() gives t the sign of diff when every difference is the same', () => {
  assert.equal(pairedTTest([5, 6, 7], [4, 5, 6]).t, Infinity);
  assert.equal(pairedTTest([4, 5, 6], [5, 6, 7]).t, -Infinity);
});

test('pairedTTest() returns dz=0 and p=1 when arms are identical', () => {
  const r = pairedTTest([5, 6, 7], [5, 6, 7]);
  assert.equal(r.dz, 0);
  assert.equal(r.p, 1);
});

// ---------------------------------------------------------------------------
// requiredNPaired()
// ---------------------------------------------------------------------------

test('requiredNPaired() is the exact noncentral-t answer', () => {
  // No factor of 2, but the paired test has half the degrees of freedom, so it is
  // not exactly half of requiredN. statsmodels TTestPower gives 23 and 34.
  assert.equal(requiredNPaired(8, 5), 23);
  assert.equal(requiredNPaired(1, 0.5), 34);
  assert.equal(requiredNPaired(8, 15), 5);
});

test('requiredNPaired() ignores the sign of delta and never returns below 2', () => {
  assert.equal(requiredNPaired(8, -5), requiredNPaired(8, 5));
  assert.equal(requiredNPaired(0, 5), 2);
});

test('requiredNPaired() returns Infinity for zero delta', () => {
  assert.equal(requiredNPaired(8, 0), Infinity);
});

test('requiredNPaired() takes the exact noncentral t at df 1', () => {
  // At two items nc reaches 17.08 and scipy's power just clears 0.80 (0.808 to
  // 0.820), so 2 is the answer. The normal shortcut past |nc| 37 is far off at
  // df 1: switched on below nc 17.08, it gives 3 here.
  for (const d of [11.75, 12, 12.08]) assert.equal(requiredNPaired(1, d), 2, String(d));
});

test('requiredN(), requiredNPaired() and verdict().needed are exact at millions of runs', () => {
  // Regression: from about 1.6e6 runs JS power drifted by up to 4e-9 near df 1e8,
  // so these came out one off from Python and from the exact answer.
  assert.equal(requiredN(1, 0.0031293263670743973), 1603006);
  assert.equal(requiredN(1, 0.002406579227202222), 2710419);
  assert.equal(requiredN(1, 0.0006020988607437198), 43301307);
  assert.equal(requiredN(1, 0.0004934995186935081), 64455970);
  assert.equal(requiredN(1, 0.00043318213387067334), 83655701);
  assert.equal(requiredNPaired(1, 0.0008603777463324598), 10602991);
  assert.equal(requiredNPaired(6.2405075662553875, 0.007377923430113166), 5615370);
  const v = verdict([0, 0], [1, 0], { target: 0.0003149497482671578, paired: true });
  assert.equal(v.needed, 77453966);
});

test('requiredN() and requiredNPaired() answer at extreme spread-to-target ratios', () => {
  // Regression: JS returned Infinity (the CLI said the target was too small for
  // the spread) and Python divided by zero, where these are the answers.
  assert.equal(requiredN(2e-300, 1e10), 2);
  assert.equal(requiredN(1e-160, 1), 2);
  assert.equal(requiredN(1, 1e200), 2);
  assert.equal(requiredN(5e-324, 5e-324), 17);
  assert.equal(requiredNPaired(5e-324, 5e-324), 10);
  assert.equal(requiredNPaired(1e-320, 1), 2);
});

// ---------------------------------------------------------------------------
// pValue()
// ---------------------------------------------------------------------------

// References are 2 * scipy.stats.t.sf(t, df).
test('pValue() matches scipy at small and fractional df', () => {
  assert.ok(Math.abs(pValue(11, 1) - 0.057715876752608954) < 1e-9);
  assert.ok(Math.abs(pValue(20, 1) - 0.03180450251235275) < 1e-9);
  assert.ok(Math.abs(pValue(5, 1.5) - 0.06537576762115618) < 1e-9);
  assert.ok(Math.abs(pValue(3.0, 10) - 0.013343655022569572) < 1e-9);
});

test('pValue() uses the t-distribution, not the normal, at df=30', () => {
  // The normal approximation would report ~0.050 here.
  assert.ok(Math.abs(pValue(1.96, 30) - 0.05934231289605049) < 1e-9);
});

test('pValue() handles t=0 and t=Infinity', () => {
  assert.equal(pValue(0, 10), 1);
  assert.equal(pValue(Infinity, 10), 0);
});

test('pValue() ignores the sign of t', () => {
  assert.equal(pValue(-2.5, 20), pValue(2.5, 20));
  assert.equal(pValue(-Infinity, 10), 0);
});

test('pValue() and tCritical() at infinite df', () => {
  // The normal limit: 2 * scipy.stats.norm.sf(1) and scipy.stats.norm.ppf(0.975).
  assert.ok(Math.abs(pValue(1, Infinity) - 0.31731050786291415) < 1e-12);
  assert.ok(Math.abs(tCritical(Infinity) - 1.959963984540054) < 1e-12);
});

test('approxPValue() is an alias of pValue()', () => {
  assert.equal(approxPValue(2.5, 7.3), pValue(2.5, 7.3));
  // JS-only: here the alias is the same function object. Python's is a wrapper.
  assert.equal(approxPValue, pValue);
});

// ---------------------------------------------------------------------------
// tCritical()
// ---------------------------------------------------------------------------

// References are scipy.stats.t.ppf(0.975, df).
test('tCritical() matches scipy at integer, fractional, and large df', () => {
  assert.ok(Math.abs(tCritical(1) - 12.706204736174694) < 1e-9);
  assert.ok(Math.abs(tCritical(1.5) - 6.016663104427927) < 1e-9);
  assert.ok(Math.abs(tCritical(12) - 2.1788128296672284) < 1e-9);
  assert.ok(Math.abs(tCritical(100) - 1.983971518523552) < 1e-9);
  assert.ok(Math.abs(tCritical(1000) - 1.9623390808264078) < 1e-9);
});

test('tCritical() finds the quantile below df 0.02, where squaring t used to overflow', () => {
  // Two independently built Decimal references agree on these; scipy's inverse fails below about
  // df 0.013. Holding the value just below the switch to 1e-13 pins the series through
  // its a^8 term.
  for (const [df, expected] of [
    [0.019999999999999997, 8.026113906397507e63],
    [0.008, 1.9084681959631213e161],
    [0.005, 5.6930352325670096e258],
    [0.0043, 1.2066604060334155e301],
  ]) {
    assert.ok(Math.abs(tCritical(df) / expected - 1) < 1e-13, `df=${df}`);
  }
});

test('tCritical() meets its bisection where it switches to the small-df expansion', () => {
  const below = tCritical(0.019999999999999997);
  assert.ok(Math.abs(below / tCritical(0.02) - 1) < 1e-12, `${below}`);
});

test('tCritical() returns Infinity where the quantile passes the largest double', () => {
  assert.equal(tCritical(0.004200348367595723), Infinity);
  assert.ok(Number.isFinite(tCritical(0.004200348367595724)));
  assert.equal(tCritical(1e-320), Infinity);
  assert.equal(tCritical(Number.MIN_VALUE), Infinity);
});

test('tCritical() stays within 3e-14 of scipy across the inversion boundary', () => {
  // scipy 1.18.1's t.ppf(0.975, df). Fixed values, so the check does not depend on the
  // installed scipy: older scipy (1.13) is itself up to a few 1e-10 off.
  const cases = [
    [1, 12.706204736174694],
    [1.5, 6.016663104427927],
    [2.25, 3.875480223220667],
    [3.7, 2.8675207071911895],
    [30, 2.0422724563012378],
    [100, 1.983971518523552],
    [250, 1.9694983934211532],
    [251, 1.9694602272245434],
    [500, 1.9647198374673676],
    [501, 1.9647103221754827],
    [550, 1.964286550912082],
    [551, 1.964278689005177],
    [624, 1.9637729605589156],
    [1000, 1.9623390808264078],
    [1e5, 1.9599877075346093],
    [100001, 1.9599877072973786],
    [1e8, 1.9599640082627663],
    [1e300, 1.9599639845400538],
  ];
  for (const [df, expected] of cases) {
    assert.ok(Math.abs(tCritical(df) - expected) <= 3e-14, `df=${df}`);
  }
});

test('tCritical() holds a high-precision reference to 4e-15 past the switch to its series', () => {
  // The exact t quantile rounded to the nearest double, from a 65-digit decimal incomplete
  // beta and Newton's method, checked against the closed forms at df 1, 2 and 4. A 5% error
  // in the series' last term is 3.7e-14 at df 251, and bisection at df 259.2 is 1e-14 off,
  // so this pins the last term and catches the switch moving later.
  const cases = [
    [251, 1.9694602272245438],
    [259.2, 1.9691584237115927],
    [300, 1.9679030112610871],
    [400, 1.9659123432294632],
    [1000, 1.9623390808264085],
    [10000, 1.9602012398906263],
  ];
  for (const [df, exact] of cases) {
    const err = Math.abs(tCritical(df) - exact);
    assert.ok(err < 4e-15, `df ${df}: off by ${err}`);
  }
});

test('tCritical() decreases across whole-number df', () => {
  // The true step between whole numbers is at least 2e-9 up to df 2e4, far above pValue's
  // rounding, which can make it rise by a few 1e-14 between adjacent doubles.
  let prev = tCritical(1);
  for (let df = 2; df <= 20000; df++) {
    const t = tCritical(df);
    assert.ok(t < prev, `df ${df}: ${t} is not below ${prev}`);
    prev = t;
  }
});

test('tCritical() holds scipy to 1e-15 past df 1e5', () => {
  // Regression: bisection on pValue, which loses about df * eps, was off by
  // about 1e-5 at df 1e12, 0.013 at df 1e15 and up to 0.44 between df 4.18e15
  // and 4.21e15.
  assert.ok(Math.abs(tCritical(3206010) - 1.9599647244853784) < 1e-15);
  assert.ok(Math.abs(tCritical(1e8) - 1.9599640082627663) < 1e-15);
  assert.ok(Math.abs(tCritical(1e12) - 1.9599639845424262) < 1e-15);
  assert.ok(Math.abs(tCritical(1e20) - 1.9599639845400538) < 1e-15);
});

test('tCritical() returns 0 for df <= 0', () => {
  assert.equal(tCritical(0), 0);
});

// ---------------------------------------------------------------------------
// README example
// ---------------------------------------------------------------------------

// JS-only, no Python mirror: js/examples/verdicts.mjs has no Python counterpart.
test('examples/verdicts.mjs still prints the README verdicts', () => {
  const out = execFileSync(process.execPath, [fileURLToPath(new URL('../examples/verdicts.mjs', import.meta.url))], {
    encoding: 'utf8',
  });
  assert.match(out, /4 runs per arm {4}\+2\.7 .*can't tell yet: need 16 per arm/);
  assert.match(out, /8 runs per arm {4}\+3\.8 .*improved/);
  assert.match(out, /12 runs per arm {3}\+0\.0 .*no shift of 3 or more/);
});

// ---------------------------------------------------------------------------
// verdict()
// ---------------------------------------------------------------------------

const BASE = [80.1, 82.4, 79.0, 83.5, 81.2, 80.6, 82.9, 79.8];

test('verdict() says cant_tell when the interval spans no change and the target', () => {
  const v = verdict(BASE.slice(0, 4), [83.9, 81.2, 86.0, 84.7], { target: 3 });
  assert.equal(v.verdict, 'cant_tell');
  assert.equal(v.reason, 'underpowered');
  assert.equal(v.needed, 16);
});

test('verdict() calls a significant shift by direction, and flips it for lowerIsBetter', () => {
  const down = [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2];
  assert.equal(verdict(BASE, down, { target: 3 }).verdict, 'regressed');
  assert.equal(verdict(BASE, down, { target: 3, lowerIsBetter: true }).verdict, 'improved');
});

const LONG = Array.from({ length: 60 }, (_, i) => 80 + ((i * 7) % 11) / 5);

test('verdict() says no_change only when the CI rules out the target', () => {
  const v = verdict(LONG, [...LONG].reverse(), { target: 1 });
  assert.equal(v.verdict, 'no_change');
  assert.equal(v.reason, 'within_target');
});

test('verdict() calls a significant shift inside the target no_change', () => {
  const v = verdict(LONG, LONG.map((x) => x - 0.3), { target: 3 });
  assert.ok(v.p < 0.05);
  assert.equal(v.verdict, 'no_change');
  assert.equal(v.reason, 'below_target');
});

test('verdict() refuses when both arms have zero spread', () => {
  for (const [a, b] of [
    [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]],
    [[0.3, 0.3, 0.1 + 0.2], [0.4, 0.4, 0.4]],
  ]) {
    const v = verdict(a, b, { target: 0.05 });
    assert.deepEqual([v.verdict, v.reason, v.needed, v.constantArm], ['cant_tell', 'zero_spread', null, null]);
  }
});

test('verdict() tests one constant arm and names it', () => {
  const up = verdict([0.1, 0.1, 0.1], [0.2, 0.25, 0.3], { target: 0.05 });
  assert.deepEqual([up.verdict, up.constantArm], ['improved', 'baseline']);
  const down = verdict([0.2, 0.25, 0.3], [0.1, 0.1, 0.1], { target: 0.05 });
  assert.deepEqual([down.verdict, down.constantArm], ['regressed', 'variant']);
  assert.equal(verdict(BASE, BASE.map((x) => x + 1), { target: 3 }).constantArm, null);
});

test('verdict() names a constant paired arm and keeps dz', () => {
  // Paired differences still have spread when just one arm is constant.
  const base = [0.5, 0.5, 0.5, 0.5, 0.5];
  const vari = [0.78, 0.81, 0.73, 0.79, 0.76];
  const up = verdict(base, vari, { target: 0.05, paired: true });
  assert.deepEqual([up.verdict, up.constantArm, up.effectName], ['improved', 'baseline', 'dz']);
  assert.ok(Number.isFinite(up.effect) && up.effect > 0);
  const down = verdict(vari, base, { target: 0.05, paired: true });
  assert.deepEqual([down.verdict, down.constantArm, down.effectName], ['regressed', 'variant', 'dz']);
  assert.ok(Number.isFinite(down.effect) && down.effect > 0);
  const flat = verdict(base, [0.75, 0.75, 0.75, 0.75, 0.75], { target: 0.05, paired: true });
  assert.deepEqual([flat.verdict, flat.reason, flat.constantArm, flat.effect], ['cant_tell', 'zero_spread', null, null]);
  assert.equal(verdict([0.3, 0.3, 0.1 + 0.2], [0.4, 0.5, 0.6],
    { target: 0.05, paired: true }).constantArm, 'baseline');
  // Both arms constant up to rounding: the differences keep a rounding-sized
  // spread, which is no spread either.
  const dust = verdict([1, 1.0000000000000011], [1.0000000000000011, 1], { target: 1e-13, paired: true });
  assert.deepEqual([dust.verdict, dust.reason, dust.constantArm, dust.spread, dust.effect],
    ['cant_tell', 'zero_spread', null, 0, null]);
});

test('verdict() reports the effect as null when there is no spread to scale it by', () => {
  // Regression: 0.1.x reported Glass's delta sentinel, 99 (or 0), as the effect.
  const base = verdict([0.8, 0.8, 0.8, 0.8, 0.8], [0.84, 0.79, 0.86, 0.83, 0.81], { target: 0.03 });
  assert.equal(base.constantArm, 'baseline');
  assert.equal(base.effect, null);
  assert.ok([base.ciLo, base.ciHi, base.p].every(Number.isFinite));
  // Equal means gave the 0 sentinel, which is no more an effect size than 99.
  assert.equal(verdict([5, 5, 5], [4, 5, 6], { target: 1 }).effect, null);
  // A constant variant leaves the baseline std as the scale, so the effect stays a number.
  const vari = verdict([0.84, 0.79, 0.86, 0.83, 0.81], [0.8, 0.8, 0.8, 0.8, 0.8], { target: 0.03 });
  assert.equal(vari.constantArm, 'variant');
  assert.ok(Number.isFinite(vari.effect) && vari.effect > 0);
});

test('verdict() reports the CI, p and effect as null with no spread at all', () => {
  // Regression: 0.1.x reported placeholders: ciLo = ciHi = shift, p 0 or 1, effect 99 or 0.
  for (const [a, b, paired] of [
    [[80, 80, 80], [85, 85, 85], false],
    [[5, 5, 5], [5, 5, 5], false],
    [[0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5], true],
    [[1, 2, 3], [1, 2, 3], true],
  ]) {
    const v = verdict(a, b, { target: 1, paired });
    assert.equal(v.reason, 'zero_spread');
    assert.deepEqual([v.ciLo, v.ciHi, v.p, v.effect, v.needed], [null, null, null, null, null]);
    assert.ok(Number.isFinite(v.shift));
  }
});

test('verdict() refuses on zero spread instead of calling it', () => {
  const v = verdict([0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5], { target: 0.1, paired: true });
  assert.equal(v.verdict, 'cant_tell');
  assert.equal(v.reason, 'zero_spread');
});

test('verdict() reports shift as variant minus baseline', () => {
  const v = verdict(BASE.slice(0, 4), [83.9, 81.2, 86.0, 84.7], { target: 3 });
  assert.ok(Math.abs(v.shift - 2.7) < 1e-9);
  assert.ok(v.ciLo < v.shift && v.shift < v.ciHi);
});

test('verdict() reports the spread it sized from', () => {
  // power --sd-diff or --std takes it to size the next run.
  const a = [40, 55, 62, 70, 78, 85, 91, 48, 66, 73];
  const b = [42, 57, 63, 72, 80, 88, 92, 50, 69, 75];
  const paired = verdict(a, b, { target: 1, paired: true });
  assert.equal(paired.spread, pairedTTest(a, b).sdDiff);
  assert.deepEqual(Object.keys(paired).slice(-3), ['needed', 'spread', 'constantArm']);
  // Welch: the pooled std of both arms, which power sizes a two-array pilot from.
  const vari = [83.9, 81.2, 86.0, 84.7];
  const pooled = Math.sqrt((stats(BASE.slice(0, 4)).std ** 2 + stats(vari).std ** 2) / 2);
  assert.ok(Math.abs(verdict(BASE.slice(0, 4), vari, { target: 3 }).spread - pooled) < 1e-12);
  // The same float steps as Python and the CLI's pooled std. Regression: from
  // Math.hypot(3, 3) / Math.SQRT2 this was 3, and from Python's math.hypot
  // 2.9999999999999996.
  assert.equal(verdict([47, 50, 53], [49, 52, 55], { target: 1 }).spread, 3);
  // No spread is measured, not undefined: 0, not null.
  assert.equal(verdict([80, 80, 80], [85, 85, 85], { target: 3 }).spread, 0);
  assert.equal(verdict([0.85, 0.65, 0.95, 0.75, 0.55], [0.8, 0.6, 0.9, 0.7, 0.5], { target: 0.1, paired: true }).spread, 0);
});

test('verdict() returns null for invalid input', () => {
  assert.equal(verdict([1], [1, 2], { target: 1 }), null);
  assert.equal(verdict([1, 2, 3], [1, 2], { target: 1, paired: true }), null);
  assert.equal(verdict([1, 2, 3], [4, 5, 6], { target: 0 }), null);
  assert.equal(verdict([1, 2, 3], [4, 5, 6], { target: NaN }), null);
  // JS-only: Python's target is a required positional argument, so it cannot be omitted.
  assert.equal(verdict([1, 2, 3], [4, 5, 6]), null);
  assert.equal(verdict([1, 2, NaN], [4, 5, 6], { target: 1 }), null);
  assert.equal(verdict([1, 2, 3], [4, 5, Infinity], { target: 1, paired: true }), null);
});

test('verdict() returns null when lowerIsBetter is not true or false', () => {
  // Regression: any other value made every significant result improved, a
  // regression included. This one drops 3.25 points: regressed, or improved
  // with lowerIsBetter true.
  const drop = [77.3, 78.9, 76.1, 79.4, 77.8, 76.7, 79.1, 78.2];
  for (const lowerIsBetter of [0, 1, null, 'false']) {
    assert.equal(verdict(BASE, drop, { target: 1, lowerIsBetter }), null, String(lowerIsBetter));
  }
  assert.equal(verdict(BASE, drop, { target: 1, lowerIsBetter: false }).verdict, 'regressed');
  assert.equal(verdict(BASE, drop, { target: 1, lowerIsBetter: true }).verdict, 'improved');
});

test('verdict() calls a paired improvement significant', () => {
  const v = verdict([40, 55, 62, 70, 78, 85, 91, 48, 66, 73], [42, 57, 63, 72, 80, 88, 92, 50, 69, 75], {
    target: 1,
    paired: true,
  });
  assert.deepEqual([v.verdict, v.reason, v.needed], ['improved', 'significant', 10]);
  assert.ok(Math.abs(v.effect - 3) < 1e-12);
});

test('verdict() counts the paired items needed at df n - 1', () => {
  // At df n the search would stop one item early, at 5.
  const v = verdict([40, 55, 62, 70, 78], [41, 58, 64, 74, 80], { target: 2.75, paired: true });
  assert.equal(v.needed, 6);
});

test('verdict() sizes a Welch run when one spread is under 1e-154 of the other', () => {
  // The variance ratio underflows to 0, so df is n - 1. Python divided by zero here.
  const v = verdict([0, 1000, 2000], [0, 1e-160, 2e-160], { target: 100 });
  assert.deepEqual([v.verdict, v.reason, v.needed, v.constantArm], ['cant_tell', 'underpowered', 1540, null]);
});

// ---------------------------------------------------------------------------
// CLI (cli.mjs). Mirrored in python/tests/test_stats.py against eval_kit.cli;
// tests/cross-validation/ holds the two CLIs to the same bytes.
// ---------------------------------------------------------------------------

const CLI = fileURLToPath(new URL('../cli.mjs', import.meta.url));
const TMP = mkdtempSync(join(tmpdir(), 'eval-kit-test-'));
let fileCount = 0;

function scoreFile(data) {
  const path = join(TMP, `scores-${fileCount++}.json`);
  writeFileSync(path, JSON.stringify(data));
  return path;
}

function cli(...args) {
  const r = spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });
  return { code: r.status, out: r.stdout, err: r.stderr };
}

function cliJson(...args) {
  const r = cli(...args, '--json');
  assert.equal(r.code, 0, r.err);
  return JSON.parse(r.out);
}

const PILOT_BASE = [80.1, 82.4, 79.0, 83.5];
const PILOT_VARI = [83.9, 81.2, 86.0, 84.7];

test('cli: small nonzero paired spread stays visible', () => {
  // Mirrored in python/tests/test_stats.py.
  const base = scoreFile({ a: 0.70, b: 0.75, c: 0.80, d: 0.72, e: 0.78 });
  const vari = scoreFile({ a: 0.73, b: 0.78, c: 0.84, d: 0.75, e: 0.81 });
  for (const command of ['compare', 'power']) {
    const r = cli(command, '--baseline', base, '--variant', vari, '--target', '0.03');
    assert.equal(r.code, 0, r.err);
    assert.match(r.out, /sd of differences 4\.5e-3|spread {4}4\.5e-3/);
  }
});

test('cli: an unexpected exception exits 2 with one line, not a stack trace', async () => {
  // Regression: it escaped main(), so Node printed a stack trace and exited 1,
  // which --gate reads as regressed.
  const { main } = await import('../cli.mjs');
  const { error } = console;
  const { from } = Buffer;
  const errors = [];
  // The fault is injected where output is written.
  Buffer.from = () => {
    throw new Error('injected');
  };
  console.error = (text) => errors.push(text);
  let code;
  try {
    code = main(['power', '--std', '8', '--target', '5']);
  } finally {
    Buffer.from = from;
    console.error = error;
  }
  assert.equal(code, 2);
  assert.deepEqual(errors, [
    'eval-kit: internal error, a bug in eval-kit and not in your input. Please report it: https://github.com/TracineHQ/eval-kit/issues',
  ]);
});

test('cli exits 2 with one line when stdout cannot be written', () => {
  // Regression: console.log dropped a failed write, so --gate exited with the
  // verdict's code (0 here, improved) and left the output empty. A write to a
  // read-only fd fails with EBADF.
  const base = scoreFile([70.1, 71.4, 69.0, 72.5, 70.3, 71.1]);
  const vari = scoreFile([80.1, 81.4, 79.0, 82.5, 80.3, 81.1]);
  const sink = scoreFile([]);
  for (const args of [['compare', '--baseline', base, '--variant', vari, '--target', '3', '--gate'], ['--version']]) {
    const fd = openSync(sink, 'r');
    try {
      const r = spawnSync(process.execPath, [CLI, ...args], { stdio: ['ignore', fd, 'pipe'], encoding: 'utf8' });
      assert.deepEqual([r.status, r.stderr], [2, 'eval-kit: cannot write stdout: Bad file descriptor\n'], args.join(' '));
    } finally {
      closeSync(fd);
    }
  }
});

test('cli power sizes two arrays as independent runs, from the pooled std', () => {
  // Regression: 0.1.0 paired two arrays by index, answered in items, and
  // refused unequal lengths with a --paired error nobody had asked for.
  const base = scoreFile(PILOT_BASE);
  const vari = scoreFile(PILOT_VARI);
  const pooled = Math.sqrt((stats(PILOT_BASE).std ** 2 + stats(PILOT_VARI).std ** 2) / 2);
  const r = cliJson('power', '--baseline', base, '--variant', vari, '--target', '3');
  assert.equal(r.design, 'welch');
  assert.ok(Math.abs(r.spread - pooled) < 1e-12);
  assert.equal(r.needed, requiredN(pooled, 3));
  assert.match(cli('power', '--baseline', base, '--variant', vari, '--target', '3').out, /^9 runs per arm .*\(pooled std 2\.05 from 4 and 4 runs,/);

  const unequal = cli('power', '--baseline', base, '--variant', scoreFile([...PILOT_VARI, 85.1]), '--target', '3');
  assert.equal(unequal.code, 0, unequal.err);
  assert.match(unequal.out, /runs per arm/);
  // A lone baseline array still sizes runs from its std.
  assert.equal(cli('power', '--baseline', base, '--target', '3').out,
    '9 runs per arm to detect a 3-point shift (baseline std 2.06 from 4 runs, 80% power, alpha 0.05)\n');
});

test('cli power pairs a pilot only when compare would', () => {
  const base = scoreFile(PILOT_BASE);
  const vari = scoreFile(PILOT_VARI);
  const byIndex = cliJson('power', '--baseline', base, '--variant', vari, '--target', '3', '--paired');
  assert.equal(byIndex.design, 'paired');
  assert.equal(byIndex.spread, pairedTTest(PILOT_BASE, PILOT_VARI).sdDiff);
  assert.equal(byIndex.needed, requiredNPaired(byIndex.spread, 3));

  const objBase = scoreFile({ a: 40, b: 55, c: 62 });
  const objVari = scoreFile({ c: 65, a: 42, b: 56 });
  for (const args of [
    ['--baseline', base, '--variant', vari, '--target', '3'],
    ['--baseline', base, '--variant', vari, '--target', '3', '--paired'],
    ['--baseline', objBase, '--variant', objVari, '--target', '1'],
  ]) {
    assert.equal(cliJson('power', ...args).design, cliJson('compare', ...args).design, args.join(' '));
  }

  const unequal = cli('power', '--baseline', base, '--variant', scoreFile([1, 2, 3]), '--target', '3', '--paired');
  assert.equal(unequal.code, 2);
  assert.equal(unequal.err, 'eval-kit: --paired needs equal lengths (baseline 4, variant 3)\n');
});

test('cli power warns when there is no spread to size from', () => {
  const minimum = 'With no spread to size from, 2 is the minimum, not a plan.';
  const flat = scoreFile([0.8, 0.8, 0.8, 0.8, 0.8]);
  const cases = [
    [['--std', '0'], 'A std of 0 means every run scores the same. That is a ceiling or a broken harness;'],
    [['--baseline', flat], 'Every baseline run scored the same (0.80). That is a ceiling or a broken harness;'],
    [['--baseline', flat, '--variant', flat], 'Every run in both arms scored the same. That is a ceiling or a broken harness;'],
    [['--sd-diff', '0'], 'An sd of 0 means every item moves by the same amount. That is usually a broken harness;'],
    [
      ['--baseline', scoreFile({ a: 1, b: 2 }), '--variant', scoreFile({ a: 2, b: 3 })],
      'Every item moved by exactly the same amount. That is usually a broken harness;',
    ],
  ];
  for (const [args, cause] of cases) {
    const r = cli('power', ...args, '--target', '3');
    assert.equal(r.code, 0, r.err);
    const lines = r.out.trimEnd().split('\n');
    assert.match(lines[0], /^2 (runs per arm|items) to detect a 3-point shift \(.* 0\.00( from \d+( and \d+)? (runs|items))?, 80% power, alpha 0\.05\)$/);
    assert.equal(lines[1], cause);
    assert.ok(lines[2].endsWith(minimum), lines[2]);
  }

  // One constant arm in a two-arm pilot: sized from the other arm, with compare's warning.
  const oneFlat = cli('power', '--baseline', flat, '--variant', scoreFile([0.84, 0.79, 0.86, 0.83, 0.81]), '--target', '0.03');
  assert.deepEqual(oneFlat.out.trimEnd().split('\n').slice(1), [
    'Every baseline run scored the same (0.80). That is a ceiling or a broken harness;',
    'check which before trusting this number.',
  ]);
  const pairedFlat = cli('power', '--baseline', scoreFile([0.5, 0.5, 0.5, 0.5, 0.5]),
    '--variant', scoreFile([0.78, 0.81, 0.73, 0.79, 0.76]), '--target', '0.05', '--paired');
  assert.deepEqual(pairedFlat.out.trimEnd().split('\n').slice(1), [
    'Every baseline item scored the same (0.50). That is a ceiling or a broken harness;',
    'check which before trusting this number.',
  ]);
  // --json prints no warning; spread 0 is the signal there.
  assert.deepEqual(cliJson('power', '--std', '0', '--target', '3'), {
    design: 'welch', target: 3, spread: 0, needed: 2, nBaseline: null, nVariant: null, constantArm: null,
  });
  assert.equal(cliJson('power', '--baseline', scoreFile([0.5, 0.5, 0.5, 0.5, 0.5]),
    '--variant', scoreFile([0.78, 0.81, 0.73, 0.79, 0.76]), '--target', '0.05', '--paired').constantArm, 'baseline');
  // Constant up to rounding counts as constant, as in verdict().
  assert.equal(cliJson('power', '--baseline', scoreFile([0.3, 0.3, 0.1 + 0.2]),
    '--variant', scoreFile([0.78, 0.81, 0.73]), '--target', '0.05', '--paired').constantArm, 'baseline');
  const dust = cliJson('power', '--baseline', scoreFile([1, 1.0000000000000011]),
    '--variant', scoreFile([1.0000000000000011, 1]), '--target', '1e-13', '--paired');
  assert.deepEqual([dust.spread, dust.needed, dust.constantArm], [0, 2, null]);
});

test('cli power refuses a lone object pilot', () => {
  // Regression: 0.2.0 sized per-item scores keyed by id as independent runs,
  // which asks for the wrong design and the wrong n.
  const items = { a: 2.0, b: 3.0, c: 2.5, d: 4.0, e: 3.5, f: 3.0 };
  const base = scoreFile(items);
  const r = cli('power', '--baseline', base, '--target', '1');
  assert.equal(r.code, 2);
  assert.equal(r.out, '');
  assert.equal(r.err, `eval-kit: ${base} is keyed by item id, so it sizes paired items: add --variant from the same items, or give --sd-diff\n`);
  // The same items in both arms size the paired design, and the line names the pilot size.
  const vari = scoreFile({ a: 0.5, b: 0.5, c: 0.5, d: 5, e: 4.5, f: 7 });
  assert.equal(cli('power', '--baseline', base, '--variant', vari, '--target', '1').out,
    '50 items to detect a 1-point shift (sd of differences 2.47 from 6 items, 80% power, alpha 0.05)\n');
  assert.deepEqual(cliJson('power', '--baseline', base, '--variant', vari, '--target', '1'), {
    design: 'paired', target: 1, spread: pairedTTest(Object.values(items), [0.5, 0.5, 0.5, 5, 4.5, 7]).sdDiff,
    needed: 50, nBaseline: 6, nVariant: 6, constantArm: null,
  });
});

test('cli refuses a repeated value flag', () => {
  // Regression: 0.2.0 silently used the last value, so --target 100 --target 3 tested at 3.
  const base = scoreFile(PILOT_BASE);
  const vari = scoreFile(PILOT_VARI);
  for (const [args, flag] of [
    [['compare', '--baseline', base, '--variant', vari, '--target', '100', '--target', '3'], '--target'],
    [['compare', '--baseline', base, '--variant', vari, '--target=100', '--target', '3'], '--target'],
    [['compare', '--baseline', base, '--variant', vari, '--variant', base, '--target', '3'], '--variant'],
    [['power', '--std', '2', '--std=1', '--target', '3'], '--std'],
    [['power', '--std', '1', '--target', '1', '--target', '2', '--std', '2'], '--target'],
  ]) {
    const r = cli(...args);
    assert.equal(r.code, 2, args.join(' '));
    assert.equal(r.out, '');
    assert.equal(r.err, `eval-kit: ${flag} given more than once\nRun eval-kit --help for usage.\n`, args.join(' '));
  }
  // Boolean flags may repeat.
  assert.equal(cli('power', '--std', '2', '--target', '3', '--json', '--json').code, 0);
});

test('cli names a bad flag the way parseArgs does', () => {
  // Regression: parseArgs' own text came through for --help=1 ("Option '-h,
  // --help' does not take an argument"), and Python said "unknown option: --"
  // for --=x. A token is flag=value only when an = comes after its first letter.
  for (const [token, message] of [
    ['--help=1', '--help takes no value'],
    ['--=x', 'unknown option: --=x'],
    ['--=', 'unknown option: --='],
    ['--=x=y', 'unknown option: --'],
  ]) {
    assert.deepEqual(cli('power', token), { code: 2, out: '', err: `eval-kit: ${message}\nRun eval-kit --help for usage.\n` }, token);
  }
});

test('cli counts the smaller Welch arm as the runs you have', () => {
  // Welch adds runs to both arms, so with 12 and 4 the count to beat is 4, in
  // either order. Counting 12 would drop the line at target 4 and misstate it at 2.5.
  const twelve = scoreFile([...PILOT_BASE, 81.2, 80.6, 82.9, 79.8, 81.7, 80.9, 82.2, 81.4]);
  const four = scoreFile(PILOT_VARI);
  for (const [base, vari] of [[twelve, four], [four, twelve]]) {
    for (const [target, needed] of [['4', 8], ['2.5', 16]]) {
      const r = cli('compare', '--baseline', base, '--variant', vari, '--target', target);
      assert.equal(r.code, 0, r.err);
      const line = `Resolving it takes ${needed} runs per arm at the spread seen so far; you have 4.`;
      assert.ok(r.out.split('\n').includes(line), `target ${target}:\n${r.out}`);
    }
  }
});

test('cli compare prints the CI, p and effect as undefined when neither arm has spread', () => {
  // Regression: 0.1.0 printed glassD 99.00, p < 0.001 and a zero-width CI here.
  const at80 = scoreFile([80, 80, 80, 80, 80]);
  const at85 = scoreFile([85, 85, 85, 85, 85]);
  for (const [vari, shift] of [[at85, '+5.00'], [at80, '+0.00']]) {
    const r = cli('compare', '--baseline', at80, '--variant', vari, '--target', '3', '--gate');
    assert.equal(r.code, 3);
    assert.ok(r.out.includes(`  shift     ${shift}  95% CI undefined\n  p         undefined\n`), r.out);
    assert.ok(r.out.includes('  glassD    undefined (no spread in either arm)\n'), r.out);
    assert.ok(r.out.includes("CAN'T TELL. Every run in both arms scored the same."), r.out);
  }
  const paired = cli('compare', '--baseline', at80, '--variant', at85, '--target', '3', '--paired');
  assert.ok(paired.out.includes('  dz        undefined (no spread in the item differences)\n'), paired.out);

  // --json keeps its shape and reports what the data cannot define as null.
  const v = cliJson('compare', '--baseline', at80, '--variant', at85, '--target', '3');
  assert.deepEqual(Object.keys(v), Object.keys(verdict([1, 2], [3, 4], { target: 1 })));
  assert.deepEqual(
    [v.verdict, v.reason, v.shift, v.ciLo, v.ciHi, v.p, v.effect, v.needed, v.constantArm],
    ['cant_tell', 'zero_spread', 5, null, null, null, null, null, null],
  );
  const pairedJson = cliJson('compare', '--baseline', at80, '--variant', at85, '--target', '3', '--paired');
  assert.deepEqual([pairedJson.ciLo, pairedJson.ciHi, pairedJson.p, pairedJson.effect], [null, null, null, null]);
  // One constant baseline: a real CI and p; the effect is off-scale in text and null in --json.
  const oneArgs = ['compare', '--baseline', scoreFile([0.8, 0.8, 0.8, 0.8, 0.8]),
    '--variant', scoreFile([0.84, 0.79, 0.86, 0.83, 0.81]), '--target', '0.03'];
  const one = cli(...oneArgs);
  assert.ok(one.out.includes('95% CI [-0.01, +0.06]\n  p         0.098\n  glassD    off-scale (the baseline has no spread)\n'), one.out);
  const oneJson = cliJson(...oneArgs);
  assert.equal(oneJson.effect, null);
  assert.ok([oneJson.ciLo, oneJson.ciHi, oneJson.p].every(Number.isFinite));
});

test('cli compare prints the spread line', () => {
  const welch = cli('compare', '--baseline', scoreFile(PILOT_BASE), '--variant', scoreFile(PILOT_VARI), '--target', '3');
  assert.equal(welch.out.split('\n')[6], '  spread    2.05 (pooled std)');
  const paired = cli('compare', '--baseline', scoreFile({ a: 40, b: 55, c: 62 }),
    '--variant', scoreFile({ a: 42, b: 56, c: 65 }), '--target', '1');
  assert.equal(paired.out.split('\n')[6], '  spread    1.00 (sd of differences)');
});

test('cli refuses scores that are all 0 or 1', () => {
  // Regression: before the refusal, 40 pass/fail items (29 and 33 passes) printed
  // IMPROVED, p 0.044, from a paired t-test; the exact sign test gives 0.125.
  const base = scoreFile([1, 0, 1, 1]);
  const vari = scoreFile([1, 1, 1, 0]);
  for (const extra of [[], ['--gate'], ['--json']]) {
    const r = cli('compare', '--baseline', base, '--variant', vari, '--target', '0.05', ...extra);
    assert.deepEqual([r.code, r.out], [2, '']);
    assert.equal(r.err, 'eval-kit: every score in both arms is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, so compare refuses it; use an exact binomial or Bayesian method instead.\n');
  }
  const power = cli('power', '--baseline', base, '--target', '0.05');
  assert.deepEqual([power.code, power.out], [2, '']);
  assert.equal(power.err, 'eval-kit: every pilot score is 0 or 1 (pass/fail). The t-tests here misstate p on pass/fail data, so power refuses it; use an exact binomial or Bayesian method instead.\n');
  // One score that is not 0 or 1 runs the test.
  assert.equal(cli('compare', '--baseline', base, '--variant', scoreFile([1, 1, 1, 0.5]), '--target', '0.05').code, 0);
});

test('cli --gate holds on a constant arm unless the verdict is regressed', () => {
  // Regression: 0.1.x exited 0 on an improved verdict over a constant baseline,
  // while the text said to check the harness before trusting it.
  const flat = scoreFile([0.8, 0.8, 0.8, 0.8, 0.8]);
  const up = scoreFile([0.86, 0.84, 0.88, 0.85, 0.87]);
  const down = scoreFile([0.74, 0.76, 0.72, 0.75, 0.73]);
  const near = scoreFile([0.8, 0.81, 0.79, 0.8, 0.8]);
  const cases = [
    ['constant baseline, improved', flat, up, 'IMPROVED.', 3],
    ['constant baseline, no change', flat, near, 'NO CHANGE.', 3],
    ['constant baseline, regressed', flat, down, 'REGRESSED.', 1],
    ['constant variant, improved', down, flat, 'IMPROVED.', 3],
    ['constant variant, regressed', up, flat, 'REGRESSED.', 1],
  ];
  for (const [label, base, vari, call, code] of cases) {
    const args = ['compare', '--baseline', base, '--variant', vari, '--target', '0.05'];
    const gated = cli(...args, '--gate');
    assert.equal(gated.code, code, label);
    assert.ok(gated.out.includes(`\n${call} `), `${label}: ${gated.out}`);
    // Only the exit code changes: the verdict and the text are the same as without --gate.
    const plain = cli(...args);
    assert.equal(plain.code, 0, label);
    assert.equal(plain.out, gated.out, label);
  }
});

test('cli refuses a repeated item id', () => {
  // Regression: 0.2.0 kept the last score for a repeated id, so this baseline
  // compared as n=3, mean 2.20, and 3 of its 6 scores vanished. JSON.stringify
  // cannot write a repeated key, so the files are raw text.
  const raw = (text) => {
    const path = join(TMP, `scores-${fileCount++}.json`);
    writeFileSync(path, text);
    return path;
  };
  const base = raw('{"r1":1.9,"r1":2.4,"r1":2.1,"r2":3.0,"r2":3.3,"r3":1.2}');
  const vari = raw('{"r1":1.6,"r2":2.9,"r3":1.0}');
  const hint = 'give each item one score (average repeated calls first; not for pass/fail calls)';
  const r = cli('compare', '--baseline', base, '--variant', vari, '--target', '1', '--lower-is-better');
  assert.deepEqual(r, { code: 2, out: '', err: `eval-kit: ${base} repeats item id "r1"; ${hint}\n` });
  // The first id whose second occurrence comes first, decoded and quoted.
  const order = raw('{"a\\n": 1, "b": 2, "b": 3, "a\\u000a": 4}');
  assert.equal(cli('power', '--baseline', order, '--target', '1').err, `eval-kit: ${order} repeats item id "b"; ${hint}\n`);
  // Only the top-level object holds item ids; a nested repeat is the wrong shape.
  const nested = raw('{"a": {"x": 1, "x": 2}, "b": 1}');
  assert.equal(
    cli('compare', '--baseline', nested, '--variant', vari, '--target', '1').err,
    `eval-kit: ${nested} must be a JSON array of numbers or an object of {"item id": number}\n`,
  );
});
