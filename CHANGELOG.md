# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.4.0] - 2026-12-27

Upgrading from 0.3.0: a failed write of the output to stdout now exits 2 in both CLIs, so a CI
step that runs `compare` without `--gate` can fail on a full disk. `compare --gate` now exits 3,
not 0, for a paired comparison with a constant arm unless the verdict is `regressed`. Both CLIs
stop reading a score file or stdin past 64 MiB and exit 2. Some text output changed in the last
digit or in how an unusual argument is read, as the entries marked **Breaking** and under Fixed
below say.

### Added

- `exactSum` (JS) and `exact_sum` (Python): the correctly rounded sum of an array. Python's is
  `math.fsum` and JS's is a port of it, so both give the same float. Where a partial sum passes
  the largest double, where `math.fsum` raises, both sum exactly and round once: the sum, or the
  infinity it rounds to. (#27)
- Python 3.15 in the supported versions. CI runs the Python tests and one cross-validation leg on it. (#42)

### Changed

- The CI lint job runs ruff and mypy at the versions in `python/uv.lock`, as `just check` does, so
  a new ruff or mypy release cannot change its result. Its JS syntax check runs on Node 24 and
  checks the same files as `just check`. (#36)
- CI lints the JavaScript with `deno lint` and its recommended rules, set in `deno.json`, on a
  pinned Deno. `just lint-js` runs it locally with the same `deno.json`. (#43)
- The macOS cross-validation job moved from pull requests to a separate workflow that runs on
  every push to main and by hand. Pull requests run on Linux only. The release job checks for a
  green macOS run on the tagged commit. The plugin install check now runs on Linux only. (#33)
- The Python CLI starts faster: `--help`, `--version`, option errors and unreadable score files
  no longer load numpy and scipy. `import eval_kit` loads them on first use of a statistics name. (#31)
- **Breaking:** A paired comparison now names a constant arm (`constantArm`) and warns about it, as Welch
  does, so `compare --gate` exits 3 there unless the verdict is `regressed`. It exited 0 before:
  the reason to hold, a ceiling or a broken harness the gate cannot tell apart, does not depend
  on the design. dz stays a number. `power` names a constant arm of a paired pilot the same way.
  Two paired arms each constant up to rounding are `cant_tell` (reason `zero_spread`), as the
  README says, even when rounding leaves their differences a tiny spread; that was a verdict. (#30)
- The release stages the exact npm tarball it built and checked against `SHA256SUMS`, and checks
  the PyPI files against the same list. Each release job after the build downloads that build's
  artifact by its ID, so a later job cannot replace the files that get published. CI requires
  every CI job, including the dependency floor, through one `ci-ok` check. (#26, #38)
- Every setup-uv step in CI and the release installs the newest uv whose checksum its setup-uv
  release bundles, and requires that checksum to match, so a setup-uv update moves uv with it.
  Before, CI and the release pinned uv 0.13.9 by hand, and the registry install check took the
  newest uv release. (#34)
- Without Node, `SKILL.md` offers `uvx tracine-eval-kit` pinned to the plugin's own version, not
  the newest on PyPI, so the skill and the CLI it runs match. (#39)
- The post-release smoke in `scripts/release.sh` keeps the maintainer's uv `exclude-newer`
  cooldown for numpy and scipy and exempts only `tracine-eval-kit`. Its empty `HOME` hid uv's
  config before, so it resolved the newest dependencies. (#39)
- The release builds the sdist and wheel with `python/build-constraints.txt`, which pins hatchling
  and every package it installs to an exact version and its hashes, and with `--require-hashes`,
  so a build dependency whose download matches none of its hashes fails the build. The
  `[tool.uv]` build pins in `pyproject.toml` must list the same versions, and the CI lint job now
  checks that they do. `[build-system]` now asks for `hatchling>=1.27`, the first hatchling that
  writes the `License-Expression` and `License-File` fields by default as core metadata 2.4, which
  defines them, so a build from the sdist cannot pick a 1.26 release that leaves them out. (#41)

### Fixed

- **Breaking:** When stdout could not take the output, both CLIs dropped it and kept the
  verdict's exit code. `compare --json --gate > out.json` on a full disk exited 0 and left
  `out.json` empty or cut short, so a CI gate passed while the step that reads `out.json` found
  nothing. The JS CLI also missed a short write to a file, as Node's file stdout ignores the
  byte count. A failed write to stdout (a full disk, a read-only fd, a short write and then a
  failure) now exits 2 in both CLIs, for every command, with one line on stderr naming the
  reason, such as `eval-kit: cannot write stdout: No space left on device`. `compare` without
  `--gate` exited 0 there, so a CI step that runs it can now fail. A reader that leaves early
  (`eval-kit ... | head`) still keeps the verdict's code and prints nothing, as in 0.3.0, and so
  does stdout closed with `>&-`. One case Python cannot reach: stdout opened on a directory
  (`1<dir`) stops the interpreter before eval-kit loads, with exit 1. (#32)
- A broken numpy or scipy install no longer crashes the Python CLI with a traceback and exit 1,
  which `--gate` read as regressed. `compare` and `power` now exit 2 and name the import error,
  and `--help` and `--version` still work. (#31)
- The text output no longer prints a real spread under 0.005 as `0.00`, which read as the
  zero-spread case. `compare`'s `spread` line and `power`'s std or sd of differences now show
  two significant digits there (`4.5e-3`), the same in both CLIs. Zero still prints `0.00`. (#29)
- The two CLIs now give the same text and exit code for unusual arguments that used to split
  them. JS read a dash inside a short-flag cluster (`-h-`) as the end of the options and printed
  help; both now say `unknown option: --` and exit 2. Python took a dash and a non-ASCII digit
  (`--target -٣`) as a value; both now say the flag needs a value. JS cut an unknown option's
  name short at a `'` and printed half of a character outside the BMP; both now print the name
  as given. After `--`, JS joined a negative number to the flag name before it in its error
  text. With these fixed, both report the same error first when one of these comes with another
  bad argument. (#24)
- Python read `base.json` for a score path written `base.json/` or `base.json/.`. It now refuses
  it with `Not a directory` and exit 2, as JS does. (#24)
- On a non-blocking stdin whose writer was still open, read as `-` or, on macOS, as
  `/dev/stdin`, Python scored whatever the pipe already held, or printed its internal-error line
  when the pipe was empty. It now stops with `cannot read stdin: EAGAIN` (or the path it was
  given) and exit 2, as JS does. (#24)
- A score path to `/dev/zero`, even through a symlink, grew memory without bound in both CLIs.
  Both now stop reading a score file or stdin past 64 MiB with `<name> is over 64 MiB, too big
  for a score file` and exit 2. Before, both read the whole input first, and JS then refused
  anything over 512 MiB. (#40)
- JS's t critical value, which every CI bound and power figure uses, stopped bisecting once its
  bracket was 1e-12 wide, which left it up to about 4e-12 from scipy. It now bisects until the
  bracket cannot shrink, and from df 250 rather than 1e5 uses its high-df series, with one more
  term. For df 1 and up it is within a few 1e-14 of the exact value, and within about 3e-15
  past df 250. That narrows the band where a value near a threshold can get a different verdict
  from the two CLIs, but does not close it: scipy 1.13 is itself up to a few 1e-10 off. (#25)
- The two CLIs could print different last digits from scores of about 4e6 up: a mean of
  4276460.52 from JS against 4276460.51 from Python, and a shift, spread or dz a cent apart.
  numpy sums pairwise and JS summed left to right. Every sum of scores is now exact in both, so
  the mean, std, shift, spread, effect size, t and df are the same float in both bindings. (#27)
- `spread` from `verdict()` and `compare --json` could differ in the last bit, from `Math.hypot`
  against `math.hypot`: `[47, 50, 53]` against `[49, 52, 55]` gave 3 from JS and
  2.9999999999999996 from Python. Both now pool the two stds as `power` does for a two-arm
  pilot, so `compare` and `power` report the same spread from the same files. (#27)
- Welch's df, se and t could differ in the last bit: Python squared with `** 2`, which goes
  through C `pow`. Both bindings now multiply. (#27)
- A mean whose scores sum past the largest double, such as that of `[0, 1e308, 1e308]`, is no
  longer infinite: both bindings take it as the exact sum of each score / n. (#27)
- Python's `paired_t_test` takes t and p from those exact sums, as JS does, instead of
  `scipy.stats.ttest_rel`. The cross-validation suite still holds both to `ttest_rel`. (#27)
- `tCritical` and `t_critical` were wrong at very small df, which no CLI reaches. JS stopped
  near 1.3e154 below about df 0.0086, where squaring t overflowed, and returned a tiny value at
  subnormal df. Python's came from scipy, which stops at 1e100 below about df 0.013 (scipy
  1.13) or near 1e152 below about df 0.0085 (scipy 1.18). Below df 0.02 both bindings now
  invert the leading term of the t tail the same way, and return Infinity below about df
  0.0042, where the quantile passes the largest double. (#28)

## [0.3.0] - 2026-12-02

Upgrading from 0.2.0: 0.3.0 needs Python 3.12, numpy 1.26 and scipy 1.13 or later for the Python
package, and Node 22 or later for the CLI and JS library. Some input that 0.2.0 scored now exits 2
with a one-line reason on stderr. `compare` without `--gate` always exited 0, so a CI step that
runs it can now fail. These entries are marked **Breaking** below: the new minimum versions,
all-0/1 scores, an item id repeated in one file, a lone `power` pilot keyed by item id, a value
flag given twice, `--std` or `--sd-diff` on `compare`, `--gate` on `power`, more than one spread
source on `power`, and an empty `--baseline` or `--variant` on `power`.

### Added
- Python 3.14 in the supported versions. CI now runs it, Node 26, and the cross-validation
  suite on Python 3.14 and macOS.
- `verdict()` in both bindings, and so `compare` and `compare --json`, reports `spread`: the sd
  of the per-item differences (paired) or the pooled std of both arms (Welch), the value
  `power --sd-diff` or `--std` takes to size the next run. The text output prints it on a
  `spread` line.
- Issue and pull request templates, Dependabot for actions and the Python lock file, and CITATION.cff.
- A per-repo marketplace manifest (`tracinehq`), with a CI job that installs the plugin from it on Linux
  and macOS, and a standalone install line in the README.
- The version check also covers python/uv.lock, the changelog compare link, CITATION.cff and the
  marketplace manifest.
- `SKILL.md` covers several calls per item (average each item's calls into one score; never key
  a call as its own item), the paired design asking for more items than the suite has (repeat
  each item, interleave the arms, size again at that k), drift and warm-up, how rough an n from
  a small pilot is, feeding a finished paired run back into `power`, latency and other skewed
  metrics, outliers, several metrics on one run, and what to report for pass/fail counts:
  each arm's passes and the items that changed, with no p-value. Pass/fail is written as 0 and 1,
  and repeated pass/fail calls are never averaged into per-item rates, which would slip past the
  CLI's pass/fail refusal into a t-test.
  Reporting is now a block to fill in from the CLI output.
- Eval cases `paired-needs-more-items`, `repeats-averaged-per-item`, `top-up-runs`,
  `both-arms-constant`, `real-shift-below-target`, and the near-miss negative
  `ignores-single-run-summary`.
  `zero-spread-harness` is now `constant-baseline`, which is what it tests. `tests/skill/`
  checks a prompt that shows every call against the per-item means in its answer key, rubric
  numbers against the CLI's shift, and every tracked and untracked, not ignored, text file
  outside evals/results/ for em and en dashes. A file without a NUL byte that is not UTF-8
  fails the check. It also parses every eval file's frontmatter as YAML:
  `ignores-single-run-summary` had an unquoted `: ` in its description, so `claude plugin eval`
  could not load it and every run exited 1.

### Changed
- **Breaking:** The Python package requires Python 3.12 or later, and numpy 1.26 or later, the
  first numpy release with Python 3.12 wheels. Python 3.10 and 3.11 are no longer supported.
- **Breaking:** The CLI and JS library require Node 22 or later. Node 20 reached end of life on
  2026-04-30.
- The `power` line names the pilot size it sized from, and `power --json` adds `nBaseline`,
  `nVariant` and `constantArm`.
- **Breaking:** `compare` and `power` refuse input where every score is 0 or 1 (exit 2). The
  t-tests misstate p on pass/fail data; the message says to use an exact binomial or Bayesian
  method instead. `SKILL.md` and the README put pass/fail out of scope at any number of items,
  not only under a few hundred: when few items flip, the paired t-test misstates p whatever the
  suite size. 300 items with 4 flipping one way give p 0.045, where McNemar's exact test gives
  0.125. The skill checks the scores first and does not run `compare` or `power` on pass/fail.
- The Python distribution is now `tracine-eval-kit` and the npm package `@tracinehq/eval-kit`,
  since both registries refuse `eval-kit` as too similar to the existing `evalkit`. The import
  (`eval_kit`), the `eval-kit` command and the plugin name stay the same, and the Python package
  adds a `tracine-eval-kit` command so `uvx tracine-eval-kit` works.
- The package READMEs, which are the npm and PyPI pages, lead with the registry installs
  (`npm install @tracinehq/eval-kit`, `pip install tracine-eval-kit`) and the `npx` and `uvx`
  one-liners. The clone route moves under "From source".
- The npm and PyPI pages say Beta, in the package descriptions and the package READMEs, as the
  plugin and the README do. The README no longer says the Python package is not on PyPI,
  and names both registry packages. Without Node, `SKILL.md` offers `uvx tracine-eval-kit` from
  0.3.0, or a clone install, on Python 3.12+.
- The PyPI page says to install into a Python 3.12+ virtual environment, since a bare
  `pip install` fails on stock macOS (system Python 3.9, and PEP 668 under Homebrew), and gives
  the uv commands that fetch a matching Python.
- With no spread in either arm, `welchTTest` / `welch_t_test` and `pairedTTest` /
  `paired_t_test` give `t` the sign of `diff`, as scipy does. It was positive Infinity even when
  the variant scored higher. Check `se === 0` (`se == 0` in Python) first, as before.
- The README scope and `SKILL.md` cover lopsided paired changes on a small suite, where a few
  items move a lot and the rest hold still: the paired t-test can call `improved` several times as
  often as its 5% allows. `SKILL.md` counts the items that went up and down before reporting
  `improved` or `no_change`, and says averaging repeats evens out call-to-call skew only.

### Fixed
- **Breaking:** The Python package allowed scipy 1.11 and 1.12, whose t quantile at small df
  differs from scipy 1.13 and later, and from the JS binding, by more than the 1e-9 the bindings
  are held to: 4e-8 at df 0.5, 4e-9 at df 1.5. The 95% CI bounds at small n carried the gap. It now
  requires `scipy>=1.13`, and CI runs the unit and cross-validation suites at the lowest
  allowed numpy and scipy.
- **Breaking:** A score file that repeats an item id kept only its last score, silently. Both
  CLIs now exit 2 and name the id: `<file> repeats item id "r1"; give each item one score
  (average repeated calls first; not for pass/fail calls)`. Only the top-level object holds ids;
  a repeat nested deeper keeps the shape error.
- The Python CLI crashed with a traceback (exit 1, which `--gate` reads as regressed) when a
  printed value reached 1e19. It now prints what the JS CLI prints, including exponent form
  from 1e21.
- An integer longer than 4300 digits got a different error from each CLI. Both now say the file
  must be a JSON array of numbers or an object of `{"item id": number}`.
- The Python CLI crashed with a traceback (exit 1, which `--gate` reads as regressed) on an
  all-digit item id longer than 4300 digits. It now checks the key is at most ten digits before
  reading it as an array index, and gives the JS CLI's verdict.
- Error messages quote item ids and escape control characters, so an id cannot forge a line or
  send a terminal escape: `missing from variant: "a", "b"; missing from baseline: "d"`.
- The Python CLI writes UTF-8 with `\n` line ends whatever the stream encoding or platform, as
  Node does.
- The README said p-value parity has a 1e-15 absolute floor; no test used one. It now states
  the tolerances the suites hold.
- The wheel, sdist and npm package now carry LICENSE and NOTICE, as Apache-2.0 asks of
  redistributions. The Python package ships py.typed, and both package READMEs use absolute
  links.
- **Breaking:** `power` sized a lone pilot keyed by item id as independent runs. It now refuses
  it and asks for `--variant` or `--sd-diff`.
- **Breaking:** `power` ignored pilot files when `--std` or `--sd-diff` was also given, and
  `--std` beat `--sd-diff`, silently. It now asks for one spread source.
- **Breaking:** `power` with an empty `--variant` sized from the baseline alone; both CLIs now
  refuse an empty `--baseline` or `--variant`, as `compare` does.
- **Breaking:** A repeated value flag silently used its last value; both CLIs now refuse it.
  `compare` refuses `--std` and `--sd-diff`, and `power` refuses `--gate`, instead of ignoring
  them.
- `power` with both arms on stdin blamed the JSON; it now says only one can be `-`.
- `verdict()` returns null (`None` in Python) when `lowerIsBetter` / `lower_is_better` is not
  true or false. JS read any other value, such as 0, 1, null or `"false"`, so that every
  significant result came back `improved`, regressions included. Python did the same with None
  or a string, and read 0 and 1 as false and true; it now refuses them too, and still takes a
  numpy bool.
- `stats` / `descriptive_stats`, both t-tests and `verdict()` return null (`None`) when a score
  is NaN or infinite. JS returned NaN fields with a Glass's delta of 99, and Python raised
  ZeroDivisionError or returned NaN. The CLIs already refused such files.
- Python `p_value` reads the absolute value of t, as JS `pValue` does. A negative t gave a
  value above 1.
- Paired scores whose differences agree to the last few bits with the arms on opposite sides of
  0, such as `[1, 1.0000000000000022]` against `[-1, -1]`, or differences near 1e-170, crashed
  the Python binding and CLI with ZeroDivisionError (exit 1, which `--gate` reads as regressed).
  JS gave a dz of Infinity. Both now read them as zero spread: `pairedTTest` gives the dz 99
  sentinel, and `verdict()` and `compare` give `cant_tell`, reason `zero_spread`.
- The Python `verdict()` and `compare` crashed with ZeroDivisionError on independent runs whose
  spreads are more than about 1e154 apart. They now size `needed` as JS does.
- Two arms holding the same constant decimal score, such as ten runs at 0.1 against three, read
  as a significant difference: t Infinity, p 0, glassD 99. Summing the scores and dividing by n
  drifts by an ulp with n, so the two means differed by about 1e-17. Both bindings now take the
  mean as the first score plus the mean of the deviations from it, so a constant arm's mean is
  that score exactly, and these give t 0, p 1 and an effect of 0. Scores more than DBL_MAX
  apart, which overflow those deviations, keep the plain mean.
- From about 1.6 million runs per arm, JS `requiredN`, `requiredNPaired` and the `needed` from
  `verdict()` and `compare` could come out one off from Python and from the exact answer. JS
  power drifted by up to 4e-9 near df 1e8: `tCritical` bisected on a p-value that loses about
  df * eps there, and the noncentral t rounded `(1 - x)^b` and took a continued fraction that
  drifts at large df. Past df 1e5 `tCritical` now sums the t quantile's expansion in 1/df, and
  the noncentral t works in log space with the direct fraction, so power holds scipy within
  1e-12 through df 1e9 and the n matches. The same change fixes JS `tCritical` itself at huge
  df, which was off by about 1e-5 at df 1e12, 0.013 at df 1e15, and up to 0.44 (2.398 for 1.960)
  at df between 4.18e15 and 4.21e15; it now holds scipy within 1e-15 past df 1e5.
- An unexpected exception in either CLI printed a stack trace and exited 1, which `--gate` reads
  as regressed. Both CLIs now print one line, `eval-kit: internal error, a bug in eval-kit and not
  in your input. Please report it: https://github.com/TracineHQ/eval-kit/issues`, and exit 2. The
  help text, the README exit table and `SKILL.md` say so.
- README corrections. Power analysis does switch to a normal approximation past a noncentrality of
  37, in both bindings, where power is above 0.99 and the n does not change. A fresh run at the
  resolving N usually resolves a `cant_tell`, but a noisier one can come back with a new, larger
  N; `SKILL.md` says the same. And `glassD = 99` from a constant baseline can come with spread in
  the variant, a finite `t` and `se` above 0, so the README now says to check
  `baselineStd === 0`, not `se === 0`.
- At extreme spread-to-target ratios, JS `requiredN` and `requiredNPaired` returned Infinity and
  `power` said the target was too small for the spread, where the answer is 2. Python crashed
  with ZeroDivisionError on subnormal spreads such as 5e-324. Both now give the exact n.
- `SKILL.md` and the Python README said library `verdict()` makes the same decision as the CLI.
  It does on scores that are not all 0 or 1, but it does not refuse pass/fail data: it runs a
  t-test on it and can call a change the CLI refuses. Both now say so.
- The `SKILL.md` CI gating section listed exit 3 without saying what a merge check does with it.
  It now says 3 holds the merge and is not a regression, and gives each cause its next step: a
  harness check on zero spread or a constant arm, whatever the verdict, and a fresh run at the n
  the CLI reports when underpowered. Where the CLI reports no n and says to add runs (arms of
  unequal size), Step 4 now says to rerun both arms fresh at one size, at least `needed`.
- The Python CLI broke on closed streams where the JS CLI did not. With stdin closed (`<&-`) it
  crashed with a traceback and exit 1, which `--gate` reads as regressed; it now says
  `stdin is not valid JSON` and exits 2. With stderr closed it printed its error on stdout, where
  a `--json` reader expects JSON; it now drops it. When the reader of its output left early
  (`eval-kit ... | head`), it printed a BrokenPipeError and exited 120; it now keeps the
  verdict's exit code and prints nothing. Any other failed write to stdout, such as a full disk or
  a read-only fd, printed the OSError and exited 120; it now drops the output and keeps the exit
  code, as the JS CLI does. On a full stdout pipe that another process had left non-blocking it
  printed a BlockingIOError and exited 120, or, unbuffered (`python -u`, `PYTHONUNBUFFERED`),
  printed only what fit (often nothing, a cut-off start or a lone newline) and kept the exit
  code. It now waits for the reader and prints everything, as the JS CLI does, buffered or not,
  and on stderr too.
- Two parse errors read differently in the two CLIs. For `--help=1` the JS CLI printed Node's
  own `Option '-h, --help' does not take an argument`, and for `--=x` the Python CLI printed
  `unknown option: --`. Both now say `--help takes no value` and `unknown option: --=x`.
- The README's `power` bullet now says its n is for detection. A run gated with `--gate` needs
  the larger resolving n that `compare` reports (`needed` in `--json`): at the `power` n an
  unchanged build still comes back `cant_tell`, exit 3, about a third of the time.
- The README no longer says the two CLIs always print identical text, errors and exit codes. It
  says they are built to, and where they can differ: the last digits of computed numbers;
  anything decided by comparing a computed number with a threshold (zero, the `--target`, 80%
  power) when the number sits that close to it, which can change the verdict, the exit code, a
  run count or a line of text; and unusual inputs, such as a score path ending in `/` or a
  directory as stdin, which can change the error text or the exit code. It also says the tests
  hold `--json` floats to 1e-9 only on scores of everyday size.

## [0.2.0] - 2026-10-15

### Changed
- `compare --gate` exits 3 when one arm is constant (`constantArm` set), unless the verdict is
  `regressed`, which still exits 1. The text output says a constant arm is a ceiling or a
  broken harness and to check which before trusting the verdict. A gate cannot check, so it
  holds the merge. 0.1.0 exited 0 on an `improved` or `no_change` verdict over a constant
  arm. The verdict and the text output are unchanged.
- `verdict()` in both bindings, and so `compare --json`, reports what the data cannot define
  as null (`None` in Python) instead of a placeholder. `effect` is null when there is no spread
  to scale it by: reason `zero_spread` (either design), or a constant baseline under Welch's
  test. A constant variant keeps a numeric effect, since Glass's delta divides by the baseline
  std. `ciLo`, `ciHi` and `p` are null for reason `zero_spread`. 0.1.0 reported Glass's delta
  or dz sentinel, 99 (0 when the means match), as the effect, and with no spread at all a
  zero-width CI at `shift` and `p` 0 (1 when the arms match). `welchTTest` / `welch_t_test`
  and `pairedTTest` / `paired_t_test` keep their sentinels. The text output is unchanged.

### Fixed
- `power` with `--baseline` and `--variant` reads the design the way `compare` does. Two
  arrays are independent runs, sized from the pooled std of both arms,
  `sqrt((sd_baseline^2 + sd_variant^2) / 2)`, the common std at which the per-arm math gives
  the standard error the two spreads give. Objects keyed by item id, or arrays with `--paired`,
  are paired items, sized from the std of their differences. 0.1.0 paired any two files by
  index, answered in items, and refused arrays of unequal length with a `--paired` error
  nobody had asked for.
- `compare` with no spread to test against (both arms constant, or every paired difference
  identical) printed a zero-width CI, `p < 0.001`, and an effect size of 99.00. The text output
  now prints them as undefined. The verdict is still `cant_tell`, reason `zero_spread`, and
  `--gate` still exits 3. `--json` keeps its shape and reports the CI bounds, p and effect as
  null (see Changed).
- `power` with no spread to size from (`--std 0`, `--sd-diff 0`, or a constant pilot) printed
  "2 runs per arm" and nothing else. It now names what had no spread and warns that 2 is the
  minimum, not a plan. A two-arm pilot with one constant arm gets `compare`'s constant-arm
  warning. `--json` is unchanged; `spread: 0` is the signal there.

## [0.1.0] - 2026-10-02

First tagged release. 0.0.x was never tagged; the Changed, Removed, and Fixed
entries are for anyone who copied `stats.mjs` from main before this release.

### Added
- `verdict` / `verdict()` in both bindings: the decision as data. Given a
  target set in advance, returns improved, regressed, no_change, or
  cant_tell, with the shift, its 95% CI, p, effect size, and the n at which,
  at the spread seen so far, the result has to be a call (the CI is too
  narrow to span both no change and the target). A significant shift whose
  whole CI sits inside the target is no_change (reason `below_target`), so
  `--gate` fails a build only when the 95% CI reaches the target on the bad
  side. One constant arm still gets a verdict, with `constantArm` naming it
  and a warning in the text output. Both arms constant, or identical paired
  differences, is cant_tell (reason `zero_spread`): check the harness.
- CLI in both bindings (`node js/cli.mjs`, `eval-kit` / `python -m eval_kit`):
  `compare` and `power`, JSON input, `--json` output, and `--gate` exit codes
  for CI (0 improved or no_change, 1 regressed, 2 usage error, 3 cant_tell).
  Cross-validation holds them to identical text, errors, and exit codes,
  and `--json` to the same tokens with computed floats within 1e-9.
- `pairedTTest` / `paired_t_test` with Cohen's dz, and `requiredNPaired` /
  `required_n_paired`, for per-item scores where the same items appear in
  both arms.
- Python binding (`eval-kit` package): same API surface, scipy-backed.
- `pValue` / `p_value` as the primary p-value names.
- `SKILL.md`: the Claude Code skill. It gets the target first, picks the
  design, sizes runs or items before testing, runs the CLI for every number,
  and says when the data can't support a call. `.claude-plugin/plugin.json`
  for the marketplace.
- `claude plugin eval` suite under `evals/`, and `tests/skill/`, which checks
  it in CI with no model calls: each answer key is the CLI's real output, and
  each grader accepts the right answer and rejects the wrong ones.
- Cross-validation suite (`tests/cross-validation/`) holding both bindings to
  scipy within 1e-9, and to each other byte for byte on CLI output.
- CI workflow running all four test suites on a matrix of Node and Python
  versions, plus a `claude plugin validate` manifest check.
- `AGENTS.md`, `CLAUDE.md`, and `CONTRIBUTING.md` with the parity rule.

### Changed
- JS p-values and t-critical values are exact, computed from a regularized
  incomplete beta function with no dependencies. This replaces the lookup
  table, bucketed small-df p-values, and normal approximation at df >= 30,
  which could overstate significance near the 0.05 bar.
- `requiredN` and `requiredNPaired` are exact: the smallest n whose power
  under the noncentral t-distribution reaches 0.80, matching statsmodels and
  Cohen's tables. JS computes the noncentral t itself; Python uses scipy. The
  z-approximation they replace ran one to two short at small n (41 instead of
  42 at std 8, delta 5).
- `approxPValue` / `approx_p_value` are now aliases of `pValue` / `p_value`.
- `glassD` uses sentinel 99 (not Infinity) when baseline std is 0, preserving
  JSON serializability.
- Switched from MIT to Apache 2.0 license.

### Removed
- The stale duplicate `lib/stats.mjs` at the repo root.

### Fixed
- Zero spread is detected on decimal scores. Floating-point dust (`0.1 + 0.2`
  next to `0.3`, or a constant per-item shift) had produced a spread of
  ~1e-17 and t ~ 1e15 instead of the sentinel.
- `requiredN` docs gave the wrong multiplier for unequal variance. Double the
  variance means ~1.5x the runs; double the standard deviation means ~2.5x.

[Unreleased]: https://github.com/TracineHQ/eval-kit/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/TracineHQ/eval-kit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/TracineHQ/eval-kit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/TracineHQ/eval-kit/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/TracineHQ/eval-kit/releases/tag/v0.1.0
