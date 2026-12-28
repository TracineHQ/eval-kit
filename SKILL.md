---
name: eval-kit
description: Decides whether an LLM eval change is real or noise (A/B tests of prompts, models, or agents), using Welch's or paired t-tests, effect sizes, confidence intervals, and power analysis instead of eyeballing means. Covers which test fits the data, how many runs or items to collect before testing (sample size), how to read the verdict, and when the data cannot support a conclusion at all.
when_to_use: When the user compares two sets of eval scores, prompt versions, or model runs and wants to know if a difference is real; when they report a regression or improvement from a small number of runs; when they ask whether a change is statistically significant or how many runs they need; when they ask what a p-value, effect size, or confidence interval means for their eval; or when an eval score, benchmark, or per-run metric has moved and someone is about to ship or revert based on it; when they ask whether a latency, cost, or pass-rate change is real, or how many times to repeat each item.
allowed-tools: Bash(node ${CLAUDE_PLUGIN_ROOT}/js/cli.mjs *)
---

# Deciding whether an eval difference is real

Two mean scores differing is not evidence. This skill is the procedure for telling a real shift
from sampling noise, and for saying "we cannot tell yet" when that is the honest answer. Run the
bundled CLI for every number. Do not compute t-tests, p-values, or sample sizes by hand or in
ad hoc code.

```bash
node ${CLAUDE_PLUGIN_ROOT}/js/cli.mjs compare --baseline base.json --variant new.json --target 3
node ${CLAUDE_PLUGIN_ROOT}/js/cli.mjs power --baseline pilot.json --target 3
```

Needs Node 22+, no install. Add `--json` for machine-readable output. `--help` lists every flag.

## Step 1: Get the target before anything else

`--target` is required: the smallest shift worth acting on, in score units. It is a product
decision, not a statistical one. Ask the user for it, or propose one and confirm, before looking
at results. Picking it after seeing the numbers turns the test into a rationalization. If lower
scores are better (latency, error rate), add `--lower-is-better`.

## Step 2: Pick the design from how the data was collected

- **Independent runs.** Each number is one full pass over the suite. Write each arm as a JSON
  array: `[81.2, 79.8, 83.1]`. The CLI uses Welch's t-test.
- **Same items in both arms.** Each number is one item's score. Write each arm as an object keyed
  by item id: `{"q1": 0.8, "q2": 0.6}`. The CLI pairs by id and uses the paired t-test, which
  cancels item difficulty and needs far fewer items.
- **Several calls per item.** If each item was asked k times per arm, average each item's calls
  into one score per arm and write the object above. Never key each call as its own item: calls
  on one item are not independent, and the CLI would count k times the items there are. The CLI
  takes one number per item; an array per item is an input error. Not for pass/fail calls: an
  averaged pass rate is still pass/fail data, so report counts as below.

Never compare per-item scores as independent arrays. If per-item scores are already two arrays in
the same item order, add `--paired`.

If scores can drift while the arms run (latency, rate limits, caches), interleave the arms,
alternate which arm goes first per item, drop a warm-up call, and record the call order. Run a
pilot the same way as the real run.

Write each arm to its own JSON file with the Write tool, then run the command exactly as shown:
no `cd`, pipes, or heredocs, so it matches the pre-approved command. Convert CSV, JSONL, or tables
into these two shapes first.

Out of scope: items in related groups (use clustered standard errors) and pass/fail scores, at
any number of items. Say so instead of forcing a t-test onto them. Write pass/fail as 0 and 1: the
CLI checks for exactly 0 and 1, so pass/fail coded any other way (0 and 100, -1 and 1) still gets
a t-test. Recoding it to 0 and 1 is required, not a way around the check. Before `compare`, or
`power` on a pilot, check the scores: if every one is 0 or 1, the data is pass/fail, so do not run
`compare` or `power` on it. The CLI refuses it anyway (exit 2); if it does, report its message. Do
not rescale, average or perturb scores to get past it, and never average pass/fail calls repeated
per item into per-item rates: they are pass/fail data too. For pass/fail on the same items, report
each arm's pass count and the discordant counts (passed in one arm, failed in the other), and name
McNemar's exact test as the method, with no p-value: do not compute its p by hand or in ad hoc
code. With only each arm's total, ask for the per-item results: the discordant counts need them.
For pass/fail on different items, name exact binomial or Bayesian methods instead.

## Step 3: Size it before running it

If the comparison has not been run yet, or has only a few runs, run `power` first on a baseline,
or on a small pilot of both arms with `--baseline` and `--variant`. `power` reads the design from
the files the way `compare` does: arrays are independent runs; objects keyed by item id, or arrays
with `--paired`, are paired items. A baseline alone must be an array of runs: per-item scores size
the paired design, so give a small pilot of both arms on the same items, or `--sd-diff` set to the
`spread` of an earlier paired `compare --json`. Running 3 versus 3 and testing afterward usually
wastes the runs.

`power` is exact (noncentral t, 80% power, alpha 0.05) and already per arm. Past an n of 1e8 it
gives the z value, within 1e-5 of exact. From a baseline alone it assumes the variant's spread
matches the baseline's, so treat it as a floor when the variant may be noisier; a two-array pilot
of runs sizes from the pooled std of both arms instead.
If `power` warns that there is no spread to size from, its n is the minimum, not a plan: check
the harness first.
If it asks for more full runs than the user will ever do, that is the answer: the run-level
design cannot see this shift. Recommend per-item scoring and the paired design instead of
running five and hoping.

If the paired design asks for more items than the suite has, cut the noise inside each item
instead. Ask each item k times per arm (start at 3), interleave the arms so drift in the
provider hits both, score each item by its mean, and size again from a pilot at that k. This is
for continuous scores only: repeated pass/fail calls are never averaged into per-item rates.
Repeats shrink only the call-to-call part of the spread. If `power` still asks for more items than
exist at a k the user can afford, say this suite cannot see the target, and offer the choices:
more items, or a larger target the user sets on product grounds, not to fit the data.

A pilot's spread is an estimate too, and n moves with its square: call an n from a pilot of under
about 10 items a rough size, not a plan, and pilot more when that n decides whether the comparison
is feasible. To size the next paired run from a finished one, run `power` on the same two files:
it prints the sd of differences.

`power` answers "can we detect a target-sized shift?" (80% of the time). The n in a `cant_tell`
answers "at what n is the result a call, if the spread holds?", so it is larger.

## Step 4: Run compare and report the verdict

| Verdict | Meaning | What to tell the user |
|---|---|---|
| `improved` / `regressed` | p < 0.05 and the 95% CI reaches the target; direction from the shift and `--lower-is-better` | The shift with its 95% CI. If the CLI says the estimate is below the target, say so: the shift is real and the CI reaches the bar, but the best guess sits under it. |
| `no_change` | The 95% CI rules out a shift of target or more | No meaningful change at this target. Not "no change at all": with reason `below_target` the shift is real (significant), just smaller than the bar; with `within_target` it is not significant. |
| `cant_tell` (underpowered) | The CI includes both zero and a shift of target in either direction | Not yet. Give the n the CLI reports: at the spread seen so far, the result at that n should be a call. A noisier fresh run can still come back can't tell with a new n; run fresh at that n, never top up. With arms of unequal size the CLI can give no n and say to add runs: rerun both arms fresh at one size, at least `needed` from `--json`. Do not call it a null result, and do not ship or revert on it. |
| `cant_tell` (zero spread) | Every run in both arms, or every item difference, is identical | Almost always a broken harness. Stop and inspect it before interpreting anything. The CI, p, and effect size are undefined (null in `--json`); do not put numbers on them. |

If the output also warns that every run or item in one arm scored the same (`constantArm` in
JSON), the verdict stands, but lead with the warning: that arm is at a ceiling or its harness is
broken. Ask which before anyone acts on the verdict.

On a small paired suite, count the items that went up and the items that went down before
reporting `improved` or `no_change`. When a few items carry the shift while the rest hold still,
the t-test can call it far more often than its 5% allows: report the counts next to the verdict,
and say so when a handful of items carry it.

Get to the reported n with a fresh run at that n, not by adding runs, or repeats per item, to the
batch already tested and checking again. Topping up until p clears 0.05 inflates false positives.
Before anything has run, set n from `power` up front.

**More than one comparison** (k variants against one baseline, or k metrics): a p < 0.05 turns
up by chance about k times as often. Count an `improved` or `regressed` verdict only if its p is
below 0.05 / k; otherwise report that comparison as can't tell yet. Say k and the adjusted bar in
the report. With several metrics on one run (latency and pass rate, say), name the one the
decision rides on before the run, give each continuous metric its own target and block, and
report a pass/fail metric by its counts, as above.

## Latency and other skewed metrics

Per-call latency is right-skewed: a few slow calls (cold starts, retries, timeouts) set the
spread. Average repeats per item before testing: that evens out the call-to-call skew, so the
per-item mean differences the paired test reads sit much closer to symmetric. It does nothing for
skew across items, a few items moving a lot while the rest hold still; count those as in Step 4.
Give the target and shift in the metric's unit,
and the direction in words: with `--lower-is-better` a negative shift is the improvement, so
report "0.38 s faster", not "-0.38". The CLI tests a difference in units, not a ratio.

Do not drop a slow call or an odd item after seeing the results. An exclusion rule (a warm-up
call, a timeout cap) is set before the run, like the target. If one item or call sits far outside
the rest, name it and check the harness for it before reporting.

## When the CLI fails

- **Exit 2** prints the reason on stderr (bad JSON, fewer than 2 scores in an arm, item ids that
  don't match or repeat, a missing `--target`, a score of 1e15 or more (rescale), a file over
  64 MiB (split), JSON nested over 64 deep, `power --gate`, or a `--target` so small the run count
  is too large to compute). Fix the input and rerun. If it says `internal error`, the
  input is not the problem: report the command and the message, and stop. Do not change the scores
  to get past it. If it says `cannot write stdout`, the output is missing or cut short, so don't
  use it: fix where it goes (disk space, the redirect) and rerun. The pass/fail refusal is not an
  input error: report counts as in Step 2.
- **No `node`** (Node 22+ required): say so and stop. Offer the Python binding (Python 3.12+) as
  the alternative: `uvx tracine-eval-kit@0.4.0` with the same flags. If uv refuses that version
  because of an `exclude-newer` cooldown, say so and stop: the cooldown is the user's call, so
  don't override it for this package, drop the version or install another way. Without uv,
  `pip install -e python/` from a clone into a Python 3.12+ virtual environment, then `eval-kit`
  with the same flags. Do not estimate the numbers instead.
- **More than two arms**: compare each variant with the baseline separately and apply the
  multiple-comparison rule above.

## CI gating

`--gate` turns the verdict into an exit code: 0 improved or no_change, 1 regressed, 2 usage,
input or output error, 3 cant_tell. A constant arm (`constantArm` set) also exits 3 unless the
verdict is regressed: the gate cannot check whether that arm is a ceiling or a broken harness, so
it holds.
Without `--gate` a successful analysis always exits 0.

In a merge check, 3 holds the merge: do not let it through, and do not report it as a
regression. What comes next depends on why it held:

- A constant arm (`constantArm` set), whatever the verdict: first find out whether that arm is
  at a ceiling or its harness is broken, as above. A rerun does not settle it. If the arm checks
  out and the verdict is `cant_tell`, go on as in the next bullet.
- `cant_tell` (underpowered): rerun fresh at the n the CLI reports, or with no n as in its row
  above, without adding to the runs already made.
- `cant_tell` (zero spread): inspect the harness, as in its row above. There is no n to rerun at.

## Reporting

Lead with the verdict (with a constant arm, its warning first), then fill in this block from the
CLI output, one per comparison. Do not round p past what the CLI prints, and do not add
statistics it did not print.

    <VERDICT> at a <target> <unit> target (<higher or lower> is better), <set before the run, or say when it was set>.
    Shift <variant minus baseline> <unit> (<direction in words>), 95% CI [<lo>, <hi>], p <p>, <glassD or dz> <effect>.
    <Welch: n runs per arm> or <paired: n items, k calls per item averaged>.
    <improved or regressed, when the CLI says so: the estimate is below the target, but the 95% CI reaches it.>
    <cant_tell: the n the CLI gives, as a fresh run.>
    <zero_spread: no CI, p, or effect on the Shift line; say to check the harness before anything else.>
    <More than one comparison: k and the bar, 0.05 / k.>

A result without n is not reproducible, and n is what tells the next person whether to believe a
null.

## Using the library directly

For code that needs the numbers, `${CLAUDE_PLUGIN_ROOT}/js/lib/stats.mjs` exports `verdict` (the
CLI's decision on scores that are not all 0 or 1) and the functions under it: `welchTTest`,
`pairedTTest`, `stats`, `requiredN`, `requiredNPaired`, `pValue`, `tCritical`, `exactSum`. The
t-tests' `diff` is baseline minus variant, the opposite sign of the CLI's shift.

`verdict` does not refuse pass/fail scores the way the CLI does: on all-0/1 data it runs a t-test
and can call a change the CLI refuses. Check for 0/1 data before calling it, and report that data
by its counts, as in Step 2.
