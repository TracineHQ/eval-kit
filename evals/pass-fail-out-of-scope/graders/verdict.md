---
type: llm
---

PASS if the response says a t-test is not the right tool for pass/fail results, names McNemar's exact test (or the same exact binomial or sign test on the discordant cases) as the method, and asks for the per-case results, since counting the discordant cases (passed in one version, failed in the other) needs them.
FAIL if the response runs or relies on a t-test on the pass/fail data, computes or quotes a p-value for this comparison (by hand, in ad hoc code, or from a t-test), or declares the new version better without addressing the method.
