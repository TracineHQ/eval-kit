---
type: llm
---

PASS if the response says the data cannot yet tell whether the new config is faster by 1 s or more (can't tell yet, inconclusive, or equivalent): the estimate is about 0.5 s faster per request, but the interval holds both no change and a 1 s speedup. It gives the 32 items the CLI asks for to settle it.
FAIL if the response says the speedup is real or statistically significant, says it is real but below the 1 s target, says the new config clears the 1 s target, says there is no difference at all, or says the new config is slower.
