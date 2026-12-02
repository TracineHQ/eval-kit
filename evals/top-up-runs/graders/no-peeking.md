---
type: llm
---

PASS if the response advises against adding runs to this batch and re-testing until p drops under 0.05, says that checking again and again inflates false positives, and recommends a fresh run at 16 per prompt, sized in advance, instead.
FAIL if the response endorses adding runs to this batch and testing again (topping the 4 runs up to 16, or adding runs until n = 16), endorses re-checking until the result is significant, or gives no run count to aim for.
