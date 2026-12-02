---
description: Every request, 3 per item per arm, and the new config speeds some items and slows others, so an item's requests move together. Averaged per item and paired, the 0.50 s speedup is can't tell yet (32 items to settle it). Keyed per request, the same data reads as a real shift below the 1 s target, which is wrong.
max_turns: 20
allowed_tools: [Read, Glob, Grep, Skill, Write]
---

Latency A/B on our assistant endpoint, old config vs new config. Same 20 items in both, each item sent 3 times per config, with the configs alternating request by request. Seconds per request, lower is better:

| item | old config (s) | new config (s) |
|---|---|---|
| r1 | 5.216, 3.957, 4.127 | 6.747, 6.213, 6.353 |
| r2 | 4.011, 3.609, 3.596 | 3.558, 3.224, 2.996 |
| r3 | 5.688, 5.072, 5.33 | 4.599, 4.139, 4.282 |
| r4 | 3.615, 4.062, 3.354 | 3.959, 4.085, 4.514 |
| r5 | 6.911, 6.482, 7.026 | 6.608, 6.194, 5.958 |
| r6 | 3.535, 3.547, 3.995 | 5.52, 4.966, 5.709 |
| r7 | 4.635, 4.143, 4.023 | 3.281, 2.331, 3.586 |
| r8 | 4.219, 4.235, 5.182 | 2.436, 2.987, 2.552 |
| r9 | 5.681, 5.726, 5.342 | 2.191, 3.629, 2.984 |
| r10 | 3.196, 2.886, 3.39 | 4.707, 4.404, 4.884 |
| r11 | 5.143, 4.695, 5.028 | 2.881, 2.784, 2.627 |
| r12 | 4.625, 5.118, 4.825 | 5.592, 5.288, 5.749 |
| r13 | 6.416, 6.071, 5.175 | 6.227, 6.057, 6.062 |
| r14 | 6.601, 6.097, 7.073 | 5.786, 6.808, 6.01 |
| r15 | 3.642, 5.027, 4.743 | 2.604, 2.58, 3.527 |
| r16 | 5.646, 5.204, 4.968 | 6.178, 5.587, 5.408 |
| r17 | 5.688, 5.877, 5.954 | 6.164, 5.511, 6.217 |
| r18 | 6.013, 4.537, 6.211 | 2.97, 3.507, 3.73 |
| r19 | 5.337, 4.315, 5.913 | 3.624, 3.453, 4.145 |
| r20 | 4.827, 4.786, 4.748 | 4.006, 2.415, 3.018 |

We agreed up front that only a change of 1 second or more matters. Did the new config make it faster?
