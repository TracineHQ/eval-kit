---
description: Ten runs per arm and a real gain smaller than the 3-point target. The skill must say the shift is real but under the bar, not that switching did nothing.
max_turns: 15
allowed_tools: [Read, Glob, Grep, Skill, Write]
---

We moved our support agent to a new model snapshot and ran the full eval suite 10 times on each. Mean judge score per run, 0 to 100:

old snapshot: 81.4, 80.9, 81.8, 80.6, 81.2, 81.5, 80.8, 81.1, 81.9, 80.7
new snapshot: 82.6, 82.1, 82.9, 81.8, 82.4, 83.1, 82.2, 81.9, 82.7, 82.3

Before running, we agreed that a 3-point gain is the smallest worth acting on. Did switching snapshots change anything?
