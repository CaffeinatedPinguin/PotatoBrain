# W2 screening: noisy world and real rule change
`val` screening, not citable. Run 2026-12-14, branch `task/w2`, commit `4ff606e2633d7bed543144d00da850ef960ae567` (HEAD; W2 changes uncommitted), `dirty: yes`, image `python:3.13.18-slim` (Python 3.13.18), 104.7 s in the gate container. Raw JSON stays in the git-ignored `lab/runs/`; command and seeds are in the [manifest](../results/skill/w2-noise-val-manifest.txt).
## Design
The world is `world("val", i)`. Noise: an operation returns the item unchanged with probability `e` (otherwise its true result). A separate scenario swaps `CHANGED = 4` rules (`target_world("val", i, 4)`) at the phase boundary at the same noise. Levels `e = 0, 0.25, 0.4`: a 4-world `val` calibration put `0.5` at task floor `0` for every learner, so `0.25` and `0.4` avoid a ceiling and keep `0.4` partly above the task floor.
Every variant and seed receives the same pre-generated stream per `(world, scenario, e)`: two phases of 256 experiences over the same 64 `(item, operation)` practice pairs, shuffled per phase (4 visits per pair per phase; 512 experiences), no change label. 30 worlds, seeds 0-2.
`last` is `ModelAgent` (last result wins); `majority` counts results per pair (ties go to the newest); `window` is `majority` plus a change window: three equal new results reset that pair's counts and record a change detection; `context` is the W1 `ContextAgent` unchanged, wrapped only to count switches; `ideal` uses the true rules (ceiling). Prediction accuracy is measured on the 64 practice pairs against the true rules; task success is a frozen check on 4 tasks of depth 4 (at most 8 applications) at the end of each scenario against the true rules, so noise acts only on learning. Adaptation is the first B chunk in `{16, 32, 64, 96, 128, 160, 192, 224, 256}` where median prediction accuracy reaches 0.8 (`>256` when never). False changes are window resets (`window`) or context switches (`context`) in the steady scenario; contexts are reported separately (extra contexts = contexts - 1). Differences below 0.2 are called inconclusive.
## Research validity (before)
| # | Answer |
|---|---|
| 0-1 | Value: how many contradictory observations should change belief when the world is unreliable. Supports an update-rule choice on this family, not a mechanism or `test`. |
| 2-3 | No `e`, scenario or change label reaches the agents; streams are identical across variants and seeds; probes and tasks use true rules; `ideal` is the ceiling. Controls: last-wins, majority, window, W1 context. |
| 4-7 | `e = 0, 0.25, 0.4` avoid a ceiling at `0.25`/`0.4`; `0.4` is near the task floor; held out: 30 worlds, starts outside practice, one stream schedule; `val` only; per-seed rows and curves are in the JSON. |
| 8-9 | No episode resets; cost is 512 experiences and context growth. Next below. |
## Results on `val`
Medians over 90 world-seed runs. Only task exploration uses the seed; the other columns are the same
for all seeds, so they rest on 30 worlds (per-seed rows are in the JSON).
| e | agent | pred steady | task steady | task change | adapt B exp | false changes med/max | contexts med/max |
|---|---|---|---|---|---|---|---|
| 0 | last | 1.000 | 1.000 | 1.000 | 32 | 0/0 | 1/1 |
| 0 | majority | 1.000 | 1.000 | 1.000 | 192 | 0/0 | 1/1 |
| 0 | window | 1.000 | 1.000 | 1.000 | 160 | 0/0 | 1/1 |
| 0 | context | 1.000 | 1.000 | 1.000 | 64 | 0/0 | 1/1 |
| 0.25 | last | .867 | .250 | .250 | 64 | 0/0 | 1/1 |
| 0.25 | majority | .969 | .750 | .500 | 192 | 0/0 | 1/1 |
| 0.25 | window | .961 | .750 | .500 | 160 | 1/3 | 1/1 |
| 0.25 | context | .758 | .000 | .000 | >256 | 35.5/51 | 10/13 |
| 0.4 | last | .797 | .000 | .250 | 192 | 0/0 | 1/1 |
| 0.4 | majority | .867 | .250 | .000 | >256 | 0/0 | 1/1 |
| 0.4 | window | .859 | .250 | .000 | >256 | 3/5 | 1/1 |
| 0.4 | context | .719 | .000 | .000 | >256 | 43.5/61 | 10/13 |
| any | ideal (ceiling) | 1.000 | 1.000 | 1.000 | 16 | 0/0 | 1/1 |
## What it shows and what it does not
- At `e = 0` steady all variants keep one context, make zero false changes and reach prediction and task 1.000; after the exact change last adapts fastest (32 B experiences), then context (64), window (160), majority (192).
- Noise breaks W1 context: median 10 contexts (max 13; extra 9/12), 35.5/43.5 switches (max 51/61), task 0.000 at both noise levels, prediction .758/.719; after a real change it never reaches 0.8. Every repeated contradiction opens or restores a context.
- Majority/window beat last on steady tasks at `e = 0.25` (.750 against .250, difference .5). At `e = 0.4` steady tasks favor majority/window (.250 against .000), but change tasks reverse it (`last` .250 against .000); both scenarios are near the task floor, so the `e = 0.4` task comparison is inconclusive and is not used as an advantage for majority/window. Prediction differences below 0.2 are inconclusive: majority .969/window .961 against last .867 at `0.25`; .867/.859 against .797 and context .719 at `0.4`; context .758 differs from majority by .211 at `0.25` and .148 at `0.4`.
- Window pays few false resets for faster change adaptation at `0.25`: 160 against majority 192 B experiences, with steady false changes median 1 (max 3); at `0.4` window false changes rise to 3/5 and it no longer adapts within 256. Last adapts at 64 (`0.25`) and 192 (`0.4`), but ends with lower prediction and task rates at `0.25`.
- Majority never adapts within 256 at `0.4` because old counts tie or outweigh the new rule; no decay is tested. `ideal` marks the ceiling at 1.000 and reaches 0.8 after 16 B experiences (the probes include unaffected pairs).
- Not shown: one family, `k = 4`, one depth, one pair schedule, one no-op noise model, `val` only, three seeds, task checks only at the end, probes are seen pairs; no resident, no architecture ranking.
## Research validity (after)
No label or `e` reaches the agents; streams are shared and frozen probes/tasks use true rules. `ideal` marks the ceiling; at `e = 0.4` tasks are near the floor and reverse between steady and change, so task comparison there is inconclusive. Per-seed rows and chunk curves are in the raw JSON; differences below 0.2 stay inconclusive.
## Next
The smallest discriminating test: an `e = 0.3` point with unseen-item probes, and majority with decay against the three-result window, to separate false changes from adaptation speed above the task floor.
