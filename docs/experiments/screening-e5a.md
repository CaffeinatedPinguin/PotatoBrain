# E5a screening: own information and later use (`val`, not citable)
Run 2026-12-14 on `task/e5a`, commit `e06dc6a` (HEAD; E5a changes uncommitted), `dirty: yes`, image `python:3.13.18-slim` (Python 3.13.18); raw JSON stays outside git; seeds and command in the [manifest](../results/e5a-val-manifest.txt).
## Design
`lab.e5a.E5a(9)` is a small occluded grid with the E3a 17-cell cone. Objects have appearance codes (2 in `maze`, 3 in held-out `open`) and binary physical properties shared by instances of one appearance; appearance-to-property mapping is drawn per episode. `MANIPULATE` on the adjacent object in front costs a tick and reveals the reaction; probing gives no reward, no material ids or tool labels are observed, and only manipulating a matching-property object at its location after the need appears rewards.
Delivered history executes one scripted probe per appearance (cheapest first) before the need; `delivered=False` keeps geometry, schedule and need but lets the agent acquire the history itself, so only the history source changes. Observation-only agents: random, reactive, last-result, decaying counter, feature memory per appearance, feature memory+map planner (reference), cheaper-first automaton, `map_planner` (ignores probe outcomes, causal baseline), `retry_planner` (map planner that remembers `reward==0` objects and tries another) and evaluation-only `privileged` oracle (marked `privileged=True`). All variants receive the same delivered history.
Measures: success on the need, ticks (including prologue), information use when the object is out of view (`out`: solved with no matching object visible at need onset, no probe after the need became active, and the winning appearance's observed reaction matched the need), per-seed rows, CPU per tick and peak memory entries. `hidden` is structurally true in delivered mode because the query pose hides every object, so the discriminating filters are the reaction/need match, no post-need probe and the causal `out` drop. The `val` table uses 100 episodes per seed, seeds 0-2 (300 episode evaluations per agent; deterministic agents repeat the same 100 episodes, so rows are not independent model seeds). Per-seed success was identical on seeds 0-2 for every agent (random 0.02/0.02/0.02); failures are budget exhaustion, no timeouts were observed. Uncertainty is Wilson 95% over 100 episodes, e.g. reference 0.970 [0.916, 0.990], retry 0.870 [0.790, 0.922], map 0.480 [0.385, 0.577], random 0.020 [0.005, 0.070], causal reference 0.440 [0.347, 0.538], transfer reference 1.000 [0.963, 1.000]. Differences below 0.2 are inconclusive.
Causal control makes delivered reactions independent of later usefulness with the same marginal (uniform reaction per appearance). Transfer uses held-out `open` geometry and 3-appearance combinations of the known binary property values.
## Research validity (before)
| # | Answer |
|---|---|
| 0 | Value: whether delivered information about a hidden material property is used later when its object is out of view; worth one small `val` screen, not a mechanism decision. |
| 1 | Claim: supports this family's memory+planner comparison and trial-free information use; does not show free acquisition, `test`, residents or general intelligence. |
| 2 | Shortcuts/leakage: no material ids, tool labels or probe rewards; two property worlds match before contact and differ after; mirror/colour/order symmetry and fixed length/action set/errors checked; retries after `reward==0` are explicitly controlled by `retry_planner`. |
| 3 | Controls: strong simple baselines random, reactive, last-result, decaying, feature memory, cheaper-first automaton, map-only planner, retry planner, plus marked privileged oracle. |
| 4 | Difficulty: standard reference 0.970 and random 0.020, simple controls max 0.870 (retry), no simple ceiling; transfer reference at 1.000 is marked as ceiling. |
| 5 | Fair comparison: identical delivered history, action set, episodes and seeds; agents see observations and rewards only; memory, interactions, ticks, CPU and privileged/episode access reported separately; deterministic agents get identical per-seed rows. |
| 6 | Generalization: held-out `open` geometry family with new 3-appearance combinations of known binary property values; seeds 0-2, `val` only. |
| 7 | Outcomes/uncertainty: 100 episodes per seed x 3 seeds = 300 episode evaluations per agent (not 90 independent runs); per-seed rows and Wilson intervals above; failures are budget exhaustion, no timeouts; raw per-episode rows stay unarchived. |
| 8 | Lifelong residents/cost: not applicable, no lifelong residents or episode resets; cost is ticks, peak memory entries (0-66.8) and CPU per tick (1.0-17.5 us under shared CI load). |
| 9 | Next: run free self-acquisition through `delivered=False` against delivered history on the same geometry/need schedule; do not tune budget to rescue a sub-0.2 comparison. |
## Results on `val`
Medians over seeds 0-2, 100 episodes per seed; 95% Wilson intervals and per-seed rows as above; `out` and `mem` (peak entries) and `cpu` (microseconds per tick) as defined above.
| agent | success | ticks | out | mem | cpu |
|---|---|---|---|---|---|
| random | 0.020 | 76.6 | 0.000 | 0.0 | 1.6 |
| reactive | 0.190 | 74.3 | 0.190 | 0.0 | 2.1 |
| last_result | 0.210 | 74.1 | 0.210 | 1.0 | 2.8 |
| decaying | 0.040 | 76.3 | 0.040 | 1.4 | 2.5 |
| feature | 0.210 | 74.1 | 0.210 | 2.0 | 3.1 |
| cheap_automaton | 0.210 | 74.1 | 0.210 | 2.0 | 3.6 |
| feature_planner | 0.970 | 58.3 | 0.970 | 66.8 | 17.5 |
| map_planner | 0.480 | 68.4 | 0.460 | 64.8 | 12.1 |
| retry_planner | 0.870 | 61.5 | 0.460 | 65.9 | 16.9 |
| privileged | 1.000 | 55.4 | 1.000 | 13.4 | 1.0 |
## Causal control and transfer
Causal control (`out` in parentheses): feature_planner 0.440 (0.320), map_planner 0.480 (0.200), retry_planner 0.870 (0.200, unchanged from standard because it ignores reactions), random 0.020, reactive 0.190, last_result 0.140, decaying 0.030, feature/cheap 0.110, privileged 1.000 (0.440). Transfer (`open`, success): feature_planner 1.000 (ceiling), retry_planner 0.930, map_planner 0.520, feature/cheap 0.460, reactive 0.390, last_result 0.300, decaying 0.040, random 0.030, privileged 1.000.
## What it shows and what it does not
- Validity checks pass: reference-minus-random success span 0.950 >= 0.2, no simple control at ceiling (max 0.870 < 1; privileged ceiling marked), no difficulty correction applied.
- Retry planner closes the success gap: feature_planner 0.970 vs retry_planner 0.870 (difference 0.100 < 0.2, inconclusive). We report this plainly, do not tune the budget, and narrow the claim from success to trial-free out-of-view information use: out 0.970 vs 0.460 (difference 0.510 >= 0.2), and ticks 58.3 vs 61.5. `map_planner` keeps 0.460 out in standard only through lucky first shots; causal `out` drops to 0.200, and retry planner's causal `out` is also 0.200.
- Memory gain depends on delivered outcomes: feature_planner falls to 0.440 and 0.320 out in causal control against 0.870 retry planner and 0.480 map planner; retry planner is identical in standard and causal, so its wins come from trials/reward, not remembered outcomes.
- Not shown: one grid size, binary properties, delivered history only, `val` only, three seeds; no residents, no `test`; transfer reference is at ceiling; differences below 0.2 remain inconclusive.
## Research validity (after)
| # | Answer |
|---|---|
| 0-1 | The screen supports only memory+planner trial-free information use in this family; free self-acquisition and `test` remain untested. |
| 2-3 | Identifiability, symmetry and no-leak tests pass; retry planner was added and exposed trial-and-error solving; marked oracle and strong controls are reported separately. |
| 4-5 | Same delivered history and action set; simple controls stay below ceiling; reference-vs-retry success difference 0.100 is inconclusive and the claim is narrowed to `out` (0.510 gap). |
| 6-7 | Transfer works on held-out geometry/property combinations with reference ceiling recorded; per-seed rows identical for deterministic agents, Wilson intervals reported, failures are budget exhaustion, no timeouts. |
| 8-9 | No lifelong residents; next is free self-acquisition (`delivered=False`) compared to delivered history without budget tuning. |
