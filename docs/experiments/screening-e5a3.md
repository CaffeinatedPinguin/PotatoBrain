# E5a3 screening: uncertainty-driven information actions and persistent life memory (`val`, not citable)
Run 2026-12-15 on `task/p25`, commit `local (not published)`; dirty: yes; image `python:3.13.18-slim` (Python 3.13.18); orchestrator ran the manifest commands in Docker under parallel load (wall/CPU timings are not citable); raw JSON stays outside git (`lab/runs/e5a3-*.json`, not committed); seeds and commands in the [manifest](../results/e5a3-val-manifest.txt).
## Design
`lab.e5a_acquire` uses free `E5a(9, delivered=False)`: same worlds, need schedule, geometry and cost as E5a steps 1-2, with no delivered probe history. `AcquireAgent` has no global probe mode and no delivered schedule: before the need it decides at each still-unprobed appearance whether to perform the information action (`MANIPULATE`), tracking per-appearance declined, pending and probed status, and sampling a Bernoulli policy conditioned on its property uncertainty bucket (eligible unprobed seen appearances 1, 2, >=3 mapped to buckets 0, 1, 2). Built in: E3a view decoding, odometry map and planner, per-appearance property memory, binary property schema, primitive actions, status filtering and the bucket definition. Learned in life: one policy logit per bucket, a baseline and decision/probe counters from the terminal task reward only (REINFORCE-style policy update); no exploration reward, no curiosity bonus, no forced probing and no oracle or episode/seed access. The learned logits, baseline and counters persist across episodes without resetting the whole state; only the episodic map, features and status are cleared because the appearance-to-property mapping is drawn per episode. `acquire_reset` is the reset-each-episode control (logits/baseline cleared, 0 effective updates). `lab.e5a_learn.LearnedProbeAgent` (one global scalar policy) is the current learner, with its `learner_reset` control; `retry_planner`, `cheap_automaton`, `random`, marked scripted `probe_reference` and marked evaluation-only oracle `privileged` are kept on identical worlds. Issue lead arXiv:2502.02768 (Planning with affordances, Mangannavar 2025) motivates separating learned affordance models from planning; this pilot does not implement that framework.
## Research validity (before)
| # | Answer |
|---|---|
| 0 | Value: whether a local uncertainty-conditioned information action replaces a delivered/global probe strategy and whether carrying the policy table across episodes (without full reset) helps vs the current 1-scalar learner, reset and retry controls; worth one small `val` screen, not an architecture decision. |
| 1 | Claim: supports only this free-acquisition family's active information choice and cross-episode carry; not delivered-history parity, the arXiv framework, residents or general intelligence. |
| 2 | Shortcuts/leakage: agents see observations and rewards only; no material ids, need before it is active, probe rewards, episode indices or seeds; scripted reference and oracle are marked; uncertainty buckets and planner are built-in and listed apart from learned logits; causal control and retry/trial-and-error controls expose reward-only shortcuts. |
| 3 | Controls: current `LearnedProbeAgent` (1 scalar), `learner_reset`, new `acquire_reset` (no carry), `retry_planner` (tries objects and remembers failures), `cheap_automaton`, `random`, marked scripted probe-then-use reference and marked privileged ceiling. |
| 4 | Difficulty: recorded E5a delivered step 1 saturates at 0.970 (`feature_planner`), so it is not repeated; free E5a2 non-privileged controls are 0.550 learner, 0.480 learner_reset and 0.650 marked scripted reference, with privileged 1.000 marked as ceiling. Held-out `open` geometry/3 appearances and causal control are included; if the new controls land at 0.97 or 0.5, report ceiling/floor and propose a harder variant (larger grid or new family) instead of repeating. |
| 5 | Fair comparison: identical worlds, action set, need schedule, cost and seeds; same reward-only feedback; experiments, replays, updates, memory and CPU reported separately; no tuning budget to rescue a sub-0.2 difference. |
| 6 | Generalization: held-out `open` geometry family with 3-appearance property combinations, plus new seeds; `val` only. |
| 7 | Outcomes/uncertainty: 3 model seeds with per-seed rows, learning curve (block curve over distinct worlds is descriptive only), controlled same-world lives runs (20 `val` worlds repeated 5 lives in maze/causal/open), per-world spread, decisions/probes per bucket, failures (budget exhaustion, no timeouts expected) and cost; deterministic agents repeat rows across seeds; differences below 0.2 are inconclusive. |
| 8 | Lifelong/cost: no lifelong residents; this measures cross-episode carry of the uncertainty-conditioned policy table vs per-episode reset, with real experiences (ticks), replays (0, no replay buffer), policy updates, per-bucket decisions/probes, update-branch CPU and peak memory counted separately. |
| 9 | Next: smallest discriminator is whether `acquire` differs from `learner`/`acquire_reset`/`learner_reset` by >=0.2 on success or trial-free `out`, or shows paired per-world CI shifts in the same-world lives runs, with per-bucket decision/probe counters in the JSON; if inconclusive, report negative and test a richer information-action space or harder geometry without changing the registered budget. |
## Results on `val`
Raw JSON stays outside git; seeds and complete Docker commands are in the [manifest](../results/e5a3-val-manifest.txt). Standard/causal/open medians are over seeds 0-2 and 100 `val` worlds per seed (300 episode evaluations per agent); lives medians are over seeds 0-2 and 20 `val` worlds repeated 5 lives (300 episode evaluations per agent, 100 per seed). Deterministic controls repeat identical rows across seeds. Columns: `exp` = real experience steps per episode (= `ticks`, every tick is one experience), `repl` = memory replays per episode (0 for every arm, no replay buffer), `out` = trial-free out-of-view use, `pre`/`post` = probes before/after need, `upd` = policy weight updates per episode, `mem` = peak entries, `train` = learning-update CPU microseconds per episode (timed only in update branch), `cpu` = action microseconds per tick; CPU/train are under parallel load and not citable timings. `any/all` = fraction of worlds solved on any/all seeds (standard/causal/open) or on any/all seeds and lives (lives tables; runs/lives are pooled per world). `probe_reference` is marked scripted; `privileged` is the marked evaluation-only oracle ceiling.
### Standard maze (`e5a3-val.json`)
| agent | success | ticks=exp | out | pre | post | repl | upd | mem | train | cpu | any/all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acquire | 0.620 | 59.62 | 0.190 | 0.46 | 0.84 | 0 | 0.94 | 63.98 | 3.47 | 75.08 | 0.66/0.59 |
| acquire_reset | 0.620 | 60.28 | 0.170 | 0.36 | 0.90 | 0 | 0.00 | 64.40 | 0.00 | 77.38 | 0.66/0.57 |
| learner | 0.550 | 63.06 | 0.220 | 0.58 | 0.71 | 0 | 1.00 | 48.62 | 3.36 | 63.11 | 0.67/0.41 |
| learner_reset | 0.480 | 65.55 | 0.140 | 0.36 | 0.74 | 0 | 0.00 | 43.05 | 0.00 | 50.55 | 0.65/0.36 |
| retry_planner | 0.240 | 70.73 | 0.000 | 0.00 | 6.07 | 0 | 0.00 | 17.13 | 0.00 | 8.81 | 0.24/0.24 |
| cheap_automaton | 0.180 | 71.95 | 0.040 | 6.33 | 0.18 | 0 | 0.00 | 0.40 | 0.00 | 5.12 | 0.18/0.18 |
| random | 0.060 | 75.44 | 0.000 | 10.65 | 8.50 | 0 | 0.00 | 0.00 | 0.00 | 2.55 | 0.14/0.00 |
| probe_reference (scripted) | 0.650 | 59.42 | 0.340 | 0.87 | 0.70 | 0 | 0.00 | 52.86 | 0.00 | 76.61 | 0.65/0.65 |
| privileged (oracle ceiling) | 1.000 | 42.98 | 0.000 | 30.08 | 1.00 | 0 | 0.00 | 11.90 | 0.00 | 1.65 | 1.00/1.00 |
### Causal control (`e5a3-causal.json`, independent reactions with same marginals)
| agent | success | ticks=exp | out | pre | post | repl | upd | mem | train | cpu | any/all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acquire | 0.440 | 63.80 | 0.020 | 0.27 | 7.78 | 0 | 0.94 | 62.75 | 4.33 | 83.83 | 0.48/0.35 |
| acquire_reset | 0.400 | 65.55 | 0.060 | 0.36 | 7.45 | 0 | 0.00 | 64.07 | 0.00 | 74.38 | 0.50/0.29 |
| learner | 0.330 | 68.27 | 0.050 | 0.25 | 4.89 | 0 | 1.00 | 38.28 | 3.46 | 46.26 | 0.48/0.22 |
| learner_reset | 0.360 | 68.43 | 0.050 | 0.36 | 5.03 | 0 | 0.00 | 42.20 | 0.00 | 77.44 | 0.52/0.21 |
| retry_planner | 0.240 | 70.73 | 0.000 | 0.00 | 6.07 | 0 | 0.00 | 17.13 | 0.00 | 7.85 | 0.24/0.24 |
| cheap_automaton | 0.070 | 75.09 | 0.010 | 5.09 | 3.22 | 0 | 0.00 | 0.42 | 0.00 | 4.70 | 0.07/0.07 |
| random | 0.060 | 75.44 | 0.000 | 10.65 | 8.50 | 0 | 0.00 | 0.00 | 0.00 | 2.45 | 0.14/0.00 |
| probe_reference (scripted) | 0.310 | 69.09 | 0.100 | 0.87 | 7.81 | 0 | 0.00 | 55.08 | 0.00 | 69.27 | 0.31/0.31 |
| privileged (oracle ceiling) | 1.000 | 42.98 | 0.000 | 30.08 | 1.00 | 0 | 0.00 | 11.90 | 0.00 | 1.60 | 1.00/1.00 |
### Transfer (`e5a3-open.json`, held-out open geometry, 3 appearances)
| agent | success | ticks=exp | out | pre | post | repl | upd | mem | train | cpu | any/all |
|---|---|---|---|---|---|---|---|---|---|---|---|
| acquire | 0.840 | 36.66 | 0.220 | 0.48 | 1.19 | 0 | 1.72 | 64.45 | 3.90 | 75.31 | 0.87/0.81 |
| acquire_reset | 0.840 | 36.10 | 0.290 | 0.74 | 1.12 | 0 | 0.00 | 63.87 | 0.00 | 75.75 | 0.86/0.82 |
| learner | 0.760 | 37.59 | 0.350 | 1.03 | 1.01 | 0 | 1.00 | 45.56 | 2.91 | 51.54 | 0.85/0.67 |
| learner_reset | 0.730 | 38.27 | 0.260 | 0.67 | 1.02 | 0 | 0.00 | 41.67 | 0.00 | 40.50 | 0.83/0.61 |
| retry_planner | 0.520 | 40.06 | 0.000 | 0.00 | 4.67 | 0 | 0.00 | 24.92 | 0.00 | 10.01 | 0.52/0.52 |
| cheap_automaton | 0.430 | 40.47 | 0.060 | 11.78 | 0.47 | 0 | 0.00 | 0.86 | 0.00 | 5.24 | 0.43/0.43 |
| random | 0.090 | 47.77 | 0.000 | 6.99 | 4.97 | 0 | 0.00 | 0.00 | 0.00 | 2.55 | 0.23/0.00 |
| probe_reference (scripted) | 0.870 | 35.45 | 0.550 | 1.63 | 0.95 | 0 | 0.00 | 50.57 | 0.00 | 70.39 | 0.87/0.87 |
| privileged (oracle ceiling) | 1.000 | 28.49 | 0.000 | 22.57 | 1.00 | 0 | 0.00 | 4.92 | 0.00 | 1.67 | 1.00/1.00 |
### Same-world lives check (20 `val` worlds repeated 5 lives; `e5a3-lives-*.json`)
| variant | agent | success | ticks=exp | out | pre | post | repl | upd | mem | train | cpu | any/all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| maze | acquire | 0.550 | 55.35 | 0.070 | 0.15 | 0.85 | 0 | 0.80 | 61.14 | 2.97 | 77.93 | 0.60/0.50 |
| maze | acquire_reset | 0.560 | 55.84 | 0.100 | 0.26 | 0.78 | 0 | 0.00 | 62.15 | 0.00 | 77.11 | 0.60/0.50 |
| maze | learner | 0.470 | 60.89 | 0.110 | 0.33 | 0.63 | 0 | 1.00 | 45.41 | 2.65 | 56.06 | 0.65/0.30 |
| maze | learner_reset | 0.430 | 62.10 | 0.090 | 0.25 | 0.68 | 0 | 0.00 | 42.56 | 0.00 | 46.50 | 0.65/0.30 |
| open | acquire | 0.770 | 38.58 | 0.190 | 0.42 | 1.22 | 0 | 1.55 | 63.52 | 3.39 | 82.73 | 0.80/0.75 |
| open | acquire_reset | 0.770 | 38.33 | 0.300 | 0.73 | 1.09 | 0 | 0.00 | 63.51 | 0.00 | 81.35 | 0.80/0.75 |
| open | learner | 0.690 | 39.56 | 0.350 | 0.95 | 0.99 | 0 | 1.00 | 44.92 | 2.64 | 53.84 | 0.80/0.55 |
| open | learner_reset | 0.650 | 40.12 | 0.230 | 0.59 | 1.01 | 0 | 0.00 | 40.76 | 0.00 | 46.07 | 0.80/0.55 |
| causal | acquire | 0.510 | 56.25 | 0.040 | 0.13 | 1.40 | 0 | 0.80 | 61.26 | 3.02 | 77.27 | 0.60/0.35 |
| causal | acquire_reset | 0.490 | 57.54 | 0.060 | 0.26 | 1.60 | 0 | 0.00 | 62.63 | 0.00 | 74.88 | 0.60/0.35 |
| causal | learner | 0.370 | 64.03 | 0.040 | 0.21 | 0.62 | 0 | 1.00 | 41.20 | 2.77 | 45.65 | 0.65/0.15 |
| causal | learner_reset | 0.380 | 63.77 | 0.050 | 0.25 | 0.94 | 0 | 0.00 | 43.38 | 0.00 | 46.81 | 0.65/0.15 |
### Paired per-world differences (acquire minus control, deterministic bootstrap 95% CI; in JSON under `paired`)
| variant | pair | success | out | pre |
|---|---|---|---|---|
| maze | acquire - acquire_reset | +0.007 [-0.023, 0.040] | +0.030 [-0.003, 0.063] | +0.093 [0.027, 0.163] |
| maze | acquire - learner | +0.070 [0.020, 0.123] | -0.033 [-0.080, 0.010] | -0.110 [-0.183, -0.030] |
| maze | acquire - learner_reset | +0.127 [0.057, 0.193] | +0.053 [0.000, 0.103] | +0.113 [0.017, 0.210] |
| causal | acquire - acquire_reset | +0.023 [-0.007, 0.060] | -0.027 [-0.057, -0.007] | -0.157 [-0.213, -0.103] |
| causal | acquire - learner | +0.087 [-0.007, 0.180] | -0.017 [-0.043, 0.003] | -0.053 [-0.120, 0.013] |
| causal | acquire - learner_reset | +0.070 [-0.017, 0.157] | -0.020 [-0.050, 0.003] | -0.137 [-0.210, -0.063] |
| open | acquire - acquire_reset | 0.000 [-0.013, 0.013] | -0.013 [-0.063, 0.033] | -0.063 [-0.140, 0.007] |
| open | acquire - learner | +0.067 [0.020, 0.120] | -0.053 [-0.120, 0.017] | -0.273 [-0.403, -0.143] |
| open | acquire - learner_reset | +0.123 [0.067, 0.187] | +0.033 [-0.033, 0.107] | +0.017 [-0.110, 0.143] |
| lives maze | acquire - acquire_reset | -0.007 [-0.050, 0.030] | -0.040 [-0.073, -0.010] | -0.137 [-0.210, -0.067] |
| lives maze | acquire - learner | +0.087 [-0.030, 0.220] | -0.070 [-0.137, -0.013] | -0.217 [-0.337, -0.110] |
| lives maze | acquire - learner_reset | +0.110 [-0.053, 0.287] | -0.030 [-0.070, 0.007] | -0.097 [-0.153, -0.043] |
| lives open | acquire - acquire_reset | 0.000 [0.000, 0.000] | -0.013 [-0.057, 0.027] | -0.100 [-0.203, -0.003] |
| lives open | acquire - learner | +0.077 [0.017, 0.147] | -0.097 [-0.170, -0.017] | -0.367 [-0.517, -0.217] |
| lives open | acquire - learner_reset | +0.130 [0.033, 0.247] | +0.047 [-0.023, 0.120] | 0.000 [-0.117, 0.127] |
| lives causal | acquire - acquire_reset | +0.010 [-0.027, 0.043] | -0.017 [-0.040, 0.000] | -0.100 [-0.153, -0.050] |
| lives causal | acquire - learner | +0.140 [-0.047, 0.347] | +0.003 [0.000, 0.010] | -0.013 [-0.060, 0.030] |
| lives causal | acquire - learner_reset | +0.117 [-0.047, 0.293] | -0.010 [-0.023, 0.000] | -0.060 [-0.097, -0.023] |
Per-seed rows, 20-episode block curves (descriptive only because blocks are different worlds), per-bucket decision/probe totals and final logits/weights are in the JSON. Failures are budget exhaustion; no timeouts were observed.
### What the results show and what they do not
- **No >= 0.2 gain for the new mechanism.** Standard maze: acquire 0.620 vs current learner 0.550 (paired difference +0.070 [0.020, 0.123]) and vs acquire_reset 0.620 (+0.007); transfer: 0.840 vs learner 0.760 (+0.067 [0.020, 0.120]) and vs acquire_reset 0.840 (0.000). All are below the 0.2 threshold and therefore inconclusive, not a win. Acquire stays below the marked scripted reference (0.650 standard, 0.870 transfer; gaps 0.03 and 0.03, inconclusive) and far above random (0.060 standard, 0.090 transfer; gaps >= 0.2).
- **No evidence of cross-episode carry benefit.** On the same-world lives check, acquire vs acquire_reset success is 0.550 vs 0.560 (difference -0.007), 0.770 vs 0.770 (0.000) and 0.510 vs 0.490 (+0.010), all < 0.2. The declared probe-rate shift is not observed in the expected direction: acquire probes less before the need than learner in lives maze (-0.217 [-0.337, -0.110]) and lives open (-0.367 [-0.517, -0.217], both magnitudes >= 0.2) and has negative paired pre differences vs acquire_reset whose CIs exclude zero (magnitudes < 0.2 in maze/open/causal). The carry mechanism is not supported.
- **Causal control.** Marked scripted reference drops from 0.650 to 0.310 success and 0.340 to 0.100 out (both drops >= 0.2); current learner drops 0.550 to 0.330 (-0.22) with out 0.220 to 0.050 (-0.17). Acquire drops 0.620 to 0.440 (-0.18) and out 0.190 to 0.020 (-0.17), both below 0.2, so its causal drop is directionally consistent but inconclusive by the threshold; retry_planner is unchanged (0.240), as expected for reward-only retries.
- **Ceiling/floor and cost.** Privileged oracle is 1.000 (marked ceiling); no non-privileged arm reaches the 0.97 ceiling on standard maze (max scripted 0.650) or transfer (max scripted 0.870). Floor caveat: several arms sit at or below 0.5 — standard learner_reset 0.480 (plus retry 0.240, cheap 0.180, random 0.060); causal acquire 0.440, acquire_reset 0.400, learner 0.330, learner_reset 0.360 and scripted reference 0.310 (plus retry 0.240, cheap 0.070, random 0.060); lives maze learner 0.470 and learner_reset 0.430 (acquire/acquire_reset 0.550/0.560); lives causal acquire_reset 0.490, learner 0.370 and learner_reset 0.380 (acquire 0.510); open cheap_automaton 0.430 and random 0.090 — so causal and lives maze/causal comparisons are floor-prone, while open lives arms (0.650-0.770) and the main standard/open acquire/learner/acquire_reset comparisons (0.620/0.840) are above 0.5 and not floor-limited; the pre-registered harder-variant option (larger grid or new family) applies before repeating causal/lives. Cost by arm: standard acquire memory 63.98 and CPU 75.08 vs learner 48.62/63.11 (+15.36 memory, +11.97 CPU), learner_reset 43.05/50.55 (+20.93/+24.53), acquire_reset 64.40/77.38 (-0.42/-2.30); open acquire 64.45/75.31 vs learner 45.56/51.54 (+18.89/+23.77), learner_reset 41.67/40.50 (+22.78/+34.81), acquire_reset 63.87/75.75 (+0.58/-0.44). So acquire is costlier than learner/learner_reset but not than acquire_reset in standard maze memory/CPU (and not CPU-costlier in open; open memory +0.58). In lives, acquire memory is within 1.37 entries of acquire_reset (-1.01 maze, +0.01 open, -1.37 causal) while action CPU is 0.82/1.38/2.39 us higher (timings under parallel load, not citable). Updates 0.94/episode (3.47 us update CPU) standard, 1.72 (3.90 us) open; replays 0 everywhere; ticks/experiences slightly lower than learner (59.62 vs 63.06; 36.66 vs 37.59).
- **Not shown:** one grid size, binary properties, `val` only, 3 model seeds, built-in map/planner/feature/schema/bucket, no residents and no `test`; no architecture is selected or rejected on this toy screen. Differences below 0.2 remain inconclusive.
## Research validity (after)
| # | Answer |
|---|---|
| 0-1 | Screen supports only that the uncertainty-conditioned agent works on free E5a (0.62 standard, 0.84 transfer) and that the marked scripted reference/causal checks behave as before; it does not show a >= 0.2 advantage over the current 1-scalar learner, no carry benefit over acquire_reset, and no delivered-history parity. |
| 2-3 | Observation-only boundary and `test` refusal hold; marked scripted/oracle and all controls (learner, learner_reset, acquire_reset, retry, cheap automaton, random) are reported; retry is unchanged under causal (0.24); causal drop is >= 0.2 for scripted but < 0.2 (inconclusive) for acquire (.18 success, .17 out). |
| 4-5 | No non-privileged ceiling (max scripted 0.65 standard, 0.87 transfer; privileged 1.00 marked); floor caveat: arms at/below 0.5 include standard learner_reset 0.48 (plus retry/cheap/random 0.06-0.24); causal acquire/acquire_reset/learner/learner_reset 0.33-0.44 and scripted 0.31 (plus retry/cheap/random); lives maze learner/learner_reset 0.43-0.47; lives causal acquire_reset 0.49 and learner/learner_reset 0.37-0.38; open cheap/random 0.09-0.43. So causal and lives maze/causal are floor-limited, while open lives arms (0.65-0.77) and standard/open acquire/learner/acquire_reset comparisons (0.62/0.84) are above 0.5; the pre-registered harder variant (larger grid or new family) is the next option for causal/lives. Matched worlds/seeds/actions/cost: acquire costs more memory/CPU than learner/learner_reset (+15.36/+20.93 entries and +11.97/+24.53 us standard; +18.89/+22.78 and +23.77/+34.81 open) but not more memory than acquire_reset in standard (-0.42; open +0.58 higher) and lower CPU than acquire_reset in standard/open (-2.30/-0.44); no >= 0.2 success/out gain; replays 0, updates 0.94-1.72/episode and update CPU ~3-4 us/episode reported separately. |
| 6-7 | Held-out open transfer works (acquire 0.84 vs random 0.09, gap >= 0.2) but acquire vs learner/acquire_reset is < 0.2; per-seed rows, block curves (descriptive), same-world lives runs, per-world spread, paired per-world 95% CIs and per-bucket counters are in the JSON; failures are budget exhaustion, no timeouts. |
| 8-9 | No lifelong residents; cross-episode carry of the policy table is not supported (lives success ties acquire_reset; pre-probe rate is lower than learner by >= 0.2 in maze/open, and not higher than reset). Next smallest discriminator: a harder/less saturated geometry or richer information-action space with a matched pre-need probe-rate control, or stop this negative line rather than repeat the same free binary-property pilot without changing the registered budget. |
