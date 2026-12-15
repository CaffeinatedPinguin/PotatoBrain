# SF dynamic priorities on N1 needs (`val`, not citable)

Run 2026-12-15 on `val`, commit `local` (not published), dirty `yes`, image
`python:3.13.18-slim`, 10 worlds, rollout seeds 0-2, practice 96, 120 ticks,
`PILOT_MAX_LEVEL=3`, change-window jitter 20 (hidden change ticks 41-80, mean
57.4-62.0 per seed). Raw JSON stays outside git (`lab/runs/sf-dynamic-val.json`);
numbers below were produced by a small script from that report object. Command and
settings: [manifest](../results/skill/sf-dynamic-val-manifest.txt). Related pilot:
[screening-successor-features.md](screening-successor-features.md).
Method references read 2026-12-15: Barreto et al., *Successor Features for Transfer in
Reinforcement Learning* (https://arxiv.org/abs/1606.05312), Barreto et al., *Transfer in
Deep Reinforcement Learning Using Successor Features and Generalised Policy Improvement*
(https://arxiv.org/abs/1901.10964), Kulkarni et al., *Deep Successor Reinforcement
Learning* (https://arxiv.org/abs/1606.02396); standard context: Dayan 1993, Borsa et al.
2019 (Universal Successor Features Approximators), Machado et al. 2018 (successor
representations and eigenoptions). No external source or dependency was copied into the
repository. CPU/RSS values are from one local container run and are not citable as
hardware benchmarks.

## Design

Question: when the need-priority vector changes mid-task, does successor-feature (SF)
revaluation handle it without retraining the strategy? One new module
`lab/skill_sf_dynamic.py` reuses the public functions of `lab/skill_sf.py` without
modifying it and the N1 needs world (`lab/skill_needs.py`, S0 8-bit world, two decaying
needs, 120 ticks, practice 96, frozen `FeatureModelAgent` seed 0, `PILOT_MAX_LEVEL=3`
from the prior SF pilot). The three observable features are provided exactly as in the
pilot: both needs alive, need 0 alive, need 1 alive. No item-use or survival strategy is
scripted; consequences come from the learned feature model and need choice from the
policies.

Each episode starts with priority weight `need0 = (0, 1, 0)` over the three features and
switches, at a hidden random tick near the middle (window `T/2 +/- T/6`, i.e. 40..80 of
120), to `need1 = (0, 0, 1)`. The evaluator uses the true phase weights to compute the
per-tick scalar reward `w . phi / sum(w)`; the agent sees only need features and that
reward, with no change flag or change tick. All resident arms start from the known
initial weight and a `PriorityTracker` infers a new weight only from observed reward on
ticks where exactly one need is alive (with only need 0 alive reward is the weight on
need 0; with only need 1 alive it is the weight on need 1; both-alive and both-dead ticks
are uninformative). The learned model, successor tables, plan cache and feature vector
are shared/frozen per world as in the pilot.

Arms: `sf_dynamic` (one successor solve for the four base need policies, GPI revaluation
when the tracker changes the weight); `replan` (from-scratch scalar DP `value_layers`
replan on each detected change, our planning baseline, zero new experiences); `ignore`
(keeps the initial GPI policy, constant plan); `plan` (current weight-independent N1
`plan` strategy from `lab/skill_needs.py`); `value_scratch` (tabular Q-learning from
scratch per weight: trained for the initial weight and retrained from scratch on real
task transitions after a detected change); `oracle` (marked privileged true-rule
constrained DP with the known weight schedule). `test` is refused.

Measured per row (world, rollout seed, arm): `reaction_steps` (decisions from the change
tick to the first choice of a different need; remaining ticks if never), `reacted`,
`preferred_share_after` (share of post-change choices for need 1), `success_after` (mean
new-weight reward after the change), overall `score`, separate practice/initial/new
experiences, `replays`, learning updates (including `post_change_learning_updates`),
successor cells, GPI/replan cells, CPU fields and per-arm process peak RSS (separate
worker process per arm in the CLI run). Sensitivity is reported by change-window phase
(early/middle/late). Differences < 0.2 are inconclusive.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: the prior SF pilot showed weight transfer when weights were static; here we test the open dynamic question, whether a mid-task weight change needs revaluation only or retraining/replanning. Cost: 6 arms x 10 worlds x 3 rollout seeds on a 120-tick toy world; worth it before choosing any SF direction. |
| 1 | Claim: with frozen learned consequences and one successor solve, SF revalues a changed weight mid-episode in ~1 decision with 0 new experiences and 0 learning updates, beating static/current controls on post-change score. It does not show feature learning, new worlds/task families, deep RL, or an architecture decision. |
| 2 | Shortcuts/leakage: change tick/flag and true weights are never passed to resident arms; the priority tracker sees only observed features and scalar reward, and the oracle is marked `privileged=true`. Provided knowledge: the three observable indicators and the known initial weight (as in the pilot). Shortcut check: `ignore` and `plan` fail or score lower if no adaptation is needed; the oracle exposes the ceiling. |
| 3 | Controls: strong simple baselines `plan` (existing N1 goal rule), `ignore` (constant old GPI policy), `replan` (from-scratch DP with the same learned model), `value_scratch` (from-scratch Q-learning on real transitions), plus marked true-rule `oracle`; not only random. |
| 4 | Discriminating difficulty: `PILOT_MAX_LEVEL=3` is the harder level where `need0`/`need1` separate SF from `plan` in the pilot; oracle is expected < 1 (constrained objective) and `success_after` is not saturated for `plan`/`ignore`. If SF and oracle tie, that is a ceiling statement, not an advantage. |
| 5 | Fair comparison: same worlds, practice stream, learned model/cache, action set, ticks and change ticks; provided features equal; experiences, learning vs revaluation updates, memory and CPU reported separately; Q-learning's own transitions are counted separately. |
| 6 | Generalization: held out are `val` worlds 0-9, rollout seeds 0-2 and hidden change ticks in the middle window; only one task family, one level/priority pair. |
| 7 | Outcomes/uncertainty: per-world-rollout-seed rows in JSON, medians over rollout seeds of per-seed world means, ranges/failure cases; rollout seeds are not model seeds (the learned model is deterministic) so no model-seed variance is claimed; no timeouts expected. |
| 8 | Lifelong residents: not tested; the experiment isolates mid-episode revaluation in one episode, and reports memory/CPU/RSS separately. |
| 9 | Next smallest discriminating test: if SF ties `replan` on success, separate them on revalue/replan updates and CPU and then vary change moment/priority pair; if detection dominates reaction, test a reward-only tracker with mixed weights on a longer horizon. |

## Results on `val`

Summary is the median over rollout seeds 0-2 of per-seed means over 10 worlds (30 runs per
arm; deterministic arms repeat across rollout seeds). Per-seed rows are below; raw JSON
keeps all 180 world-seed-arm rows. `reacted` is the share of episodes whose chosen need
changed after the change tick; `preferred_share_after` is the post-change share of choices
for the new priority need (need 1). Every arm saw the same change tick for a given
(world, rollout seed).

| arm | score | before | success_after | reaction_steps | reacted | preferred_after | detected |
|---|---|---|---|---|---|---|---|
| sf_dynamic | 0.980000 | 0.994614 | 0.962736 | 1.100 | 1.000 | 0.948276 | 1 |
| replan | 0.980000 | 0.994614 | 0.962736 | 1.100 | 1.000 | 0.920746 | 1 |
| ignore | 0.485000 | 0.994614 | 0.000000 | 61.500 | 0.000 | 0.000000 | 0 |
| plan | 0.506667 | 0.539360 | 0.481124 | 1.600 | 1.000 | 0.516881 | 0 |
| value_scratch | 0.700000 | 0.896652 | 0.472553 | 1.800 | 1.000 | 0.478466 | 1 |
| oracle (marked ceiling) | 0.993333 | 0.992573 | 0.991738 | 54.800 | 1.000 | 0.921750 | 0 |

Ranges over the 30 runs: `success_after` sf_dynamic/replan 0.9048-0.9873, ignore
0.0000-0.0000, plan 0.3239-0.5217, value_scratch 0.3000-0.9677, oracle 0.9524-1.0000;
reaction sf_dynamic/replan 1-2, plan 1-3, value_scratch 1-3, ignore 40-79, oracle 1-79
(the privileged oracle can act on its known schedule before the change tick, so its
reaction metric is not an adaptation claim). Detected changes in every tracker arm are
`[1]`; `plan` and `oracle` do not run a tracker.

Per-seed rows (means over the 10 worlds of that rollout seed):

| arm | seed | change_tick_mean | score | success_after | reaction | reacted | preferred_after | new_exp | revalue_cells | replan_cells | post_updates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sf_dynamic | 0 | 62.00 | 0.980000 | 0.962004 | 1.100 | 1.000 | 0.949022 | 0 | 4096 | 0 | 0 |
| sf_dynamic | 1 | 57.40 | 0.979167 | 0.962736 | 1.200 | 1.000 | 0.946863 | 0 | 4096 | 0 | 0 |
| sf_dynamic | 2 | 58.50 | 0.980000 | 0.965281 | 1.100 | 1.000 | 0.948276 | 0 | 4096 | 0 | 0 |
| replan | 0 | 62.00 | 0.980000 | 0.962004 | 1.100 | 1.000 | 0.920555 | 0 | 0 | 237568 | 0 |
| replan | 1 | 57.40 | 0.979167 | 0.962736 | 1.200 | 1.000 | 0.920746 | 0 | 0 | 256409.6 | 0 |
| replan | 2 | 58.50 | 0.980000 | 0.965281 | 1.100 | 1.000 | 0.925883 | 0 | 0 | 251904 | 0 |
| ignore | 0 | 62.00 | 0.514167 | 0.000000 | 58.000 | 0.000 | 0.000000 | 0 | 0 | 0 | 0 |
| ignore | 1 | 57.40 | 0.475833 | 0.000000 | 62.600 | 0.000 | 0.000000 | 0 | 0 | 0 | 0 |
| ignore | 2 | 58.50 | 0.485000 | 0.000000 | 61.500 | 0.000 | 0.000000 | 0 | 0 | 0 | 0 |
| plan | 0 | 62.00 | 0.503333 | 0.477863 | 1.600 | 1.000 | 0.519494 | 0 | 0 | 0 | 0 |
| plan | 1 | 57.40 | 0.507500 | 0.483119 | 1.400 | 1.000 | 0.516881 | 0 | 0 | 0 | 0 |
| plan | 2 | 58.50 | 0.506667 | 0.481124 | 1.800 | 1.000 | 0.515799 | 0 | 0 | 0 | 0 |
| value_scratch | 0 | 62.00 | 0.736667 | 0.462788 | 1.500 | 1.000 | 0.478466 | 3600 | 0 | 0 | 3600 |
| value_scratch | 1 | 57.40 | 0.672500 | 0.472553 | 1.800 | 1.000 | 0.463015 | 3600 | 0 | 0 | 3600 |
| value_scratch | 2 | 58.50 | 0.700000 | 0.506732 | 2.100 | 1.000 | 0.479889 | 3600 | 0 | 0 | 3600 |
| oracle | 0 | 62.00 | 0.993333 | 0.991738 | 50.800 | 1.000 | 0.921586 | 0 | 0 | 0 | 0 |
| oracle | 1 | 57.40 | 0.993333 | 0.990924 | 55.300 | 1.000 | 0.923261 | 0 | 0 | 0 | 0 |
| oracle | 2 | 58.50 | 0.992500 | 0.993539 | 54.800 | 1.000 | 0.921750 | 0 | 0 | 0 | 0 |

Sensitivity to the change moment (mean over rows in each phase of the middle window;
13 early, 9 middle, 8 late runs per arm):

| arm | phase | runs | change_tick | success_after | reaction | reacted | preferred_after |
|---|---|---|---|---|---|---|---|
| sf_dynamic | early | 13 | 48.69 | 0.970767 | 1.077 | 1.000 | 0.922611 |
| sf_dynamic | middle | 9 | 61.44 | 0.962431 | 1.333 | 1.000 | 0.938629 |
| sf_dynamic | late | 8 | 74.12 | 0.952294 | 1.000 | 1.000 | 1.000000 |
| replan | early | 13 | 48.69 | 0.970767 | 1.077 | 1.000 | 0.905469 |
| replan | middle | 9 | 61.44 | 0.962431 | 1.333 | 1.000 | 0.907959 |
| replan | late | 8 | 74.12 | 0.952294 | 1.000 | 1.000 | 0.966138 |
| ignore | early | 13 | 48.69 | 0.000000 | 71.308 | 0.000 | 0.000000 |
| ignore | middle | 9 | 61.44 | 0.000000 | 58.556 | 0.000 | 0.000000 |
| ignore | late | 8 | 74.12 | 0.000000 | 45.875 | 0.000 | 0.000000 |
| plan | early | 13 | 48.69 | 0.459784 | 1.538 | 1.000 | 0.499301 |
| plan | middle | 9 | 61.44 | 0.495086 | 1.889 | 1.000 | 0.557658 |
| plan | late | 8 | 74.12 | 0.498513 | 1.375 | 1.000 | 0.501487 |
| value_scratch | early | 13 | 48.69 | 0.503624 | 1.846 | 1.000 | 0.478016 |
| value_scratch | middle | 9 | 61.44 | 0.510046 | 1.889 | 1.000 | 0.501098 |
| value_scratch | late | 8 | 74.12 | 0.410400 | 1.625 | 1.000 | 0.436200 |
| oracle | early | 13 | 48.69 | 0.995566 | 60.692 | 1.000 | 0.904180 |
| oracle | middle | 9 | 61.44 | 0.994736 | 51.111 | 1.000 | 0.915724 |
| oracle | late | 8 | 74.12 | 0.983378 | 45.000 | 1.000 | 0.958764 |

Costs (medians over rollout seeds; separate counters; `replays=0` for every arm;
`new_exp` is post-change learning experience; `initial_exp` is Q training for the initial
weight; `post_updates` counts learning updates after change; `revalue_cells`/`replan_cells`
are revaluation/DP cells written after change; CPU/RSS are from one local run, not
citable):

| arm | practice_exp | initial_exp | new_exp | replays | learning_updates | post_updates | successor_cells | revalue_cells | replan_cells | memory_cells | solve_cpu_us | shared_cpu_us | revalue_cpu_us | act_cpu_us | peak_rss_kib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sf_dynamic | 96 | 0 | 0 | 0 | 0 | 0 | 49152 | 4096 | 0 | 53248 | 9596.5 | 20339.5 | 9909.9 | 10788.3 | 95760 |
| replan | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 251904 | 491520 | 113829.6 | 0.0 | 58090.1 | 59019.9 | 96028 |
| ignore | 96 | 0 | 0 | 0 | 0 | 0 | 49152 | 0 | 0 | 53248 | 13563.6 | 20339.5 | 0.0 | 1006.3 | 95652 |
| plan | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 1249.5 | 95668 |
| value_scratch | 96 | 3600 | 3600 | 0 | 7200 | 3600 | 0 | 0 | 0 | 8192 | 18480.4 | 0.0 | 18371.3 | 19236.4 | 95672 |
| oracle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 491520 | 89935.0 | 0.0 | 0.0 | 832.7 | 96200 |

Gaps on `success_after` and the registered 0.2 rule: `sf_dynamic - replan = 0.0`
(inconclusive), `sf_dynamic - plan = +0.482` (clears), `sf_dynamic - ignore = +0.963`
(clears), `sf_dynamic - value_scratch = +0.490` (clears), `sf_dynamic - oracle = -0.029`
(inconclusive; oracle below one = true, 0.992).

## What it shows and what it does not

- **Dynamic SF revaluation works without retraining.** After the hidden priority switch,
  `sf_dynamic` changes its chosen need in 100 % of episodes (median 1.1 decisions, range
  1-2), reaches `success_after` 0.963, and uses **0 new experiences, 0 replays and 0
  learning updates** after the change; it writes 4096 GPI revaluation cells at 9.9 ms
  `revalue_cpu` (one GPI pass over 4096 states). Its frozen successor tables
  (`successor_cells=49152`, memory 53248) were solved once before the episode.
- **Against controls:** `ignore` never changes need (`reacted=0`) and scores 0 after the
  change; current N1 `plan` scores 0.481 after change (its small `reaction` reflects its
  natural alternation, not weight adaptation); `value_scratch` reaches only 0.473 after
  change despite 3600 new real transitions and 3600 post-change TD updates (7200 total
  learning updates, 7296 total experiences). SF clears the 0.2 threshold over all three.
- **Tie with replanning on outcome, not on cost:** `replan` matches `sf_dynamic` exactly
  on success (0.963, gap 0.0, inconclusive) and reaction, but writes 251904 DP cells
  (~61x the 4096 GPI cells) and keeps 491520 layer cells, with 58.1 ms vs 9.9 ms
  post-change CPU. This local toy does not separate them by outcome; it separates them
  by revaluation cost.
- **Ceiling is marked and not saturated at 1:** true-rule privileged `oracle` reaches
  0.992 after change (overall score 0.993), 0.029 above SF (within the 0.2 rule), so SF
  is near but not exactly at the constrained ceiling; no arm exceeds the oracle's
  overall score.
- **Moment sensitivity is small:** SF `success_after` is 0.971 / 0.962 / 0.952 for
  early / middle / late change phases (spread 0.019 < 0.2) and `reaction` 1.0-1.3;
  `ignore`'s reaction is simply the remaining ticks (71 / 59 / 46) and its success stays
  0; `value_scratch` is weakest on late changes (0.410).
- **RSS limitation:** each arm ran in its own forked worker process (peak RSS
  95.7-96.2 MiB), but the shared parent world setup is inherited copy-on-write and
  dominates that number, so RSS does not rank arm structures; `memory_cells` reports the
  arm-specific structures separately. Timings are from one local container run.
- **Not shown:** learned features (three observable indicators are provided), initial
  weight inference (initial weight is provided as in the pilot; only the change is
  inferred from reward), mixed weights or priority vectors beyond `need0 -> need1`,
  other levels/world families, model-seed uncertainty (learned model is deterministic),
  lifelong residents, deep SF, or any architecture choice.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The run answers the dynamic question at this small scale: with frozen learned consequences and one successor solve, SF revalues a mid-task weight change in ~1 decision, 0 new experiences, 0 learning updates and 4096 revalue cells, and reaches 0.963 post-change success (tied with from-scratch DP replanning, above plan/ignore/Q-learning by >=0.2). It does not show feature learning, general task families, lifelong residents or an architecture winner. |
| 2-3 | No change tick/flag or true weights reach resident arms; the reward-only tracker works on single-need-alive ticks and missed no changes (detected `[1]` in all tracker episodes); `oracle` is marked `privileged=true`; provided features and known initial weight are stated. Strong controls `plan`, `ignore`, `replan`, `value_scratch` behave as intended (ignore 0.000, plan 0.481, Q 0.473, replan 0.963). |
| 4-5 | Not saturated at 1: oracle 0.992 < 1 (constrained objective) and SF is 0.029 below it (inconclusive under 0.2); plan/ignore are far below. Same worlds, practice, model, cache, ticks and change ticks; costs separated (SF 0 new experiences/updates, replan 251904 DP cells, Q 3600 new experiences/updates). |
| 6-7 | Held out: val worlds 0-9, rollout seeds 0-2, hidden change ticks 41-80 (three phases); per-seed and per-phase rows above; deterministic arms repeat across rollout seeds (no model-seed variance is claimed); no timeouts. `success_after` ranges and inert/floor cases (ignore 0, plan max 0.522) are reported. |
| 8-9 | Not a lifelong resident test; per-episode revaluation cost is 4096 cells / 9.9 ms vs replan 251904 cells / 58.1 ms and Q 3600 transitions, RSS limitation noted. Next smallest discriminating test: compare SF vs replan on mixed held-out weights with a reward-only tracker and changed dynamics/priority pairs where DP replanning budget or success separates them, and add model-seed spread if the learned model becomes stochastic. |
