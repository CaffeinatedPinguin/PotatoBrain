# Successor-feature transfer to new goals (`val`, not citable)

Run 2026-12-15 on `val`, commit `local` (not published), dirty `yes`, image
`python:3.13.18-slim` (Python 3.13.18), 10 worlds 0-9, rollout seeds 0-2, 96 practice
observations, 120 ticks, `PILOT_MAX_LEVEL=3`; raw summary JSON stays outside git in
`lab/runs/sf-transfer-val.json` (git-ignored). Command and settings:
[manifest](../results/skill/sf-transfer-val-manifest.txt).
Method references: Barreto et al., *Successor Features for Transfer in Reinforcement
Learning*, arXiv:1606.05312 (https://arxiv.org/abs/1606.05312, NIPS 2017; abstract read
2026-12-15); Barreto et al., *Transfer in Deep Reinforcement Learning Using Successor
Features and Generalised Policy Improvement*, arXiv:1901.10964
(https://arxiv.org/abs/1901.10964, ICML 2018; abstract read 2026-12-15). Timings were
recorded under other jobs and are not citable.

## Design

The world and task are the N1 needs task (`lab.skill_needs.needs_task`, 8-bit S0 world,
two decaying needs, refill on bit `0 -> 1`, `PILOT_MAX_LEVEL=3`, 120 ticks, practice 96).
The three observable features `(both_alive, need0_alive, need1_alive)` of the current
levels are explicitly provided, as in the SF pilot: feature learning is not claimed and
the provided features count as supplied knowledge. A frozen `FeatureModelAgent` seed 0
learns consequences from the same 96-pair practice stream in each world; the agent never
sees rules and no oracle is inside the agent.

Goals are non-negative weight vectors over those features (normalised; score is the
weighted return over 120 ticks). Training goals are `train_a=(0.4,0.4,0.2)`,
`train_b=(0.4,0.2,0.4)`, `train_c=(0.2,0.4,0.4)`. Held-out goals are disjoint and not in
the training convex hull: `need1_extrap=(0,0,1)` and `alive_extrap=(1,0,0)`; the easy
contrast `in_hull=(1/3,1/3,1/3)` is a strict convex combination of the training weights.
`lab.skill_sf_transfer.goal_family` verifies hull membership for every run.

For every training goal the agent derives one stationary need policy on the learned
transition model by discounted value iteration (`gamma=0.95`, same gamma as the SF
solve), then solves exact successor-feature tables for those three policies from the
same learned model (`lab.skill_sf` public functions imported read-only). A held-out goal
provides only its new weight vector (0 adaptation experiences, no strategy retraining):
GPI chooses the need per state from the SF library (`sf_gpi`) or from one policy table
(`sf_single`, nearest training weight); `one_policy` applies that nearest training
policy directly. Features, consequence model and weights are reported apart. Current
`lab.skill_needs` strategies `fixed`, `greedy`, `plan`, `random` use the same learned
plan cache; `lab.skill_i0`'s needs phase uses fixed rotation plus the shared
`PlanCache`, which is the `fixed` arm. `value_scratch` is tabular Q-learning from
scratch per held-out weight on real task interactions (`TD_EPISODES=30`, `alpha=0.2`,
`epsilon=0.1`, `gamma=0.95`); `oracle` is the marked privileged true-rule exact
finite-horizon constrained DP ceiling.

Costs are separate per row: consequence experiences (96 practice observations), model
observations/updates, adaptation experiences (0 for SF given weights, `30*ticks=3600`
for `value_scratch`), replays (0), action/GPI adaptation updates, shared training/SF
updates, memory cells, per-arm process peak RSS (`peak_rss_kib`: each arm runs in its
own fresh subprocess and reports its `VmHWM` after resetting the high-water mark at
worker start), and learn/shared/adapt/act CPU. `one_policy` is charged the training
solve cost (`shared_updates`/`shared_cpu_us`) of the nearest training policy it reuses.
`test` is refused by the API and CLI.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does one shared consequence model and SF library learned on three training goals realise held-out goals outside their convex hull with 0 new experiences, versus current needs/planning, Q-learning from scratch, one policy and the marked ceiling? Small `val` pilot, one feature family; worth one run, no matrix. |
| 1 | Claim and limits: would support or limit SF/GPI transfer only for this toy N1 needs world, three provided features, level 3, 96 practice observations and these goal weights; not general feature learning, intelligence, lifelong residents, `test`, or an architecture choice. |
| 2 | Shortcuts/leakage: agents see items, levels, actions and results only; rules hidden; features are explicitly provided and counted as supplied knowledge; held-out weights are supplied at test with 0 experiences; no oracle inside resident agents; true rules only in the marked `oracle` ceiling; `test` refused. |
| 3 | Controls: current needs strategies `fixed`/`greedy`/`plan`/`random` (including the i0 fixed-planning interface), `value_scratch` Q-learning from scratch per weight, `one_policy` direct nearest training policy, `sf_single` GPI with one policy table, `sf_gpi` GPI with the three-policy library, and marked true-rule `oracle`. |
| 4 | Discriminating difficulty: goals are not saturated at 1 (oracle 0.9933/0.2592/0.4247 on `need1_extrap`/`alive_extrap`/`in_hull`); the easy in-hull point is close to its own ceiling and cannot separate architectures; the outside-hull goals are the discriminating test. |
| 5 | Fair comparison: identical worlds, practice stream, frozen model, learned plan cache, ticks, action interface and rollout seeds; consequences, adaptation experiences, model/action updates, CPU and memory are reported separately; `value_scratch` pays its own 3600 transitions per weight; `oracle` is privileged and excluded from resident comparisons. |
| 6 | Generalization: held-out `val` worlds 0-9, disjoint held-out goals outside the training convex hull plus an in-hull contrast; no new task family, no `test` split. |
| 7 | Outcomes and uncertainty: per-world×rollout-seed rows in the JSON report, summary medians over seeds of world means with `per_seed` maps; deterministic arms repeat across rollout seeds, only `random` varies; no timeouts; differences below 0.2 are inconclusive. |
| 8 | Lifelong/cost: no continual residents or episode resets; one 96-observation model, three policy solves, three SF tables and per-goal GPI are measured apart, with process peak RSS (not per-arm isolated) and no replay. |
| 9 | Next experiment: if the open question is library vs one policy or alive-like extrapolation, use a pre-registered held-out/training family where that gap exceeds 0.2; current need1 extrapolation already clears 0.2 vs needs/Q but not vs one-policy GPI. |

## Results on `val`

Scores are medians over rollout seeds 0-2 of per-seed means over 10 worlds (30 runs per
cell); per-world/per-seed rows are in the JSON. All arms except `random` are
deterministic in the rollout seed (zero observed spread); `random` per-seed scores
(seeds 0/1/2) are `need1_extrap` 0.4308/0.4933/0.4833, `alive_extrap`
0.1333/0.1442/0.1042, `in_hull` 0.3808/0.3850/0.3708. Differences below 0.2 are
inconclusive. `oracle` is marked privileged.

| strategy | need1_extrap (outside) | alive_extrap (outside) | in_hull (inside, contrast) |
|---|---|---|---|
| fixed | 0.5033 | 0.0675 | 0.3603 |
| greedy | 0.4842 | 0.0592 | 0.3572 |
| plan | 0.4858 | 0.0633 | 0.3589 |
| random | 0.4833 | 0.1333 | 0.3808 |
| value_scratch (Q) | 0.4917 | 0.2342 | 0.3669 |
| one_policy | 0.9442 | 0.0433 | 0.3533 |
| sf_single (one table GPI) | 0.9933 | 0.2117 | 0.4081 |
| sf_gpi (library GPI) | 0.9933 | 0.2358 | 0.4081 |
| oracle (marked ceiling) | 0.9933 | 0.2592 | 0.4247 |

Training-goal alignment (score, sf_gpi / oracle): `train_a` 0.4103/0.4108, `train_b`
0.4090/0.4095, `train_c` 0.4473/0.4578; `value_scratch` 0.3990/0.3372/0.4302 and `plan`
0.3335/0.3252/0.4180. Thus SF reproduces the training-goal ceiling within 0.0105.

Gaps and the `< 0.2` inconclusive rule (rounded from full-precision JSON):

| goal | sf_gpi - plan | inc.? | sf_gpi - value_scratch | inc.? | sf_gpi - sf_single | inc.? | sf_gpi - one_policy | inc.? | sf_gpi - oracle |
|---|---|---|---|---|---|---|---|---|---|
| need1_extrap | +0.5075 | no | +0.5016 | no | 0.0000 | yes | +0.0491 | yes | 0.0000 |
| alive_extrap | +0.1725 | yes | +0.0016 | yes | +0.0241 | yes | +0.1925 | yes | -0.0234 |
| in_hull | +0.0492 | yes | +0.0412 | yes | 0.0000 | yes | +0.0548 | yes | -0.0166 |

Costs (medians over held-out goals/worlds/seeds; representative; timings not citable;
`replays=0` and `experiences=consequence+adapt` for every arm):

| arm | consequence/adapt exps | model updates | adapt/shared updates | memory cells | learn/shared/adapt CPU us | act CPU us | peak RSS KiB |
|---|---|---|---|---|---|---|---|
| fixed/greedy/plan/random | 96/0 | 96 | 0/0 | 0 | 4543-4909/0/0 | 660-967 | 27628-27912 |
| value_scratch (Q) | 96/3600 | 96 | 3600/0 | 8192 | 4543/0/18583 | 482 | 27780 |
| one_policy | 96/0 | 96 | 0/778377 | 4096 | 4689/228285/0 | 478 | 27744 |
| sf_single | 96/0 | 96 | 4096/1268531 | 40960 | 4757/399508/2781 | 483 | 30676 |
| sf_gpi | 96/0 | 96 | 4096/1268531 | 40960 | 4633/412961/7531 | 483 | 30696 |
| oracle (marked) | 0/0 | 0 | 491520/0 | 491520 | 0/0/110751 | 493 | 27828 |

Peak RSS is per arm in its own subprocess (fresh process per strategy, `VmHWM` after
resetting the high-water mark at worker start); maximum arm peak was 30,696 KiB
(`sf_gpi`), with SF arms about 3 MiB above the non-SF arms. Shared SF updates include
three policy value-iteration state updates plus three SF tables (`3*4096*3 = 36,864`
cells); persistent SF memory is 40,960 cells (tables plus action map), reported apart
from cumulative updates. `one_policy` pays only the value-iteration updates and solve
CPU of the one training policy it reuses (778,377 updates / 228 ms), not the full SF
library.

## What it shows and what it does not

- **Strong transfer on one outside-hull goal.** On `need1_extrap`, `sf_gpi` reaches the
  marked oracle ceiling (0.9933) with 96 practice observations and 0 adaptation
  experiences, while current needs/planning (`plan` 0.4858) and Q-learning from scratch
  (`value_scratch` 0.4917) stay below it by >0.5, clearing the 0.2 rule. `one_policy`
  reaches 0.9442 (gap +0.0491, inconclusive), and `sf_single` also reaches 0.9933, so
  this goal alone does not separate library GPI from one-policy GPI.
- **Second outside-hull goal is not decisive.** On `alive_extrap`, `sf_gpi` (0.2358)
  is below the oracle (0.2592) by 0.0234 and above `plan` (0.0633) by 0.1725 and
  `one_policy` (0.0433) by 0.1925, both below the 0.2 threshold (inconclusive);
  `value_scratch` (0.2342) is essentially tied (+0.0016, inconclusive). Directional
  ordering is consistent with transfer but the pilot does not establish a >=0.2
  advantage here.
- **Easy in-hull contrast is non-discriminating.** `in_hull` is close to its own
  ceiling (oracle 0.4247, `sf_gpi` 0.4081); all arms lie within 0.0714, so gaps <0.2
  select nothing.
- **Policy-library vs one policy is unresolved.** Library GPI is never worse than
  `sf_single` or `one_policy`, and matches the oracle on `need1_extrap`, but no held-out
  goal has a >=0.2 `sf_gpi - sf_single` or `sf_gpi - one_policy` gap; the largest is
  0.1925 on `alive_extrap` (inconclusive).
- **Cost.** SF pays 96 observations, one shared policy/SF solve (~1.27M shared updates,
  40,960 persistent cells, per-arm RSS ~30.7 MiB) and 0 adaptation experiences per new
  weight; one_policy pays only its single reused policy solve (~778k updates, 4,096
  cells); Q pays 3,600 own transitions and 3,600 updates per weight with 8,192 cells
  and ~27.8 MiB. The oracle pays 491,520 cells/updates and true rules. Timings are not
  citable; RSS is per-arm isolated-process peak (`VmHWM`).
- **Not shown:** learned features (provided), another world/task family, held-out goal
  sets beyond these three, a >=0.2 library-vs-one-policy effect, `test`, lifelong
  residents, or model-seed uncertainty (model seed fixed 0; rollout seeds are not model
  seeds). Sub-0.2 differences are inconclusive, not negative.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | New knowledge: on `need1_extrap` SF/GPI transfers from three training goals to a held-out goal outside their convex hull and matches the marked oracle ceiling with 0 adaptation experiences, clearing 0.2 vs needs and Q; the second outside-hull goal, the in-hull contrast and library-vs-one-policy gaps are below 0.2 and inconclusive. It does not show general feature learning, general intelligence, `test`, or an architecture choice. |
| 2-3 | No oracle in resident agents; `test` refused; features explicitly provided; controls are the same learned-model needs strategies, Q from scratch per weight, direct one policy, one-table GPI and marked true-rule oracle. |
| 4-5 | Oracle is below 1 (0.9933/0.2592/0.4247), so no 1.0 saturation; the in-hull point is near its own ceiling and cannot rank; strong separation appears only on `need1_extrap`. Same worlds, practice, model, cache, ticks, action set and seeds; experiences, updates, CPU and memory separate; Q pays its own transitions; one_policy is charged its reused policy solve; timings not citable, RSS per-arm isolated-process peak. |
| 6-7 | Held out: `val` worlds 0-9, disjoint goals outside the training convex hull plus an in-hull contrast; 1,620 per-world×seed rows with `per_seed` summary; deterministic arms repeat across rollout seeds and `random` varies; no timeouts, all arms ran to 120-tick horizon. |
| 8-9 | No lifelong resident; one shared consequence model/SF library reused across goals at per-goal GPI cost; per-arm isolated-process peaks are 27.6-30.7 MiB (SF arms higher); next smallest test is a pre-registered held-out/training family where library-vs-one-policy or alive-like extrapolation exceeds 0.2, or an independent world seed check before any wider matrix. |
