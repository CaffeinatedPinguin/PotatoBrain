# Successor-feature pilot on N1 needs (`val`, not citable)

Run 2026-12-15 on `val`, commit `local` (not published), dirty `yes`, image
`python:3.13.18-slim`, 10 worlds, rollout seeds 0-2, practice 96, 120 ticks,
`PILOT_MAX_LEVEL=3`; raw JSON stays outside git (`lab/runs/sf-val.json`). Command and
settings: [manifest](../results/skill/sf-val-manifest.txt).
Method reference: Barreto et al., *Successor Features for Transfer in Reinforcement Learning*,
arXiv:1606.05312 (https://arxiv.org/abs/1606.05312, NIPS 2017; abstract read 2026-12-15).
Wall/cost timings were recorded under parallel jobs and are not citable timings.

## Design

The world and task are the N1 needs task (`lab.skill_needs.needs_task`, S0 8-bit world, two
decaying needs, refill on bit `0 -> 1`, 120 ticks, practice 96; `test` is refused). A frozen
`FeatureModelAgent` is fitted to the same 96-pair practice stream in every world and fixed
model seed 0. The agent sees only items, levels, its own actions and results; the marked
oracle sees the true rules and is evaluation-only. Because the known N1 alive regime at
`MAX_LEVEL=4` is near 0.5 and `fixed` is within 0.0061 of the ceiling, the pilot registers
a harder level `PILOT_MAX_LEVEL=3` before this run for the main comparison and uses `alive`
only as a sanity control (not as a transfer claim).

Provided, not learned: a three-component observable feature vector of the current need
levels (both needs alive, need 0 alive, need 1 alive). The task also supplies non-negative
need weights over these features: sanity weights `alive` (`1,0,0`, the N1 objective),
`need0` (`0,1,0`) and `need1` (`0,0,1`) are alignment/validity checks because they match
individual base policies directly; the transfer claim uses only held-out weights with no
matching base policy, `mix` (`0.5,1,2`) and `even` (`0,1,1`). Consequence prediction is
learned from local observations as the feature model's predicted action results;
valuation is the weight vector, kept separate from prediction.

Successor features (`lab.skill_sf`): for each of four stationary base need policies
(`need0`, `need1`, `greedy`, `plan` from the shared frozen model), exact discounted successor
features `psi^pi(s) = phi(s) + gamma psi^pi(s')` are solved from the learned transition model
(`gamma=0.95`, constrained need choice with the cached refill plan's first step). The
weight-independent tables are solved once per world. A new weight vector is valued by GPI:
per state choose the need maximizing `psi^pi(s') . w` over the base tables and two actions,
without new experiences or a new successor solve. `sf_plan` and `sf_greedy` use one base
policy each (policy dependence); `sf_gpi` uses all four. `gamma` is a design choice for
stationary SF; evaluation is the same finite 120-tick rollout as the N1 controls.

Controls and factors: current `skill_needs` need strategies `fixed`, `greedy`, `plan`,
`random`; `value_scratch` is ordinary tabular Q-learning from scratch per weight on real
task interactions (`TD_EPISODES=30`, `alpha=0.2`, `epsilon=0.1`, `gamma=0.95`, training seed
derived deterministically from world/weight/dynamics), using the shared learned plan cache
only for the constrained need action; its own `30*ticks` transitions per weight are counted
in `experiences`/`updates`; `oracle` is the marked true-rule exact constrained DP ceiling
(for the `alive` weight it is the N1 constrained optimum of `skill_needs_optimum`). Changed
dynamics permutes operation labels (reversed rule tuple, an isomorphic reachable graph); the
same 96 `(item, op)` practice pairs are re-observed under the reversed rules, and the shifted
`FeatureModelAgent` is trained from scratch on those 96 new results (96 model observations;
192 total interactions in that scenario). `sf_tables_stale` keeps the new shifted model/cache
but uses the standard-dynamics successor tables, isolating stale successor values from
model/plan staleness; `sf_stale` keeps both the old model/cache and old successor tables.
`rollout_seeds` 0-2 are episode/rollout seeds only (deterministic arms repeat across them);
they are not model seeds, and no model-seed uncertainty is claimed. The fit and training
are deterministic given world and weight.

## Results on `val`

Summary scores are medians over rollout seeds 0-2 of per-seed means over 10 worlds (30 runs
per arm-weight-dynamics cell). Deterministic arms produce identical rows across rollout
seeds (zero observed spread); `random` is the only seed-dependent arm; per-world and
per-rollout-seed rows are in the JSON. No scripted arm exists in this pilot; the marked
ceiling is `oracle` (`privileged=true`). Differences below 0.2 are inconclusive.
Scores are normalized weighted return; `alive` column is the sanity weight's score.

Standard dynamics (score by weight):

| arm | alive (sanity) | need0 (aligned) | need1 (aligned) | mix (held-out) | even (held-out) |
|---|---|---|---|---|---|
| fixed | 0.068 | 0.510 | 0.503 | 0.443 | 0.507 |
| greedy | 0.059 | 0.528 | 0.484 | 0.436 | 0.506 |
| plan | 0.063 | 0.528 | 0.486 | 0.437 | 0.507 |
| random | 0.133 | 0.525 | 0.483 | 0.441 | 0.505 |
| value_scratch (Q) | 0.176 | 0.849 | 0.464 | 0.372 | 0.507 |
| sf_plan | 0.259 | 0.998 | 0.601 | 0.575 | 0.509 |
| sf_greedy | 0.236 | 0.998 | 0.600 | 0.576 | 0.509 |
| sf_gpi | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 |
| oracle (marked ceiling) | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 |

Shifted dynamics (score by weight):

| arm | alive (sanity) | need0 (aligned) | need1 (aligned) | mix (held-out) | even (held-out) |
|---|---|---|---|---|---|
| fixed | 0.068 | 0.510 | 0.503 | 0.443 | 0.507 |
| greedy | 0.059 | 0.528 | 0.484 | 0.436 | 0.506 |
| plan | 0.063 | 0.528 | 0.486 | 0.437 | 0.507 |
| random | 0.133 | 0.525 | 0.483 | 0.441 | 0.505 |
| value_scratch (Q) | 0.232 | 0.932 | 0.466 | 0.364 | 0.507 |
| sf_plan | 0.259 | 0.998 | 0.601 | 0.575 | 0.509 |
| sf_greedy | 0.236 | 0.998 | 0.600 | 0.576 | 0.509 |
| sf_gpi | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 |
| oracle (marked ceiling) | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 |
| sf_stale (old model+tables) | 0.017 | 0.017 | 0.017 | 0.017 | 0.017 |
| sf_tables_stale (new model, old tables) | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 |

GPI-vs-control gaps and the registered 0.2 rule (`inconclusive` = |gap| < 0.2):

| dynamics / weight | sf_gpi - plan | inconclusive | sf_gpi - value_scratch | inconclusive | oracle |
|---|---|---|---|---|---|
| standard / alive | +0.196 | yes | +0.083 | yes | 0.259 |
| standard / need0 | +0.470 | no | +0.148 | yes | 0.998 |
| standard / need1 | +0.508 | no | +0.529 | no | 0.993 |
| standard / mix | +0.139 | yes | +0.204 | no | 0.576 |
| standard / even | +0.002 | yes | +0.002 | yes | 0.509 |
| shifted / alive | +0.196 | yes | +0.027 | yes | 0.259 |
| shifted / need0 | +0.470 | no | +0.066 | yes | 0.998 |
| shifted / need1 | +0.508 | no | +0.528 | no | 0.993 |
| shifted / mix | +0.139 | yes | +0.212 | no | 0.576 |
| shifted / even | +0.002 | yes | +0.002 | yes | 0.509 |

Gaps are rounded from the full-precision JSON `sf_gpi_minus_*` fields (e.g. standard
`need0` vs Q is 0.1483, which appears as 0.149 when subtracting the 3-decimal score cells).

Costs (separate counters; representative `mix` weight, standard/shifted as `std/shift`;
other weights have the same counters except small solve-CPU variation; `replays=0` for all):

| arm | experiences std/shift | total_interactions std/shift | updates | shared_updates | memory_cells | solve_cpu_us std/shift | shared_cpu_us std/shift | act_cpu_us std/shift |
|---|---|---|---|---|---|---|---|---|
| fixed | 96 / 96 | 96 / 192 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 676 / 732 |
| greedy | 96 / 96 | 96 / 192 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 696 / 740 |
| plan | 96 / 96 | 96 / 192 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 950 / 1017 |
| random | 96 / 96 | 96 / 192 | 0 | 0 | 0 | 0 / 0 | 0 / 0 | 796 / 857 |
| value_scratch (Q) | 3696 / 3696 | 3696 / 3792 | 3600 | 0 | 8192 | 19234 / 18055 | 0 / 0 | 480 / 517 |
| sf_plan | 96 / 96 | 96 / 192 | 4096 | 12288 | 16384 | 3197 / 3098 | 6766 / 4551 | 475 / 512 |
| sf_greedy | 96 / 96 | 96 / 192 | 4096 | 12288 | 16384 | 3202 / 2941 | 4669 / 4439 | 477 / 513 |
| sf_gpi | 96 / 96 | 96 / 192 | 4096 | 49152 | 53248 | 10692 / 9848 | 20927 / 18817 | 479 / 512 |
| oracle | 0 / 0 | 0 / 0 | 491520 | 0 | 491520 | 119718 / 109326 | 0 / 0 | 490 / 531 |
| sf_stale (shifted) | — / 96 | — / 96 | 4096 | 49152 | 53248 | — / 11261 | — / 20927 | — / 473 |
| sf_tables_stale (shifted) | — / 192 | — / 192 | 4096 | 49152 | 53248 | — / 10635 | — / 20927 | — / 518 |

## What it shows and what it does not

- **SF reaches the marked oracle ceiling on every listed weight in both dynamics**
  (`sf_gpi` equals oracle to displayed precision), using 96 practice observations and a
  one-time successor solve reused across weights. The SF-vs-oracle comparison is therefore
  saturated; oracle < 1 reflects the constrained task objective, not an unsaturated gap.
- **Held-out `mix`:** `sf_gpi` (0.576) is above `plan` (0.437) by 0.139 in both dynamics,
  which is **below the 0.2 threshold (inconclusive vs our current solution)**. It is above
  the Q-learning `value_scratch` control (0.372 standard, 0.364 shifted) by 0.204/0.212,
  which clears 0.2 in both dynamics, though Q-learning's budget and sample cost are reported
  separately (3696 transitions vs 96 practice observations per weight).
- **Held-out `even` is non-discriminating/floor-like:** all arms lie at 0.505-0.509, oracle
  0.509, so no arm separates; this weight is not evidence for or against transfer.
- **Aligned/sanity weights:** `need0`/`need1` are near the oracle ceiling (0.993-0.998) and
  match base policies (`need0`/`need1` are in `BASES`), so they are validity checks, not a
  transfer claim; `alive` is a low sanity control (oracle 0.259) and SF vs plan is 0.196,
  under 0.2 (inconclusive).
- **Policy dependence:** on sanity weight `need1`, single-base `sf_plan`/`sf_greedy`
  (0.601/0.600) fall well below `sf_gpi` (0.993); on `mix` they are close (0.575-0.576).
- **Changed dynamics:** with the old model/plan and old tables (`sf_stale`), every weight
  collapses to 0.017; adapting the model/cache restores full score. Keeping new model/cache
  with old successor tables (`sf_tables_stale`) gives the same score as adapted `sf_gpi` on
  all weights, so this operation-permutation test does **not** isolate a stale-SF-table
  penalty; it mainly shows that stale consequence model/plan fails and re-observation fixes it.
- **Cost:** Q-learning pays 3696 experiences and 3600 updates per weight at ~8192 memory
  cells; SF pays 96 observations, 4096 action recombine writes per weight plus one-time base
  solves (shared_updates 12288-49152, memory 16384-53248); current strategies pay no value
  table/update but score lower on `mix` (vs `plan` +0.139, below the 0.2 threshold —
  inconclusive). Timings were recorded under parallel jobs and are not citable.
- **Not shown:** general feature learning (features are provided), new task families, a
  >=0.2 transfer advantage over our current `plan` solution on a held-out weight, a
  discriminating `even` condition, a stale-SF-table effect under changed dynamics, lifelong
  residents, `test`, or model-seed uncertainty.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The pilot shows the decomposition works mechanically: one frozen consequence model + one SF solve + GPI matches the marked true-rule oracle on all listed weights and reproduces current strategies' floor behavior, with SF above Q-learning on held-out `mix` by >=0.2. It does not show a >=0.2 advantage over current `plan` on `mix` (+0.139, inconclusive), does not show a transfer effect on `even` (floor-like 0.505-0.509), and does not support general/intelligence claims. |
| 2-3 | No oracle in resident agents; `test` refused; features are explicitly provided simple observables; `need0`/`need1` are aligned sanity checks excluded from transfer claim; `oracle` marked privileged; Q baseline learned from own real task transitions (3696 experiences/3600 updates per weight) and reported separately. |
| 4-5 | SF-vs-oracle is saturated (SF equals oracle on every weight); oracle itself is below 1 (0.259/0.576/0.509 on `alive`/`mix`/`even`) because of the constrained task objective, though aligned `need0`/`need1` are near ceiling (0.998/0.993). Same worlds/practice/ticks/action set; costs separated; Q sample budget larger and reported; deterministic arms repeat across rollout seeds (no model-seed spread). |
| 6-7 | `val` worlds 0-9, rollout seeds 0-2; held-out `mix` SF vs plan +0.139 (inconclusive) and SF vs Q +0.204/+0.212 (clears threshold); `even` non-discriminating; per-world/rollout-seed rows in JSON; summary medians and calibration booleans above; no timeouts, all arms ran to horizon. |
| 8-9 | No lifelong residents; cost shows SF reuses one successor solve across five weights versus Q per-weight 3600 updates. Next smallest discriminating test: choose a held-out weight between `mix` and an unsaturated both-need trade-off (or alter level/dynamics) with a pre-registered spread >0.2 against `plan`, and use changed dynamics that actually alters successor consequences (not just an isomorphic operation relabel) to test stale SF tables and online adaptation. |
