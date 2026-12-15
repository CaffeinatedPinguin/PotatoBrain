# Successor-feature extensibility screening on N1 needs (`val`, not citable)

Run 2026-12-15 on `val`, commit `local` (not published), dirty `yes`, image
`python:3.13.18-slim`; 10 worlds, rollout seeds 0-2, practice 96, extension 24, 120 ticks,
`PILOT_MAX_LEVEL=3`; raw JSON stays outside git (`lab/runs/sf-extend-val.json`). Command and
settings: [manifest](../results/skill/sf-extend-val-manifest.txt). Method references: Barreto et
al., *Successor Features for Transfer in Reinforcement Learning*, arXiv:1606.05312
(https://arxiv.org/abs/1606.05312); Barreto et al., *Transfer in Deep Reinforcement Learning using
Successor Features and Generalised Policy Improvement*, arXiv:1901.10964
(https://arxiv.org/abs/1901.10964); Dayan 1993, *Improving Generalization for Temporal Difference
Learning*; Kulkarni et al., *Deep Successor Reinforcement Learning*, arXiv:1606.01540
(https://arxiv.org/abs/1606.01540); Borsa et al., *Universal Successor Features Approximators*,
arXiv:1811.11682 (https://arxiv.org/abs/1811.11682); Machado et al., *Eigenoption Discovery
through Successor Representations*, arXiv:1707.09066 (https://arxiv.org/abs/1707.09066).
Timings were recorded in a shared container environment and are not citable timings.

## Design

The world and task are the N1 needs task (`lab.skill_needs.needs_task`, S0 8-bit world, two
decaying needs at `max_level=3`, 120 ticks, practice 96, `test` refused). This continues the
merged SF pilot (`docs/experiments/screening-successor-features.md`) without changing its
hypotheses, thresholds, code or results; `lab/skill_sf.py` is imported read-only.

Provided, not learned: the old three observable feature indicators (`both_alive`, `need0_alive`,
`need1_alive`, post-decay levels `> 0`) and the new three provided indicators at a higher level
threshold (`both_healthy`, `need0_healthy`, `need1_healthy`, post-decay levels `>= 2` at
`max_level=3`; threshold `max(1, max_level-1)` generally). No item uses, hand-coded survival
strategies or privileged fields are supplied; consequence prediction is the learned feature
model from the 96-pair practice stream, and valuation is the provided weight vector. These
features are counted as provided knowledge, not learned feature discovery.

Life protocol per world: the resident fits one `FeatureModelAgent(0)` on the initial 96 pairs,
freezes it, and solves exact discounted successor features (`gamma=0.95`) for four base need
policies (`need0`, `need1`, `greedy`, `plan`) on the three old features. During life, without a
reset, the three new feature dimensions and two new weights are added. The simplest extension
strategy (`extend`) appends only the new columns to the same base tables using the existing
learnt model and base policies; old columns are untouched and no new interaction or replay is
needed. New weights use GPI over the extended tables (`buffer` mixes old and new components).
Old weights have zero weight on the new columns, so old task performance before/after extension
measures retention and interference.

Controls: `extend_before` is the old table/old weight state before extension; `reset` discards
all knowledge and relearns the extended SF from scratch on the 24 new extension practice pairs
only (knowledge loss); `reset_full` resets and replays the 96 old plus 24 new pairs from scratch
(cost of full relearn); `separate` keeps the old tables for old weights but learns a separate
extended SF module for new weights on the 24 extension pairs only with no transfer from old
knowledge; current `fixed`/`greedy`/`plan`/`random` need strategies; `value_scratch` is tabular
Q-learning from scratch per weight on its own `TD_EPISODES*ticks` interactions (30 episodes,
`alpha=0.2`, `epsilon=0.1`, `gamma=0.95`); `oracle` is the marked true-rule exact constrained
DP ceiling (`privileged=true`, evaluation only). Weights: old `alive`, `need0`, `need1` (sanity/
alignment), `mix`, `even` (held-out in the previous pilot, padded with three zeros); new
`healthy` (`0,0,0,1,0,0`, new feature only) and `buffer` (`0.5,1,2,1,2,1`, old+new). Differences
below 0.2 are inconclusive. `healthy` weights only `both_healthy`; since one operation changes at
most one bit and only the selected need is refilled per tick, both post-decay levels can be `>= 2`
only at tick 0 (starting `3,3` decay to `2,2`), so `both_healthy` is structurally capped at
`1/120 = 0.008333` for every policy and oracle. The pure `need0_healthy`/`need1_healthy` columns
are carried in the extended state but are not separately weighted in this registered run; a clean
weight on them (or a new observable sensor/feature that can vary) is the next test, not a change
to these registered weights/results. `lab.skill_save` save/resume is checked on the extended
state.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does appending a new feature dimension/new weights to a learned SF table preserve old task performance and how much experience/update/CPU/RAM does it cost versus resetting, separate SF, current strategies and Q-learning? This is the direct extensibility question; 10 worlds/3 validation rollout seeds at 120 ticks is cheap and separates a mechanical claim from an architecture choice. |
| 1 | Claim: with provided features and a fixed learned transition model, append-only SF extension keeps old weight policies exactly and adds new weights with no new interactions; it does not show learned feature discovery, general intelligence, transfer to a qualitatively new world, or that SF beats current `plan` by >=0.2. Any gap below 0.2 is reported as inconclusive. |
| 2 | Shortcuts/leakage: no oracle inside a resident; `oracle` is explicitly marked and evaluation-only; `test` is refused; old/new features are observable level indicators explicitly provided and counted as provided knowledge; no item-use rules or scripted survival policies. The old weight `need0`/`need1` aligned sanity checks are not transfer evidence; `healthy`/`buffer` are held-out new weights. |
| 3 | Controls: reset/relearn from scratch with extension budget only (knowledge loss), full replay reset, separate SF per feature set without transfer, current `fixed`/`greedy`/`plan`/`random` strategies, Q-learning `value_scratch` from own interactions, and marked true-rule `oracle`; old weights before extension plus new weights after. |
| 4 | Difficulty: `oracle` is below 1 for most weights (`alive` was 0.259 at level 3 in the pilot); we report ceiling/floor per weight and mark saturated cells non-discriminating rather than as negative evidence. `even` was floor-like in the pilot and remains an alignment/sanity weight, not transfer evidence. |
| 5 | Fair comparison: same worlds, starts, practice stream, action set, ticks, features and feature-model seed; extension-arm interactions, replays, policy updates, SF table updates, state cells/bytes, solve/extension/shared/model/act CPU and per-arm peak RSS are reported separately. `reset` intentionally lacks old experience (its knowledge-loss control), `reset_full` and `separate` spend more experiences/replays; Q pays its own per-weight interactions. |
| 6 | Generalization: `val` worlds 0-9 only, same family/task; no `test`, no model-seed uncertainty (fit is deterministic); held-out weights `mix`, `even`, `healthy`, `buffer`; per-world and per-rollout-seed rows are in JSON. |
| 7 | Outcomes/uncertainty: per-seed means over worlds then median over seeds; deterministic arms repeat across rollout seeds (only `random` varies); no timeouts expected; failures and any ceiling/floor cells reported. |
| 8 | Lifelong residents: one stream without episode reset; extension reuses the existing model/plans and old columns. Cost is reported with state size (cells and SF JSON bytes), per-arm peak RSS in fresh processes, and CPU; timings are not citable under shared load. |
| 9 | Next smallest test: if `extend` retains old weights and new weights reach a sensible score, test a genuinely new sensor/feature branch or stronger stale-model/dynamics shift to separate column extension from model retention; if `healthy`/`buffer` saturate, replace with a pre-registered unsaturated weight or harder level before repeating. |

## Results on `val`

Summary scores are medians over rollout seeds 0-2 of per-seed means over 10 worlds (30 runs
per arm-weight cell); full-precision per-world/per-seed rows and summary are in the raw JSON
(`lab/runs/sf-extend-val.json`, git-ignored). Deterministic arms repeat across rollout seeds
(`random` is the only seed-dependent arm; the per-seed table below shows the key cells).
`oracle` is marked `privileged=true`; differences below 0.2 are inconclusive.

Score by weight (3 decimals; full precision in JSON; `extend_before` has only old weights):

| arm | alive | need0 | need1 | mix | even | healthy (new) | buffer (new) |
|---|---|---|---|---|---|---|---|
| extend_before | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 | — | — |
| extend | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 | 0.008 | 0.339 |
| reset | 0.042 | 0.509 | 0.508 | 0.353 | 0.361 | 0.008 | 0.229 |
| reset_full | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 | 0.008 | 0.339 |
| separate | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 | 0.008 | 0.229 |
| fixed | 0.068 | 0.510 | 0.503 | 0.443 | 0.507 | 0.008 | 0.310 |
| greedy | 0.059 | 0.528 | 0.484 | 0.436 | 0.506 | 0.008 | 0.308 |
| plan | 0.063 | 0.528 | 0.486 | 0.437 | 0.507 | 0.008 | 0.308 |
| random | 0.133 | 0.525 | 0.483 | 0.441 | 0.505 | 0.008 | 0.310 |
| value_scratch (Q) | 0.176 | 0.849 | 0.464 | 0.372 | 0.507 | 0.008 | 0.296 |
| oracle (marked ceiling) | 0.259 | 0.998 | 0.993 | 0.576 | 0.509 | 0.008 | 0.340 |

Retention/interference of old knowledge: for every one of the 10 worlds and 5 old weights
(50 policy checks), the extended old-weight GPI policy is byte-identical to the pre-extension
policy (50/50); all 150 matched world-seed-weight score checks have `max_score_diff = 0.0`.
`extend_before` and `extend` scores match exactly on all old weights. On new weights:
`healthy` is structurally floor-like (0.008333 = 1/120 for every arm and oracle because only
`both_healthy` is weighted and both post-decay levels cannot stay `>= 2` after tick 0), so it is
non-discriminating; pure `need0_healthy`/`need1_healthy` weights were not registered here.
`buffer` has oracle 0.339778 (below 1), extend 0.339333 (within 0.0005 of oracle), plan
0.308333, reset 0.228833, separate 0.228833, value_scratch 0.295833. Extend-minus-control
gaps (`inconclusive` when |gap| < 0.2):

| weight | extend - plan | inconclusive | extend - Q | inconclusive | extend - reset | inconclusive | extend - separate | inconclusive |
|---|---|---|---|---|---|---|---|---|
| alive | +0.196 | yes | +0.083 | yes | +0.217 | no | 0.000 | yes |
| need0 | +0.470 | no | +0.148 | yes | +0.488 | no | 0.000 | yes |
| need1 | +0.508 | no | +0.529 | no | +0.486 | no | 0.000 | yes |
| mix | +0.139 | yes | +0.204 | no | +0.223 | no | 0.000 | yes |
| even | +0.002 | yes | +0.002 | yes | +0.147 | yes | 0.000 | yes |
| healthy | 0.000 | yes | 0.000 | yes | 0.000 | yes | 0.000 | yes |
| buffer | +0.031 | yes | +0.044 | yes | +0.110 | yes | +0.110 | yes |

Per-seed means over worlds (rollout seeds 0, 1, 2; all shown arms are deterministic here and
repeat; per-seed rows for every arm, including `random`, are in JSON):

| weight / arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| mix / extend | 0.575952 | 0.575952 | 0.575952 |
| mix / plan | 0.437381 | 0.437381 | 0.437381 |
| mix / reset | 0.353452 | 0.353452 | 0.353452 |
| mix / value_scratch | 0.372381 | 0.372381 | 0.372381 |
| buffer / extend | 0.339333 | 0.339333 | 0.339333 |
| buffer / separate | 0.228833 | 0.228833 | 0.228833 |
| buffer / reset | 0.228833 | 0.228833 | 0.228833 |
| buffer / plan | 0.308333 | 0.308333 | 0.308333 |
| healthy / all arms | 0.008333 | 0.008333 | 0.008333 |

Costs (medians; representative weight `buffer`, except `extend_before` which only has old
weights and uses `mix`; CPU columns are microseconds and are **not citable** because recorded
in a shared container environment; `state_bytes` is the JSON size of the SF tables;
`model_fit_cpu_us` is the initial shared model fit per world, `fit_cpu_us` is the extension
model fit for reset/separate/oracle; top-level `model_cpu_us` is the sum of initial model fits
over worlds; `peak_rss_kib` is the peak of a fresh process per arm on the full
10-world/3-rollout-seed run):

| arm | experiences | extension_exp | replays | updates | shared_updates | extension_updates | memory_cells | state_bytes | solve_cpu_us | extension_cpu_us | shared_cpu_us | model_fit_cpu_us | fit_cpu_us | act_cpu_us | peak_rss_kib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| extend_before | 96 | 0 | 0 | 4096 | 49152 | 0 | 53248 | 607871 | 28959 | 0 | 18878 | 4580 | 0 | 600 | 32344 |
| extend | 96 | 0 | 0 | 4096 | 98304 | 49152 | 102400 | 1101258 | 37801 | 28666 | 47603 | 4560 | 0 | 575 | 38668 |
| reset | 24 | 24 | 0 | 4096 | 98304 | 98304 | 102400 | 848354 | 38840 | 55978 | 55978 | 0 | 1438 | 566 | 45196 |
| reset_full | 120 | 24 | 96 | 4096 | 98304 | 98304 | 102400 | 1127997 | 39426 | 53842 | 53842 | 0 | 5382 | 590 | 45048 |
| separate | 120 | 24 | 0 | 4096 | 147456 | 98304 | 151552 | 1456225 | 38502 | 52392 | 74008 | 4734 | 1510 | 565 | 42184 |
| fixed | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4516 | 0 | 792 | 28844 |
| greedy | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4488 | 0 | 787 | 28592 |
| plan | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4479 | 0 | 1154 | 28956 |
| random | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4454 | 0 | 914 | 28496 |
| value_scratch (Q) | 3696 | 3600 | 0 | 3600 | 0 | 0 | 8192 | 0 | 22163 | 0 | 0 | 4495 | 0 | 582 | 28800 |
| oracle | 0 | 0 | 0 | 491520 | 0 | 0 | 491520 | 0 | 107593 | 0 | 0 | 0 | 0 | 604 | 28924 |

## What it shows and what it does not

- **Extending a feature dimension is append-only and lossless here.** Adding the three new
  feature columns left every old column untouched and every old-weight GPI policy byte-identical
  across all 10 worlds x 5 old weights (50/50 checks, max score difference 0.0), using 0 new
  interactions and 0 replays; extension cost is 49,152 new table-cell updates (half of a full
  6-dimension solve, 98,304), 102,400 cells / ~1.10 MB SF JSON versus 53,248 cells / ~0.61 MB
  before (1.9x cells, 1.8x bytes), and 38,668 KiB peak RSS versus 32,344 KiB before and
  28,956 KiB for `plan` in fresh processes. Extension solve CPU is lower than a full solve in
  these non-citable timings (~28.7k vs ~52k-56k us extension solve CPU), and the shared initial
  model fit is reported in `model_fit_cpu_us` (~4.5-4.7k us per world, also for extend), while
  `fit_cpu_us` is the extra reset/separate fit; timing is not a citable result.
- **Old knowledge is lost on reset without replay.** `reset` (24 extension pairs only) drops
  old weights by +0.217 (alive), +0.488 (need0), +0.486 (need1), +0.223 (mix) — all >=0.2 —
  and +0.147 on `even` (<0.2, inconclusive); its new `buffer` score is 0.229 vs extend 0.339
  (+0.110, below 0.2, inconclusive). `reset_full` (replaying 96 old + 24 new pairs) restores the
  extend scores on every weight but pays 120 experiences, 96 replays, a full 98,304-cell solve,
  ~5.4k us fit CPU and 45,048 KiB RSS. Thus the measured retention benefit is the absence of
  forgetting/relearning cost, not a >=0.2 score advantage on new weights.
- **Separate SF per set keeps old tables but transfers nothing to the new set.** For old weights
  `separate` equals `extend` exactly (retains old tables); for new weights it equals `reset`
  on the 24 new pairs only (buffer 0.229 vs extend 0.339, +0.110 <0.2 inconclusive; healthy
  floor-like). It stores both modules (151,552 cells, ~1.46 MB SF JSON, +48% cells / +32% bytes
  vs extend), doubles extension table updates (98,304 vs 49,152) and uses 42,184 KiB RSS.
- **Comparison with current strategies and Q-learning is inconclusive at 0.2 on the held-out
  new weight.** On `buffer`, extend is only +0.031 over `plan`, +0.044 over `value_scratch`
  and +0.029 over the best current strategy (`random` 0.310); on old `mix`, extend is +0.139
  over `plan` (inconclusive, matching the earlier pilot) and +0.204 over Q (clears 0.2).
  `healthy` is floor-like for everyone (oracle 0.0083), so it gives no evidence. On old sanity
  weights `need0`/`need1`, extend equals oracle and beats plan/Q by >=0.2 (alignment checks,
  not new-transfer evidence).
- **Save/resume after extension is compatible.** `lab/tests/test_skill_sf_extend.py` saves the
  extended state (model, plan cache, six-dimension tables, features, start/bits, weights) via
  `lab.skill_save` and checks exact state hash, tables, cache/model predictions, identical
  extended-weight rollout and refusal of a state without `sf_extend`; the new module does not
  modify `lab.skill_sf.py` or `lab.skill_save.py`.
- **Not shown:** learned feature discovery (new features are explicitly provided level
  indicators), a >=0.2 new-weight advantage over current `plan`/reset/separate/Q on a
  non-floor weight, a discriminating pure-new-feature weight (`healthy` is structurally capped
  at 1/120 by one refill per tick and weights only `both_healthy`; a clean weight on
  `need0_healthy`/`need1_healthy` or a varying new sensor/feature is the next test), changed
  dynamics/model staleness with extension, model-seed uncertainty, `test`, or a resident/world
  beyond the N1 toy task. Timings/RSS are reported as measurements and timings are not citable.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Shows append-only feature-column extension mechanically preserves all old SF columns and old-weight policies/scores exactly (50/50 policies, max score diff 0.0) with 0 extension experiences, and gives a near-oracle `buffer` policy and a diagnostic cost/state/RSS comparison against reset, full replay, separate SF, current strategies, Q and oracle. Does not show feature learning, a >=0.2 new-weight advantage (buffer vs plan +0.031, reset +0.110, Q +0.044, separate +0.110 all inconclusive), a discriminating pure-new weight (`healthy` is structurally capped at `1/120` because only `both_healthy` is weighted and both post-decay levels `>=2` occur only at tick 0), or an architecture selection. |
| 2-3 | No oracle in residents (`privileged` only on oracle); `test` refused in evaluate and CLI, including `--per-arm-rss`; features are provided observable indicators and counted as provided knowledge; no item-use rules/scripted survival policies. Controls include reset with extension budget only (knowledge loss), full-replay reset (recovery at cost), separate SF without transfer, current fixed/greedy/plan/random, Q from own 3600 transitions/weight, and marked true-rule oracle. |
| 4-5 | Same worlds/task/practice/action set/ticks/seed; costs separated (experiences, extension experiences, replays, updates, shared/extension table updates, cells, JSON bytes, model_fit/solve/extension/shared/fit/act CPU, per-arm RSS). Oracle below 1 for most weights (alive 0.259, mix 0.576, buffer 0.340); `healthy` is structurally floor-like (1/120, not evidence); extend is near oracle on buffer (0.3393 vs 0.3398, small residual) and on old weights. Deterministic fit; no model-seed spread; Q has larger interaction budget and `reset` intentionally has only 24 extension observations while `reset_full`/`separate` pay 120. |
| 6-7 | Held out: `val` worlds 0-9, old held-out `mix`/`even` and new `healthy`/`buffer`, rollout seeds 0-2; per-world/per-seed rows and summary medians/calibration in JSON; deterministic arms repeat across seeds (`random` only seed-dependent); no timeouts; all arms ran to horizon. |
| 8-9 | Lifelong single stream, no reset for `extend`; extension needs 0 new interactions/replays and keeps old state (1.9x cells/~1.10 MB SF JSON vs pre-extension, +9,712 KiB RSS vs plan, less than reset/full/separate 42,184-45,196 KiB). Unresolved: no non-floor new weight showing >=0.2 separation from plan/controls, and no new-dynamics branch. `healthy` is structurally floor `1/120` (both post-decay levels `>=2` only at tick 0; only `both_healthy` weighted), so pure `need0_healthy`/`need1_healthy` columns were not separately valued here. Next smallest test: pre-register a clean weight on `need0_healthy`/`need1_healthy` or a new observable sensor/feature that can vary (or unsaturated combined weight/harder level), and add a genuine model/dynamics change to separate column extension from model retention. |
