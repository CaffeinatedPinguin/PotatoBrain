# M1.5 meta-strategy screening: strategy transfer across qualitatively new families

`val` pilot, not citable; it draws no architecture or innate-budget decision. Code:
`lab.skill_meta`, tests `lab/tests/test_skill_meta.py`. Raw JSON stays in git-ignored
`lab/runs/meta-val.json`; command and manifest in
[the manifest](../results/skill/meta-val-manifest.txt).

## Design

**Question.** Does experience on earlier problem families speed up learning qualitatively new
families when the families share no items, rules or hidden solutions, but share a way of solving
(explicitly testing hypotheses, ordering exploration, counting evidence and adapting)? Fresh versus
experienced resident on the new families: time to first success, experiences to a successful
episode, and generalization to unseen problem instances.

**Difference from existing experiments.** U3 (`lab/skill_prior.py`,
`screening-u3-metalearning.md`) learns a pre-life prior over *rule structure* and re-tests families
with the same rule schema (S0 bit rules, common `condition = target +/- 1` relation); N1/I0/SF
experiments (`lab/skill_needs.py`, `lab/skill_i0.py`, `lab/skill_sf*.py`) test memory, planning,
needs or successor features on one world family. Here every train/val family has a different task
structure and fresh hidden mappings/actions per episode; no rule, item, transition or solution is
shared. Only a generic strategy library and its learned selection prior cross the family boundary.
The `knowledge` arm explicitly carries memorized consequences from train families to separate
knowledge transfer from strategy transfer.

**Literature actually read.**
- MAML (Finn, Abbeel, Levine 2017, [arXiv:1703.03400](https://arxiv.org/abs/1703.03400), abstract):
  meta-learning trains a model on a variety of learning tasks so a new task needs only a few
  gradient steps/samples; here the analogue is one learned prior over strategies, not a network.
- RL^2 (Duan et al. 2016, [arXiv:1611.02779](https://arxiv.org/abs/1611.02779), abstract): a slow
  learner encodes a fast RL algorithm in recurrent weights that sees observations, actions, rewards
  and retains state across episodes of unseen MDPs; tested on random bandits and finite MDPs.
- Wang et al. 2016 (Learning to reinforcement learn,
  [arXiv:1611.05763](https://arxiv.org/abs/1611.05763), abstract): deep meta-RL trains one RL
  algorithm whose recurrent dynamics implement a second learned RL procedure that exploits
  training-domain structure.
- Harlow 1949 learning sets (via the Harlow summary at
  [en.wikipedia.org/wiki/Harry_Harlow](https://en.wikipedia.org/wiki/Harry_Harlow), not the primary
  paper): "learning to learn" / "learning sets"; new problems resembling more previous problems
  are solved more suddenly after earlier trial-and-error.
- Bayesian program learning (Lake, Salakhutdinov, Tenenbaum 2015; via the Omniglot summary at
  [en.wikipedia.org/wiki/Omniglot](https://en.wikipedia.org/wiki/Omniglot) and the BPS overview at
  [en.wikipedia.org/wiki/Bayesian_program_synthesis](https://en.wikipedia.org/wiki/Bayesian_program_synthesis),
  not the primary paper): a Bayesian prior over programs shared across concepts; not used here as
  a mechanism because our scale is a tiny discrete strategy library, not program inference.

**One mechanism.** A count-based learned prior over five fixed, observation-only strategies
(`lab.skill_meta.STRATEGIES`): `random` actions; `cyclic` systematic exploration; `win_stay`
(win-stay/lose-shift); `count_greedy` (observation-keyed full-history empirical greedy with
optimistic untried actions); `recent_greedy` (same with a recent window of 8). Pre-life training
runs UCB over strategies on 3 train families, 16 episodes per family, 24 ticks/episode, seed 0 and
1. A `StrategyPrior` stores only 5 sums and 5 counts (80 payload bytes), no family rules, items or
hidden state. In val, `experienced` starts from these counts and all meta arms continue the same
UCB updates during val. `fresh` starts from zero. `reset` is the experienced-without-meta-transfer
control: it charges and records the same pre-life train experiences, updates, CPU and payload
bytes that `experienced` trained (`pre_life_*`, `prior_reset=True`), then discards the prior before
val (`prior_bytes=0`, `state_bytes=0`). Because this architecture has no lasting state other than
the prior, `reset` is mathematically identical in behaviour to `fresh`; it is a consistency check
and a pre-life accounting control, not a separate learner. `random` chooses a uniformly random
strategy each episode.

**Train families.** Constant observation `(0,0)`, 4 actions, 24 ticks, new hidden target per
episode: `fixed` (one target), `switch` (target changes once mid-episode), `noisy` (good action
rewards 1 with p=0.7). **Held-out val families (never trained on).** New structure: an observable
2-bit context `(0,0)` or `(1,0)` selects a distinct hidden action, `context` (stable mapping) and
`context_change` (one context's mapping changes mid-episode). Thus the low-level structure differs
qualitatively while the useful way of solving is the same generic hypothesis-testing/adaptation
strategy.

**Strong control and knowledge separation.** `memory` always runs `count_greedy` from an empty
within-episode table (our strong explicit-memory baseline, no meta-learning). `knowledge` runs the
same learner preloaded with observation-action consequence counts memorized during train episodes
(no strategy prior); `memory` vs `knowledge` isolates memorized consequences. `oracle` chooses the
true hidden action and is marked `ceiling=True` (evaluation only, never an agent).

**Pre-fixed criteria and metrics.** Per `(family, world, seed, arm)` row: `experiences` (timed
ticks), `replays` (0; no replay pass), `meta_updates` (strategy selection updates),
`value_updates` (strategy table updates), `first_success_experiences` (1-based tick of first
reward 1; unreached = `experiences + 1`), `episodes_to_threshold` (first episode with return >= 0.6;
unreached = `episodes + 1`), `experiences_to_threshold` (`episodes_to_threshold * ticks` when
reached; unreached = `(episodes + 1) * ticks + 1`, i.e. 601 for the default 24 episodes x 24 ticks),
`return_all` (mean episode return = generalization to unseen instances), `return_last4`,
`strategy_plays`, `knowledge_hits/facts/bytes`, `pre_life_experiences/updates/cpu_us/bytes`,
`prior_reset`, `prior_bytes/state_bytes`, `act_cpu_us`, `val_cpu_us`. Summary medians average seeds
per world (world is the sampling unit, n=worlds),
with min/max spread; 12 worlds x seeds 0,1 = 24 rows per cell. Primary strategy-transfer criterion
(pre-fixed before the run): median paired per-world relative reduction in
`experiences_to_threshold` for `experienced` vs `fresh` >= 0.25 AND shorter in >= 0.75 worlds. A
`return_all`/`return_last4` difference < 0.2 is reported as inconclusive for generalization;
material >= 0.2. Knowledge transfer is declared only if `knowledge` vs `memory` meets the same
experience criterion or a >= 0.2 return gain. Tasks must be non-saturated: oracle return 1.0,
while fresh and the strong baseline are below ceiling and the random arm is below them.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether a tiny count-based prior over generic strategies learned on three different task structures shortens learning on two never-seen structures, and whether any apparent gain is only memorized consequences. Cost: one small val run (12 worlds x 2 seeds x 7 arms x 2 families x 24 episodes x 24 ticks) plus tiny train; worth it because U3 tested only shared rule structure. |
| 1 | Result would support only that this strategy prior transfers across these synthetic families at this scale; it would not show general intelligence, MAML-like gradient meta-learning, or any architecture/budget choice. A negative result is valid. |
| 2 | No oracle in agents; all strategies see only observations and rewards; hidden targets/mappings are evaluator-only. `knowledge` overlaps observations in val (`(0,0)`) and reuses no hidden fields, exposing stale memorized facts. `random`, `memory` and `fresh` expose shortcuts. |
| 3 | Controls: `fresh` (same learner, uniform start), `reset` (charges/records the same pre-life train experiences/updates/CPU/bytes as experienced then discards the prior; behaviour equals fresh by construction because no other persistent state exists), `random` (uniform random strategy per episode), `memory` (strong observation-keyed explicit-memory baseline), `knowledge` (memorized consequences only), marked `oracle` ceiling. |
| 4 | Non-saturation: val good strategies cannot be perfect because within-episode exploration costs ticks; random/cyclic stay near chance; oracle is 1.0. Threshold 0.6 separates good episodes from chance and is reached only after selecting/using a suitable strategy. |
| 5 | Same val episodes, action set, horizons, observation stream and agent seeds across arms; pre-life train experiences, val experiences, meta/value updates, replay=0, CPU, payload bytes are reported separately; no tuning on test or val. |
| 6 | Held out: both val families are structurally unseen (observable context and context change), plus new hidden mappings and new worlds; only `val` is run, `test` is refused by evaluate and CLI. |
| 7 | Per-world/per-seed rows and world-averaged paired spreads are in JSON; no timeouts expected; failures would be reported not dropped. Seed 0/1 are model seeds, worlds are the sampling unit. |
| 8 | Relates to a lifelong resident only via 80-byte persistent strategy statistics vs value table; no episode reset of strategy stats in meta arms; reset records/discards the 80-byte prior and its pre-life 1,152 experiences/48 updates; cost compared with memory/knowledge payload and CPU. |
| 9 | Next smallest test if inconclusive: cross-family matrix with a family-specific best strategy and different strategy capacities, or a richer strategy library; no stop reason claimed before this pilot is read. |

## Results on `val` (run 2026-12-15, round 2)

Ran in `python:3.13.18-slim` (Python 3.13.18) with commit
`1d0d188c73b03966b244d9019fa05f7c07ccb610`, dirty yes, via the CLI-equivalent call
`python -m lab.skill_meta --split val --worlds 12 --seeds 0,1 --train-episodes 16 --val-episodes 24 --ticks 24 --commit 1d0d188c73b03966b244d9019fa05f7c07ccb610 --dirty yes --image python:3.13.18-slim --out lab/runs/meta-val.json`
(the gate shell runs in a read-only container, so the raw 339,840-byte JSON was read from the
temporary output file; sha256 `8420f21dbe5b5e8a7b67158faf98e592c0974fa9c7749c23e51660c2d13233ec`,
336 rows). Timings are process CPU inside the test gate and are not citable. Whole-process peak
RSS 99,680 KiB (includes the test runner), evaluate CPU 1,520,930 us; per-row act CPU medians are
1,519-2,167 us and val CPU 4,223-5,212 us. Every row has `experiences=576`, `replays=0`; meta arms
have `meta_updates=24`; memory/knowledge have `value_updates=576`, meta_updates 0; `fresh` has all
pre-life fields 0, `experienced`/`reset` record `pre_life_experiences=1152`,
`pre_life_updates=48`, `pre_life_bytes=80`, `pre_life_cpu_us` median 4,486.3 us (reset has
`prior_bytes=0`, `state_bytes=0`, `prior_reset=True`; experienced carries 80 prior bytes), and
`knowledge` records `pre_life_experiences/updates=1152/1152`, 64 bytes, CPU median 5,179.9 us.
Training (per seed, train only): 48 episodes, 1,152 experiences, 48 updates, `replays=0`, 80 prior
bytes; seed 0 means count_greedy .667, recent_greedy .653, win_stay .757, cyclic/random .229,
4,485.9 us; seed 1 count_greedy .632, recent_greedy .667, win_stay .758, random .167, cyclic .229,
4,486.6 us. Consequence store training: 1,152 experiences/updates, 1,152 facts, 64 payload bytes,
5,175.5/5,184.4 us. The prior thus favours `win_stay` and the two greedy strategies and suppresses
cyclic/random.

Summary (world averaged over seeds 0 and 1, n=12 worlds; medians unless noted; `exp` is
`experiences_to_threshold`, range in parentheses; `first` is `first_success_experiences`;
`return` is `return_all`, `last4` is `return_last4`):

| family | arm | exp (range) | ep | first | return / last4 [range] | meta/value upd | hits/state B | pre-life exp/upd/prior/state B | act/val CPU us | share |
|---|---|---|---|---|---|---|---|---|---|---|
| context | fresh | 48 (24-72) | 2.0 | 4.0 | .575 / .589 [.553-.595] | 24/360 | 0/0 | 0/0/0/0 | 1897/4872 | 1.000 |
| context | experienced | 36 (36-36) | 1.5 | 2.75 | .632 / .646 [.625-.641] | 24/420 | 0/80 | 1152/48/80/80 | 2005/4929 | 1.000 |
| context | reset | 48 (24-72) | 2.0 | 4.0 | .575 / .589 [.553-.595] | 24/360 | 0/0 | 1152/48/0/0 | 1866/4726 | 1.000 |
| context | random | 60 (24-84) | 2.5 | 3.25 | .499 / .490 [.430-.516] | 0/264 | 0/0 | 0/0/0/0 | 1638/4291 | 1.000 |
| context | memory | 24 (24-24) | 1.0 | 3.0 | .750 / .750 [.750-.750] | 0/576 | 0/0 | 0/0/0/0 | 2156/4937 | 1.000 |
| context | knowledge | 72 (48-312) | 3.0 | 4.75 | .517 / .542 [.396-.628] | 0/576 | 286.5/64 | 1152/1152/0/64 | 2167/5160 | 1.000 |
| context | oracle | 24 (24-24) | 1.0 | 1.0 | 1.000 / 1.000 [1.000-1.000] | 0/0 | 0/0 | 0/0/0/0 | 0/1726 | 1.000 |
| context_change | fresh | 126 (36-528.5) | 5.25 | 2.75 | .413 / .378 [.371-.455] | 24/276 | 0/0 | 0/0/0/0 | 1656/4529 | 0.875 |
| context_change | experienced | 126 (48-216) | 5.25 | 3.0 | .435 / .445 [.406-.474] | 24/312 | 0/80 | 1152/48/80/80 | 1719/4639 | 1.000 |
| context_change | reset | 126 (36-528.5) | 5.25 | 2.75 | .413 / .378 [.371-.455] | 24/276 | 0/0 | 1152/48/0/0 | 1669/4551 | 0.875 |
| context_change | random | 126 (36-396.5) | 5.25 | 3.25 | .396 / .372 [.382-.420] | 0/216 | 0/0 | 0/0/0/0 | 1519/4223 | 0.958 |
| context_change | memory | 96 (24-384) | 4.0 | 3.0 | .492 / .469 [.451-.521] | 0/576 | 0/0 | 0/0/0/0 | 2163/5013 | 1.000 |
| context_change | knowledge | 96 (24-336) | 4.0 | 4.75 | .340 / .328 [.312-.467] | 0/576 | 284/64 | 1152/1152/0/64 | 2165/5212 | 1.000 |
| context_change | oracle | 24 (24-24) | 1.0 | 1.0 | 1.000 / 1.000 [1.000-1.000] | 0/0 | 0/0 | 0/0/0/0 | 0/1684 | 1.000 |

`hits/state B` is `knowledge_hits_median/state_bytes_median`; `share` is
`threshold_reached_share` (return >= 0.6). Per-row `knowledge_hits` ranged 262-299 on `context` and
262-315 on `context_change` (summary medians 286.5 and 284; state bytes 64), so that threshold is
relatively easy; returns still leave a clear oracle gap (best non-oracle .75 vs oracle 1.0, random
.40-.50). Unreached threshold rows use the exact sentinels `episodes+1=25` and
`(episodes+1)*24+1=601`.

Per-seed medians over worlds (full detail in JSON):

| family | arm | seed | first | exp | ep | return | last4 | meta/value | hits (range) | pre-life exp/upd |
|---|---|---|---|---|---|---|---|---|---|---|
| context | fresh | 0 | 4 | 48 | 2 | .576 | .599 | 24/360 | 0 | 0/0 |
| context | fresh | 1 | 3 | 24 | 1 | .571 | .620 | 24/360 | 0 | 0/0 |
| context | experienced | 0 | 2.5 | 24 | 1 | .633 | .615 | 24/432 | 0 | 1152/48 |
| context | experienced | 1 | 2.5 | 48 | 2 | .633 | .698 | 24/408 | 0 | 1152/48 |
| context | reset | 0 | 4 | 48 | 2 | .576 | .599 | 24/360 | 0 | 1152/48 |
| context | reset | 1 | 3 | 24 | 1 | .571 | .620 | 24/360 | 0 | 1152/48 |
| context | random | 0 | 3 | 60 | 2.5 | .482 | .505 | 0/252 | 0 | 0/0 |
| context | random | 1 | 3.5 | 24 | 1 | .484 | .495 | 0/228 | 0 | 0/0 |
| context | memory | 0 | 2.5 | 24 | 1 | .750 | .750 | 0/576 | 0 | 0/0 |
| context | memory | 1 | 3 | 24 | 1 | .750 | .750 | 0/576 | 0 | 0/0 |
| context | knowledge | 0 | 4.5 | 72 | 3 | .517 | .542 | 0/576 | 286.5 (262-299) | 1152/1152 |
| context | knowledge | 1 | 4 | 72 | 3 | .517 | .542 | 0/576 | 286.5 (262-299) | 1152/1152 |
| context | oracle | 0 | 1 | 24 | 1 | 1.000 | 1.000 | 0/0 | 0 | 0/0 |
| context | oracle | 1 | 1 | 24 | 1 | 1.000 | 1.000 | 0/0 | 0 | 0/0 |
| context_change | fresh | 0 | 2 | 120 | 5 | .426 | .385 | 24/276 | 0 | 0/0 |
| context_change | fresh | 1 | 4 | 132 | 5.5 | .411 | .365 | 24/264 | 0 | 0/0 |
| context_change | experienced | 0 | 2 | 132 | 5.5 | .444 | .458 | 24/312 | 0 | 1152/48 |
| context_change | experienced | 1 | 4 | 96 | 4 | .432 | .396 | 24/312 | 0 | 1152/48 |
| context_change | reset | 0 | 2 | 120 | 5 | .426 | .385 | 24/276 | 0 | 1152/48 |
| context_change | reset | 1 | 4 | 132 | 5.5 | .411 | .365 | 24/264 | 0 | 1152/48 |
| context_change | random | 0 | 2 | 120 | 5 | .407 | .349 | 0/228 | 0 | 0/0 |
| context_change | random | 1 | 4 | 108 | 4.5 | .402 | .385 | 0/240 | 0 | 0/0 |
| context_change | memory | 0 | 2 | 96 | 4 | .493 | .469 | 0/576 | 0 | 0/0 |
| context_change | memory | 1 | 3.5 | 96 | 4 | .492 | .469 | 0/576 | 0 | 0/0 |
| context_change | knowledge | 0 | 3.5 | 96 | 4 | .345 | .328 | 0/576 | 284 (262-315) | 1152/1152 |
| context_change | knowledge | 1 | 5 | 96 | 4 | .335 | .328 | 0/576 | 284 (262-315) | 1152/1152 |
| context_change | oracle | 0 | 1 | 24 | 1 | 1.000 | 1.000 | 0/0 | 0 | 0/0 |
| context_change | oracle | 1 | 1 | 24 | 1 | 1.000 | 1.000 | 0/0 | 0 | 0/0 |

Paired per-world (n=12) comparisons (median [min, max]):
- `context`, experienced vs fresh (and identically vs reset): relative `experiences_to_threshold`
  reduction +0.250 [-0.500, +0.500], shorter in 0.583 worlds; episodes difference -0.500
  [-1.500, +0.500]; first-success difference -1.000 [-2.500, +2.000] ticks; `return_all`
  difference +0.056 [+0.039, +0.079]; `return_last4` difference +0.047 [-0.068, +0.208].
  Pre-fixed material criterion: **false** (share 0.583 < 0.75; reduction exactly at 0.25). Return
  gain < 0.2 -> inconclusive.
- `context_change`, experienced vs fresh/reset: relative reduction -0.125 [-1.750, +0.783],
  shorter in 0.417 worlds; episodes difference +0.500 [-15.500, +3.500]; first-success difference
  -0.500 [-4.500, +6.500] ticks; `return_all` difference +0.026 [-0.002, +0.050]; `return_last4`
  +0.065 [-0.042, +0.156]. Criterion **false**; return gain < 0.2 -> inconclusive.
- `knowledge` vs `memory`: `context` relative reduction -2.000 [-12.000, -1.000], shorter 0.000
  worlds, episodes difference +2.000 [+1.000, +12.000], first-success difference +2.000
  [0.000, +12.500], `return_all` difference -0.233 [-0.354, -0.122], `return_last4` -0.208
  [-0.406, -0.052] (stale facts are materially worse); `context_change` relative reduction +0.192
  [-13.000, +0.812], shorter 0.500 worlds, episodes difference -0.500 [-13.000, +13.000],
  first-success difference +0.500 [-2.500, +17.000], `return_all` difference -0.135 [-0.179, -0.054],
  `return_last4` -0.151 [-0.281, +0.031]. Knowledge transfer criterion **false** on both; the stale
  store's per-row `knowledge_hits` ranged 262-299 (`context`) and 262-315 (`context_change`), summary
  medians 286.5 and 284, and hurt returns.

## What it shows and what it does not

- **No material strategy transfer in this pilot.** Pre-fixed criterion fails on both held-out
  families: `context` reduction exactly 0.250 but only 0.583 worlds shorter; `context_change`
  reduction -0.125 and 0.417 worlds shorter. `fresh` and `reset` are behaviourally identical by
  construction: reset charges/records the same pre-life train experiences/updates/CPU/bytes
  (1,152/48/4,486.3 us/80 B per row) then zeroes the only persistent state, so it is a consistency
  and accounting control, not a separate learner. First-success differences are -1.000 ticks
  (`context`) and -0.500 ticks (`context_change`) paired, both crossing zero; return differences
  (+0.056/+0.026) are < 0.2 and inconclusive, not positive evidence.
- **Strong baseline not beaten.** Fixed `memory` (`count_greedy`) gets .750/.492 returns and
  reaches threshold in 24/96 ticks, while experienced meta arms get .632/.435 and 36/126 ticks.
  Both meta arms are above random (.499/.396 returns), so they learn some strategy preference
  (experienced values: context count 208 + recent 212 = 73% of 576 plays vs fresh count 176 +
  recent 179 = 62%; cyclic+random only 68 vs 143), but the prior learned mostly `win_stay` (train
  mean .757), which is not the best way on contextual families. The task is not at ceiling (oracle
  1.0, memory .75/.49, random .50/.40; returns range), but the 0.6 success threshold is easy (most
  arms reach it) and fresh UCB tries all 5 strategies once, so within 24 episodes it catches up;
  the pilot is short.
- **Knowledge does not transfer and can mislead.** Train consequence store (64 bytes, 1,152 facts)
  has real observation overlap (per-row `knowledge_hits` 262-299 on `context`, 262-315 on
  `context_change`; summary medians 286.5/284); reusing it lowers `context` return by .233
  (pre-fixed >= 0.2 material in the negative direction) and `context_change` by .135 (< 0.2
  inconclusive). This confirms the strategy arm carries strategy statistics (80 bytes), not
  memorized consequences; it also shows stale facts are harmful across new hidden mappings.
- **Not shown:** generalization to other strategy libraries, longer lives, real-world tasks,
  gradient meta-learning, `test` results, or any budget/architecture decision. The strategy space
  is a hand-built 5-item library and the families are small synthetic bandit/context tasks; a
  negative result here refutes only this simple count prior at this scale.

## Research validity (after)

0-2 hold: prior and knowledge read train only; agents see observations/rewards only; oracle is
marked ceiling and returns 1.0; `knowledge` overlaps only public observation keys and is stale.
3-5: controls share worlds, episodes, seeds, action set and horizons; pre-life experiences/updates/
CPU/bytes separate from val and now recorded/charged for reset (`pre_life_*`, state zero) as well as
experienced/knowledge; 576 experiences and 0 replays per row; CPU and payload bytes reported;
timings non-citable inside gate. 6-7: both val families unseen, new mappings and worlds,
per-world/per-seed rows and paired spreads in JSON; no timeouts or dropped rows. 8-9: persistent
strategy state is 80 bytes per experienced arm (discarded by reset); reset behaviour equals fresh
by construction because no other persistent state exists, a noted control limitation rather than
an independent treatment; the pilot answers the small-scale question negatively/inconclusively
and does not justify a lifelong component. Next smallest test: one pre-registered held-out family
where the train-best strategy (`win_stay`) is explicitly harmful and only recency/context-aware
counting succeeds, longer episodes/budget and final-window return criterion; if the prior still
fails there, stop this strategy-prior direction and keep the strong `memory` baseline.
