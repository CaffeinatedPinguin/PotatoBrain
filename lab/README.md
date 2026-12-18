# Laboratory

`lab` is a small, deterministic harness for the M1 laboratory. Standard library only.

Results are never archived in the repository: a run is recorded by a manifest (commit, image, command,
seeds) under `docs/results/` and its JSON stays outside git.

## Run

```sh
python -m lab.run --agent scripted_memory --delay 5 --split val --episodes 100 --out lab/runs/run.json
```

`--agent` is `random`, `reactive` or `scripted_memory`; `--delay` is the number of distractor ticks
(`>= 0`); `--split` is `train`, `val` or `test`; `--episodes` is `>= 1`. Optional flags are
`--agent-seed`, `--experiment EXP-NNN`, `--commit`, `--dirty yes|no` and `--image`.

`--env` selects `e1` (default cue recall), `e2` (a visible symbol, only the tick-0 action counts),
`e2b` (a fresh symbol every tick and a hidden credited tick) or `e4` (a hidden rule that changes
without a signal). E2 and E2b allow only `random` and `reactive`; their `config.env` is `e2` or
`e2b`, while E1 keeps `cue_recall`. `--decisions N` (E2b only, `1..delay+1`) limits the hidden
credited tick to `N` ticks that can be rewarded, and `--first F` (E2b only, `0..delay`) moves that
window to start at tick `F`; neither changes the symbols or observations. They are recorded in
`config.decisions` and `config.first` when given.

E4 (`lab.e4.E4(change_rate, k=8)`) has 2500 ticks and constant observation `(0,)`; after tick 0
a hidden rule among 8 actions changes with probability `change_rate` to a different rule (it can
return). Every tick pays 1 for the current rule. `--change-rate` is required for E4 and `--delay`
is refused; `config.env` is `e4` and `config.k` is 8. E4 allows `random`, `adaptive` (win-stay,
lose-shift) and `frozen` (latches the first rewarded action); those two are refused elsewhere.
Accuracy is the fraction of rewarded ticks rather than episodes.

W7 (`training/e4_adaptation.py`) extends the E4/LAB-008 family with probabilistic consequences
(`p=0.8` matching-rule reward, seeded shared chance stream), reuses `lab.e4_protocol.scheduled_episode`
A -> B -> A blocks and compares trained-GRU `frozen`/`reset`/`plastic` arms with simple
`random`/`frozen`/`wsls`/`counter`/`window`/`overwrite` controls and a marked evaluator-only oracle;
state-vs-weight probes, per-seed rows and train calibration are reported in
[i1-w7.md](../docs/experiments/i1-w7.md) and [i1-w7-manifest.txt](../docs/results/i1-w7-manifest.txt);
`test` is refused by API and CLI.

A `test` run is accepted only with `--experiment EXP-NNN` (exactly this form), a matching
`docs/experiments/EXP-NNN-*.md` entry, known `--commit` and `--image`, and `--dirty no`. A refused
run exits non-zero and writes no output file.

## Environment and agents

`cue_recall(delay, k=4)` builds an episode from `(split, index)`. Its observation is an immutable
tuple of `k + 2` numbers: a `k`-value one-hot symbol, `is_cue` and `is_query`. The cue tick carries
the cue; the next `delay` ticks carry random distractors from a separate stream; the last tick has
an all-zero symbol and `is_query=1`. Only the query action counts, reward 1 when it names the cue.
Cue and distractor streams are derived with SHA-256 from the split and index, never from `hash()`.

An agent implements `reset()`, `act(observation) -> int` and `observe(reward, done)`. It sees only
observations and rewards, never the episode, its seed or the split. The controls are `random` (its
own seeded stream), `reactive` (the current observation only) and `scripted_memory` (stores the
symbol seen with `is_cue`).

`e2b(delay, k=4)` has `delay + 1` ticks, each with a new random symbol from its own stream; the
observation is the one-hot symbol plus `(0, 0)`. A separate seeded stream picks the significant tick
`tau` uniformly from the window `first..first+decisions-1` (or `first..delay` when `decisions` is
`None`), so overriding `tau` changes nothing else. Only the action from tick `tau` counts: reward 1
on the last tick when it names `symbols[tau]`.

## Grid environments and CLI

`lab.e3a` is a limited 17-cell view maze with a forced tour and then a budgeted query phase;
`lab.e3b` is a fully visible maze filtered to planning tasks. `random` works everywhere,
`memory`/`memoryless` are E3a-only and `planner`/`greedy` E3b-only.

```sh
python -m lab.grid_run --env e3a --agent memory --size 9 --split val --episodes 1000 \
  --out lab/runs/grid/e3a-memory-9.json
```

`--start N` selects the first episode (default 0), so a run covers `N .. N + episodes - 1`.

`lab/grid_matrix.sh` runs every allowed pair at sizes 5, 9 and 15 into `lab/runs/$NAME/`
(default `grid-<UTC>`) and writes `summary.md`. Variables: `SPLIT` (`val`), `START` (`0`),
`EPISODES` (`1000`), `RANDOM_SEEDS` (`0` to `9`, one random run per seed), `EXPERIMENT` and
`NAME`. A `test` run is refused, before anything is created, without an `EXP-NNN` entry, a clean
tree or a fresh results directory; it also needs a known commit, image and `--dirty no`.

`lab/grid_summary` prints one row per `(env, size, agent)`. With several `agent_seed` runs the
success, SPL and CPU columns are the median and `n` counts the seeds; `normalized` uses the median
`random` and reference. A directory with a repeated seed or manifests that disagree on split,
episodes, commit, image or experiment is refused.

## Memory family (G-1)

`mem.MemoryTask(pairs, delay, overwrites=0, keys=32, values=4, jitter=8, spread=8)` builds a key-value
episode: `0..jitter` distractors, `pairs` pairs with distinct keys, `overwrites` pairs that give an
already shown key a new value, `delay + U{0..spread}` distractors (the `spread` draw uses its own
stream), then one query tick. With `spread=0` the last pair sits a fixed number of ticks before the
question; with `spread>0` that position varies. The observation width is
fixed at `keys + values + 2` on every rung: one-hot key, one-hot value, `is_pair`, `is_query`.
Distractors look like pairs but carry `is_pair=0`. The query key is drawn uniformly from the
**stored pair keys**, never only from the overwritten ones, so one overwrite cannot reveal the answer
through recency; the reward is 1 only for the newest value of that key. `episode.rewritten` says
whether the query key was overwritten.

The controls in `mem_agents` see observations only: `RandomAgent(seed)`, `ReactiveAgent` (current
observation, 0 on a blank value), `LatchAutomaton` (one last pair), `SlotMemory(slots=4)` (explicit
memory, existing keys move to the newest slot and the oldest slot is evicted) and `FullStore` (every
pair; the best observer). `mem_eval.evaluate` returns the fraction of correctly answered episodes;
`mem_eval.evaluate_by_rewrite` returns `all`, `rewritten` and `kept` (effectiveness per group, `None`
for an empty group). All three functions refuse `test` unless `experiment="EXP-NNN"` names an
existing `docs/experiments/EXP-NNN-*.md` entry; tests pass `experiments_dir`.

`mem_eval.shortcut_table(task, split, episodes)` scores the trivial shortcuts below and returns
`random`, `reactive`, `first_pair`, `last_value`, `frequent_key`, `fixed_offset`, `latch`, `slot4`
and `full`. Every control is built with the task's `keys` and `values`. `fixed_offset` covers the
offsets `1 .. delay + spread + pairs + overwrites + 1` in one `val` pass, and reports the
`val`-selected offset on `split` (the maximum for `val`); selection never looks at `test`.

| Shortcut | What it uses | Works at | Reduced by |
|---|---|---|---|
| `reactive` | value in the current observation | never (the query value is blank) | — |
| `first_pair` | first pair value | `pairs=1` | `pairs>=4`: the query key is uniform over all keys |
| `last_value` | last pair value | `pairs=1` | `pairs>=4` |
| `frequent_key` | most written key | `pairs=1` | `pairs>=4` (and overwrites) |
| `fixed_offset` | value at a fixed tick | `spread=0`, `pairs=1` | `spread>0` |
| `latch` | last pair, keyed | `pairs=1` | `pairs>=4` |
| `slot4` | four explicit slots | `pairs<=4` | `pairs>=16` |
| `full` | every pair | always | — |

"Closed" means reduced, not removed: an agent that keeps one pair still answers `1/pairs` of the questions,
so its normalized score is about `1/pairs` (0.5 at two pairs, 0.25 at four). Read every rung against these
controls, not against the random agent.

At `pairs=1` the first/last/frequent controls score 1.0. That is a retention control point, not a
capacity test: with one pair every positional and single-pair shortcut still has the answer.

## Skill acquisition (S0/S1)

`lab.skill` is a world of 8-bit items with hidden one-bit rules; `lab.skill_agents`, `skill_model`
and `skill_tasks` hold the observation-only controls, the S1 feature model and the verified tasks.

```sh
DIRTY=unknown
if STATUS=$(git status --porcelain 2>/dev/null); then [ -z "$STATUS" ] && DIRTY=no || DIRTY=yes; fi
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_eval --split val --worlds 3 --tasks 32 --depths 2,4,8 \
  --practice 0,64,512 --agents random,greedy,table,history,model --seeds 0,1,2 \
  --commit "$(git rev-parse HEAD)" --dirty "$DIRTY" --image python:3.13.18-slim \
  --out lab/runs/skill.json
```

`results` has one row per `(depth, practice, seed, agent)` with `planner` and planner-only `nodes`
(`null` for `random`/`greedy`); `summary` holds the `solved_median` across seeds (per-seed rows are in
`results`), the `normalized` fraction over the `history` reference, `beats_reference` (`random` and
`history` excluded) and a `ceiling` flag when the reference is at 1.0; `cells_beaten` lists the
cells someone beat. Each row also has totals over its 30 worlds: `real_experiences`, `observe_cpu_us`
and `build_cpu_us` (learning), `act_cpu_us`, `nodes_total` and `decisions` (test actions), so a cell
cost can be read without the per-act means. `history` is a partial family reference (pinned-target
propagation, not a full permutation search); `model` gets object features, so `normalized` measures
recovery of that reference, not general intelligence, and can exceed 1.0 when the learner beats it.
`manifest` records `commit`, `dirty`, `image` and the Python version; `peak_rss_kib` covers the
whole process (measured after the task checks), and `cpu_us_per_act`/`cpu_us_per_observe` matter
only off a shared CI. `build_cpu_us` is one `prepare()` per world after practice: the feature model
builds its trees there, before the frozen copy and the per-task measurement, so the cost columns
exclude the build. `task_checks` reports the `chain_lengths` min/max over every shortest path,
the share of tasks with min chain equal to the depth, the share whose Hamming distance from start to
goal equals the depth, the share of tasks where every shortest path has a Hamming-increasing step
(`every_path_detours`), and the `random_walk_control` (seed from the
split, world and task position, so a task keeps its stream when `--tasks` or `--worlds` changes), `greedy_true` (oracle with the
hidden rules, not an agent) and `fixed_ops` controls. `test` is refused: no S0/S1 experiment is registered.

`--variant detour` selects the S2 variant (`lab.skill.detour_world`, `lab.skill_tasks.detour_tasks`,
depth 4..8): a unique forced chain flips a detour bit away from the goal and restores it at the end.
The old `world` and generator are unchanged; one bit is targeted twice, so `history`'s
pairwise-target prior does not hold there, `normalized` is not a ranking, and `beats_reference`
(`null`) and `cells_beaten` (`[]`) are not computed for it.

`--variant composition` selects the S3 variant (`lab.skill.composition_world`,
`lab.skill_tasks.composition_tasks`): two independent depth-4 detour gadgets on disjoint bits, so
depth 4 is a one-chain task and depth 8 a two-chain task. `composition_practice` removes the four
states with both gadgets ready, so a two-chain task never appears in practice. Each detour bit is
targeted twice, so `history`'s prior fails here too and `normalized` is not a ranking.

`--variant open` keeps the composition world and practice but pre-applies the detour step to every
start (`composition_open_tasks`): depth 3 is one chain and depth 6 both, and every shortest path has
no Hamming-increasing step. `oneshot` (`OneStepAgent`) is the same `FeatureModelAgent` without
search: it takes the operation whose predicted result is closest to the goal in Hamming distance (an
unknown prediction is no change), breaks ties with its seed and expands no nodes. A test checks that
`model` and `oneshot` hold the same model state after the same practice.

`--frozen yes` deep-copies the agent after practice for every task and never observes during the test:
`solved` and the planner cost (`plan_nodes_solved`/`_unsolved`, `plan_cpu_us_solved`/`_unsolved`, mean
per task) then describe the frozen check, while `solved_learning` and `solved_learning_median` come
from a separate pass that observes during the test. The default `no` keeps the old behaviour: S0/S1
learned during the test, and their published numbers include that.

## Behavioural material abstraction (ab1/ab2/ab3)
`lab.skill_abstraction` learns hidden material classes from 2-bit probe reactions and a need -> signature map, with controls `prototypes`, `no_prototypes`, `appearance_memory`, `no_transfer`, `random_grouping` and a marked provided `ceiling`; `test` is refused. ab2 adds per-probe missing (`-1`) and flipped reactions (`--noise`, `--dropout`), fresh unknown appearances in a new 1-target/3-complement-decoy application, and new experiences to a 3-success threshold versus `fresh` and no-abstraction controls (`--protocol ab2`). ab3 (`--protocol ab3`) changes the application relation to choose the complement of the discovery need material on two globally fresh objects with public one-use probe costs and availability, reusing the `e5a_voi` belief/VOI functions and reliability estimator, with controls `fresh`, `no_abstraction`, `appearance_memory`, `heuristic` and marked provided `ceiling`. See [screening-abstraction.md](../docs/experiments/screening-abstraction.md) (ab1, ab2 and ab3 sections) and the manifests [abstraction2-val-manifest.txt](../docs/results/skill/abstraction2-val-manifest.txt), [abstraction3-val-manifest.txt](../docs/results/skill/abstraction3-val-manifest.txt).

## Needs screening (N1)

`lab.skill_needs` puts two decaying needs on the S0 world: each is a bit condition, refilled by
leaving and re-reaching it. `--practice` builds one frozen feature model shared by all policies;
`fixed` (A/B rotation, switches only after the selected refill), `greedy` (lower level), `plan`
(smallest level minus plan length, level fallback when no plan) and `random` differ only in the chosen
need; `oracle` plans with the true rules. The report is JSON; `test` is refused. See
[screening-n1-needs.md](../docs/experiments/screening-n1-needs.md).

## I0 screening (one stream)
`lab.skill_i0` runs one stream (learning, tasks, A -> B -> A, fixed needs); variants
`i0_context`, `i0_overwrite`, `random`, `ceiling` (true rules, evaluation only). A live plan/search
is invalidated when an observation contradicts stored knowledge, switches context, or changes the
model prediction of a remaining plan step (`invalidations` total plus `invalidation_causes` with
`contradiction`, `context`, `predictions`, only for live plan/search; a first new pair that leaves
plan predictions unchanged does not count). Plans store predicted transitions in
`Thinker.plan_predictions`, and their verification is charged as `nodes_verify` to the same
per-tick budget (deferred to the next tick when full; `nodes_verify_max`, `cpu_verify_us_*`,
included in `nodes_max_per_tick`). `Searcher` records predictions and supports `changed()`,
bounded cursor `verify(limit)` and `verify_slice(budget)` for item searches (`bit=None`) as well
as refill searches; `Thinker.decide` and `PlanCache.path` charge checked predictions to their
tick node budget and report verification, needs verifies are included in `nodes_needs` and
`nodes_verify` without double counting, an unfinished Thinker item search restarts when checked
predictions change, and I0 reserves one node on resumed searches for observation verification
(invalidating on changed predictions or conservatively when the budget cannot check the tree).
Pre-p114 saves default the new fields and resume identically. One shared node budget per tick
covers the Thinker direct, resumed and new planning paths, prediction verification, and needs;
`refill_plan(predict, item, bit, limit=PLAN_NODES)` and
`PlanCache.path(self, item, position, limit=None)` reuse the same `Searcher` BFS (with refill
states `(item, left)` and bit goal) so node limits and resuming share one mechanism while the
no-limit behaviour is unchanged. A limited call stores an unfinished search in
`PlanCache.pending`; if its recorded predictions change, the partial tree and cache are
discarded and recomputed from the root under the new predictions. The selected need is planned
first; if deferred, the item is kept and the same search resumes next tick without starving the
other need (deferral counted as `deferred` in needs / summary `needs_deferred` and
`NeedsState.deferred` in saves). Rows/summary report
per-path CPU mean/max and node counts (`cpu_{direct,resumed,new,needs}_us_*`, `nodes_*`,
`nodes_max_per_tick`; unplanned `random` has zeros on the Thinker paths, while `needs` planning is
still measured). It also reports per-phase lived/delivered/updates/predictions and CPU
(`accounting`). See [screening-i0.md](../docs/experiments/screening-i0.md).

## I0-R screening (what is lost)
`lab.skill_i0r` composes I0 to check the pair-replay/practice-prefix confounds, cross dynamics
with disjoint/overlapping later pairs, trace learning curves for fresh vs after-life agents,
measure retention before/after B with an A->A->A control, and clean stale exact entries on an
isolated copy. See [screening-i0r.md](../docs/experiments/screening-i0r.md).

## Long cognitive life (LL1/LL2)
`lab.long_life` runs one uninterrupted `I0Agent` (`ContextAgent` or `ModelAgent` control) across
alternating `val` worlds A, changed B and detour for many ticks, with a shared 32-pair warm-up,
checkpoints every N ticks measuring current-context held-task access from earlier phases,
early-pair interference, further learning vs a fresh same-seed twin on a never-lived world,
memory/state bytes and per-tick CPU mean/p99/max; a marked evaluator-only diagnostic reads each
stored context to separate storage from access. Variants are `context`, `overwrite` and `idle`
(same ticks and phase/task schedule, no new observations after the shared warm-up: time
control); the true-rules ceiling is marked privileged and `test` is refused. `continuity` saves mid-life with
`lab.skill_save` and compares actions and full `state_hash` against the uninterrupted run.
LL2 adds variant `latent` (existing `lab.skill_latent.LatentCauseAgent` via a thin adapter:
bounded causes, no log/replay), one-factor controls `context_noverify` (prediction verification
off), `context_noplan` (existing one-step `lab.skill_agents._one_step` instead of Thinker search)
and `context_shared` (evaluator-scheduled dense shared experience stream), plus `--diagnostics`:
privileged evaluator probes for state facts vs access, self-directed recovery (family B),
below-ceiling hard further learning (`target_world(changed=8)`, fixed fresh/ceiling, registered
`HARD_BUDGET=32`) and stale-entry cleanup interference; memory reports uniform
`persistent_bytes` (model only) and `planning_bytes` (temporary Thinker/search/plan state)
separately while keeping legacy `state_bytes`/`model_bytes`; `--jobs N` parallelises independent
worlds with standard-library ProcessPoolExecutor (timings in parallel gates not citable).
See [screening-long-life.md](../docs/experiments/screening-long-life.md),
[long-life-val-manifest.txt](../docs/results/skill/long-life-val-manifest.txt),
[long-life2-val-manifest.txt](../docs/results/skill/long-life2-val-manifest.txt) and
[long-life3-val-manifest.txt](../docs/results/skill/long-life3-val-manifest.txt).
LL3 (`--ll3`/`--ll3-calibrate`, `lab.long_life.evaluate_ll3`/`calibrate_ll3`) adds: source life in
the plain skill family; `train`-only difficulty calibration of target experience budget
(registered mean fresh held-rate criterion in [0.2,0.8], 8 worlds; selected B=48); on `val` the
structurally different `composition_world` target family (depth-6 two-gadget open target life
tasks, depth-8 both-gadget held tasks); self-acquired main target experiences (exactly B=48) and
delivered diagnostic controls all with identical B=48 (yoked exact sequence, diverse random
practice, repeat 4 pairs, privileged coverage of true held-path pairs, fresh-zero); privileged
four-cause probes (old-fact interference with `_clean_stale`, best/active context retrieval,
path-prediction vs planner/no-plan/large-budget planning, coverage and extra balanced practice);
and reuse of `skill_options.learn_options`/`_verify_reachable`/`plan_with_options` on the resident
model for selective update after one evaluator-only gadget rule change (8-bit items padded to the
existing 16-bit API). World-parallel `--jobs`. `test` and `train` are refused by the val evaluator
(calibration refuses val/test); LL3 results are in the LL3 sections of
[screening-long-life.md](../docs/experiments/screening-long-life.md).
`lab.i1_w9` is the W9 long-life plasticity screen (`val` only, `test` refused by API and CLI;
train-only budget calibration): one uninterrupted LL resident (`context`, `overwrite`, `latent`)
runs to 10 000 ticks with isolated copies at 1000/4000/10000 prior lengths; an identical-stream
fresh twin and experienced copy learn the unrelated `changed=8` depth-4 task (8 tasks, 96
pairs, frozen budget 32 selected on train) with separate marked copy probes for old-entry
conflict cleanup (`_clean_stale`), latent capacity expansion (4 -> 12), stored facts, old A
retention, evictions, model/state bytes and CPU; `render_report`/`render_manifest` render tables
from JSON; marked true-rule ceiling only. Results and calibration saturation are in
[i1-w9.md](../docs/experiments/i1-w9.md) and
[i1-w9-manifest.txt](../docs/results/i1-w9-manifest.txt).
## I1 integrated life protocol (stages 1-3)
## I1 integrated life protocol (stages 1-3 and I1b)
`lab.i1_env` defines the controlled I1 family: an unknown hidden-rule transition world plus a
hidden-property probe world (2 objects, 4 channels, public costs, hidden reliabilities), skill A
transition tasks, skill B episodes, partial rule change (`CHANGED=2`), a new detour family,
composite task C requiring object choice and transition planning (conjunction), and the I1b
interaction family `interaction_tasks`/`InteractionSession`: one public transition task plus a
public `post_op` applied after its goal, whose actual A outcome decides whether B's hidden object
is chosen or flipped (balanced hidden and flip, public goal/post_op, no hidden object in
observations). Stage-2, conjunction and interaction tasks use disjoint deterministic slices.
`lab.i1_life` runs one `Resident` object without reset using existing components
(`skill_i0.I0Agent`, `skill_belief.TrackedContext`/`ModelAgent`,
`e5a_voi.LearnedVoiAgent`/`NeverAgent`/`AlwaysAgent`/`ThresholdAgent`/`CheapestOnceAgent`/
`ScriptedVoiAgent`/`PrivilegedVoiAgent`). The registered stages 1-3 CLI keeps variants
`resident`, `overwrite`, `scratch`, `no_voi`, `always`, `threshold`, `cheapest_once`, marked
`scripted`, `random` and marked `ceiling` and renders `render_report` (see
[i1-protocol.md](../docs/experiments/i1-protocol.md), manifest
[i1-val-manifest.txt](../docs/results/i1-val-manifest.txt)). The I1b suite
(`--suite i1b`, variants `delivered` control, `self` with its `SelfAcquirer` observed-memory
component and source-counted own/delivered counters, `random`, marked `ceiling`) adds a frozen
stage-4 probe (`learn=False`) of C-conjunction and C-interaction in the same resident with fresh
per-family controls `a_only`, `b_only`, `both_independent` (natural B choice + standalone A plan),
`scratch` planning from zero and marked `ceiling`, full per-policy counters (ticks, transitions,
predictions, updates, replays, nodes, finished/abandoned/timeouts, CPU) and final transition/VOI
memory; `render_report_i1b` renders tables from the JSON. The ablation interface
`Resident(..., components=...)`/`resolve_components`/`--components` toggles `context` and `voi`
(including the stage-3 fresh agent); `sf`, `latent_cause` and `discovered_skills` are reserved
and not attached yet. Stages 5-6 stay registered in the protocol and are not run. Both CLI modes
refuse `test`. CLI:
`python -m lab.i1_life --split val --worlds 5 --seeds 0,1,2 --out lab/runs/i1-val.json`
or `python -m lab.i1_life --suite i1b --split val --worlds 5 --seeds 0,1,2 --out lab/runs/i1b-val.json`;
manifest `docs/results/i1b-val-manifest.txt`.

## Performance and cost of a resident life (pf1)
`lab.perf_life` is a `val`-only cost protocol (no algorithm changes, no oracle): it runs one
resident life with existing `lab.long_life` I0 (`i0`), `lab.skill_sf_i0` I0+SF (`i0_sf`, when
available) and `lab.i1_life` stages 1-3 (`i1`, when available), in isolated worker processes for
real `/proc` RSS, and writes JSON with CPU per tick mean/p95/p99/max, process RSS current/peak,
saved state bytes on disk, wall throughput, population scaling 1/4/16 in one process (total and
per-resident RAM/time), counter fields (experiences, replays, updates, predictions separately),
hardware from `/proc/cpuinfo` and `/proc/meminfo`, and manifest (Python, image, commit/dirty,
machine label). `python -m lab.perf_life --split val --configs i0,i0_sf,i1 --ticks 2000
--seeds 0,1,2 --populations 1,4,16 --machine NAME --commit ... --dirty ... --image ...
--out lab/runs/perf-life.json`; `render_comparison(reports)` prints the machine x configuration
table. Manifest records `/proc/loadavg` before/after the run. `test` (and `train`) is refused;
timings from a shared host are not citable; the quiet-host dev-container reference is in the
experiment doc (still not representative of Wyse). See
[perf-life.md](../docs/experiments/perf-life.md) and
[perf-life-ref-manifest.txt](../docs/results/perf-life-ref-manifest.txt).

pf2 extends the same `val` cost protocol without changing earlier results: `i0_sf` now runs the
full updated SF resident (`SFI0Agent` with `BudgetSFJob` over the `TrackedContext` context cache,
at least 6000 ticks so prep/solve/GPI complete and the SF policy is used), `i1` runs all stages
1-6 through the existing `i1_life` stage functions on one `Resident` (fixed stage life length),
`perf_life.evaluate` records `/proc/loadavg` and `/proc/uptime` before/after plus hardware in the
manifest, measures a world-only tick (`skill.World.apply`), and adds `world_cost`/`world_costs`
and `render_world_costs(report)`: `cpu_s_per_clock_s(N) = tick_rate * (N * c_res + c_world)`,
one-core/all-core percentages from the measured logical cores, and explicit 40 %/50 % resident
fit formulas and assumptions. `--tick-rate` sets the world clock rate (default 10 Hz); state
save covers the partial/full SF budget job. See the pf2 section of
[perf-life.md](../docs/experiments/perf-life.md) and
[perf-life-ref2-manifest.txt](../docs/results/perf-life-ref2-manifest.txt).

pf3 extends the same `val` cost protocol without changing earlier results or algorithms: adds
the actual integrated I1d configuration (`i1d`, per-cause SF `_SFManager`, gap VOI and skills
through the existing I1d stage functions), makes `i0_sf` re-observe practice pairs in a changed
world mid-life so model updates, SF invalidation/update nodes and a refreshed budget job are
measured during life, separates real simulated ticks, timing samples and internal operations,
reports real process CPU with the non-sample difference, state save CPU/wall/bytes, p99/max and
RSS, runs population scaling in one shared tick loop (outer tick, inner residents) with
per-resident state save, and marks the single `World.apply` world term as a lower bound (not
full world cost) with explicit 30-40 % mean / 50 % hard whole-simulation limits relative to
declared logical cores (hardware-relative assumptions; P1-P6 proposals). A single-transition
world term is not a full future world cost. The pf3 r2 follow-up (same file) separates process,
resident-only and sample CPU columns, makes `world_cost` use resident-only CPU per real simulated
tick (not sample count/sample mean), adds a sample-count != tick-count regression test, and
flags I1d (and other non-scaling configs) multi-resident shared-tick population as not measured
rather than extrapolating it from I0; r1 numbers remain historical. The pf3 r3 follow-up wraps `resident.sf` (`_SFManager
_prune/bundle`) in the I1d resident-only timer (`sf_cpu_ms`), reruns only touched i1d `val`
rows and corrects its resident CPU/fits (r2 i1d values kept historical; r3 was measured under
extreme host load and is non-citable). See the pf3 r3 follow-up in
[perf-life.md](../docs/experiments/perf-life.md) and
[perf-life-i1d-manifest.txt](../docs/results/perf-life-i1d-manifest.txt).

pf4 measures the actual I1d population N=1,4,16 in one really shared outer tick loop (no
sequential whole-life replay, no I1d extrapolation from I0), separates organism, world,
diagnostics, save/restore and whole-process CPU, reports state save/restore bytes+time,
memory/RSS and load peaks, and adds 1x/2x/4x uninterrupted-life state-growth checkpoints for one
resident. `--scale-config i1d` selects the shared population config; the owner's Docker command,
result format and machine x configuration table are in the pf4 section of
[perf-life.md](../docs/experiments/perf-life.md); per-seed manifest is
[perf-life-population-manifest.txt](../docs/results/perf-life-population-manifest.txt). Timings
from a shared host are not citable and not a Wyse 5070 proof; `test` is refused. The r2 follow-up
routes `skill_i0._needs_phase` ticks through the same shared tick proxy/clock as `i1_life` and
reports `population_cost_load.categories.process` from real whole-process CPU with `shared_loop`
reported separately (r1 numbers kept historical in [perf-life.md](../docs/experiments/perf-life.md)).
The merge of #168 and #176 keeps both updates: I1d `resident_cpu_ms` includes the resident SF
manager (`sf_cpu_ms`/`sf_cpu_ns`), the injected shared-tick clock reaches both component groups and
rows keep `sf_cpu_ms` plus `run_cpu_ms`/`organism_cpu_ms`/`world_cpu_ms`/`diagnostics_cpu_ms`; the
merged reference rerun and the separate Wyse placeholder/command are in the new sections of
[perf-life.md](../docs/experiments/perf-life.md) and
[perf-life-merge-manifest.txt](../docs/results/perf-life-merge-manifest.txt).

The I1c continuation suite (`--suite i1c`, `lab.i1_life.evaluate_i1c`/`render_report_i1c`) runs one
self-acquired `Resident` through stages 1-6: unchanged frozen stage 4, stage 5 partial `CHANGED=2`
adaptation (`target_tasks`, unchanged/changed held-out probes, recovery experiences, fresh control
with the same observations, marked changed-rule ceiling) and stage 6 new detour problem with
self-chosen new experiences, frozen evaluation at 16/32/64, fresh/scratch/marked new-world ceiling
controls and old-world retention. Stepwise component variants are `base` (ModelAgent + planner),
`base_voi` (+LearnedVoiAgent), `base_voi_latent` (+LatentCauseAgent from `lab/skill_latent.py`),
`base_voi_latent_consequence` (+ModelVoiAgent/ConsequenceModel from `lab/e5a_voi.py`), `belief`
(BeliefAgent control), `current` (TrackedContext + LearnedVoiAgent strong control), `random` and
marked `ceiling`. `resolve_components` attaches `context`, `belief`, `voi`, `consequence`,
`latent_cause`; `sf` (its `lab/skill_sf_i0.py` is absent) and `discovered_skills` remain reserved.
Each row reports stages, experiences/updates/predictions/own/delivered/replays separately,
whole-life CPU mean/p95/p99/max, state bytes, transition/VOI/latent memory and save/restore
continuity; `render_report_i1c` adds per-world ranges and the cumulative marginal table. See
[i1-continuation.md](../docs/experiments/i1-continuation.md) and manifest
[i1c-val-manifest.txt](../docs/results/i1c-val-manifest.txt). CLI:
`python -m lab.i1_life --suite i1c --split val --worlds 3 --seeds 0,1,2 --out lab/runs/i1c-val.json`;
`test` is refused.

The R2 continuation (`--suite i1r`, `evaluate_i1r`/`render_report_i1r`) adds (a) stage-4 interaction
self-discovery without the delivered mapping rule via a transparent public-reward `MappingLearner`
(`resident_discover`, hypotheses `inferred/xor_flip/const0/const1`) alongside the delivered-rule
integration control (marked demonstration only) and `both_independent`; (b) strong fresh-learning
controls `fresh_learning_delivered`/`fresh_learning_discover` (`learn=True` during C with fresh
transitions/VOI); (c) acquisition variants `self` (observed-frontier `SelfAcquirer`), `explore`
(uniform random) and `gap_voi` (knowledge-gap `e5a_voi._voi_gain` ranking of missing planning
transitions), all with shared transition memory (acquirers read the resident model, no copied
transition dictionary; `observe` no-op); and (d) stages 5-6 through the same `Resident` object.
CLI: `python -m lab.i1_life --suite i1r --split val --worlds 3 --seeds 0,1,2 --out lab/runs/i1r-val.json`;
`test` is refused. Results and before/after validity are in the R2 section of
[i1-continuation.md](../docs/experiments/i1-continuation.md).

The I1d integration suite (`--suite i1d`, `evaluate_i1d`/`render_report_i1d`) runs the existing
`Resident` through stages 1-6 with one shared latent-cause model (`LatentModel`), per-cause
versioned known-feature SF tables (`_SFManager("latent_sf")`), gap-directed VOI acquisition and
selective option learning from the same model's successful trajectories (`SkillI0Agent` reusing
`lab/skill_options.learn_options`/`plan_with_options`, `reverify_options` for selective
invalidation). Variants are `integrated`, `current` (strong control), ablations `no_sf`,
`no_skills`, `no_gap_voi`, marked `diagnostic_model` (correct model with limited planner, not an
agent) and marked `ceiling`. SF tables drive need-choice decisions inside the shared life with
counted SF vs fallback decisions; `SkillI0Agent` shares one node budget per tick between option
and I0 planning. Per-attempt JSON diagnostic failure labels cover stages 2, 4 interaction, 5 and 6
(after and fresh, with alternative-path check) and a correct-hypothesis -> plan -> execution ->
result table; strong fresh-learning controls are retained in stage 4. `--jobs N` runs independent
worlds in parallel (timings under parallel/shared load are not citable); `test` is refused. See
[i1-integration.md](../docs/experiments/i1-integration.md) and manifest
[i1d-val-manifest.txt](../docs/results/i1d-val-manifest.txt).

The I1e suite (`--suite i1e`, `evaluate_i1e`/`render_report_i1e`) continues the I1d integration
section as a new `val` pilot: the default `minimal` architecture (shared `LatentModel`,
`GapVoiAcquirer`, `LearnedVoiAgent`; SF and option learning off by default but kept as
`with_sf`/`with_skills` options), `no_gap_voi` and `current` ablations/strong control, marked
`diagnostic_model` and marked `ceiling`. It compares an experienced resident with a fresh
resident built by the same architecture/config/budget builder (`_i1e_resident(..., fresh=True)`,
architecture signatures stored per row) on interaction C, matched stage-5 observations and
stage-6 detour; replaces synchronous SF with the budgeted `_SFManager` path (`tick_budget=16`,
SF and fallback decisions counted separately, per-tick SF+plan nodes <= 16, no synchronous
calls); uses public `skill_options.selective_update` from a real task start and counts all
verification experiences in stage-5 and matched fresh totals; adds per-attempt knowledge/plan/
feedback fields (`knowledge_ok`, `plan_reached`, `feedback_observed`) to interaction-C
diagnostics. `--jobs N` runs independent worlds in parallel (timings under parallel/shared load
are not citable); `test` is refused. The r2 follow-up keeps before/after stage-5 checkpoints
around verification, counts verification actions/ticks in stage-5 accounting, adds a matched
no-skills control with the identical extra verification and detour observation streams (hash
checked by ordered SHA-256, mismatch raises), and regression tests for these mechanisms. Results
and before/after validity are in the I1e section of
[i1-integration.md](../docs/experiments/i1-integration.md) with manifest
[i1e-val-manifest.txt](../docs/results/i1e-val-manifest.txt).
`lab.i1_calibration` (CAL6) is the independent stage-6 detour difficulty calibration module:
`task_world(level, split, index)` and `tasks_for_level(level, split, index, count)` prepare
existing detour depths 4..8 and two-block composition levels, with `control4` exactly the
existing `new_problem_world`/`new_problem_tasks` regression control; harder detour levels keep
outside-practice tasks first and fill from all verified forced-chain pattern states when fewer
than `NEW_TASKS`. `calibrate` runs only on `train` (complete-level pooled fresh rate 0.3-0.8,
closest to 0.5 tie by level order; otherwise closest-to-0.5 `best` with `calibrated=false`),
`verify` only on `val`, and `screen` runs train calibration then frozen val verification with
`control4`; fresh uses the existing default `Resident` transition and `SelfAcquirer` with
`NEW_LEARN=64`, `scratch` is the zero-experience floor and the marked evaluation-only
`I0Agent(TrueRules)` oracle is the reachability ceiling. `render_report` renders tables from the
JSON; `test` is refused by API and CLI. See
[i1-calibration.md](../docs/experiments/i1-calibration.md) and manifest
[i1-calibration-manifest.txt](../docs/results/i1-calibration-manifest.txt).
`lab.i1_transfer_diag` is the NT1 negative-transfer diagnostic (`val` only, `test` refused): it
runs the existing minimal `current` resident through stages 1, 2, 5 and reproduces stage-6
self-acquisition (64 detour observations), then compares the experienced state with fresh
(same observations), fresh_zero floor, and deep-copy ablations `remove_old_conflicting`,
`zero_context`, `full_budget` (16 -> 256 nodes) and marked `diagnostic_model` (`TrueRules`,
same limited planner; diagnostic/privileged, not agent). It reports per-world/seed solved
rates, true-path prediction stats, before/after state and conflict counts, first acquisition
and frozen-task divergence ticks, paired cause gains/ranking, failure labels and separate
transition counters/CPU/state bytes; `--jobs N` parallelises worlds (shared-host timings not
citable) and `render_report_diag` renders all tables from the JSON. CLI:
`python -m lab.i1_transfer_diag --split val --worlds 5 --seeds 0,1,2 --jobs 2 --out
lab/runs/i1-transfer-diag-val.json`. See
[i1-transfer-diagnosis.md](../docs/experiments/i1-transfer-diagnosis.md) and manifest
[i1-transfer-diag-manifest.txt](../docs/results/i1-transfer-diag-manifest.txt).
`lab.i1_nt2` is the NT2 calibrated stage-6 negative-transfer diagnosis (`val` only, `test`
refused; thin runner/analysis over the existing I1e builders, cal6 frozen `detour6` level
and NT1 copy helpers): it runs the I1e `minimal`, `with_skills` and `minimal_extra` life
variants through stages 1, 2, 5 and calibrated stage 6 (64 `gap_voi` observations, chunks
16/32/64), measures before/after solved rates, recovery curve/experiences, earlier-skill
retention, wrong predictions/conflicts, planner/skill usage and separate
experiences/updates/predictions/replays/CPU/state, and compares deep-copy diagnostic
ablations `remove_old_conflicting` (privileged diagnostic/oracle), `zero_old_knowledge`,
marked `diagnostic_model` and marked `ceiling`; ordered SHA-256
task/verification/full/stage-6 streams and budgets are checked and mismatches raise.
Rows report required vs informational stream/budget flags per world-seed, organism CPU
separately from diagnostic-copy CPU, paired `vs_fresh`/`vs_minimal` differences per
world-seed with `floor`/`ceiling`/`other` strata; copy ablations replace only `agent.model`
and a serialization test verifies all other state is identical. `--jobs N` parallelises
worlds (shared-host timing not citable), `render_report` renders tables from the JSON and
`test` is refused by API and CLI. CLI: `python -m lab.i1_nt2 --split val --worlds 5 --seeds 0,1,2 --jobs 2 --level
detour6 --out lab/runs/i1-nt2-val.json`. See
[i1-nt2.md](../docs/experiments/i1-nt2.md) and manifest
[i1-nt2-manifest.txt](../docs/results/i1-nt2-manifest.txt).
`lab.i1_calibration_partial` (CAL7) is the new partial-credit task-family module (`train`
calibration and `val` verification; `test` refused): it diagnoses the unchanged `detour6`
all-or-nothing result structurally and per-task (`diagnose_detour6`: shared required path ops
and fired rules, all-or-nothing fraction and pairwise task agreement), and defines the
`partial` family from the existing `composition_world`: both depth-4 gadgets start ready at the
existing `_spare_items` starts outside composition practice, each task asks for one gadget's
forced chain, and `tasks_for_level(split, index, count=NEW_TASKS)` returns a balanced
gadget-alternating prefix. `task_world`/`tasks_for_level` are the simple NT3/RET1 interface;
`task_gadget` is evaluator-only. Fresh is the existing default `Resident` with 64 self-chosen
observations, `scratch` is the zero-experience floor and the marked evaluation-only
`I0Agent(TrueRules)` is the oracle ceiling. The registered train criterion (complete family,
reachable tasks, oracle 1.0, at least 25% world-seed rows with fresh strictly inside
(0.2,0.8), mean within-world task std >= 0.10) freezes the fixed parameters and is verified on
`val`; `render_report` renders tables from JSON and the CLI exposes `calibrate`/`verify`/
`screen`/`diagnose`. See [i1-calibration-partial.md](../docs/experiments/i1-calibration-partial.md)
and manifest [i1-calibration-partial-manifest.txt](../docs/results/i1-calibration-partial-manifest.txt).
`lab.i1_nt2b` is the NT2b negative-transfer diagnosis on the frozen CAL7 `partial` family
(`val` only, `test` refused): it reuses `lab.i1_nt2` unchanged through a small adapter
(`partial.task_world`/`tasks_for_level`) and runs the same I1e `minimal`, `with_skills` and
`minimal_extra` life variants through stages 1, 2, 5 and stage 6 with 64 `gap_voi` observations,
same-observation fresh control, copy ablations `remove_old_conflicting` (privileged
diagnostic/oracle), `zero_old_knowledge`, marked `diagnostic_model` and marked `ceiling`, with
ordered SHA-256 stream/budget checks, per-world paired differences and `floor`/`ceiling`/`other`
strata; `render_report` prepends NT2b calibration metadata to the reused NT2 tables. CLI:
`python -m lab.i1_nt2b --split val --worlds 5 --seeds 0,1,2 --jobs 2 --out
lab/runs/i1-nt2b-val.json`. See [i1-nt2b.md](../docs/experiments/i1-nt2b.md) and manifest
[i1-nt2b-manifest.txt](../docs/results/i1-nt2b-manifest.txt).

`lab.i1_nt3` is the NT3 self-limited negative-transfer screening (`val` only, `test`
refused by API and CLI): it reuses the existing minimal I1e resident builders/stages,
frozen cal6 `detour6`, and existing memory models. Arms `A_minimal` (`LatentModel`),
`B_fresh` (same fresh architecture with identical B/return streams), `C_trust`
(`BeliefAgent`), `D_repeat_update` (`WindowAgent`) and `E_early_context`
(`TrackedContext`) run one uninterrupted prior life then a 128-observation B stream and
64-observation return A in `change` (calibrated detour6 target) and `steady` (no
environment-change control) scenarios; marked privileged diagnostic/oracle copies
`diag_remove_old_conflicting`, `diag_zero_old_knowledge`, `diag_diagnostic_model` and
`diag_ceiling` are never agent arms. Ordered SHA-256 B/return stream equality and budget
checks raise on mismatch; checkpoints 0/16/32/64/128, recovery, retention/forgetting,
false changes, acquisition counters, self-directed-acquisition copies, separate
experiences/own/delivered/updates/predictions/replays/CPU/state bytes/memory, fresh-rate
floor/ceiling/other strata and per-world-seed paired differences are reported;
`render_report` renders tables from the JSON and `test` is refused. The r2 follow-up
corrects the saturated detour6 `change` ceiling to ceiling/inconclusive (only the
`steady` no-change control is used for false-change/retention measurements not relying
on the saturated fresh arm) and reruns the registered harder `detour7` level with the
same protocol (still ceiling on `change`, inconclusive). CLI:
`python -m lab.i1_nt3 --split val --worlds 10 --seeds 0,1,2 --jobs 2 --level detour6
--out lab/runs/i1-nt3-val.json` (or `--level detour7 --out
lab/runs/i1-nt3-detour7-val.json`). See
[i1-nt3.md](../docs/experiments/i1-nt3.md) and manifest
[i1-nt3-manifest.txt](../docs/results/i1-nt3-manifest.txt).

`lab.i1_ctx1` is the CTX1 ablation of the NT3 `E_early_context` difference (`val` only,
`test` refused by API and CLI): a thin adapter over the reused `lab.i1_nt3` protocol with its
condition/model patch, the existing CAL7 `partial` adapter from `lab.i1_nt2b`, existing
`LatentModel`/`TrackedContext` and single-factor diagnostic subclasses (`a_first_contradiction`,
`b_old_before_new`, `c_no_log_context`, `d_no_replay_context`, `e_weighted_old_context`,
`f_large_capacity`). It keeps `A_minimal`, `B_fresh`, `E_early_context` and marked copy
diagnostics, checks identical SHA-256 streams, reports per-world-seed rows, strata and paired
differences, and renders reused NT3 tables; no learner, dependency or default runtime is
changed. CLI: `python -m lab.i1_ctx1 --split val --worlds 6 --seeds 0,1,2 --jobs 2
--out lab/runs/i1-ctx1-val.json`. See [i1-ctx1.md](../docs/experiments/i1-ctx1.md) and
[i1-ctx1-manifest.txt](../docs/results/i1-ctx1-manifest.txt).
`lab.i1_nt4` is the NT4 replication of NT3 on the frozen CAL7 `partial` family
(`val` only, `test` refused by API and CLI): it reuses NT3 helpers/protocol,
NT2b's CAL7 adapter, CAL7's frozen `partial` world/tasks and the existing memory
models `LatentModel` (minimal), `ModelAgent` (`C_overwrite`) and `TrackedContext`
(`E_early_context`), with `B_fresh` on identical B/return streams and marked
privileged diagnostic/oracle copies (`diag_remove_old_conflicting`,
`diag_zero_old_knowledge`, `diag_diagnostic_model`, `diag_ceiling`). A
pre-registered rule selects the main evaluation checkpoint on `train` (non-saturated
fresh majority-other, pooled in (0.2,0.8), closest to 0.5) before the `val` run;
full checkpoints 0/16/32/64/128, `change` and `steady` no-change scenarios, A -> B ->
A return, matched vs separate self-acquisition, retention, false changes, model
counters, memory growth and separate experiences/own/delivered/updates/predictions/
replays/CPU/RSS are reported with fresh-rate strata and paired per-world-seed
differences; ordered SHA-256 stream checks raise on mismatch. CLI:
`python -m lab.i1_nt4 --split val --worlds 10 --seeds 0,1,2 --jobs 2 --level
partial --main-checkpoint 64 --out lab/runs/i1-nt4-val.json` (train budget:
`--mode train-budget --split train --worlds 8 --seeds 0,1,2 --jobs 2 --out
lab/runs/i1-nt4-train-budget.json`). See
[i1-nt4.md](../docs/experiments/i1-nt4.md) and manifest
[i1-nt4-manifest.txt](../docs/results/i1-nt4-manifest.txt).

`lab.i1_ctx2` is the CTX2 decisive ablation on the frozen CAL7 `partial` family
(`val` only, `test` refused by API and CLI): a thin adapter over the reused NT4
runner/protocol and CTX1 single-factor models, keeping the NT4 train-selected main
checkpoint 64 fixed. It compares `A_minimal`, `B_fresh`, `C_overwrite`,
`E_early_context`, `a_first_contradiction` and `c_no_log_context` (E without the
observation log) with matched streams and separate self-acquisition on `change`,
`steady` and A -> B -> A, and adds the marked privileged copy diagnostic
`diag_old_context` (E at main with the old-world context active) that separates lost
knowledge from temporary lack of access to the stored old context. Fresh-rate
floor/ceiling/other strata, paired per-world-seed differences (threshold 0.2),
retention, false changes, memory growth and separate experiences/updates/predictions/
replays/CPU/state bytes/memory are reported; no default runtime is changed. CLI:
`python -m lab.i1_ctx2 --split val --worlds 10 --seeds 0,1,2 --jobs 2 --out
lab/runs/i1-ctx2-val.json`. See [i1-ctx2.md](../docs/experiments/i1-ctx2.md) and
[i1-ctx2-manifest.txt](../docs/results/i1-ctx2-manifest.txt).
`lab.i1_w10` is the W10 minimal skills-vs-matched-extra-experiences study on the frozen CAL7
`partial` family (`train` calibration and `val` evaluation; `test` refused by API and CLI): it
shares one I1e/SkillI0Agent prior life (32 composition-practice observations + six own training
partial tasks) per world-seed, copies it into `with_skills` (existing `_learn_skills_stage`
learning from own trajectories and public reachable `selective_update` verification),
`minimal_extra` (exact same verification observation stream without options) and `minimal`
(no skills/verification), adds 64 gap-VOI observations and frozen 2-task eval; controls
`fresh` (same 64-observation budget), `scratch` floor, and marked privileged/oracle `given`
(true rules + true gadget options) and `ceiling` (TrueRules primitive planner). It reports
per-world-seed solved rates, actual skill uses/planner decisions, matched stream hashes,
experiences/updates/predictions/replays, state bytes/memory, skills/ops/literals and eval CPU
(shared-host non-citable), plus train fresh calibration, strata, paired differences and a
pre-registered 0.2 decision; `render_report` renders from JSON. CLI:
`python -m lab.i1_w10 --mode screen --train-worlds 8 --worlds 5 --seeds 0,1,2 --out
lab/runs/i1-w10-val.json`. See [i1-w10.md](../docs/experiments/i1-w10.md) and manifest
[i1-w10-manifest.txt](../docs/results/i1-w10-manifest.txt).

## Save/resume and sensor schema (SAVE-1)
`lab.skill_save` wraps an `I0Agent` from outside (`Resident(agent, env, needs, task)`): `save`
writes a checksummed, versioned JSON state (models, exact memory, contexts, suspended
search/plan, plan caches, needs, RNGs, counters, `_Counted` wrapper, environment rules) atomically
and keeps `.prev`; `load` falls back to the previous complete save on a corrupt/truncated latest
file. `skill_model` adds schema 2 (legacy 8 bits + `sensor` with `UNAVAILABLE=-1` distinct from
`0`); `migrate_sensor`/observing a schema-2 item keeps old results, change examples and trees. See
[screening-save1.md](../docs/experiments/screening-save1.md).
`lab.skill_sf` is the successor-feature pilot on the same N1 needs world at the pre-registered harder level 3: three simple observable level features (both needs alive, need 0/1 alive) are explicitly provided and valued by non-negative weights (`alive`, `need0`, `need1` sanity/alignment checks; held-out transfer weights `mix`, `even`); a frozen `FeatureModelAgent` seed 0 learns consequences from the shared 96-pair practice stream, exact discounted successor features are solved once per world for base need policies (`need0`, `need1`, `greedy`, `plan`), and GPI revalues them for new weights without new experiences or a successor solve. Controls are current `fixed`/`greedy`/`plan`/`random`, tabular Q-learning from scratch per weight (`value_scratch`, fixed TD budget), `sf_plan`/`sf_greedy` policy-dependence arms, shifted-dynamics (reversed operation labels, same 96 pairs re-observed; adapted, `sf_tables_stale` new model + old SF tables, and `sf_stale` old model + old tables), and marked true-rule `oracle` (N1 constrained optimum for `alive`). `--rollout-seeds` are rollout seeds (deterministic arms repeat across them, no model-seed variance). The JSON reports per-world-rollout-seed rows and summary with separate experiences, total interactions, replays, updates, shared SF updates, memory cells and solve/act/shared CPU; `test` is refused. The 2026-12-15 `val` results (not citable) are recorded in [screening-successor-features.md](../docs/experiments/screening-successor-features.md).

`--experiment sf2` runs the SF2 screening: the changed dynamics retarget every operation to a different bit and condition (a real transition-function change, not an operation relabel), refit the shared model only from the 96 re-observed local pairs, evaluate changed held-out weights `bias0=(0.5,4,1)` and `bias1=(0.5,1,4)` under unchanged and changed structure, and add fixed per-need `need0`/`need1`, a weight-aware `weighted_plan` control, stale-model/stale-tables arms, per-phase shared solve/action memory costs (stale arms have 0 new shared solve cost), `model_cpu_us`, process high-water `peak_rss_kib` and model mismatch checks; same controls, `oracle` marked privileged, `test` refused. Results: [screening-successor-features.md](../docs/experiments/screening-successor-features.md), manifest `docs/results/skill/sf2-val-manifest.txt`.
`lab.skill_sf_extend` screens SF extensibility on that world without modifying `lab/skill_sf.py`: old learned SF tables on the three alive indicators are extended during life (no reset) by appending three provided higher-threshold `healthy` columns and two new weights (`healthy`, `buffer`) using the existing model/base policies; `extend` uses 0 extension experiences/replays and keeps old columns/policies exact. Controls are `extend_before`, `reset` (24 extension pairs only, knowledge loss), `reset_full` (96 old replays + 24 new pairs), `separate` (old tables kept plus a separate module trained without transfer), current `fixed`/`greedy`/`plan`/`random`, Q `value_scratch` per weight and marked true-rule `oracle`; `--per-arm-rss` runs each arm in its own process and records `peak_rss_kib`, `--arm` filters an arm, and `save_extended`/`load_extended` save the post-extension state through `lab.skill_save`. The JSON has per-world/per-rollout-seed rows with separate experiences, extension experiences, replays, updates, SF table updates, state cells/bytes, model_fit/solve/extension/shared/fit/act CPU and per-arm RSS; `test` is refused including `--per-arm-rss` and child failures propagate as exit 2. The 2026-12-15 `val` results (not citable) are in [screening-sf-extend.md](../docs/experiments/screening-sf-extend.md).
`lab.skill_sf_transfer` screens SF transfer to completely new goals on the same N1 needs world: training weights `(0.4,0.4,0.2),(0.4,0.2,0.4),(0.2,0.4,0.4)` over the three provided observable level features, held-out goals disjoint and outside their convex hull (`(0,0,1)`, `(1,0,0)`) plus an in-hull contrast (`1/3,1/3,1/3`). A frozen `FeatureModelAgent` learns consequences from 96 practice observations; per-training-goal policies are derived by discounted value iteration on the learned model and their SF tables by `lab.skill_sf` public functions; a new weight is valued by GPI with 0 adaptation experiences. Controls are current needs strategies, Q-learning from scratch per weight (`value_scratch`), nearest single policy (`one_policy`), one-table GPI (`sf_single`), library GPI (`sf_gpi`) and a marked true-rule oracle. Rows are per world/rollout seed with separate consequence/adaptation experiences, model/adaptation/shared updates, replays, memory cells, CPU phases, per-arm isolated-process peak RSS (each arm in its own subprocess) and refusal of `test`; `one_policy` is charged its reused training policy solve. `val` results (not citable) are in [screening-sf-transfer.md](../docs/experiments/screening-sf-transfer.md).
`lab.skill_sf_integration` runs four small SF integration ablations on the same N1 needs
world (val only, `test` refused): model-plan vs SF source of truth on disagreement plus
exact-observation state arbitration (a), contextual vs overwrite memory before/after
reversed-rule change (b), belief confidence/age trust and gating/refresh of old vs
refreshed SF tables (c), and SF need choice under the shared I0 per-tick `BUDGET=16`
against split-budget plan and single-need full-budget greedy controls (d). It reports
per-seed rows separately for experiences, replays, updates/shared updates, memory cells,
solve/act CPU, plan nodes/tick, max nodes/tick, fresh per-arm process peak RSS and marked
oracle ceiling; results are in
[screening-sf-integration.md](../docs/experiments/screening-sf-integration.md).
`lab.skill_sf_i0` is the thin SF integration into I0: `SFI0Agent` wraps `I0Agent`, reuses the same model and shared per-tick node budget, and `SuccessorSolve`/`SuccessorSolveSet` in `lab.skill_sf` make the SF solve/refresh resumable; `lab.skill_i0._needs_phase` accepts an optional need source and `lab.skill_save` whitelists the SF classes. After merging #114, the `_before_search` hook and needs source planning both spend from the same per-tick budget as Thinker search and prediction verification (combined nodes/tick <= `BUDGET`); `test` is refused. Arms are `sf_i0`, current `fixed`, `weighted_plan`, `need0`/`need1`, `replan` and marked true-rule `oracle`; rows report preparation/update/storage/CPU/tick costs, resumable-equality checks, computable vs new-experience feature extension costs, and save/resume checks. Results: [screening-sf-i0.md](../docs/experiments/screening-sf-i0.md), manifest `docs/results/skill/sf-i0-val-manifest.txt`. The `--experiment sf2` follow-up adds `coupled_needs_task` (seeded hard needs, fallback when none found), `BudgetSFJob` sharing one per-tick node budget across model-table prep, SF solve, GPI and invalidation updates, `SFI0Agent.observe` invalidation of unfinished SF work on knowledge change, and `TruncatedLocalPolicy` (on-demand horizon-8 local GPI without a stored SF table); results in the `sf2` section of the same experiment doc and manifest `docs/results/skill/sf-i0-2-val-manifest.txt`.
`lab.skill_sf_dynamic` extends that SF pilot with a hidden mid-episode change of need priorities (`need0` to `need1`) at a seeded random tick near the middle (`--change-jitter`, default 20 ticks) and records the hidden `change_tick` per row. Resident arms see only the observable need features and scalar per-tick reward, never a change tick or flag: `PriorityTracker` keeps the provided initial weight and infers a new weight only from reward on single-need-alive ticks. Arms: `sf_dynamic` (one frozen successor solve, GPI revaluation on detected change, 0 new experiences/learning updates), `replan` (from-scratch scalar DP on change), `ignore` (constant old GPI policy), `plan` (current weight-independent N1 strategy from `skill_needs`), `value_scratch` (Q-learning from scratch per weight, initial and post-change transitions counted) and marked privileged `oracle` (true-rule constrained DP with the known schedule). It reports `reaction_steps`/`reacted`, `preferred_share_after`, `success_after`/`score`, separate practice/initial/new experiences, `replays`, learning updates (including `post_change_learning_updates`), successor/revalue/replan cells, memory cells, CPU fields, per-arm process peak RSS (separate worker process per arm by default; `--no-isolate-rss` for in-process tests), sensitivity by change phase and calibration gaps (`test` is refused). Results: [screening-sf-dynamic.md](../docs/experiments/screening-sf-dynamic.md).
`lab.skill_sf_features` is the learned-feature SF pilot on the same N1 needs world (`val` only, `test` refused): the same SF/GPI base policies and weights as `lab.skill_sf` but the 3 features are `provided` (hand-made alive indicators, marked feature ceiling), `random_features` (seeded Gaussian projection of raw observation), or `learned_features` (centered linear predictive autoencoder of one-step reward-free observed consequences at feature budgets 32/128/512), with controls `table_value` (tabular Q-learning from scratch per weight), current `needs_plan`/`needs_fixed` strategies and marked privileged true-rule `oracle`. Raw observation is 8 item bits plus one-hot joint need levels; non-provided arms fit task readout weights by least squares with intercept over all 4096 states, marked as provided-knowledge supervision (`provided_knowledge`, `supervision_states`, separate CPU, no environment interactions); `reward_r2`/`feature_r2` are centered/intercept R^2; the report separates practice/feature/TD experiences, replays, updates/shared updates, memory cells/encoder params, feature learn/prepare/readout/SF/act CPU, per-arm peak RSS (`arm_peak_rss_kib` from fork child processes) and per-seed rows. The 2026-12-15 `val` pilot is negative/weak for the centered linear learner and recorded in [screening-sf-features.md](../docs/experiments/screening-sf-features.md). A NEW protocol (`--experiment representations`, same `val`/budgets, `test` refused) keeps the first pilot's results untouched and tests reward-free 3-dim `linear_features`, small tanh `nonlinear_features`, and discounted 8-step `sr_features` with a **limited** 64-observation goal-reward readout (`readout_states`/`reward_readout_experiences`/`supervision_states=64`, never full-state fitting), plus `provided` (ceiling), `no_features`, `random_features`, Q/current/oracle controls; its own manifest is [sf-features2-val-manifest.txt](../docs/results/skill/sf-features2-val-manifest.txt) and the negative/weak limited-readout results are in the pilot-2 section of the same experiment doc.

`lab.skill_sf_literature` is the bounded diagnostics follow-up to that negative learned-feature result (`val` only, `test` refused; reuses `lab.skill_sf`/`lab.skill_sf_features` and `observe_transitions`): it sweeps width only (3/8/16) of the centered linear one-step predictive autoencoder at 512 reward-free transitions, reports unique-state coverage (32/128/512 streams and 64/512/full readout), compares `f(s)` with an additive action-conditioned `f(s,a)` next-state predictor (one diagnostic mechanism), probes the existing nonlinear learner's training R2/MSE across pre-registered epochs/lr, trains a marked supervised known-feature probe with the same linear architecture, and separates `feature_r2` decodability from reward readout fit on 64 vs 512 vs marked privileged 4096 states; controls are `provided` (ceiling), `random_features`, current `needs_plan`/`needs_fixed`, `table_value` Q and marked `oracle`. Rows report practice/feature/readout experiences, replays=0, updates/shared updates/memory/params, supervision/probe states, CPU buckets, peak RSS and per-world/model-seed/rollout-seed values; `--render-json` renders tables from the JSON. Results: [screening-sf-diagnostics.md](../docs/experiments/screening-sf-diagnostics.md), manifest [sf-diagnostics-val-manifest.txt](../docs/results/skill/sf-diagnostics-val-manifest.txt). A second NEW diagnostic section (`--experiment diagnostics2`, same module, val only, `test` refused) adds small L2 ridge readout grid on 64/512 observed states, unique state and state-action pair coverage, and state-action interaction test plus one minimal bilinear per-action linear next-state diagnostic against state-only/additive encodings, reusing controls and marked ceiling; results in the diagnostics2 section of the same doc and manifest [sf-diagnostics2-val-manifest.txt](../docs/results/skill/sf-diagnostics2-val-manifest.txt).

`lab.skill_analogy` screens transfer to a renamed B. U2a adds `--sources`, `--replaced`, `certain`
and `find_partial_renaming`/`PartialTransferAgent` (the rest is learned from B): results in
`docs/experiments/screening-u2a-analogy.md`.
## Plan fragments (P3/U1)

`lab.skill_fragments` trains the feature model on practice pairs, solves seeded tasks over practice
items, keeps frequent contiguous sub-plans (lengths 2/3, min support 2) and uses each as one BFS
macro step under the same node budget. Planned steps (sum of returned plan lengths) and plan memory
(fragment library) are reported separately from real experiences and observed-pair memory:
`practice_steps` counts practice observations (0 for oracle), `experienced_steps` counts world
actions in the measured phase (0 in prediction-only `discover`, held-out test actions in rows,
including oracle), and `experience_memory` counts distinct observed `(item, operation)` pairs supplied
to the agent (practice plus test, 0 for oracle), independent of `memory_fragments`/`memory_ops`.
Oracle actions count as experienced steps but not observations. Controls: scratch, random fragments
of the same count and lengths, true-rules oracle (evaluation only); `test` is refused. See
`docs/experiments/screening-u1-fragments.md` and `lab/skill_fragments.py --help`.

## Skill discovery options (SK1)

`lab.skill_options` runs a 16-bit, 12-operation world with three seeded four-flip chains A, B, C
(A enables B, B enables C; C unused). A resident learns operation rules from practice observations,
executes depth-4 A and B training tasks, and clusters its own successful trajectories into options
with learned initiation literals (constant across observed starts) and effect literals (consistent
changed bits). A macro is one BFS transition only when its initiation set matches, jumping to its
effect state; held-out depth-8 A-then-B tasks are balanced between training context and an unseen
context bit. Fair controls share the learned model, observations, tasks and budget: `scratch`
(primitives), `random` fragments of the same count/lengths, `u1` (existing
`skill_fragments.discover`, lengths 2/3, min support 2) and `ungated` (U1 with lengths 4, no
initiation/effect gate); `given` is a separate privileged ceiling (true rules and two true options
supplied, 0 learned experiences). Test is frozen; practice and discovery experiences, replays,
updates, experience memory, option memory, nodes and CPU are reported separately, with
per-world/seed rows and `test` refused. See `docs/experiments/screening-skill-discovery.md` and
`lab/skill_options.py --help`.

`--experiment discovery2` runs the SK2 screening in the same module: it refines the learned
initiation set with one-literal counterexample executions from a synthetic test-state reset
(drop a literal only when reversing it still gives the learned effect), observes every test,
verification and relearn step into the feature model, and marks `refined`/`reverify` as
`harness_reset` (privileged synthetic reset, excluded from fair-information claims like `given`).
It evaluates held-out composition and discrimination tasks against fair `options`/`ungated` and
other controls (real CPU ms per task reported next to nodes), then applies an actual rule change
(last B rule targets a spare bit) and compares `stale` with `reverify` (one execution per option,
invalidate and relearn on contradiction); `given` is the marked privileged supplied-conditions
ceiling and `test` is refused. Results are recorded in the SK2 section of
`docs/experiments/screening-skill-discovery.md` with manifest
`docs/results/skill/skill-discovery2-val-manifest.txt`.

`--experiment discovery3` runs the SK3 screening in the same module (val only, `test` refused):
reachable real-action counterexample tests (bounded model BFS to a literal pattern, contiguous
travel + option executions observed into the model, no state reset/`harness_reset`), causal
hypothesis update via `skill_causal` and VOI test choice via `e5a_voi` against a fixed-order reachable
control; hazard tasks where applying an option without its necessary condition (`blind` control)
exhausts a real resource budget; and selective invalidation after one rule change (keep unchanged A,
relearn changed B) versus `stale`, `ungated`, `scratch`, `reset_all` (wipes model+skills and redoes
practice/training/refinement) and privileged `given`, with A-retention tasks. Reports condition and
invalidation per-world/seed rows, experiences, zero replays, actual updates, memory pairs/literals,
CPU phases and supports `--workers N` for independent worlds. Results are recorded in the SK3 section
of `docs/experiments/screening-skill-discovery.md` with manifest
`docs/results/skill/skill-discovery3-val-manifest.txt`.

`--experiment multi` runs the SK3 v1 multi-rule-change life on `val` (`test` refused): the SK3 world
undergoes 5 cumulative changes of 3 rules (B last target spare2/spare1/spare0 and C toggle rules) in
one resident life; `selective` verifies and invalidates/relearns only changed skills, `stale` keeps
the old library, `reset_all` discards model+skills and redoes practice/training/refinement each phase,
`given` is the marked privileged ceiling; reports changed/retained tasks, invalidation/relearning,
phase/cumulative experiences, updates, memory, replays and CPU with `full_cost=True` VOI (travel +
option test steps; unreachable skipped). Shared VOI selection (`e5a_voi.InfoChoice/choose_voi/
accuracy_gain/net_voi`) is used by counterexample tests, causal interventions and property probes.
`lab.skill_abstraction --protocol ab4` adds cross-goal transfer arms on the ab3 world: `transfer`
starts from its own discovery need->signature map (no handed `_complement_map`) and corrects from
reward, controls `no_transfer` (same discovery, empty map), `fresh`, `no_abstraction` and marked
`ceiling`. Results are in the SK3 v1 section of `docs/experiments/screening-skill-discovery.md`
and [screening-voi-causal.md](../docs/experiments/screening-voi-causal.md), manifest
[skill-voi-val-manifest.txt](../docs/results/skill/skill-voi-val-manifest.txt).

SK3 r2 exposes `skill_options.selective_update(env, agent, options, start, *, limit=PLAN_LIMIT,
ops=None)` (plus `reachable_refinement`) as the shared selective-invalidation API for I1/i1d: real
contiguous actions, observation-only model (`ops=lab.skill.OPS` when the model has no `ops`),
keep unchanged skills, invalidate/relearn only changed effect/initiation, stats include full
travel/test experiences/updates and unavailable skips; `evaluate_multi` calls it. `lab.skill_abstraction
--protocol ab5` adds `rejectable_prior`, `sticky_prior`, `no_prior`, `fresh`, `no_abstraction` and
marked `ceiling`: object property signatures (probe-only) are stored separately from goal usefulness
(reward-only), the prior discovery map is a rejectable hypothesis after contradictions and no
complement rule is used on failure; reports prior rejection events/episodes/experiences, before/after
success, property/usefulness memory, probes/info cost, updates and CPU per seed/world. See the SK3
r2 section of `docs/experiments/screening-skill-discovery.md` and the same manifest.

## Acquisition screening (EXP1)
`lab.acquire` runs the `val`-only acquisition experiment on a train-calibrated graded task suite
in `composition_world`: fresh diverse-experience calibration chooses a suite (depth-1 easy plus
depth-8 hard tasks, disjoint from transfer keys) and experience budget such that every train world
is strictly between 0 and 1; `evaluate_acquisition` compares self-directed acquisition policies
`random`, existing `SelfAcquirer`, existing `GapVoiAcquirer` (`e5a_voi._voi_gain`),
count-based state/transition `DiversityAcquirer` and leaf-committee `DisagreementAcquirer`, all
sharing one `I0Agent`/`ContextAgent` model and one sequential action/experience budget, against
marked delivered diagnostics (`delivered_diverse`, `delivered_repeat`, privileged
`delivered_coverage` true path pairs). Rows report actions, experiences, own/delivered, unique
pairs/states/ops, updates, predictions, replays, half/final graded rates, equal-budget probe
accuracies (rule probes, path prediction, no-plan, large planner budget, true-rules limited-planner
ceiling), transfer solved rates (`chain`, `open`, changed-rule `changed`), CPU and
persistent/planning/state memory; `render_report` renders tables from JSON. Calibration runs on
`train` only and refuses `val`/`test`; the evaluator refuses `train`/`test`; `test` is never used.
CLI: `python -m lab.acquire --calibrate --split train --worlds 8 --seeds 0 --jobs 4 --out
lab/runs/acq-cal.json` and `python -m lab.acquire --split val --worlds 6 --seeds 0,1
--suite-name <selected> --jobs 4 --out lab/runs/acq-val.json`. See
[screening-acquisition.md](../docs/experiments/screening-acquisition.md) and
[acquisition-val-manifest.txt](../docs/results/skill/acquisition-val-manifest.txt).

## Context and evidence screening (W1/W2/W12)

## E5a material information (step 1)
`lab.e5a.E5a` builds an occluded grid with objects whose shared hidden material property is revealed by local manipulation; delivered history probes each appearance before the need (`delivered=False` changes only the history source). `e5a_agents` holds observation-only controls, feature memory, map planner, causal baseline and marked privileged oracle; `e5a_eval.evaluate`/`run` reports success, ticks, out-of-view use, CPU per tick, memory entries and per-seed rows. See [screening-e5a.md](../docs/experiments/screening-e5a.md).

## E5a2 free acquisition (step 2)
`lab.e5a_learn` evaluates `E5a(delivered=False)` with identical worlds, need schedule and cost. `LearnedProbeAgent` uses one Bernoulli pre-need probe policy with a single effective REINFORCE scalar update per episode (2 persistent scalars, no exploration bonus); its update CPU is timed only inside the update branch; `reset_each=True` is the reset-each-episode control (0 effective updates). `ScriptedProbeAgent` (marked `scripted`) probes unknown appearances before the need; `FreePrivilegedAgent` is the marked oracle ceiling. `evaluate_free`/`run` report success, ticks, trial-free out-of-view use, probes before/after need, updates, learning-curve blocks, CPU/memory and per-world rows; rows include `worlds`, `weight`, `baseline` and `curve`; `lives` repeats the same worlds, `block` groups episodes, and helpers `spread`, `curve_medians` and `paired_ci` reproduce per-world spread, block medians and paired bootstrap CIs. See [screening-e5a2.md](../docs/experiments/screening-e5a2.md).

## E5a3 uncertainty-driven acquisition (step 3)
`lab.e5a_acquire` evaluates `E5a(delivered=False)` with `AcquireAgent`: no delivered probe schedule or global probe mode; before the need it chooses the information action (`MANIPULATE`) per still-unprobed appearance from a Bernoulli policy indexed by its property-uncertainty bucket (eligible unprobed appearances 1, 2, >=3 -> buckets 0, 1, 2), with per-appearance declined/pending/probed status. Built-in parts are the E3a view, map/planner, feature memory, binary property schema, status filtering and bucket definition; learned in life are one policy logit per bucket, baseline and counters from the terminal task reward, persisted across episodes without reset of the whole state (only the episodic map/features/status clear). `acquire_reset` clears logits/baseline per episode (0 effective updates); existing E5a2 controls (`learner`, `learner_reset`, `retry_planner`, `cheap_automaton`, `random`, marked scripted `probe_reference`, marked oracle `privileged`) run on the same worlds. `run`/`evaluate`/`medians` and the CLI (`python -m lab.e5a_acquire --split val --out ...`) report success, ticks, out-of-view use, probes before/after need, real experiences, replays (0), policy updates, decisions/probes per bucket, learning-curve blocks, paired per-world CIs, CPU, memory, `lives` and per-seed rows; `test` is refused. Val results recorded in [screening-e5a3.md](../docs/experiments/screening-e5a3.md) (acquire ties acquire_reset and shows no >= 0.2 gain over the current learner; marked scripted/oracle ceilings reported).

## E5a4 value-of-information choice (step 4)
`lab.e5a_voi` replaces further simple-policy variants with a general information-choice task: two candidate objects with public prior `P(object 0 good)=0.70`, four property channels with public costs and hidden reliabilities (some informative, some `q=0.5` noise), probe payoff costs and knowledge-dependent Bayesian VOI with multi-probe stop/continue. `LearnedVoiAgent` (`learned`) estimates per-property reliabilities from its own probe outcomes inferred from its own choice and terminal net reward (no oracle, no given utility; clamped `[0.5,0.99]` estimates with UCB bonus; persistent counts, episodic belief resets; model seed breaks exact gain ties) and chooses probes by expected net VOI; controls are `never`, `always`, `threshold` (fixed order, assumed `q=0.75`, ignores cost/utility), simple `cheapest_once` (lowest-index cheapest property once), marked scripted true-VOI `scripted` and marked oracle `ceiling`. Variants are `standard` (lowest-index cheap channel is noise; informative channel priced away from it), held-out `transfer` (new informative index/costs/values) and all-noise `noise`; `evaluate`/`run`/`evaluate_agent`/CLI refuse `test`. Reports success, net payoff, information cost, probes, unnecessary probes (true expected net VOI <= 0), probe histogram, first-probe support/oppose continuation counts, experiences/ticks, replays (0), updates, CPU/memory, curves, spread, paired CIs and per-seed rows. Val results in [screening-e5a4.md](../docs/experiments/screening-e5a4.md) (learned learns useful channels, exercises multi-probe VOI, stops probing under noise; scripted true-VOI remains slightly better; cost/cheapest controls reported). The follow-up adds `cost_change` and `reliability_change` variants (separating cost from reliability change; `change` remains the both-change control), `StaleVoiAgent` (`stale`: age-decayed reliability evidence with half-life 8 episodes, so old beliefs can become VOI-positive verification probes), and `MemoryCausalAgent`/`MemoryVoiCausalAgent` with the `partial` causal variant in `lab/skill_causal.py`; `test` stays refused. Results and before/after validity are in [screening-voi-causal.md](../docs/experiments/screening-voi-causal.md) and manifest [voi-causal-val-manifest.txt](../docs/results/skill/voi-causal-val-manifest.txt).

`lab.skill_context` runs A -> B -> A without a change label; `lab.skill_noise` compares last,
majority, window, W1 context and ideal under noisy no-op actions. `lab.skill_evidence` adds
`EvidenceAgent` (a W1 `ContextAgent` needing `--evidence` contradictions of one pair before a
switch or new context) and compares evidence, majority, overwrite, unchanged W1 context and the
true-rules ideal on one shared A -> B -> A stream plus a new-pairs phase on unseen items; it
reports false contexts/switches, recovery, retention, fresh-probe accuracy, CPU mean/max and
held state, refuses `test`, and exposes the same CLI flags as `lab.skill_noise` plus `--evidence`
and `--changed` (`python -m lab.skill_evidence --help`).

`lab.skill_prior` screens a generic pre-life prior over rule structure (U3 mechanics screen).
`family_world` gives hidden regularity families `regular`, `uniform` and `shifted` (train KEEP=6,
val held-out KEEP=4); `learn_prior` reads only `train` worlds and stores generic ordered
`(condition, target)` pair and value counts (no offset feature, rules or items); `PriorAgent`
orders candidates by the prior (`None` is the flat control), stops learning at the MAP rule, and
`history`/`random`/`oracle` (`IdealAgent`) are controls with the oracle marked as ceiling.
`evaluate`/the CLI report held-out accuracy curves, experiences to 0.9, updates-to-threshold and
candidate changes, pre-life vs life CPU/bytes/break-even, paired per-world spreads (seeds averaged,
n=worlds), depth 2/4/8 tasks with learning during the test and normalized task score, and the
second `shifted` family; `test` is refused. See
[screening-u3-metalearning.md](../docs/experiments/screening-u3-metalearning.md).

## LAB-008 protocols
`lab.e4_protocol` runs hidden A -> B -> A E4 blocks with `TARGET=0.8` and `WINDOW=25`: `learning`, `frozen`,
`reference`, `from_scratch`; `feedback=False` never calls `observe`; `continue_state` keeps one agent across
episodes. `lab.protocols` is the new-skill protocol (experienced A practice vs fresh with matched B budget,
old-task retention before/after; `Tally` counts lived experiences, replays and updates apart; `test` refused).
`lab.skill_retention` is W3: time (runner sanity only, inert idle), new experiences and interference one at a
time; no replay vs at most 32 replays; B checked before/after replay; frozen checks; loss uses median >= 0.2;
scratch below 0.8 makes failure to learn inconclusive. See
[screening-lab008.md](../docs/experiments/screening-lab008.md). E4 recovery is N/A where the pre-event action
already matches the new rule; new-skill reports threshold brackets/fractions and never drops unreached runs.
## Selective consolidation pilot (p23)
`lab.skill_consolidation` runs the W3 retention setup with a bounded observed archive (capacity 96,
binding eviction) and equal-budget replay selection: `none`, `uniform` (existing W3 source-only random
replay, same `w3-replay` seed), `newest`, `error` (encoding-time prediction error/uncertainty),
`utility` (weak binary changed-bit proxy with newest tie-break) and marked `ceiling` (all surviving
source archive, not equal-budget); only observed facts are replayed (no hypothetical samples).
Situation loss, recovery from `old_post_situation`, net loss, interference, archive capacity, B
scratch guard (`< 0.8` inconclusive), CPU and per-seed rows are reported; `test` is refused. The
`val` pilot results (all arms tied, no recovery) are in
[screening-consolidation.md](../docs/experiments/screening-consolidation.md).
The p23b repeat adds `--capacities 160,256` (no eviction in the 160-entry stream), one shared lived
pool per world/seed/situation, per-run `needed_facts`/removed/available/replayed counters, and
`--orders fixed,shuffled,reversed` for equal-budget arms; the new `val` results and manifest are in
the same document and
[consolidation2-val-manifest.txt](../docs/results/skill/consolidation2-val-manifest.txt).

## Belief-currency pilot (p20)
`lab.skill_belief` runs a noisy two-phase stream over 32 practice pairs on `val` (`steady`: A -> A;
`change`: A -> B with 2 partially changed rules; noise 0.2; each phase's full order shuffled), comparing
`overwrite` (`ModelAgent`), `context` (W1 `ContextAgent`), `evidence` (W2 `MajorityAgent` evidence
counts), `window` (W2 `WindowAgent` three-result change window), `belief` and a marked `ceiling`
(`IdealAgent`). `lab/skill_evidence.py` is not present in this tree. `BeliefAgent` keeps a per-pair
confidence (capacity 4, start 2): confirmations refresh it, contradictions subtract 1 (2 when the
belief has not been supported for more than `stale_age = 64` ticks), and the old value is decayed and
replaced only at confidence zero. The default run uses one model seed (0) because observe/predict are
deterministic; rows report `experiences`, updates, context replays, false decays, 0-based detection lag
(checked at B start and after each B experience), retention/adoption/prediction, window resets, CPU and
memory; `test` is refused. `--suite currency2` adds the p20b ablations (`belief_both`, `belief_conf`,
`belief_age`, `belief_none`) and scenarios `steady_hard`, `rare`, `rare_noisy` and `return` (A -> B ->
A), reporting unseen-item probes and return lag versus a fresh same-kind scratch reference; see the
same document and the `belief-currency2` manifest. See
[screening-belief-currency.md](../docs/experiments/screening-belief-currency.md).

## Latent-cause pilot (p20c)
`lab.skill_latent` tests whether old A beliefs survive and recover after A -> B -> A without a
costly full-log replay, using a bounded-capacity Chinese Restaurant Process latent-cause agent
(`LatentCauseAgent`: at most 4 compact per-cause `ModelAgent` tables, no log, no replay; mismatch
evidence and CRP/likelihood odds with `alpha=4`, noise prior 0.1, decision odds 9, min evidence 2
switch to a stored cause or open a new one; literature grounding in Gershman/Blei/Niv 2010,
Gershman/Blei 2011 tutorial and Adams/MacKay 2007 is in the screening doc). Shared streams:
`steady` A -> A -> A and `return` A -> B -> A, 32 pairs, 128 experiences per phase, noise 0.2,
changed 2, 12 `val` worlds x 3 seeds in the recorded manifest. Controls: existing
`overwrite`, W1 `context` (switch/replay tracking), W12 `evidence` (tracked replay cost), W2
`window`, p20b `belief`, bounded-archive uniform replay (`replay_uniform`: archive 160, existing
W3 `select("uniform")`, budget 32 every 64 lived observations, no phase labels) and marked
`ceiling` (`IdealAgent`, evaluation only). Rows report experiences, replays, updates, false
changes, detection/recovery lags, retention/recovery rates, unseen probes, CPU mean/max and
replay CPU, memory entries/state bytes/archive bytes, and per-seed medians; `test` is refused.
Results are in
[screening-latent-cause.md](../docs/experiments/screening-latent-cause.md) and
[latent-cause-val-manifest.txt](../docs/results/skill/latent-cause-val-manifest.txt).

`lab.skill_latent_life` (p129b) adds the integrated latent-cause life and per-context successor
feature screening (`val` only, `test` refused): one uninterrupted `i1_life.Resident` with
`I0Agent(LatentModel)` as transition memory over `rare` (noise .05), `long` (10,512 experiences,
noise .02) and `contexts` (6 contexts > cap 4/2/1, post-hoc evicted-cause labels) scenarios with
task success after life versus a fresh individual and controls `overwrite`, `context`, `belief`,
`window`, `replay_uniform`, latent ablations `latent_capped` (`weight_cap=32`), `latent_cap2`,
`latent_cap1` and marked `ceiling`; `LatentModel` exposes `current`/`models` for the existing
I0Agent/I1 interface without algorithm copies. The SF part stores successor-feature bundles per
latent cause and switches/reuses them on context change (`latent_sf`), against `stale_sf`,
`refresh_sf`, `overwrite_sf`, `context_sf`, `fresh_sf` and marked true-rule `ceiling` on the N1
needs world A1 -> B changed structure -> A2, reporting task score/alive, builds/reuses/switches,
cells, state bytes, replays and CPU separately. `lab/skill_latent.py` also fixes capacity=1
eviction (evicts the active/only cause) and adds optional `weight_cap` default unchanged. Results
are in [screening-latent-cause.md](../docs/experiments/screening-latent-cause.md) and
[latent-cause2-val-manifest.txt](../docs/results/skill/latent-cause2-val-manifest.txt).

`lc2` extends that screening without changing earlier results: `Cause.cid` is a persistent
monotonic context id with a cheap `Cause.version` (changed result only); `_SFManager` reuses the
#134 `skill_sf_i0` resumable solver, keys its cache by persistent context id, task, representation,
max level and reward weights, and drops an evicted context's SF tables; `skill_save` supports the
latent/SF classes, bytearrays and per-context PlanCache owners for exact save/resume. The
`integrated` suite runs 8 `val` worlds on an N1 long 11,024-experience stream (A 10k -> B 512 ->
A 512) plus 6-context > capacity runs against overwrite, context, fresh and marked ceiling.
Results: [screening-latent-cause.md](../docs/experiments/screening-latent-cause.md)
(lc2 section) and
[latent-cause3-val-manifest.txt](../docs/results/skill/latent-cause3-val-manifest.txt).

The `lcsf` section of the same doc extends that cache with the genuinely resumable
`BudgetSFJob` stepped per tick (`_SFManager.advance`/`bundle` with serializable job state,
fallback decisions), separate consequence-table entries and bounded per-weight policy LRU
(caps 4/4), weight-only GPI revaluation without consequence recomputation, capped restarts plus
forced approximate completion and stable-refresh debounce for frequent knowledge changes, a
non-saturated hidden 4-tick need-weight switch task family where weighted_plan and replan stay
below the marked privileged true-rule oracle by >= 0.2, and a local-vs-full SF memory/quality
check using whole-structure bytes and measured SF-vs-fallback tick counts (lcsf exact SF 31/240,
fallback 209/240, fallback score not attributed to SF); inactive-context jobs are suspended,
synchronous paths are diagnostic-only markers, approximate completions are marked
exact/current=false, and the val run can execute worlds in parallel (`--lcsf-workers`). Results
in the lcsf section of
[screening-latent-cause.md](../docs/experiments/screening-latent-cause.md) and
[lcsf-val-manifest.txt](../docs/results/skill/lcsf-val-manifest.txt).

`evaluate_sf_compare` / `--suite sf-compare` runs the registered decisive `val` comparison of
full SF, local SF and the strong simple planners on that same non-saturated hidden-switch
family (10 worlds x seeds 0-1 by default; `test` refused in API and CLI before output): it
reuses the existing `_LCSFSource` arms (`weighted_plan`, `replan`, `full_sf`, `local_sf`,
budgeted `lcsf`, marked privileged `oracle`) and adds explicit success/optimum
(`success_ticks`/`success_rate`), exact-SF versus fallback tick accounting with
`unaccounted_ticks`, per-row one-time model/prep/solve/policy/revalue CPU, per-tick CPU
mean/p95/max, per-tick node budget, whole-structure bytes and cells, per-seed rows, per-world
spread and deterministic bootstrap 95% CIs with paired differences, and a mechanism summary;
it also reports calibration flags for the pre-registered full-SF/default and local-SF lighter
decision. Its r2 review follow-up corrects the per-tick budget accounting for every arm
(common path planner, replan DP on weight change, local SF work, full-SF policy rebuild, lcsf
SF job), labels off-tick/unmeasured work explicitly (`budget_scope`,
`per_tick_work_measured`, `off_tick_work_bounded`, `unbounded_work`, `unmeasured_work`,
`budget_accounting`), and separates planner, SF-update and policy-rebuild CPU/nodes/counts.
Results and the keep-experimental decision are in
[screening-sf-compare.md](../docs/experiments/screening-sf-compare.md) and
[sf-compare-val-manifest.txt](../docs/results/skill/sf-compare-val-manifest.txt).

## Few-shot pilot (fs1)

`fewshot.FewShotTask(mode, objects, repetitions=1, update=False, shuffled=False, distractors=2, gap=4)`
builds a deterministic stream (`stream(split, index).codes`) of 30-number observations: a 16-bit code,
the action, the reward, a requested action and five flags. Codes belong to a split when
`derive_seed("fewshot-code", code) % 3 == SPLITS.index(split)`. `shown` reveals the good action with
reward 1; `reward` shows the agent's own action and reward; `shuffled` randomises the shown action and
`update` (shown only) changes one object's good action. `fewshot_agents` has `RandomAgent`, `FullStore`,
`SlotStore` and `LastConsequence`; `fewshot_eval.evaluate` returns the nine effectiveness keys and runs
every question on `copy.deepcopy(agent)`; `test` needs an `EXP-NNN` entry.

## Observation traces (OBS-001)

`lab.trace` defines the versioned JSON Lines envelope (`v`, `kind`, `run`, `world`, `resident`,
`tick`, `seq`, `type`, `view`, optional `wall_ms`/`ref`/`model`). `kind` separates durable
`event` records (observed, prediction, hypothesis, action, outcome, unavailable, durable
evaluator `episode` truth) from live `snapshot` records; `view` separates resident observations
from evaluator-only truth; readers ignore unknown fields and report ordering errors and sequence
gaps. `lab.trace_adapters` wraps I0 and E3a/grid agents from outside without changing them;
`lab/tests/test_trace.py` checks off/on decision parity and measures overhead on `val`, using
the small fixtures in `lab/tests/fixtures/trace/`. See
[observation-contract.md](../docs/architecture/observation-contract.md).
## LAB-009 rung 6 and A10

`lab/rung6.py` adds observation-only `Rung6Agent` (private map plus resumable bounded A*
`BoundedPlanner` with `step`/`cancel`/`resume`) and planner-free controls `WallFollowerAgent`
and `SmallAutomatonAgent`; `run_e3(episodes=50, split="val")` compares them on E3a/E3b (val only).
`lab/a10.py` benchmarks planning CPU/memory and private map memory on deterministic val maps; see
[lab-009-planning.md](../docs/results/lab-009-planning.md) and its manifest. Render the report tables
and text from the recorded manifest with:

```sh
python -m lab.a10 --render-tables docs/results/lab-009/a10-val-manifest.txt
```

## Event Recorder pilot (OBS-002)

`lab.recorder.EventRecorder` adds a bounded non-blocking queue and one writer to the v1 contract:
append/chunk-flushed JSON Lines, live snapshots, explicit `unavailable` gap markers,
`complete=false` after loss, duplicate `eid`, out-of-order rejection, partial-tail restart and
strict `replay`. Rerun timings: `python -m lab.recorder_bench --pilot`; see
[screening-obs002.md](../docs/experiments/screening-obs002.md).

`lab.recorder_growth` writes deterministic 1e3/1e4/1e5-record synthetic traces at 0/10/50%
gap markers and measures gap-structure sizes and restart/replay time: rerun
`python -m lab.recorder_growth`; see
[recorder-gaps-and-resume.md](../docs/architecture/recorder-gaps-and-resume.md) and the
one-run manifest [obs002-gaps-manifest.txt](../docs/results/obs002-gaps-manifest.txt).
## Live Viewer (OBS-003)

Read-only offline-first replay of `lab.trace` v1 JSON Lines. Open the demo with one command:

```sh
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD:/w:ro" -w /w \
  python:3.13.18-slim python -m lab.viewer --demo --host 0.0.0.0 --port 8000
```

Browse `http://127.0.0.1:8000/` (I0 symbolic fixture; `?trace=1` for the E3a grid). The GET-only
server embeds validated frames in a plain HTML/JS/CSS page: state, tick, action, outcome, local
observation, plan, observed changes, learning changes (only from explicit learning events; otherwise
unavailable with a reason), unavailable markers and gaps, a pause/scrub timeline, a 17-cell
resident view and a separate evaluator-only E3 canvas. Resident and evaluator data never mix.
`--trace PATH` (repeatable) selects traces, `--follow` polls for appended records via `/api/tail`,
and `--out FILE` writes a standalone offline page (use `--network none` there; no port is needed).
Unknown versions are refused; measurements, real-E3a run commands and limits are in
[screening-obs003.md](../docs/experiments/screening-obs003.md). `python -m lab.trace_adapters
--e3a-out FILE` writes a real E3a trace through `GridTrace`.

## Observation analyst (OBS-005)

`lab.obs_analyst` is a stdlib-only, non-AI analyst over schema v1 traces. `extract_evidence`
reads resident events only, ignores all evaluator records (including evaluator `unavailable`),
and lists missing-data markers/gaps as `unavailable`. `detect_changes` compares fixed windows
against a baseline over four signals (`environment`, `action_distribution`,
`prediction_quality`, `skill_success`) with effect `>= 0.2` and persistence;
`count_window_control` is the simple count/window control over the same evidence with the same
threshold and persistence. Alerts carry evidence seqs, seq/tick ranges, alternative explanations,
confidence, uncertainty and limitations; they do not infer intention. `synthetic_trace` builds
controlled synthetic scenarios (variable onset/magnitude/noise/rare/missing) and `pilot_report`
(or `python -m lab.obs_analyst [--trace path] [--out file]`) reports false alarms, misses, delay,
uncertainty, CPU/RSS and real `val` fixture evidence. The 2026-12-15 pilot manifest reports on 16
synthetic scenarios: effect detector 0 false alarms/0 misses, count/window control 0 false
alarms/1 miss, and real fixtures evidence-only/unavailable (too few samples). See
[screening-obs005.md](../docs/experiments/screening-obs005.md).

The long real-trace follow-up adds `--long` (writes real I0 and E5a `val` traces through the
adapters into git-ignored `lab/runs/`), explicit pairing counters and gap/unavailable handling
(including unavailable prediction/result keys), numeric `score` alerts
(`score_is_probability: false`; legacy `confidence` is ordinal only), and a score-bin calibration
table valid only for the frozen synthetic scenarios. Windows are chunked inside tick runs (wait
ticks are an explicit action category and may fill gaps), and the long analysis continues after
early alerts while the default pilot command still stops after the first alert per signal; on the
I0 long traces `environment` is marked as a sampling-artifact/ceiling signal (excluded from
detection labels because it alarms on the same-rules A2 reshuffle), and long rows carry
per-signal false-alarm counts and missed signals. `write_i0_long_trace` and
`E5aTrace`/`write_e5a_trace` cover long I0 and E5a resident traces
without evaluator truth; `test` splits are refused. Results and per-seed rows are in
[screening-obs005.md](../docs/experiments/screening-obs005.md) and
[obs005-long-manifest.txt](../docs/results/obs005-long-manifest.txt).

The detector-comparison follow-up adds `gtest_control` (two-sample homogeneity G/log-likelihood
ratio, default threshold 16), `cusum_detect` (two-sided standardized tabular CUSUM, Page 1954,
default threshold 4.0), `aggregate_alerts` (same-signal alerts within a fixed 20-tick gap merge
into one event), `rate_per_1000` (approximate Wilson helper) and `bootstrap_rate_per_1000`
(run-level bootstrap over unique trajectories), `write_i0_change_free_trace` (fixed-rule I0
`train`/`val` trace; refuses `test`) and `--detectors` / `detector_report`: 12 distinct
change-free `train` runs select one threshold per method (target 2 aggregated events/1000 ticks),
12 `val` change-free rows (10 unique trajectories; duplicates marked `duplicate_of`) report
false-alarm rates per signal and method, and three changed `val` runs report misses/delay; every
run is analyzed independently and CPU covers `extract_evidence + detector` like `_long_analysis`.
The online baselines missed the changed traces; PELT is deferred as offline penalized
segmentation with a different target/penalty and proposed as the next test if wider
CUSUM/stable-baseline work fails. After merging #139, `effect`, `count`, `gtest` and `cusum`
all analyse each `(run, world, resident)` separately (per-run rows/summary, run-scoped alert
aggregation) with one G-test and one CUSUM implementation; the `val` rerun and discrepancies
with the old manifests are recorded in
[obs-merge-manifest.txt](../docs/results/obs-merge-manifest.txt). Results and manifest:
[screening-obs005.md](../docs/experiments/screening-obs005.md),
[obs005-detectors-manifest.txt](../docs/results/obs005-detectors-manifest.txt).
The ob2 calibration follow-up adds `baseline_mode="window_median"` to the existing CUSUM
(fixed 4-window warm-up baseline, median of baseline window means), `calibration_report` /
`--calibration` (20 independent change-free `val` worlds, 10 changed `val` worlds, per-world
rows, bootstrap intervals, sensitivity/delay and a pre-registered PELT trigger), and
`pelt_change_points` (small exact offline L2 PELT per Killick et al. 2012 Algorithm 2);
`test` is refused. The negative stable-baseline result, per-world rows and PELT decision are in
[screening-obs-calibration.md](../docs/experiments/screening-obs-calibration.md) and
[obs-calibration-manifest.txt](../docs/results/obs-calibration-manifest.txt).
The ob3 follow-up keeps online and offline analysis as separate interfaces/reports:
`online_detection_report` (CUSUM alerts, `mode: "online"`) and `offline_pelt_report` (existing
`pelt_change_points` historical changepoints, `mode: "offline"`), each fresh per independent
run with `test` refused and no state carried across runs; `pelt_report` / `--pelt` evaluates
the current online CUSUM controls against offline PELT on real `train`/`val` traces with
per-world rows, false alarms per 1000 ticks, sensitivity, delay, bootstrap intervals and
separate experiences/updates/replays/CPU/memory. Results and the new manifest are in
[screening-obs-calibration.md](../docs/experiments/screening-obs-calibration.md) and
[obs-pelt-manifest.txt](../docs/results/obs-pelt-manifest.txt). The ob3 r2 follow-up adds
`signal_alignment_report` / `--signals --workers N` (resident-only semantic signals
`prediction_error`, `failed_plan`, `skill_success`, `unmet_predicted_consequence`; registered
signal<->change mapping, per-world before/after diffs, changed vs disjoint change-free control
worlds, parallel world workers, `val` only) and keeps PELT offline without further tuning;
`lab.obs_package --suite i1-stage6 --sample` writes a small event-selected package with
`selected_evidence.json` into `docs/results/obs-package-sample/`, and `--suite i1d` traces real
I1d stage-6 lives with plan/action/result and memory/context fields. The ob4 follow-up adds
`semantic_signal_audit()` known-case checks for `prediction_error` and
`unmet_predicted_consequence`, scopes semantic extraction per run and breaks pairings across
sequence gaps; `--tick-range`/`--tick-start`/`--tick-end` (and selection `tick_range`) bound
selected evidence without raising global limits. The ob4 r2 follow-up makes the default
`--suite i1d` package export one complete failed task attempt (`selection.attempt_id`, all
records with `attempt_id` in `(tick, seq)` order, no sampling/truncation, verified
`continuity` seq/tick gaps, 128 KiB complete-attempt cap) and splits `knowledge_update` from
`context_change` event types in selected evidence. The r3 follow-up makes
`verify_attempt_continuity()` check completeness against independent attempt bounds
(first/last seq/tick and expected source count), detecting missing first/last/middle records,
duplicates and wrong order, and checks derived events against their source parents without
counting them as source records. Detector tuning (CUSUM/PELT) stays paused.
Results/tables are in [screening-obs-calibration.md](../docs/experiments/screening-obs-calibration.md),
[obs-signals.md](../docs/experiments/obs-signals.md) and
[obs-package.md](../docs/experiments/obs-package.md), hashes in
[obs-pelt-manifest.txt](../docs/results/obs-pelt-manifest.txt) and
[obs-i1d-package-manifest.txt](../docs/results/obs-i1d-package-manifest.txt).
## Observation export (#89)

`lab.obs_export` writes a deterministic read-only package for human or external-AI analysis:
`report.md` (goal, method, results, limitations), `metrics.json`, `evidence.json` (bounded
fragments around analyst alerts with event ids/refs, top-level marked bounded evaluator truth
section, separated resident/evaluator views and explicit `unavailable`/gaps), `manifest.json`
(versions, command, seed, input hashes) and `questions.md`. Command:
`python -m lab.obs_export --trace TRACE.jsonl --out DIR`; optional `--alerts FILE` (labelled as
caller-provided/unverified), `--results FILE`, `--seed N`, and `--event-id RUN:SEQ`, `--run RUN`,
`--resident ID`, `--tick-range START:END` (`--tick-start`/`--tick-end`) to add a bounded
`selected_evidence.json` with the context window around a selected event/run/resident/tick range
and identifiers without raising the global limits; `--pilot` prints pilot JSON. It runs the
OBS-005 analyst over resident-only events, omits resident snapshots,
redacts path/e-mail strings and keys, bounds the whole evidence file plus metrics/report/results
lists and refuses `test` splits before creating output. See
[obs-export.md](../docs/experiments/obs-export.md),
[obs-export-manifest.txt](../docs/results/obs-export-manifest.txt) and the selected-export
section in [obs-package.md](../docs/experiments/obs-package.md).

## Long real-trace observation package (p89b)

`lab.obs_package` runs the real I0 `i0_context` `val` stream (default 10 worlds x seeds 0-2,
A/B/A learning and task phases, 4431 ticks) through the read-only trace adapter and wraps
`lab.obs_export` with conversation limits (6 files, <= 192 KiB total, bounded evidence with
explicit truncation), an `index.md` and a per-seed summary. Command:
`python -m lab.obs_package --split val --worlds 10 --seeds 0,1,2 --out lab/runs/obs-package --summary lab/runs/obs-package-val.json`.
It refuses `test` before creating output, writes no raw trace to Git, adds zero resident
experiences/replays/updates and builds twice to check byte-identical determinism. The ob3
`--suite i1-stage6` mode traces real `val` I1 resident stage-6 failures through existing
`lab.i1_life` functions and `lab.obs_export` (resident only; one failed run selected via
`selected_evidence.json`; unchanged package/report limits; `--split test` refused) for the
owner/ChatGPT review. See [obs-package.md](../docs/experiments/obs-package.md),
[obs-package-manifest.txt](../docs/results/obs-package-manifest.txt) and
[obs-pelt-manifest.txt](../docs/results/obs-pelt-manifest.txt).

## Manifest

The output JSON has exactly these fields: `commit`, `dirty`, `image`, `experiment`, `python`,
`platform`, `cpu_model`, `config` (`env`, `agent`, `delay`, `k`), `split`, `episodes` (`[start, start + N]`),
`agent_seed`, `accuracy`, `trace_sha256`, `cpu_us_per_act`, `peak_rss_kib`. `trace_sha256` covers
the episode indices, every observation, action and reward; timings and RSS are not hashed.

Notes on the numbers and the boundaries:

- `cpu_us_per_act` includes the cost of the two timer calls around every `act`, so for the trivial
  control agents it is mostly timer overhead, not agent work.
- `peak_rss_kib` is the high-water mark of the whole process, so it is meaningful only for one run
  per process; two in-process runs report the same peak.
- E4 `config` replaces `delay` with `change_rate`; its accuracy is the mean reward over all ticks.
- Episodes of different delays share the cue and the distractor prefix by design: the delay only
  adds distractor ticks, it does not re-seed the episode.
- The observation-only boundary is a convention for in-process code, not a sandbox. Nothing stops
  agent code from importing the environment module.

## Meta-future screening (mf2)

`lab.skill_prospective --protocol future` reuses the S0 needs world, `RefillPlanner` and the
practice model to stage a predicted near-future need before a deadline (`none`, `random_prep`,
`prepare`, eager `current`, marked true-rule `ceiling`), reporting per-seed success, urgent ticks,
staged share, calm/urgent actions, nodes, plan-cell memory and CPU, with `test` refused.
`lab.skill_meta --protocol method` learns four logistic scoring weights over full-history mean,
recent EMA and untried features on fixed/switch/noisy train families and evaluates `fresh`,
`method`, `reset`, `knowledge` (train consequence store), fixed `memory`/`recent`/`random`
heuristics and marked `oracle` on held-out context/context_change families, separately reporting
pre-life/val experiences, updates, replays, CPU and 32/64-byte state; `test` is refused. See
[screening-meta-future.md](../docs/experiments/screening-meta-future.md) and
[meta-future-val-manifest.txt](../docs/results/skill/meta-future-val-manifest.txt).

## RET1 retention benchmark (NT3 reusable)
`lab.i1_retention` measures the existing I1 memory mechanisms on identical delivered streams
through scenarios A_A, A_B_A, A_B_C_A and A_B_repeat with checkpoints 0/16/32/64/128
observations per phase, arms `minimal` (default LatentModel), `current` (TrackedContext strong
control), `overwrite` (ModelAgent) and marked privileged `ceiling` (TrueRules, not an agent).
`run(scenario, arm, world=0, seed=0, split="val", checkpoints=...)` returns per-phase
checkpoints (probe accuracy on every scenario environment, task success, context choice with
base-pair accuracy, contexts/causes/switches/swaps), same-stream fresh twin curves, counters,
memory/state bytes and derived forgetting/recovery/interference/relearning metrics;
`evaluate(...)` adds per-seed summaries, fresh strata (floor/ceiling/other), paired
differences per world-seed/stratum and `render_report`. CLI:
`python -m lab.i1_retention --split val --worlds 8 --seeds 0,1,2 --jobs 2 --out lab/runs/ret1-val.json`;
`test` is refused by API and CLI. Results and limits are in
[i1-retention.md](../docs/experiments/i1-retention.md), manifest
[i1-retention-manifest.txt](../docs/results/i1-retention-manifest.txt).

## RET2 contextual memory vs overwrite at limited relearning budget
`lab.i1_ret2` is a thin analysis over `lab.i1_retention` with checkpoints
0/1/2/4/8/16/32/64/128 and scenarios A_B_A, A_B_C_A and A_B_repeat (same builders/arms:
`minimal` default LatentModel, `current` TrackedContext strong control, `overwrite`
ModelAgent baseline and marked evaluation-only `ceiling`). It measures return-phase
recovery speed, learning AUC (`early_auc` 0..16 and full 0..128), A-rule accuracy split
into rules not yet re-observed since the return vs already re-observed rules, wrong
context-choice share/switch counters, forgetting and intervening-world interference,
with same-stream fresh twins, fresh strata and paired differences per world-seed/stratum.
`run(...)`, `evaluate(...)` and deterministic `render_report` write JSON/markdown; `test`
is refused by API and CLI. CLI:
`python -m lab.i1_ret2 --split val --worlds 8 --seeds 0,1,2 --jobs 2 --out lab/runs/ret2-val.json`;
results and limits are in [i1-ret2.md](../docs/experiments/i1-ret2.md), manifest
[i1-ret2-manifest.txt](../docs/results/i1-ret2-manifest.txt).

## W8 retention robustness under noisy sparse overlapping contexts

`lab.i1_w8` is a thin runner/analysis over `lab/i1_retention.py` and existing agents on a
harder noisy/sparse stream: fewer repetitions (`phase_length` calibrated only on `train`,
frozen 48 for `val`), partially overlapping A/B contexts (2 of 8 rules changed, phase pair
subsets drawn with replacement from the 32 practice pairs), i.i.d. observation noise 0.2 and
2 seeded sporadic contradictions per phase. Arms are existing `minimal` (LatentModel),
`context` (TrackedContext), `window` (WindowAgent), `belief` (BeliefAgent), `overwrite`
(ModelAgent) and marked evaluation-only `ceiling` (TrueRules). Scenarios `steady` (A -> A)
and `return` (A -> B -> A); checkpoints 0/8/16/32/48. It reports false changes, mechanism
counters, knowledge/current loss, retention of A rules not re-observed since return
(`return_unseen_accuracy` primary endpoint), recovery time/AUC, interference, and separate
experiences/updates/predictions/replays/CPU/state bytes/memory, with per-world-seed rows,
fresh strata and paired differences; `test` is refused by API and CLI. CLI:
`python -m lab.i1_w8 --split train --calibrate --worlds 4 --seeds 0 --candidates 24,32,48 --out lab/runs/i1-w8-cal.json`
and `python -m lab.i1_w8 --split val --worlds 8 --seeds 0,1,2 --phase-length 48 --jobs 2 --out lab/runs/i1-w8-val.json`.
Results and limits are in [i1-w8.md](../docs/experiments/i1-w8.md), manifest
[i1-w8-manifest.txt](../docs/results/i1-w8-manifest.txt).

## Memory growth of the current resident (MEM1)

`lab.mem_growth` runs one uninterrupted I1e resident (`minimal` default, `current`
`TrackedContext` strong control and marked privileged true-rules `ceiling`) through
existing `perf_life._I1DRunner` stage cycles at 1x/4x/16x in stable, cyclic and variable
worlds on `val`, reusing `long_life` persistent/planning byte helpers and `perf_life`
state save/restore/RSS/CPU helpers. Checkpoints report per-structure entries (contexts,
log, model pairs/pending, cache, plans, harness stage log, skills, VOI), persistent vs
temporary planning bytes, full state bytes, save/restore and prediction cost, RSS vs
Python object size, per-tick CPU samples and counters (experiences, delivered/own,
updates, replays, predictions) separately; growth slopes per 1000 experiences classify
bounded/sublinear/linear with per-world intervals. No resident algorithm or shared
runtime is changed; 64x is a documented cost decision; timings on a shared host are not
citable; `test` is refused by API and CLI. Results and before/after validity are in
[mem-growth.md](../docs/experiments/mem-growth.md) and manifest
[mem-growth-manifest.txt](../docs/results/mem-growth-manifest.txt).

## Long-life memory limits, eviction and restore (MEM2)

`lab.mem_growth2` extends MEM1 to 64x uninterrupted lives of the same I1e resident
(`minimal`, `current` strong control and marked privileged `ceiling`) on `val` (variable
worlds, minimal worlds 0-1, controls world 0, seed 0, lengths 1/4/16/64). It reuses MEM1's
runner/checkpoint/slope helpers (`lab/mem_growth.py`, validation now up to 128) and adds:
per-cause/context capacity limits (4 causes; finite 2048-pair table per cause, 8192
total), an evaluate-only temporary observer on `LatentCauseAgent._append_cause` that
records evicted cause id/index/weight/last touch/pairs/age and checks the existing minimum
`(last,index)` non-active LRU policy, per-cycle task effectiveness/retention trends
(stage1/2/3/4/5/6 early vs late, 0.2 threshold), late-half stabilization slopes for
memory/state/CPU, full-resident save/restore checks with canonical state hash and action
hash at each length, and an explicit organism-vs-benchmark split: `organism_state_bytes`
is pickle size of learned model/VOI state and RNG only; `benchmark_state_bytes` reports
excluded world env (`world_state_bytes`), stages, transition stats/diagnostics/caches and
privileged truth, with separated `organism_python_bytes`/`benchmark_python_bytes`.
No resident algorithm or shared runtime is changed; timings on a shared host are not
citable; 128x is a documented cost decision; `test` is refused by API and CLI. Results and
before/after validity are in [mem-growth2.md](../docs/experiments/mem-growth2.md) and
manifest [mem-growth2-manifest.txt](../docs/results/mem-growth2-manifest.txt).

## LOOP1 S0 integrity harness

`lab.loop1_world` defines the minimal deterministic 2D world (7x7 grid, walls, two decaying
needs, one resource cell per need with finite stock/recharge and hidden availability schedule,
six actions, radius-2 local sensor patch or whole-map 7x7 view, six independent flags
`partial_view`, `two_needs`, `exploration`, `delayed_consequence`, `availability_change`,
`midlife_change`). Full-view controls observe all 49 map cells at every body position;
`exploration=True` places both resources outside the radius-2 patch for every allowed start
(24 interior starts; the centre is excluded with an explicit `ValueError` and no silent
fallback; geometry/base state stays comparable across toggle variants). The public
`Observation` whitelist is exactly `version`, `sensor_patch`, `own_needs`, `last_outcome`,
`done`; the world/body seeds derive deterministically from `(split, world index)` via
`lab.env.derive_seed`. `lab.loop1_contract` keeps `World`, `Body`,
`Brain` (counter contract plus memoryless test stubs `RandomBrain`/`ReactiveBrain`), separate
`Evaluator` and `Runner`, with per-component RNGs, versioned snapshots, atomic checksummed
`save_state`/`load_state` and `swap_brain`. `lab.loop1_s0` is the `val` integrity harness and
CLI:

```sh
python -m lab.loop1_s0 --split val --worlds 3 --seeds 0,1,2 --ticks 32 --out lab/runs/loop1-s0-val.json
```

It reports per-world/seed/brain rows for determinism, mid-life save/restore, fresh-brain swap,
separate counters (`own_exp`, `delivered_exp`, `updates`, `replays`, `predictions`,
`decisions`), CPU and state bytes; `test` is refused by API and CLI, the stubs are not a
candidate architecture, and no capability claim is made. The static I1e interface check records
that an 8-bit item/op adapter cannot injectively represent the 2D patch/needs observation
(70.1-bit lower bound vs 8 bits), so the candidate adapter is deferred and variants are
documented instead of forking algorithms. See
[loop1-s0.md](../docs/experiments/loop1-s0.md) and manifest
[loop1-s0-manifest.txt](../docs/results/loop1-s0-manifest.txt).

## LOOP1 S1 control/toggle calibration

`lab.loop1_s1` is the S1 calibration module on the frozen S0 world/contract (`train`
calibration, `val` screening, `test` refused by API and CLI): observation-only
controls `random`, `reactive`, `wall_follower`, bounded explicit-memory `planner`
(local patch map + BFS node limit 64), tabular `q_learning`, shortcut probes `camper`
and `cyclic`, and a marked privileged evaluator-only `ceiling` using true map, needs,
stocks/timers and schedule. It runs one-factor difficulty toggles from full defaults,
shortcut checks (camping, periodic schedules, held-out layouts, cyclic policy,
evaluator-only `NoNeedsWorld`), per-world/seed rows, separate counters
(`own_exp`, `delivered_exp`, `updates`, `replays`, `predictions`, `decisions`), CPU
and state/brain bytes, and renders JSON-derived tables. CLI:

```sh
python -m lab.loop1_s1 --split train --calibrate --worlds 6 --seeds 0,1,2 \
  --candidates 64,96,128 --out lab/runs/loop1-s1-cal.json
python -m lab.loop1_s1 --split val --worlds 6 --seeds 0,1,2 --ticks 64 \
  --out lab/runs/loop1-s1-val.json
```

The recorded `train` calibration froze 64 ticks; `val` screening found the criterion
not met (planner median 1.000 saturated, ceiling 1.000, random 0.609; five toggles
0.000 and exploration +0.391 for reactive only; camper/cyclic 0.609; needs-off
changes outcome), so S1 does not allow S2 yet and the world needs a difficulty
change. Shared-host timings are not citable; no candidate/M2 claim. See
[loop1-s1.md](../docs/experiments/loop1-s1.md) and manifest
[loop1-s1-manifest.txt](../docs/results/loop1-s1-manifest.txt).

## Tests

```sh
python -m unittest discover -s lab/tests -t .
```
