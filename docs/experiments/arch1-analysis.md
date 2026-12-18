# ARCH1: architecture analysis for the spatial organism (V1-V4) and the smallest S2 candidate

Date: 2026-12-18. Status: **documentation and architecture analysis only** (spec arch1 v1); no
implementation, no shared-runtime change, no new experiment, no new run, no new test block and no
new dependency. Only `docs/experiments/arch1-analysis.md` and the index entry in `docs/index.md`
were changed. Existing results, thresholds, commands and manifests are unchanged. All `val` data
quoted below are existing JSON-derived tables from committed manifests/screens; `test` is untouched
and remains refused by the existing APIs/CLIs. This document does not accept M2-0, does not
register a threshold and does not authorize implementation; owner decisions remain with the owner.

`[F]` marks a recorded fact with its source; `[A]` marks an assessment/recommendation, not a
measured result. Differences below 0.2 are inconclusive; saturated floor/ceiling cells are not an
architecture verdict.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: LOOP1 S0 showed a thin no-loss 8-bit adapter does not exist (`injective_8bit_mapping_possible=false`, `thin_adapter_feasible=false`) and left V1-V4 as an owner decision. This analysis compares V1-V4, identifies concrete reuse and 8-bit coupling, separates which organism functions can be separated without assuming separate modules, and fixes the smallest sensible S2 candidate, one simple baseline and the result-driven decision before any implementation or compute is spent. Cost is documentation only; no new empirical run is claimed. |
| 1 | Claim and limits: supports only an architecture/reuse assessment over the existing 8-bit family, the frozen 2D LOOP1 S0 contract, and the recorded `val` screens (`W8`, `W9`, `CTX2`, `NT4`, I1e/GAP1/COV1). It is not a capability result, not a new architecture ranking, not a promise that V3-min works, no `test` or M2 claim, and does not promote any existing model into the spatial default. |
| 2 | Shortcuts and leakage: no new data or code. The analysis flags the V1 proxy information loss (`70.1` bits observation lower bound vs 8-bit item), keeps the candidate observation-only through the existing whitelist (`version, sensor_patch, own_needs, last_outcome, done`), forbids oracle/privileged information inside an agent, and keeps oracles only as a marked evaluator-only ceiling. `test` refusal remains required and unchanged. |
| 3 | Controls: S2 uses one strong simple baseline (explicit-memory map + shortest-path planner, same partial sensor/no privileged map) plus the required random floor and marked evaluator-only ceiling; candidate ablations would only be added if S2 positive and owner-approved. Existing negative controls (overwrite/window/belief/context/latent/ceiling, fresh twins, steady no-change, copy-only privileged diagnostics) are cited rather than replaced. |
| 4 | Discriminating difficulty: proposals keep the `>= 0.2` practical threshold, the 0.8 normalized target, and the rule that floor/ceiling-saturated cells are inconclusive, not negative. S1 must still show strongest simple control below 0.8 and ceiling `>= 0.8` and `>= 0.2` above random; if not, stop/re-scope instead of comparing architectures on a saturated task. |
| 5 | Fair comparison: S2 candidate and baseline share world seeds, starts, observation/action contract, tick/experience budgets, evaluation slices and cost accounting; only the brain changes. Experiences (`own_exp`, `delivered_exp`), replays, updates, predictions, decisions, CPU and state/RSS are reported separately per world-seed; shared-host timings are marked non-citable. |
| 6 | Generalization: S2 holds out new `val` worlds/seeds, parameter values and at least one new layout/availability configuration; calibration only on `train`/`val`, never `test`; no claim across task families without a registered held-out family. V1..V4 conclusions are limited to the documented 8-bit and 2D families. |
| 7 | Outcomes and uncertainty: this round adds no empirical result; all quoted numbers come from existing JSON-derived manifests (per-seed rows/ranges where available) and keep their small-sample limits. Future S2 must report per-world-seed rows, curves, failures/timeouts and `n/a`, not only medians; no CI/p-value claim is made here. |
| 8 | Lifelong residents and cost: the S2 candidate is one uninterrupted brain, observation-only, with versioned separate world/body/brain snapshots and no reset. CPU/RAM state targets are the existing `<= 0.4 ms/tick` practical target and Wyse 30-40 %/50 % requirements; no Wyse proof is claimed and shared-host numbers stay non-citable. Memory migration is explicit versioning/refusal, not lossy conversion. |
| 9 | Next smallest test: owner approval, then S2 on the frozen S0 harness comparing the V3-min candidate against the explicit-map baseline plus random floor and marked ceiling. Positive: candidate reaches normalized >=0.8, >=0.2 over baseline and valid cost -> keep candidate for S3; negative/inconclusive after one difficulty change: do not add mechanisms or integrate I1e, keep the simple baseline and record negative/unresolved. No broad matrix. |

## Evidence base (facts)

- **Loop1 S0 integrity (`val`)**: 18/18 rows deterministic, save/restore-preserving and
  brain-swap-preserving on 3 worlds x 3 seeds x 2 stubs; separate counters all `own_exp=32`,
  `delivered_exp=32`, `updates=0`, `replays=0`, `predictions=0`, `decisions=32`; state bytes
  27,926-28,011; shared-host CPU 87.4-100.9 us/tick (not citable); process peak RSS 109,812 KiB.
  Observation whitelist, action effects, `test` refusal API+CLI and hidden-truth isolation are
  tested (`docs/experiments/loop1-s0.md:116-163`, `docs/results/loop1-s0-manifest.txt:1-13`).
  `[F]`
- **S0 adapter check**: a 25-cell patch over 5 codes plus two needs (65 values) has a cheap lower
  bound `25*log2(5) + 2*log2(65) = 70.1` bits versus an 8-bit `Item` (8 bits); the existing
  `I0Agent.decide(item, goal)` / `LatentModel.observe(item, op, result)` /
  `GapVoiAcquirer.choose(state)` / `LearnedVoiAgent.act(observation)` interfaces use 8-bit items
  and 8 operations or the E5a probe/cost schema (`docs/experiments/loop1-s0.md:61-78`,
  `docs/results/loop1-s0-manifest.txt:8`). `[F]`
- **LOOP1 design**: the 2D contract fixes `Observation` to five whitelisted fields, 6 actions,
  7x7 deterministic grid, two decaying needs, finite stock/recharge and hidden availability
  schedules; its controls include explicit-memory map + shortest-path planner as strong simple
  control and marked evaluator-only ceiling; S2 is gated on S1 calibration and requires normalized
  >=0.8 and >=0.2 over the strongest simple control (`docs/experiments/loop1-design.md:68-164,
  189-234, 305-353`). `[F]`
- **GAP1/COV1**: there are no class A gaps; C gaps cover adaptation, retention/robustness,
  generalization/2D, exploration/acquisition, skills/composition, integrated-resident ablations
  and long-term plasticity; cost/perf is C, migration/continuity B, causal/observation D.
  Existing evidence is saturated or floored in many cells and differences <0.2 are inconclusive
  (`docs/experiments/m15-gap-matrix.md:15-55`, `docs/experiments/m15-coverage-analysis.md:24-165`).
  `[F]`
- **W8 (`val`)**: 288 rows; `return_unseen_accuracy` medians minimal 0.406, context 0.391,
  belief 0.422, overwrite 0.469, window 0.516, marked ceiling 1.000; no arm reaches +0.2 over
  overwrite and window (largest absolute paired median 0.109); steady current-knowledge loss
  median 0.000 (max 0.125) for every arm; fresh strata floor 19 / other 5 / ceiling 0
  (`docs/experiments/i1-w8.md:174-201`, `docs/results/i1-w8-manifest.txt:64-136`). `[F]`
- **W9 (`val`)**: after 1000/4000/10000 prior ticks the experienced resident reaches 0.000-0.125
  new-task rate at frozen budget 32 while the identical-stream fresh twin reaches 0.375-1.000;
  fresh world 1 is 1.000, so the registered verdict is `inconclusive_fresh_saturation`;
  negative transfer is supported (conflict 0.625-0.750; privileged cleanup restores 0.375-1.000
  in every row), capacity expansion gives 0 lift, evictions are 0 except 2, and state grows to
  162/494/1057 KB (context), 72/102/106 KB (overwrite), 13/50/75 KB (latent) at 1000/4000/10000
  (`docs/experiments/i1-w9.md:88-179`, `docs/results/i1-w9-manifest.txt:3-42`). `[F]`
- **CTX2 (`val`)**: on frozen CAL7 partial at fixed NT4 main checkpoint 64 (change strata
  3 floor / 9 ceiling / 18 other; steady 0/4/26), `E_early_context`, `a_first_contradiction`
  and `c_no_log_context` each gain median +0.250 solved over `A_minimal` in change (other +0.250)
  but none beats `B_fresh` (median 0.000; pooled 40/47/40 vs 72/120), all active arms fail
  change retention (early arms extra -0.250 old-task vs A), E fails component growth 30/30
  (log 286-292 entries, return state ratio 1.647), c removes the log but still fails retention
  and shows steady model switches/creates, and `diag_old_context` recovers probe knowledge by
  median +0.239 but old task only 0.000. Decision: negative/tradeoff; keep minimal default; no
  mechanism promoted (`docs/experiments/i1-ctx2.md:181-472`,
  `docs/results/i1-ctx2-manifest.txt:5-26`). `[F]`
- **NT4 and I1e context**: NT4 replicated negative transfer and E's partial +0.250 advantage but
  E failed retention and component growth (`docs/experiments/i1-nt4.md:317-463, 535-611`).
  I1e default `minimal` is `LatentModel` + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`;
  `with_sf` never becomes ready and matches minimal, `with_skills` stage-6 gain is matched by
  `minimal_extra` identical extra experiences (difference 0.0), and stage-6 after-life is 0.250
  vs fresh 1.000 (`docs/experiments/i1-integration.md:770-839, 1090-1186`). `[F]`

## Variant comparison V1-V4

| Variant | What it does / reuse | 8-bit dependency and information-loss risk | CPU/RAM evidence and memory migration | Generalization | Implementation complexity | Assessment |
|---|---|---|---|---|---|---|
| **V1 lossy adapter** | Thin wrapper around `I0Agent`/`LatentModel` encoding a small item proxy (e.g. current cell + need bucket); actions mapped to 8 ops. | Hard 8-bit dependency: `BITS=8`, `OPS=8`, `Item` tuple, 256 states (`lab/skill.py:18-19,56-58`); proxy cannot preserve 70.1 bits of observation (`loop1-s0.md:70-73`). Loses patch geometry, unknown cells, need levels, stock/recharge/schedule, `last_outcome`; aliasing distinct spatial states is guaranteed. | Cheapest code (~150-250 LOC, S0 estimate `loop1-s0.md:82-85`); adds proxy conversion to existing model cost (~0.38-0.44 ms/tick I1e minimal, state 29-33 KB, shared host non-citable `i1-integration.md:774-776`), but no new spatial state is actually stored; old 8-bit memory cannot represent 2D state so migration is not meaningful. | Negative/ablation-only: cannot represent spatial structure or held-out layouts; tests the proxy, not spatial cognition. | Low (~150-250 LOC) but requires a lossy mapping and a marked ablation label. | **Reject as S2 candidate.** Keep only as an optional marked lossy-control ablation if the owner wants to demonstrate that the 8-bit representation cannot answer spatial questions. Any "success" would be a proxy result, not a spatial resident. `[A]` |
| **V2 generalise 8-bit runtime** | Extend `skill_i0`, `skill_thinking`, `skill_latent_life`, `skill_model`, `skill_agent` to variable-size states/actions and 6 spatial actions. | Removes fixed width, but all existing model/planner internals assume binary `Item` tuples, `range(OPS)`, goals as items, 256-node exhaustive plan, and `FeatureModelAgent` per-bit decision trees (`lab/skill_model.py:18-37,120-180`; `lab/skill_agent.py:9,62-113`; `lab/skill_thinking.py:50-275`). Generalizing feature trees to 5-valued cells/needs and 49 cells is a substantial redesign, not a wrapper. | S0 estimate ~300-600+ LOC with shared-runtime edits/fork risk and regression reruns (`loop1-s0.md:86-89`); existing I1d reference is already 533-686 us/real tick, state 0.66-1.27 MB, RSS ~42-46 MiB process on shared host (`perf-life-merge-manifest.txt:36-41,80`); memory growth/linear context and eviction costs are unresolved (`mem-growth2-manifest.txt:38-45`). Migration requires new state schema; old 8-bit learned tables cannot be converted injectively. | Potentially can test existing algorithms on 2D, but carries unresolved W8/W9/CTX2 failures (no retention gain; long-life negative transfer; context tradeoff) into the new world before the spatial family has shown a reason to use them. | High (~300-600+ LOC plus shared-runtime changes, regression suite and coordinator approval); breaks the no-parallel/shared-runtime rule without approval. | **Reject for S2 now.** Not the smallest candidate and does not address the measured memory/retention failures; revisit only if a written question requires a generalized shared runtime. `[A]` |
| **V3 reuse primitives + spatial state + planners** | Keep the spatial contract (`Observation`, actions, body/world/brain separation) and reusable cognitive *patterns* (counters, resumable bounded planner, save/version/refusal, planner/action-choice separation, need-urgency logic) with a spatial state representation; no automatic `LatentModel`/`TrackedContext` promotion. | Spatial state removes the 8-bit width bottleneck if geometry/unknown/needs/availability are represented explicitly. Direct code dependency is still severe: `I0Agent`/`Searcher`/`Thinker` index `Item`/`OPS`; `grid.py` is 3-action heading control; `FeatureModelAgent` decision trees are 8/9-bit binary; `LatentModel`/`TrackedContext` use `(op,item)` tables/logs. Naive flattening of the 5x5 patch into a tuple still loses geometry unless coordinates/relative frame are kept. | S0 estimate ~400+ LOC new mechanism (`loop1-s0.md:90-92`); candidate-specific cost is not measured yet. Existing reusable pieces have measured costs: I1e minimal ~381-438 us/tick mean, state 28.9-33.3 KB; current context ~397-456 us, state 34.4-40.6 KB; `with_sf` 660-755 us, state 43-67 KB; `with_skills` 431-436 us, state 35.8-37.8 KB (all shared host, non-citable `i1-integration.md:774-794`). New spatial schema must be versioned; old memory is not migrated. | Directly tests a new 2D partial-view family; keeps the reuse surface explicit and can hold out layouts/schedules. However, reusing existing planners unchanged is not possible; it needs a small spatial planner or a generalized planner decision. | Medium-high: spatial memory + consequence model + need policy + small resumable planner in new module(s); no shared-runtime edit. Still risks duplicating planner algorithms if not bounded by KISS/YAGNI. | **Use only the minimal subset (V3-min) as the S2 candidate after owner approval**, with simple overwrite/window memory and no automatic `LatentModel`/`TrackedContext`/SF/skills/VOI. Reusing "existing planners" means reusing the planner *pattern/budget/invalidations*, not copying 8-bit code unchanged. `[A]` |
| **V4 defer direct I1e integration** | Do not integrate `LatentModel`, `I0Agent`, `GapVoiAcquirer`, `LearnedVoiAgent`, `TrackedContext`, SF or skills into the spatial organism now; keep the S0 contract and use only the small V3-min candidate for S2. | No 8-bit dependency enters the spatial brain; no lossy mapping and no 8-bit state migration. The risk is giving up existing capability reuse, but those mechanisms have no demonstrated spatial transfer and their own screens are negative/inconclusive. | Zero new integration code/cost now; S0 harness already runs stubs at ~87-101 us/tick and ~27.9-28.0 KB state on shared host (not citable, `loop1-s0-manifest.txt:7,13`). Avoids carrying I1e state (29-67 KB, or 0.66-1.27 MB for I1d reference) and avoids any old-to-spatial migration. | Leaves spatial generalization to the new minimal candidate/baseline; no claim that old I1e abilities transfer. | Lowest integration complexity; only the S2 candidate code is new. | **Recommended for the I1e path:** defer direct I1e integration; combine with the V3-min candidate below for S2. No automatic promotion of `LatentModel` or `TrackedContext`. `[A]` |

### Negative-result constraints that shape the choice

- **W8** says on a noisy/sparse partially overlapping stream no tested contextual/trust memory
  beats simple `overwrite`/`window` by >=0.2 on retention of not-re-observed rules, and
  `overwrite`/`window` remain the default choice (`i1-w8.md:223-231, 263-267`). `[F]` Therefore
  the S2 candidate should start with a simple bounded overwrite/window rule for availability and
  consequence memory, not a new latent-cause/context module. `[A]`
- **W9** says after long life the existing resident suffers negative transfer from old conflicting
  entries (cleanup restores fresh-level learning), capacity is not the bottleneck, fresh world 1
  is saturated so the registered verdict is inconclusive, and state/CPU grow with life
  (`i1-w9.md:129-179`). `[F]` Therefore copying old memory into the spatial world is risky and
  any old-to-new migration must be refused or explicitly versioned, not silently replayed. `[A]`
- **CTX2/NT4** say early contradiction reaction gives +0.250 median adaptation over minimal on
  non-saturated `other` rows but fails change retention, adds steady switches/creates, and E's
  observation log is unnecessary memory cost; no mechanism was promoted
  (`i1-ctx2.md:411-472`). `[F]` Therefore no automatic `TrackedContext` (and no automatic
  `LatentModel`) promotion; no observation-log/replay memory in S2. `[A]`

## Possibility of separation (where it pays and where it does not)

| Function | Separate boundary? | Where separation pays / where it does not | S2 scope recommendation |
|---|---|---|---|
| Perception representation | **Yes, strongly.** | Already separated by the S0 contract: `World.observe` builds the whitelisted `Observation` (`lab/loop1_world.py:92-105,239-246`) and `Runner.step` passes only `Observation` to the brain (`lab/loop1_contract.py:206-228`). This boundary enforces leakage isolation, brain swap and testability; keep it frozen. | Keep existing `Observation`/`Action` contract unchanged; no new fields. `[A]` |
| Spatial memory | **Boundary yes, separate module not required.** | Perception is instantaneous; assembling the observed patch into a body-anchored/relative spatial memory across moves is a distinct stateful function and is the main new piece. It pays to keep it behind a small query/update interface (cells, unknown, age, stock hypothesis) so planner/model/controls can share it, but a single small class inside the candidate is enough; multiple modules would add overhead without evidence. | One bounded spatial belief/map updated from `Observation` and known action outcomes; explicit `unknown`; no hidden coordinates. `[A]` |
| Transition model and consequences | **One model interface, split fields not modules.** | Movement (moved/blocked) and resource consequences (consume/refill, depletion/recharge, hidden closures) are both action -> next-observation/need outcomes and share observation parsing and credit assignment. Splitting them into separate algorithms would duplicate update/age logic and make inventory/controls harder. It pays to keep separate *fields/queries* (cell occupancy/availability, last seen/stock estimate) inside one consequence model so the planner can reason about immediate vs delayed consequences. | One simple bounded consequence model with overwrite/window updates and age/recency; no LatentModel/context/log. `[A]` |
| Contextual memory | **Do not make a separate module now.** | CTX2 and W8 show no mechanism gain over simple overwrite/window and CTX2 shows retention/steady/memory failures; W9 shows old-entry interference. Context can be carried implicitly as age/timestamp/recency in spatial and consequence memory; a separate cause/context/switch module would add complexity without a registered hypothesis. Revisit only if S2/S3 shows >=0.2 contextual gain with retention <=0.1 and bounded memory. | No separate context module, no observation log/replay; age/recency fields only. `[A]` |
| Homeostatic motivation | **Separate policy from planner; reuse concept, not 8-bit code.** | Two needs live in `Body` and are public observations (`lab/loop1_world.py:108-134,239-246`). Choosing which need to satisfy (urgency, deadline/slack, expected travel) is separable from computing a path and pays because `two_needs` is an independent toggle and simple `fixed`/`greedy`/`plan` controls already exist as concepts (`lab/skill_needs.py:153-204`). The existing code itself indexes 8-bit bits and `PLAN_NODES=2*(1<<BITS)=512` (`lab/skill_needs.py:25-28,49-82`), so copy only the policy shape/urgency idea, not the 8-bit implementation. SF/weighted full lookahead is not default: GAP1 reports simple planner within 0.2 and full SF costs/benefits unresolved (`m15-gap-matrix.md:25`). | Simple need-score selection using own need levels and estimated travel/availability; no SF/skills; keep `fixed`/`greedy` as simple ablations only if owner registers them. `[A]` |
| Planning and action choice | **Separate model query from bounded search; keep action policy small.** | Planning over believed spatial states is separable from the memory/model via a `predict(state, action)` query and a shared per-tick node budget; this pays for reuse across controls/ablations and for invalidation/verification tests. The existing resumable-bounded pattern (`Searcher`/`Thinker`/`I0Agent` shared 16-node budget, `skill_thinking.py:50-275`, `skill_i0.py:134-205`, `m15-gap-matrix.md:24`) is conceptually reusable, but its code is coupled to `Item`/`OPS`/8-bit goals, and `lab/grid.py:53-95` is a 3-action heading BFS; neither fits the 6-action loop1 contract unchanged. Action choice (need score + plan execution + fallback/stay/explore) can remain one small policy layer; splitting it further is unnecessary at S2. | Small bounded spatial planner/controller in the candidate module, reusing budget/resume/invalidation patterns; no shared-runtime edit, no separate planner framework. `[A]` |

Overall `[A]`: separation pays at the **external contract** (world/body/brain/evaluator,
observation whitelist, snapshots), at the **model query vs planner** boundary, and at the
**need-policy vs path-planner** boundary. It does not currently pay to build separate latent-cause,
contextual-memory, SF or VOI modules: the recorded negative/tradeoff results do not justify them
in S2 and would inflate implementation and cost.

## Concrete reuse inventory and 8-bit dependencies

| Fragment (file:line) | Reuse / dependency | Risk or decision |
|---|---|---|
| `lab/env.py:15-28` `SPLITS`, `derive_seed` | Directly reusable split/seed utilities; independent of 8-bit representation. | Keep as-is; no new RNG scheme. `[F]` |
| `lab/loop1_world.py:16-36,92-105,108-139,142-288` | Frozen spatial spec, whitelisted `Observation`, `Body`, `World`, 6 actions, snapshots and `test` refusal. Reuse unchanged. | This is the S2 contract; no 8-bit dependency. Do not alter flags/thresholds. `[F]` |
| `lab/loop1_contract.py:21-83,86-199,206-340` | Brain counter contract, `Runner`, `Evaluator`, separate snapshots, `swap_brain`, checksummed atomic save/`.prev` and version refusal. Reuse pattern/interface for S2 candidate. | `BRAIN_KINDS` currently has only test stubs; S2 adds a brain kind/implementation, not a change to existing primitives. `[F]` |
| `lab/skill.py:18-53,56-64` `BITS=8, OPS=8, Item, Rule, World.apply` | Defines 8-bit binary item/op transition world used by I0/I1 models and all I1 experiments. | Hard dependency: cannot represent 5-valued spatial cells, 6 actions, needs 0..64, partial patch geometry; do not map S2 state onto it. `[F]` |
| `lab/skill_agent.py:9,12-113` `MAX_NODES=256`, `PlanningAgent` | Planner pattern (cache/reuse, node budget); actual code assumes `Item` states, `range(OPS)`, goal as `Item`. | Reuse pattern only; do not edit shared `PlanningAgent` for V2 without approval. `[F]` |
| `lab/skill_model.py:18-37,102-180` `FeatureModelAgent` | Per-bit decision trees/sensor schema migration idea; exact pair table `_results` keyed by op int/item. | 8-bit/9-bit binary only (`item_schema` rejects other widths; wider item clears trees); cannot encode 25-cell patch/needs directly; reusing it is V2-scale work. `[F]` |
| `lab/skill_thinking.py:40-275` `Rules`, `Searcher`, `Thinker` | Resumable BFS, node budget, prediction verification/invalidation and branch finding; `Searcher` state is `Item` or `(Item, left-bit)` and loops `range(OPS)`. | Reuse budget/resume/verification *pattern*; existing code cannot plan over 2D belief/multi-need state without generalization. `[F]` |
| `lab/skill_i0.py:84-246` `TrueRules`, `I0Agent` | `I0Agent.decide(item, goal)`/`observe(item,op,result)`, shared node budget across verification/search, invalidation causes; `TrueRules` is a marked ceiling. | 8-bit `Item`/`OPS` and `_results[op][item]`; not directly reusable; marked ceiling pattern reusable only as evaluator-only, never an agent. `[F]` |
| `lab/skill_latent.py:46-158` `Cause`, `LatentCauseAgent` | Bounded CRP mixture over compact per-cause pair tables; no log/replay. Interface is `observe(item, op, result)` and `predict(item, op)` returning `Item`. | Coupled to 8/9-bit model internals; records W8/W9 negative/insufficient retention evidence and negative transfer; not promoted to spatial default. `[F]` |
| `lab/skill_latent_life.py:143-180,422-560` `LatentModel`, `_SFManager` | `LatentModel` wraps causes with `current`/`models`; `_SFManager` implements bounded per-context SF cache/jobs and fallback. | SF cost/state higher (`with_sf` 43-67 KB, 616-756k us total vs minimal 29-33 KB, 356-432k on shared host) and no ready policy under 16-node budget (`i1-integration.md:777-779,818-825`); defer. `[F]` |
| `lab/skill_belief.py:39-116,119-157` `BeliefAgent`, `TrackedContext` | Per-pair confidence/decay and context switch/replay wrappers; keys `(item, op)`. | Context/log costs and CTX2/W8 failures; no automatic promotion; per-pair confidence is an optional simple control concept only. `[F]` |
| `lab/skill_context.py:58-123` `ContextAgent` | One model per context plus `log`/`histories`/replay/repair on exact contradiction. | Depends on hashable `Item` tuples and `_exact`; log growth (E log 286-292 entries; 30/30 component growth rows CTX2) and retention tradeoff; do not reuse as S2 memory. `[F]` |
| `lab/skill_needs.py:25-82,85-204` `MAX_LEVEL`, `needs_task`, `refill_plan`, `PlanCache`, `select_need`, `run` | Two-need decay/refill policy, slack-based need choice, resumable plan cache concept. | Strongly 8-bit (`BITS`, `PLAN_NODES=2*(1<<BITS)`, `item[bit]`, `range(OPS)`, `env.apply(item,op)`); copy policy concept only; do not import code into spatial runtime. `[F]` |
| `lab/skill_options.py:32-74` `BITS=16, OPS=12`, `Option` | Option discovery/initiation/effect macros and selective update interface pattern. | Separate 16-bit/12-op family and GAP1/COV1 says skill gain unresolved; not needed in S2; defer. `[F]` |
| `lab/e5a_voi.py:26-38,335-379` `LearnedVoiAgent` | Learned reliability counts for 4 probe properties and expected-VOI formula; binary schema `P=4, OBJECTS=2`. | Not the spatial observation/action schema; no gain over simple rules in E5a5/COV1; no automatic VOI component in S2 (`m15-gap-matrix.md:34`). `[F]` |
| `lab/i1_life.py:197-280,594-605,2674-2732` `SelfAcquirer`, `GapVoiAcquirer`, `Resident`, `_i1e_resident` | Active acquisition pattern and I1e default builder (`LatentModel(4)+I0Agent+GapVoiAcquirer+LearnedVoiAgent`). | All acquisition methods loop `OPS` and `_model_exact` 8-bit tables; I1e is the deferred candidate; `no_gap_voi` and `minimal` are inconclusive on prior-life benefit and stages 5-6 have negative/tradeoff results (`i1-integration.md:798-839`). `[F]` |
| `lab/skill_save.py:64-79,82-215,260-298` | Generic object pack/unpack whitelist, RNG serialization, state hash, atomic save/load and `.prev` pattern; version/schema refusal. | Whitelist coupled to I0/I1 classes; `Resident` bundles agent+env; schema 1->2 migration only 8-bit+1 sensor (`skill_model.py:112-118`). Reuse pattern, not old schema; S0 already has separate world/body/brain snapshots. `[F]` |
| `lab/grid.py:8-23,26-95` | 2D grid walls, movement, BFS planner and 17-cell cone layout. | Actions are `FORWARD/TURN_LEFT/TURN_RIGHT` with heading, not loop1's 6 absolute actions; BFS state is `(pos, heading)`. Do not change shared E3a/E3b code for S2; use pattern only. `[F]` |
| `lab/agents.py:15-123` | Simple random/reactive/adaptive/frozen control patterns for E1 tuples. | Observation schema differs; reuse policy patterns only, not code. `[F]` |

**8-bit dependency summary**: the existing skill/I1 runtime is effectively a binary 8-bit
(main family) or 16-bit/12-op (options) tuple-item world with `OPS` fixed operations and per-bit
feature models. The spatial world needs 5 cell codes, 25-cell local patches, two 65-level needs,
6 actions, spatial coordinates/pose belief, stock/recharge and hidden schedules. There is no
injective mapping; any V1 adapter is lossy by construction, and V2 is a runtime-design change,
not a thin reuse. `[F]`/`[A]`

## Measured CPU/RAM evidence (from manifests; shared-host timings non-citable)

| Source/run | Measured fields (JSON-derived) | Citable? |
|---|---|---|
| LOOP1 S0 `random`/`reactive` stubs, 32 ticks (`docs/results/loop1-s0-manifest.txt:7,13`, `loop1-s0.md:126-157`) | CPU 87.419-100.897 us/tick; state 27,926-28,011 B; 18/18 deterministic/save/restore/brain-swap; process peak RSS 109,812 KiB | No (shared host; process-wide RSS) |
| I1e r3 variants, 3 worlds x 3 seeds (`i1-integration.md:770-794`) | `minimal` CPU mean 381.4-438.5 us/tick, p95 ~762-764 us, state 28,801-33,312 B; `with_sf` 660.5-754.7 us mean, state 43,315-67,093 B; `with_skills` 431.2-435.9 us mean, state 35,820-37,759 B; `current` 397.2-456.4 us mean, state 34,435-40,586 B; ceiling 354.2-355.5 us mean, state ~9.1 KB | No (shared/parallel host) |
| I1d perf-life merge reference (`perf-life-merge-manifest.txt:24-44,80`) | `i1d` resident 533.3-685.9 us/real tick (p95 ~739 us; p99 ~1.1-1.3 ms; max outliers 333-426 ms); state 655,313-1,273,533 B; save/restore 7-17 ms; process RSS peak 42-46 MiB (delta/res 4.8-5.3 MiB); `i0` resident 621-648 us/tick, state 245-254 KB; replay 0 | No (shared dirty dev host; not Wyse) |
| MEM2 64x minimal/current (`mem-growth2-manifest.txt:37-46`) | minimal 64x organism state 39,874-50,869 B (median 45,371.5), total state 81,723-95,576 B (median 88,649.5), CPU median 357 us/tick, 89/89 LRU evictions, contexts cap 4, pair limit not reached (max 309/cause; total 785/8192), all 16 restore hashes match; current context state 1,255,187 B, 72 contexts, log 10,238, 7,649 replays, linear growth | No (shared host) |
| W8 `val` (`i1-w8.md:203-219`) | Return state medians: minimal 21,919 B, context 47,699 B, window 13,985 B, belief 11,227 B, overwrite 10,984 B; steady 10,594-39,090 B; replays 0 except context 32-171; updates 28-123 per phase; shared CPU non-citable | No (shared host; state structural) |
| W9 `val` (`i1-w9.md:163-173`, manifest `:42`) | Canonical state medians at 1000/4000/10000 ticks: context 162,303/493,980/1,056,584 B; overwrite 72,190/101,902/105,771 B; latent 13,482/50,054/75,177 B; model pickle bytes up to 314 KB; CPU interval means 591-2,278 us (shared) | No (shared host) |
| CTX2 `val` (`i1-ctx2.md:368-409`) | Change return state median: C 26,326 B, E 44,390 B, a 36,946 B, c 41,110 B; E log 286-292 vs A 0; all arms replays=0; process peak RSS 37,072-37,084 KiB | No (shared/parallel host) |

**Cost implication** `[A]`: existing 8-bit/I1e memory components already approach or exceed the
0.4 ms/tick practical target on the shared reference and carry state/replay growth; V4 + V3-min
avoids importing those costs before they are justified. No Wyse measurement exists and no timing
above should be used as Wyse proof (`docs/specs/practical-limits.md:58-64`).

## Memory migration and versioning

- **No automatic conversion**: old memory entries are 8-bit `(item, op) -> result` tables,
  context logs/`histories`, `LatentModel` causes, VOI counts and 8-bit `Resident` state
  (`lab/skill_save.py:64-79`, `lab/skill_latent.py:46-158`, `lab/skill_context.py:58-123`).
  There is no injective or semantics-preserving mapping into spatial positions/patches, 6
  actions, need levels 0..64 and stock/recharge beliefs; V1's lossy proxy is not a migration.
  `[F]`/`[A]`
- **Keep versions separate**: the S0 contract already has its own `potato-loop1-state` v1 schema,
  separate world/body/brain/evaluator snapshots, hashes, checksummed JSON and refusal of
  incompatible versions (`lab/loop1_contract.py:23-24,239-271,282-340`). S2 must add its brain
  snapshot under that contract and refuse older/unknown brain versions rather than reinterpret
  them. The existing `skill_save` checksum/atomic/`.prev`/version pattern is reusable as a
  pattern; its whitelist and 8-bit classes are not. `[F]`
- **Start S2 fresh**: do not copy old I1e state into S2; W9 shows old conflicting entries cause
  negative transfer, and no spatial transfer evidence exists. If a later migration is wanted, it
  needs its own registered question and explicit field-by-field semantic migration with old-task
  regression, not a silent replay (`m15-gap-matrix.md:30`, `m15-coverage-analysis.md:174-177`).
  `[A]`
- **State budget check**: S0 stub state is ~27.9-28.0 KB for a 32-tick life; existing I1e/I1d
  state is 29-67 KB per shorter life to 0.66-1.27 MB; MEM2 minimal 64x total state is ~89 KB
  with contexts capped at 4. S2 must report state bytes and evictions per seed and keep the new
  spatial brain bounded/versioned; no Wyse claim. `[F]`/`[A]`

## Smallest sensible S2 candidate and one simple baseline

### Candidate: V3-min minimal spatial resident (for S2 only; not implemented in ARCH1)

`[A]` This is the smallest candidate that answers the S2 question without importing the failed
8-bit runtime or automatically promoting `LatentModel`/`TrackedContext`:

1. **Perception**: use the frozen S0 `Observation` whitelist and 6-action contract unchanged;
   no new fields, no oracle, no seed/split/map/schedule/phase access.
2. **Spatial state/memory**: maintain one bounded body-anchored/relative spatial belief built
   only from the local patch and public move outcomes (`moved/blocked/stayed/...`), preserving
   explicit `unknown` cells, body-relative coordinates/pose belief and observed resource codes;
   update by simple last-write/window with recency/age, not by a latent-cause/context/log module.
   Keep cell/age/availability fields inside one small belief object (not many modules).
3. **Transition and consequence model**: one simple bounded model/table for observed action
   outcomes (blocked/moved/stay/consume) and resource availability/stock/recharge evidence
   (observed patch changes, own need refill, `no_resource` outcomes), with overwrite/window
   updates and age/recency; no observation log, no replay, no `LatentModel`/`TrackedContext` promotion.
4. **Homeostatic motivation**: simple need-choice policy using only `own_needs` and estimated
   travel/availability (urgency/slack style analogous to `skill_needs.select_need` `plan`,
   reimplemented spatially); no SF, no weighted full lookahead, no learned VOI.
5. **Planning/action choice**: a small bounded resumable planner/policy over the believed spatial
   state and 6 actions with the existing shared per-tick node-budget convention (16 in I0/I1
   design; freeze exact budget before the run); plan to the chosen need's believed resource,
   `consume` when appropriate, and use a simple safe fallback when the target is unknown/
   unavailable. Reuse the resumable/invalidation *pattern* from `skill_thinking.py:50-275` /
   `skill_i0.py:134-205`, not their 8-bit code; no shared-runtime edits, no new dependency.
6. **Explicitly excluded**: `LatentModel`, `TrackedContext`, `BeliefAgent`, `ContextAgent`,
   `FeatureModelAgent` 8-bit trees, `GapVoiAcquirer`, `LearnedVoiAgent`, SF, skills, observation
   log/replay and oracle. Add any of them only after a new owner-approved question and S2
   positive evidence.

### One simple baseline: explicit-memory map + shortest-path planner

`[A]` Use the strong simple control already specified in LOOP1 design (`loop1-design.md:199-210,
235, 313-320`): the same world seeds/starts/observations/6-action set/budget, a hand-coded
explicit map of visited cells/resources from the same partial sensor, a fixed simple need choice
(e.g. lowest need as in the design) and shortest-path BFS with a limited search; no privileged
map, no hidden truth, no oracle. This is the one simple baseline for S2; it is stronger than a
random/reactive floor and prevents a candidate from looking good merely by beating a memoryless
policy. Required harness controls alongside it: `random` floor and a marked evaluator-only
`ceiling` (true map/availability with the same actions/ticks, never an agent, reported
separately; `loop1-design.md:189-213`). Do not add a broad matrix or extra arms in S2.

### S2 protocol and decision (fixed before running; no new threshold registered here)

- **Setting**: frozen S0 world/contract and one S1-calibrated held-out setting on `val` (never
  `test`; calibration only where registered); same worlds/seeds/starts/budgets for candidate,
  baseline, random and marked ceiling. Report per world-seed rows, learning/adaptation curves,
  failures/timeouts, separate `own_exp`, `delivered_exp`, replays, updates, predictions,
  decisions, CPU, state bytes/RSS and evictions; shared-host timings non-citable.
- **Primary comparisons**: normalized score `>= 0.8` and candidate minus baseline `>= 0.2` on
  the primary endpoint (same normalization rules as `loop1-design.md:222-234`); differences
  `< 0.2` are inconclusive; floor/ceiling saturation is inconclusive, not a negative architecture
  verdict; if baseline is already at 0.8 or above, report saturation and stop/re-scope rather
  than claiming candidate support.
- **Positive S2**: candidate reaches normalized `>= 0.8`, beats baseline by `>= 0.2` on the
  primary endpoint with valid cost/state bounds, passes leakage/observation/`test`-refusal and
  continuity checks -> keep V3-min as the minimal spatial candidate and proceed only to an
  owner-approved S3 (adaptation/retention/plasticity) or targeted next mechanism; still do not
  auto-promote `LatentModel`/`TrackedContext` without separate evidence.
- **Negative/inconclusive S2** (after at most one registered difficulty change on `train`/`val`,
  never `test`): candidate fails `< 0.2` over baseline, is saturated/floor, or violates cost/
  integrity -> do not add mechanisms, do not fork/generalize the 8-bit runtime and keep V4
  deferral; record the negative/unresolved result, keep the simple baseline as the working
  control and require a new written owner-approved question before any new architecture work.
- **Failure/ablation rule**: if S2 fails, single-factor diagnostics may name the failing
  mechanism but must not trigger a broad tuning sweep or an automatic new module wave.

## Research validity (after, analysis round)

| # | Check against this analysis |
|---|---|
| 0 | No new empirical run or JSON was produced in ARCH1; the new knowledge is the V1-V4 comparison, concrete reuse/8-bit dependency map, separation assessment, memory-migration rule and the fixed S2 candidate/baseline/decision. It is worth its documentation cost because it prevents building a lossy proxy or an unauthorized 8-bit-runtime fork before the spatial question is tested. |
| 1 | Claims are limited to consistency/architecture analysis over existing `val` evidence and the frozen S0 contract; no capability, architecture superiority or `test`/M2 claim. V3-min is a proposal, not a measured result. |
| 2 | No new data/code; flagged V1 information loss and hidden-truth/oracle risks; candidate remains observation-only through the whitelist; oracles only marked ceiling; `test` untouched and refused; no existing threshold/result changed. |
| 3 | Strong simple baseline (explicit-map + shortest-path) plus random floor and marked ceiling named for S2; existing W8/W9/CTX2/NT4 controls and negative results are cited, not weakened or replaced. |
| 4 | Saturation/floor and `< 0.2` rules are explicit; S2 cannot claim an architecture if baseline is saturated or differences are <0.2; one difficulty change only on `train`/`val`. |
| 5 | Fair comparison requires same seeds/starts/observations/actions/budgets and separate experiences/replays/updates/predictions/decisions/CPU/state/RSS; shared-host timings marked non-citable; no Wyse proof claimed. |
| 6 | Generalization requires held-out layouts/schedules/configuration, not only new seeds; no tuning on `test`; existing 8-bit/2D family limits are stated. |
| 7 | No new per-seed results exist this round; all quoted numbers keep their source sample limits and per-seed tables where available; differences <0.2 remain inconclusive. |
| 8 | Lifelong design uses one uninterrupted observation-only brain with separate versioned snapshots; old 8-bit memory is not migrated; state/CPU targets and absence of Wyse measurements are stated. |
| 9 | Next smallest test is owner approval and S2 candidate vs explicit-map baseline (+ random floor and marked ceiling) with the pre-stated positive/negative decision; if S2 fails, stop and keep V4 deferral; no broad matrix. |

## Test split

No `test` run, new test block, result or manifest was created or modified in ARCH1. All existing
thresholds, results, manifests and `docs/experiments/test-ledger.tsv` are unchanged; `test`
remains refused by the existing APIs/CLIs and is never tuned on.
