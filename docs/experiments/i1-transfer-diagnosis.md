# NT1 negative-transfer diagnosis (`val`, not citable)

This is a new diagnostic document for the I1 continuation. It reproduces and explains the
negative transfer observed at stage 6: the experienced minimal resident solves only about
0.25 of the new detour tasks after 64 self-chosen detour observations, while a fresh resident
with the same 64 observations solves them all. Only `val` is used; `test` is refused by the
API and the CLI. Existing protocols, thresholds, commands and results in
[i1-protocol.md](i1-protocol.md), [i1-continuation.md](i1-continuation.md) and
[i1-integration.md](i1-integration.md) are unchanged.

## Question and relation to existing experiments

Question: when the existing **minimal default** resident (`current`: `TrackedContext` +
`I0Agent` + `LearnedVoiAgent`) enters stage 6 after stages 1, 2 and 5 and receives 64 new
self-chosen detour observations, which part of its prior state explains the 0.25-vs-1.0 gap
with a fresh individual given the same observations? Specifically, how do earlier **knowledge**,
**wrong predictions**, **rule conflicts**, **context selection**, **planning** and the available
**node budget** contribute, can wrong **world model** be separated from **planning** errors, how
does the state compare before and after the environment change, and at which first
tick/action/prediction do experienced and fresh behaviour diverge?

Existing work is complementary and is not repeated as a new mechanism:
[i1-protocol.md](i1-protocol.md) registers stages 1-6 and the I1b interface;
[i1-continuation.md](i1-continuation.md) (I1c and R2) measures after-life detour 0.25 vs fresh
1.0 and a component ladder, but does not ablate the experienced state on copies or locate the
first divergence; [i1-integration.md](i1-integration.md) (I1d) diagnoses integration and
composition failures with shared latent/SF/VOI/option memory, while the minimal `current`
resident remains the strong baseline. Single-mechanism sources (`screening-latent-cause.md`,
`screening-belief-currency.md`, `screening-i0.md`) change or compare one memory component.
NT1 adds no algorithm to the resident, no forgetting or reset policy, and no new experiment on
a separate object: all diagnostic ablations use deep copies of the one existing `Resident`
state. The minimal architecture stays the default; experimental full SF is not extended.

### Sources actually read (2026-12-16)

- Interference theory, [Wikipedia](https://en.wikipedia.org/wiki/Interference_theory): proactive
  interference is "the interference of older memories with the retrieval of newer memories", and
  "Proactive interference build-up occurs with memories being learned in similar contexts." This
  motivates measuring prior exact/rule conflicts and active-context composition in a new world
  that reuses the same item/operation observations; it is not claimed as a tested mechanism here.
- Negative transfer, [Wikipedia](https://en.wikipedia.org/wiki/Negative_transfer) (redirects to
  Language transfer): negative transfer "can occur when speakers and writers transfer items and
  structures that are not the same in both languages", and "the greater the differences between
  the two languages, the more negative transfer can be expected." This motivates a controlled
  old/new rule difference and a fresh control with identical new observations.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  the hippocampal system "permits rapid learning of new items without disrupting this structure",
  while gradual interleaved neocortical learning "discover[s] the structure in ensembles of
  items". This motivates contrasting fast single-context fresh learning with old structured
  memory interference; no biological mechanism is claimed to be simulated.

## Minimal interface and selected diagnostic mechanism

One mechanism: run the existing minimal `Resident("current", env, seed, ("context", "voi"))`
through existing stages 1, 2 and 5 (`lab.i1_life._stage1`, `_stage2`, `_stage5`), then reproduce
stage-6 self-acquisition with the existing `SelfAcquirer`/`_make_acquirer("self")` and
`_observe_source` for exactly `NEW_LEARN = 64` detour observations on the same resident. Stages
3 and 4 are omitted because they only run VOI episodes or copies and never mutate
`resident.transition`; this pilot makes no VOI claim and reports transition counters only. One
`Resident` object holds the memory; all diagnostic ablations run on `copy.deepcopy` copies and
never mutate it. No new hook is needed in `lab/i1_life.py`: the new module
`lab/i1_transfer_diag.py` uses only existing functions/objects (`Resident`, `I1C_COMPONENTS`,
`_stage1`, `_stage2`, `_stage5`, `_transition_agent`, `_make_acquirer`, `_observe_source`,
`_raw_predict`, `_model_exact`, `_counts`, `_replays`, `_memory_i1c`, `_reverse`, environment
constructors, `TrackedContext`/`ModelAgent`/`TrueRules`).

| Condition | What it changes on a copy | Purpose |
|---|---|---|
| `experienced` | none (frozen copy of the post-life, post-acquisition resident) | baseline |
| `fresh` | fresh `I0Agent(TrackedContext(seed))`, fed the same 64 observations | strong same-observation control |
| `fresh_zero` | fresh individual, no new observations | floor control |
| `remove_old_conflicting` | drops only pre-detour exact log samples whose result contradicts detour truth from each context and rebuilds context models from kept samples | old conflicting rules ablation |
| `zero_context` | replaces the model with a fresh empty same-type context model and replays the same 64 detour observations; planner RNG/`tried` state kept | old context/model-state ablation |
| `full_budget` | planner node budget 16 -> `MAX_NODES = 256` (whole 8-bit state space); task action/tick limits unchanged | planner budget ablation |
| `diagnostic_model` | copy with `TrueRules(detour)` correct world model and the same limited planner/budget; marked diagnostic/privileged, not agent | world-model vs planning diagnostic |

Measured apart: solved rate on the four registered detour tasks, true-shortest-path prediction
accuracy/missing/wrong counts per model, frozen-play prediction mismatches, failure labels
(`success`, `model`, `no_plan`, `planning`, `budget`), first acquisition prediction divergence
step, first frozen task decision and prediction divergence tick along the fresh trajectory,
contexts/active context/switches, old and detour observations in the active context, prior and
post-acquisition exact known/conflicting counts, stage-5 before/after change checkpoints, and
per-world cause gains `condition solved_rate - experienced solved_rate` with a ranking.
Experiences, own/delivered, updates, predictions, replays, CPU and state bytes are reported
separately. Conflict and divergence labels are evaluator diagnostics, not causal proof.

## Controls

`fresh` with the identical 64 observations is the strong simple control; `fresh_zero` is the
floor; the existing minimal `current` resident is our current solution and the experienced
baseline. `remove_old_conflicting`, `zero_context` and `full_budget` change one state component
on a copy while preserving the rest; `diagnostic_model` is the only oracle and is marked
`diagnostic=True`, `privileged=True`, `agent=False`. No oracle, true rule, hidden state or
evaluator label reaches the resident or the agent-type conditions; diagnostic truth is used
only for frozen evaluation, copy ablations and post-hoc conflict counting. `test` is refused.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: first mechanistic explanation of the recorded stage-6 negative transfer (0.25 experienced vs 1.0 fresh on the same 64 observations) on the minimal resident: separates old conflicting rules, whole context/model state, wrong world model vs planning and planner budget, compares before/after change and locates the first divergence. Small `val` pilot 5 worlds x 3 seeds (15 lives, 7 conditions per life), low compute; not an architecture change. |
| 1 | Claim: only this controlled 8-bit transition + detour family on `val`, minimal `TrackedContext`/`I0Agent` resident, 4 detour tasks and 64 self-chosen observations; diagnostic copies are analyses of one state, not new agents; marked `diagnostic_model` is not an agent; no `test`, no general intelligence or new algorithm claim. |
| 2 | Shortcuts/leakage: resident and acquisition see only observations/task rewards and self-chosen transitions; no rules, detour truth, conflict label, context diagnostic or oracle in agent conditions; `fresh` gets exactly the same 64 observations; conflicts/ablations use truth only on frozen copies/evaluation; `test` refused. |
| 3 | Controls: same-observation `fresh`, `fresh_zero` floor, experienced minimal `current` strong baseline, one-component copy ablations `remove_old_conflicting`/`zero_context`/`full_budget`, marked `diagnostic_model` correct model with the same limited planner; no oracle in resident. |
| 4 | Discriminating difficulty: fresh reaches the recorded ceiling 1.0 and experienced is low (0.25); 4 detour tasks give 0.25 steps per task; 5 worlds x 3 seeds is small and per-world spread is reported; gaps < 0.2 are called inconclusive; ceiling/floor gaps < 0.2 are not used for a claim. |
| 5 | Fair comparison: same worlds, seeds, stage slices, detour tasks, acquisition budget (64), action/tick limits and planner budget except the named `full_budget` condition; fresh receives the same observations; experiences/own/delivered/updates/predictions/replays/CPU/state/memory reported apart; shared/parallel-host CPU is not citable. |
| 6 | Generalization: held-out stage-1 pairs, stage-2 tasks, stage-5 probes/tasks and the new detour task family; ablations evaluated on the same held-out tasks across 5 worlds x 3 seeds; only `val`, never `test`. |
| 7 | Outcomes/uncertainty: per-world-seed raw rows and per-seed medians plus per-world min..max ranges; 4 tasks and 5 worlds are small; no statistical CI is claimed, so failure to meet the 0.2 practical threshold is distinguished from statistical uncertainty; first divergence recorded per world; differences < 0.2 inconclusive. |
| 8 | Lifelong/cost: one uninterrupted `Resident` carries stage 1 -> 2 -> 5 -> stage-6 acquisition; all ablations are copies of its final state; stages 3-4 are omitted as VOI/copy-only and no VOI claim is made; transition experiences, updates, predictions, replays, CPU phases, state bytes, contexts/observations/rules and per-condition timing reported separately. |
| 9 | Next smallest test: if old conflicting rules or whole prior context are the main cause, test a smallest targeted memory change only after this diagnosis (not here); if planner budget or planning dominates, test a fair planner budget on the same tasks; if world model is dominant and `zero_context` does not recover, separate prior non-conflicting generalization from context assignment; if no condition reaches +0.2, report unresolved causes rather than adding a mechanism. |

## Registered criteria and decisions before the run

Criteria are fixed here before the `val` run and will not be changed after seeing results:

- **Reproduction and thresholds**: experienced vs fresh solved rate is compared on the same 4
  detour tasks; a difference < 0.2 is inconclusive, not a win or loss. The practical threshold
  remains 0.2; this is separate from statistical uncertainty, for which only per-world min..max
  ranges over 5 worlds x 3 seeds are shown (no CI claimed). A negative result is valid.
- **Decision D1 (world model vs planning)**: if `diagnostic_model` (correct model, same limited
  planner) gains >= 0.2 solved rate over `experienced` and closes the gap to `fresh`, the wrong
  learned world model is a necessary/main cause; if its gain is < 0.2, planning/budget remains
  unresolved and model error alone does not explain the failure.
- **Decision D2 (old conflicting rules)**: if `remove_old_conflicting` gains >= 0.2, old exact
  samples that contradict the new world are a main cause; if < 0.2, conflicting exact samples
  are not sufficient and old non-conflicting generalization/context mixing remain.
- **Decision D3 (prior context/model state)**: if `zero_context` gains >= 0.2 (and matches
  `fresh`), the old context/model state as a whole is a main cause; `zero_context` minus
  `remove_old_conflicting` separates all prior knowledge/context assignment from conflicting
  exact samples. If `zero_context` does not recover (gap < 0.2 vs `fresh`), non-model planner
  state or budget also contributes.
- **Decision D4 (planner budget)**: if `full_budget` gains >= 0.2, the limited 16-node planner
  budget is a main cause under the experienced model; if < 0.2, budget does not rescue. If
  `diagnostic_model` succeeds while `full_budget` fails, the bottleneck is the world model, not
  budget.
- **Decision D5 (first divergence)**: if the first acquisition prediction divergence, conflict
  or context change occurs during the 64 new observations, negative transfer begins during new
  acquisition; if acquisition predictions match and divergence appears only on frozen task
  predictions/decisions, the failure emerges at test generalization/planning. `None` means no
  recorded divergence.
- **Decision D6 (ranking)**: each cause gain is the paired per-world difference
  `condition solved_rate - experienced solved_rate`; causes are ranked by descending median
  gain per seed with per-world evidence shown. A gap < 0.2 is inconclusive and not called
  supported.
- **Safety/validity**: `test` must be refused; `TrueRules` only in marked `diagnostic_model`;
  existing results/thresholds/commands must not change; timings on a shared/parallel host are
  not citable; results are written from the run JSON via the small renderer in the same round.

## Results on `val` (5 worlds x seeds 0,1,2 = 15 lives, 7 conditions each)

Run in the `python:3.13.18-slim` gate container with the command and settings in
[i1-transfer-diag-manifest.txt](../results/i1-transfer-diag-manifest.txt). All tables below are
rendered from the run JSON by `lab.i1_transfer_diag.render_report_diag`; values are per
world-seed unless a median/range is shown. `test` was never used. The minimal `current`
resident reproduces the recorded negative transfer on 8/15 world-seeds (below fresh 1.000), is
at ceiling (1.000) on 6/15, and both experienced and fresh fail (0.000) on world 2 seed 2;
seed-0 median is saturated (3/5 worlds at 1.000) while seeds 1-2 are 0.250.

### Condition solved rate per world-seed (4 detour tasks)

| world | seed | experienced | fresh | fresh_zero | remove_old_conflicting | zero_context | full_budget | diagnostic_model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.750 | 1.000 | 0.000 | 1.000 | 1.000 | 0.750 | 1.000 |
| 0 | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0 | 2 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 0.250 | 1.000 |
| 1 | 0 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 | 1 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 0.250 | 1.000 |
| 1 | 2 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 0.250 | 1.000 |
| 2 | 0 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 1 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 0.250 | 1.000 |
| 2 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| 3 | 0 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 1 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 2 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 0 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 0.250 | 1.000 |
| 4 | 1 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| 4 | 2 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |

### Per-world cause gains (condition - experienced) and first divergence

`first_acq` is the first acquisition observation step where experienced and fresh raw
predictions differ; `first_pred` / `first_dec` are the first frozen task tick where the
experienced model prediction on the fresh trajectory differs / the experienced decision
differs (`t<task>@<tick>`, `-` none). Table names abbreviate causes: ranking order uses full
names `context_selection`, `old_conflicting_rules`, `world_model`, `planner_budget`.

| world | seed | old_conflicting_rules | context_selection | world_model | planner_budget | ranking | first_acq | first_pred | first_dec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.250 | 0.250 | 0.250 | 0.000 | context_selection,old_conflicting_rules,world_model,planner_budget | 1 | t1@1 | t1@0 |
| 0 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | context_selection,old_conflicting_rules,planner_budget,world_model | 1 | - | - |
| 0 | 2 | 0.750 | 0.750 | 0.750 | 0.000 | context_selection,old_conflicting_rules,world_model,planner_budget | 1 | t1@0 | t1@0 |
| 1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | context_selection,old_conflicting_rules,planner_budget,world_model | 1 | - | - |
| 1 | 1 | 0.750 | 0.750 | 0.750 | 0.000 | context_selection,old_conflicting_rules,world_model,planner_budget | 1 | t1@0 | t1@0 |
| 1 | 2 | 0.750 | 0.750 | 0.750 | 0.000 | context_selection,old_conflicting_rules,world_model,planner_budget | 1 | t1@0 | t1@0 |
| 2 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | context_selection,old_conflicting_rules,planner_budget,world_model | 1 | - | - |
| 2 | 1 | 0.750 | 0.750 | 0.750 | 0.000 | context_selection,old_conflicting_rules,world_model,planner_budget | 1 | t1@0 | t1@0 |
| 2 | 2 | 0.000 | 0.000 | 1.000 | 0.000 | world_model,context_selection,old_conflicting_rules,planner_budget | 1 | - | t0@0 |
| 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | context_selection,old_conflicting_rules,planner_budget,world_model | 1 | - | - |
| 3 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | context_selection,old_conflicting_rules,planner_budget,world_model | 3 | - | - |
| 3 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | context_selection,old_conflicting_rules,planner_budget,world_model | 1 | - | - |
| 4 | 0 | 0.750 | 0.750 | 0.750 | 0.000 | context_selection,old_conflicting_rules,world_model,planner_budget | 1 | t1@3 | t1@0 |
| 4 | 1 | 0.000 | 1.000 | 1.000 | 0.000 | context_selection,world_model,old_conflicting_rules,planner_budget | 1 | t0@0 | t0@0 |
| 4 | 2 | 0.000 | 1.000 | 1.000 | 0.000 | context_selection,world_model,old_conflicting_rules,planner_budget | 1 | - | t0@0 |

### State before and after the detour change (per world-seed)

`prior_known/prior_conf` and `after_known/after_conf` are active-context exact stored pairs and
those contradicting detour truth; `active_old/active_new` count pre-detour / detour observations
in the final active context; `path_before/path_exp/path_fresh` are true-shortest-path prediction
rates before acquisition, for experienced after acquisition, and for fresh after the same
observations; `exp_mismatch` is frozen experienced execution prediction mismatches.

| world | seed | ctx_b | ctx_a | active_old | active_new | prior_known | prior_conf | after_known | after_conf | path_before | path_exp | path_fresh | exp_mismatch | conflicts_obs | ctx_changes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 2 | 2 | 19 | 64 | 18 | 12 | 78 | 12 | 0.000 | 0.500 | 1.000 | 2 | 0 | 0 |
| 0 | 1 | 1 | 2 | 0 | 42 | 78 | 61 | 40 | 0 | 0.000 | 1.000 | 1.000 | 0 | 1 | 1 |
| 0 | 2 | 1 | 1 | 68 | 64 | 68 | 50 | 119 | 50 | 0.000 | 0.500 | 1.000 | 18 | 0 | 0 |
| 1 | 0 | 1 | 2 | 0 | 59 | 92 | 61 | 55 | 0 | 0.000 | 1.000 | 1.000 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 89 | 64 | 88 | 58 | 140 | 58 | 0.000 | 0.250 | 1.000 | 17 | 0 | 0 |
| 1 | 2 | 1 | 1 | 97 | 64 | 92 | 46 | 151 | 46 | 0.000 | 0.250 | 1.000 | 13 | 0 | 0 |
| 2 | 0 | 1 | 2 | 0 | 52 | 107 | 75 | 47 | 0 | 0.000 | 1.000 | 1.000 | 0 | 1 | 1 |
| 2 | 1 | 2 | 2 | 49 | 64 | 49 | 33 | 90 | 33 | 0.000 | 0.250 | 1.000 | 21 | 0 | 0 |
| 2 | 2 | 1 | 2 | 0 | 49 | 81 | 67 | 28 | 0 | 0.000 | 0.000 | 0.000 | 0 | 1 | 1 |
| 3 | 0 | 1 | 2 | 0 | 58 | 108 | 75 | 54 | 0 | 0.000 | 1.000 | 1.000 | 0 | 1 | 1 |
| 3 | 1 | 2 | 2 | 7 | 64 | 7 | 7 | 65 | 7 | 0.000 | 1.000 | 1.000 | 0 | 0 | 0 |
| 3 | 2 | 1 | 2 | 0 | 55 | 86 | 67 | 52 | 0 | 0.000 | 1.000 | 1.000 | 0 | 1 | 1 |
| 4 | 0 | 1 | 1 | 82 | 64 | 73 | 50 | 131 | 50 | 0.000 | 0.250 | 1.000 | 16 | 0 | 0 |
| 4 | 1 | 1 | 2 | 0 | 1 | 91 | 64 | 1 | 0 | 0.000 | 0.000 | 1.000 | 29 | 1 | 1 |
| 4 | 2 | 1 | 2 | 0 | 23 | 84 | 64 | 22 | 0 | 0.000 | 1.000 | 1.000 | 32 | 1 | 1 |

Stage-5 change checkpoints (before first changed task vs after the changed-world tasks;
per-world ranges over the 15 lives are 0.600-0.977 unchanged before and 0.000-0.625 changed
before, 0.341-0.953 unchanged after and 0.000-1.000 changed after; per-world rows are in the
JSON/rendered output; the old model starts near chance on changed probes and retains most
unchanged probes). The detour change repeats the pattern more strongly: before detour
acquisition all 15 models have
`path_before = 0.000` on the new tasks despite 7-108 prior exact rules, and 64 detour
observations either mix into the old active context (7/15 world-seeds with no context change,
retaining 7-58 conflicting old exact rules) or trigger a late context switch (8/15, leaving
0 old observations but sometimes only 1-59 detour observations in the new active context).

### Per-seed medians and ranges, causes, and failure causes

`failure_causes` counts task attempts over 5 worlds per seed (`success`, `model`, `no_plan`,
`planning`, `budget`); all non-success labels in this run are `model`.

| seed | condition | median | range | path_median | path_range | failure_causes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | experienced | 1.000 | 0.250..1.000 | 1.000 | 0.250..1.000 | success:16,model:4 |
| 0 | fresh | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 0 | fresh_zero | 0.000 | 0.000..0.000 | 0.000 | 0.000..0.000 | model:20 |
| 0 | remove_old_conflicting | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 0 | zero_context | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 0 | full_budget | 1.000 | 0.250..1.000 | 1.000 | 0.250..1.000 | success:16,model:4 |
| 0 | diagnostic_model | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 1 | experienced | 0.250 | 0.000..1.000 | 0.250 | 0.000..1.000 | success:10,model:10 |
| 1 | fresh | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 1 | fresh_zero | 0.000 | 0.000..0.000 | 0.000 | 0.000..0.000 | model:20 |
| 1 | remove_old_conflicting | 1.000 | 0.000..1.000 | 1.000 | 0.000..1.000 | success:16,model:4 |
| 1 | zero_context | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 1 | full_budget | 0.250 | 0.000..1.000 | 0.250 | 0.000..1.000 | success:10,model:10 |
| 1 | diagnostic_model | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |
| 2 | experienced | 0.250 | 0.000..1.000 | 0.500 | 0.000..1.000 | success:6,model:14 |
| 2 | fresh | 1.000 | 0.000..1.000 | 1.000 | 0.000..1.000 | success:16,model:4 |
| 2 | fresh_zero | 0.000 | 0.000..0.000 | 0.000 | 0.000..0.000 | model:20 |
| 2 | remove_old_conflicting | 1.000 | 0.000..1.000 | 1.000 | 0.000..1.000 | success:12,model:8 |
| 2 | zero_context | 1.000 | 0.000..1.000 | 1.000 | 0.000..1.000 | success:16,model:4 |
| 2 | full_budget | 0.250 | 0.000..1.000 | 0.500 | 0.000..1.000 | success:6,model:14 |
| 2 | diagnostic_model | 1.000 | 1.000..1.000 | 1.000 | 1.000..1.000 | success:20 |

`zero_context` equals `fresh` row-by-row in all 15 worlds (solved rate and path rate).

| seed | old_conflicting_rules (remove_old_conflicting) | context_selection (zero_context) | world_model (diagnostic_model) | planner_budget (full_budget) | ranking |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.000 (0.000..0.750) | 0.000 (0.000..0.750) | 0.000 (0.000..0.750) | 0.000 (0.000..0.000) | context_selection,old_conflicting_rules,planner_budget,world_model |
| 1 | 0.000 (0.000..0.750) | 0.750 (0.000..1.000) | 0.750 (0.000..1.000) | 0.000 (0.000..0.000) | context_selection,world_model,old_conflicting_rules,planner_budget |
| 2 | 0.000 (0.000..0.750) | 0.750 (0.000..1.000) | 0.750 (0.000..1.000) | 0.000 (0.000..0.000) | context_selection,world_model,old_conflicting_rules,planner_budget |

### Counters per world-seed (shared-host timings not citable)

| world | seed | experiences | own | delivered | updates | predictions | replays | cpu_us | life_cpu_us | diag_cpu_us | state_bytes | contexts | observations | rules |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 165 | 165 | 0 | 157 | 11030 | 0 | 269586.2 | 180020.5 | 89565.7 | 41946 | 2 | 157 | 0 |
| 0 | 1 | 143 | 143 | 0 | 140 | 12862 | 0 | 187945.1 | 112764.7 | 75180.4 | 38778 | 2 | 140 | 0 |
| 0 | 2 | 132 | 132 | 0 | 119 | 16456 | 0 | 309723.0 | 158792.4 | 150930.6 | 33694 | 1 | 119 | 0 |
| 1 | 0 | 163 | 163 | 0 | 152 | 13557 | 0 | 276358.6 | 197578.8 | 78779.8 | 39291 | 2 | 152 | 0 |
| 1 | 1 | 153 | 153 | 0 | 140 | 10995 | 0 | 290031.2 | 158177.5 | 131853.7 | 34925 | 1 | 140 | 0 |
| 1 | 2 | 161 | 161 | 0 | 151 | 9120 | 0 | 332001.0 | 162148.1 | 169852.9 | 34311 | 1 | 151 | 0 |
| 2 | 0 | 174 | 174 | 0 | 166 | 9012 | 0 | 185096.3 | 123536.5 | 61559.7 | 39408 | 2 | 166 | 0 |
| 2 | 1 | 170 | 170 | 0 | 145 | 10405 | 0 | 295613.2 | 173175.9 | 122437.3 | 42527 | 2 | 145 | 0 |
| 2 | 2 | 147 | 147 | 0 | 123 | 8772 | 0 | 148706.1 | 86361.0 | 62345.1 | 37973 | 2 | 123 | 0 |
| 3 | 0 | 172 | 172 | 0 | 166 | 6806 | 0 | 144193.4 | 83176.4 | 61017.1 | 38533 | 2 | 166 | 0 |
| 3 | 1 | 158 | 158 | 0 | 149 | 6349 | 0 | 163102.8 | 100133.9 | 62968.9 | 39674 | 2 | 149 | 0 |
| 3 | 2 | 150 | 150 | 0 | 147 | 10469 | 0 | 180997.7 | 113141.8 | 67855.9 | 38090 | 2 | 147 | 0 |
| 4 | 0 | 146 | 146 | 0 | 131 | 13953 | 0 | 235775.7 | 144369.9 | 91405.8 | 33800 | 1 | 131 | 0 |
| 4 | 1 | 157 | 157 | 0 | 129 | 9010 | 0 | 162551.3 | 112412.7 | 50138.6 | 38029 | 2 | 129 | 0 |
| 4 | 2 | 148 | 148 | 0 | 142 | 14601 | 0 | 209308.9 | 141878.6 | 67430.3 | 38904 | 2 | 142 | 0 |

## What the run shows and does not show

- **Reproduction and practical threshold.** The minimal resident has solved-rate median
  1.000/0.250/0.250 on seeds 0/1/2 and is below fresh on 8/15 worlds (fresh 1.000 on 14/15,
  0.000 on world 2 seed 2 where experienced is also 0.000; the remaining 6/15 are at experienced
  ceiling 1.000). The overall 15-world median of experienced solves is 0.250, matching the
  recorded 0.25 negative transfer; seed 0 is ceiling-saturated (3/5 worlds at 1.000, with
  0.750 and 0.250 on the other two), so its median gain 0.000 is a ceiling/conclusion limit, not
  evidence of no effect. Differences < 0.2
  are called inconclusive; the per-world range is 0.000..1.000 for both seeds 1-2 and 0.250..1.000
  for seed 0. No statistical CI is claimed from 5 worlds x 3 seeds: one fresh failure (world 2
  seed 2) and the 0.25 task granularity show that "negative transfer on every world" is not
  established, and failure to meet the 0.2 practical threshold on a seed is not a proof of no
  effect when per-world spread is wide.
- **D1 - world model vs planning: wrong learned world model is the main necessary cause.**
  `diagnostic_model` (true detour rules, same limited planner/budget) solves 60/60 task attempts
  (15/15 worlds), including 8 fresh-recoverable experienced failures and the one world where
  even fresh fails. Its paired gain is 1.000 on 3/15 worlds (world 2 seed 2 and world 4 seeds
  1-2), 0.750 on five, 0.250 on one, and 0.000 on the six ceiling worlds (median gain
  0.000/0.750/0.750 over seeds 0/1/2). The same
  limited planner therefore succeeds with a correct model, so the deficit is world-model
  knowledge, not the planner. All experienced failures are labelled `model` (28/60), none
  `no_plan`, `planning` or `budget`; the classifier is a diagnostic heuristic, and the
  correct-model control confirms it here.
- **D2 - old conflicting exact rules: partial cause, not sufficient alone.**
  `remove_old_conflicting` gains 0.750 on five worlds where detour observations were mixed into
  the old active context (worlds 0/2, 1/1, 1/2, 2/1, 4/0) and 0.250 on world 0/0; across these
  six worlds it recovers 16 new solved tasks (24/24 solved after ablation), but gains 0.000 on
  world 4 seeds 1-2 where a late context switch left the active
  context with only 1 or 23 detour observations (old observations 0). On world 2 seed 2 both
  fresh and remove_old_conflicting score 0.000 because fresh also lacks task-path coverage;
  `zero_context` matches that 0.000. Thus removing old exact contradictions is not enough when
  context assignment itself put most new observations in an old/non-active context.
- **D3 - whole prior context/model state: main cause.** `zero_context` (fresh empty
  `TrackedContext` replaying exactly the same 64 detour observations, keeping experienced
  planner RNG/`tried` state) matches `fresh` on every one of the 15 worlds (solved rate and
  path rate identical row-by-row), including the late-switch worlds and the fresh-failure
  world. Since `zero_context` differs from `fresh` only in non-model planner state, and it
  recovers the fresh outcome everywhere, the experienced minimal failure is caused by the old
  model/context state, not by planner warm state. `zero_context` minus
  `remove_old_conflicting` isolates the remaining context-assignment/generalization part.
- **D4 - planner budget: not a cause.** `full_budget` (16 -> 256 nodes) has 0.000 gain on all
  15 worlds and identical solved rate/failure labels to `experienced` everywhere (60/60
  attempts differ not at all). A correct model with the original limited budget solves 60/60
  (`diagnostic_model`). The limited planner budget is not what blocks the minimal resident.
- **D5 - first divergence.** During the 64 new observations, experienced and fresh raw
  predictions first diverge at acquisition step 1 on 14/15 worlds (step 3 on world 3 seed 1),
  showing old memory changes predictions from the start of acquisition; in 8/15 worlds a
  context change occurs (one switch each), in 7/15 no switch occurs and the final active
  context retains both old observations (7-97) and all 64 detour observations. On frozen tasks,
  first decision divergence is recorded on 9/15 worlds (typically task 0 or 1 at tick 0), first
  prediction divergence on 7/15 worlds (task 0/1 at tick 0-3); the 6 worlds where both solve
  all four tasks show no frozen task divergence even though acquisition predictions differed.
  World 2 seed 2 has no prediction divergence on the fresh trajectory (both fail) but does have
  a decision divergence at task 0 tick 0.
- **Before/after environment change.** Before stage-5 change the old model is near chance on
  changed probes and mostly high on unchanged probes; after stage-5 changed tasks vary widely
  (0.000-1.000 changed accuracy), and old rules remain in the active context as conflicting
  exact entries. Before detour acquisition all 15 active models have `path_before = 0.000` on
  the new tasks while holding 7-108 exact old pairs (7-75 contradicting the detour world); after
  64 new observations the no-switch worlds retain 7-58 conflicting old exact entries and have
  frozen mismatch counts 0-21, while switch worlds have zero conflicting old entries in
  the active context but may have almost no detour observations there (1-59). This is the
  concrete mechanism of the negative transfer: context selection either mixes new observations
  into the old conflicting model or switches to a near-empty context, and fresh avoids both by
  keeping all 64 observations in one new context.
- **Cause ranking (with per-world evidence).** Tie at top for seeds 1-2: `context_selection`
  (`zero_context`, median gain 0.750, range 0.000..1.000) and `world_model` (`diagnostic_model`,
  median 0.750, range 0.000..1.000; 1.000 on the fresh-failure world), with
  `context_selection` fixing the state and `diagnostic_model` showing necessity of correct
  world knowledge; `old_conflicting_rules` (`remove_old_conflicting`, median 0.000, range
  0.000..0.750) is a partial cause on 6/8 fresh-recoverable failures; `planner_budget`
  (`full_budget`, median 0.000, range 0.000..0.000) is last/not supported. On seed 0 all
  paired gains have median 0.000 because 3/5 worlds are at experienced ceiling; per-world gain
  0.250-0.750 appears on the two where experienced drops. Differences < 0.2 are inconclusive;
  rankings reflect paired condition gains, not causal proof beyond this family.
- **Cost, state and limits.** Per world-seed transition experiences are 132-174 (all own,
  delivered 0), updates 119-166, predictions 6349-16456, replays 0; life CPU 83-198 ms and
  diagnostic-copy CPU 50-170 ms on the shared/parallel host, **not citable**; state bytes
  33.7-42.5 KB, contexts 1-2, observations 119-166. Stages 3-4 were omitted (VOI/copy-only),
  so these are transition-diagnostic counters, not whole-life cost; only `val` was used; the
  sample is 5 worlds x 3 seeds x 4 tasks and flagged small, no CI claimed; labels and conflict
  counts are evaluator diagnostics, not causal proof; marked `diagnostic_model` is not an
  agent and the resident never sees detour truth.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: first copy-ablation diagnosis of the recorded minimal stage-6 negative transfer. It separates wrong world model vs planner/budget (`diagnostic_model` 60/60 vs `full_budget` unchanged vs experienced), old conflicting rules (partial recovery 6/8, fails late-switch worlds) from whole prior context/model state (`zero_context` exactly matches fresh 15/15), and records before/after state plus first divergence (acquisition prediction divergence at step 1 on 14/15, step 3 once; frozen decision divergence on 9/15 and prediction divergence on 7/15 worlds, ticks 0-3). Scope is the controlled 8-bit detour family on `val`, minimal resident, 5x3 small sample; no general intelligence or `test` claim. |
| 2-3 | Leakage/controls: resident sees only its own observations/rewards; fresh gets the same 64 observations, fresh_zero 0/4, all other agent conditions keep the resident minimal components; only marked diagnostic_model uses TrueRules and is agent=False/privileged=True; ablations use deep copies and the original resident is untouched; conflict/first-divergence labels use evaluator truth post hoc; `test` refused by API and CLI. |
| 4-5 | Difficulty/fairness: fresh ceiling 1.000 on 14/15 worlds, fresh_zero 0.000, experienced 0.250 overall median with seed-0 ceiling saturation (3/5 worlds at 1.000) explicitly flagged; same worlds/seeds/tasks/observations/action-tick limits and same 16-node budget except named full_budget=256; one fresh failure noted; differences <0.2 inconclusive; per-world ranges given, no CI; experiences/own/delivered/updates/predictions/replays/CPU phases/state/memory separate; shared-host timings non-citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out stage-1/2/5 slices and new detour task family; one uninterrupted Resident carries memory through stages 1,2,5 plus stage-6 acquisition; all ablations are copies; 5 worlds x 3 seeds x 4 tasks is small and reported per world with medians/ranges; 0.25 task granularity and a single fresh failure are limits; stage 3-4 VOI omission and diagnostic-only cost scope stated. |
| 9 | Next smallest test: keep `val`; if the aim is to recover after-life advantage, test only after this diagnosis one targeted context-management or memory-update change on the same 64-observation budget and the same detour tasks against fresh/zero_context/full_budget/diagnostic_model controls; first inspect the late-switch/near-empty-context cases (world 4 seeds 1-2, world 2 seed 2) and the no-switch mixed-context cases, and do not add mechanisms while `zero_context` already matches fresh. A negative/unresolved result remains valid. |
