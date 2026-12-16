# I1d integration and failure diagnosis (`val`, not citable)

This is a new section/document for the I1 continuation: it integrates the accepted components
around one shared resident memory and diagnoses why the steps after a correct composition
hypothesis still fail. Only `val` is used; `test` is refused by the API and the CLI. Existing
protocols, thresholds, commands and results in [i1-protocol.md](i1-protocol.md) and
[i1-continuation.md](i1-continuation.md) are unchanged.

## Question and relation to existing experiments

Question: when the best existing components cooperate on one resident's shared observations
(Latent Cause context at `lab/skill_latent.py`/`lab/skill_latent_life.py`, known-feature successor
tables at `lab/skill_sf_i0.py`, VOI at `lab/e5a_voi.py`, selective option learning at
`lab/skill_options.py`), (a) does the shared memory work as one memory (cause selects and versions
the transition model and SF tables; gap VOI reads the same model; options are learned from the
same model's successful trajectories), (b) where do failures occur at stages 2, 4, 5 and 6
(no knowledge, wrong context, wrong hypothesis, no plan, wrong plan execution, limited budget),
(c) why does a correct final composition hypothesis (reported in R2 in 7/9 variant-seeds) not
produce successful C interaction actions, and (d) how does self-discovered composition compare
with a marked diagnostic using the true transition model and the same limited planner?

Existing work is complementary: `i1-protocol.md` registers stages 1-6 and runs the stages 1-3
pilot; `i1-continuation.md` (I1c/R2) runs stages 4-6, component ablations, self-discovery of the C
mapping, fresh-learning controls, gap VOI and shared transition memory. Single-mechanism sources
are `screening-latent-cause.md`, `screening-sf-i0.md`, `screening-e5a4.md` and
`screening-skill-discovery.md`. I1d is the first integrated one-memory run plus per-attempt failure
diagnosis and hypothesis -> plan -> execution tables; it adds no new algorithm.

### Sources actually read (2026-12-16)

- Value of information, [Wikipedia](https://en.wikipedia.org/wiki/Value_of_information): "Value of
  information (VOI or VoI) is the amount a decision maker would be willing to pay for information
  prior to making a decision"; it also states that "the value of information can never be less
  than zero since the decision-maker can always ignore the additional information". It cites
  Howard (1966), "Information Value Theory", IEEE Transactions on Systems Science and Cybernetics
  2(1):22-26, doi:10.1109/TSSC.1966.300074 (the original paper was not read). This supports using
  the existing VOI component for plan-gap information choice.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  the models "discover the structure in ensembles of items if learning of each item is gradual and
  interleaved with learning about other items", while the hippocampal system "permits rapid
  learning of new items without disrupting this structure". This motivates measuring shared,
  uninterrupted experiences and interference; it is not claimed as a tested mechanism here.

## Selected mechanism, integration and controls

One mechanism: the existing `Resident` object runs the same stages 1-6 in one uninterrupted life.
The `integrated` variant uses one shared `LatentModel` (`lab/skill_latent_life.py`, an adapter of
`LatentCauseAgent` for `I0Agent`) with:

- **Latent Cause memory selects and versions SF tables**: the existing `_SFManager("latent_sf")`
  wraps the same `LatentModel` object (`sf.agent is transition.model`); its known-feature
  (`alive`, `need0`, `need1`) SF tables are keyed by cause id and cause version, rebuilt on change
  and reused when the cause and version are unchanged, and pruned when a cause is evicted. The SF
  stage runs inside the same resident life after stage 1 (initial plus reuse check), after stage 5
  (changed world) and after stage 6 (detour world) using `lab/skill_sf_i0._model_bundle`,
  `_solve_full` and `lab/skill_sf.rollout` (no copied algorithm).
- **VOI chooses information for plan gaps**: the shared model is read by the existing
  `GapVoiAcquirer` (`lab/e5a_voi._voi_gain`) for stage-1/stage-6 acquisition and `LearnedVoiAgent`
  for B and C; no separate transition dictionary is kept.
- **Selective skill learning uses the same model**: `SkillI0Agent` (a thin `I0Agent` wrapper)
  learns gated options with existing `lab/skill_options.learn_options` from its own successful
  stage-2/5 task trajectories (same shared model) and may follow a path planned by existing
  `lab/skill_options.plan_with_options` using that shared model; every step prediction is still
  checked against the model.
- **Failure diagnosis per attempt**: stage-2/5/6 task plays and stage-4 interaction C attempts
  record a compact JSON attempt with a single primary cause from `success`, `no_knowledge`,
  `wrong_context`, `wrong_hypothesis`, `no_plan`, `wrong_plan_execution`, `budget_limited`,
  `wrong_inference`. Knowledge is checked on the true shortest path (evaluator diagnostic);
  wrong context is active cause failing while another existing cause predicts the path;
  wrong hypothesis is a non-None wrong prediction; budget is action/tick exhaustion; no plan is
  no actions or a model-consistent path not reaching the goal. The resident never sees these
  evaluator labels.
- **Diagnostic comparison**: `diagnostic_correct_model` is a marked diagnostic policy (not an
  agent) using `I0Agent(TrueRules(env))` — correct transition model with the same limited planner
  budget/task limits — and the same `MappingLearner` and resident VOI copy. It is reported with
  `diagnostic: true`, `privileged: true`, `agent: false` and is excluded from agent claims.

Protocol variants in the new suite (`--suite i1d`): `integrated`, `current` (existing
`TrackedContext` + `LearnedVoiAgent` + `SelfAcquirer`, the strong control), `diagnostic_model`
(marked diagnostic with correct model and limited planner, same life) and `ceiling` (marked
`TrueRules` + `PrivilegedVoiAgent` oracle ceiling). The stage-4_r2 comparison also keeps the strong
`fresh_learning_delivered` and `fresh_learning_discover` controls (fresh resident with same
components that learns transition observations during C, not only a frozen fresh model), plus
`resident_delivered`, `both_independent` and the marked diagnostic policy. Only `val` is used.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: first integrated one-memory resident run with per-attempt failure causes on stages 2/4/5/6 and a direct test of whether the 7/9 correct-hypothesis failure is planning/execution or mapping discovery; small `val` pilot of 5 worlds x seeds 0,1,2 x 4 variants (60 lives), worth low compute; not an architecture decision. |
| 1 | Claim: only this controlled 8-bit transition + VOI + needs-SF + interaction-C family on `val`; diagnostic is not an agent, ceiling is marked; no claim about `test`, general intelligence or new algorithms. |
| 2 | Shortcuts/leakage: resident sees observations, task reward and its own counters; no rules, changed list, stage label, hidden object or cause label; probes/tasks/C slices are held out and disjoint; diagnosis uses evaluator-only ground truth after attempts are recorded; `test` refused; only marked `ceiling`/`diagnostic_model` use `TrueRules`. |
| 3 | Controls: `current` strong control, fresh-learning delivered/discover during C, `both_independent`, random-free planner checks, marked `ceiling`, marked diagnostic `diagnostic_correct_model` with correct model and limited planner; shared-memory mechanism tests assert the same model object and SF cause/version reuse. |
| 4 | Discriminating difficulty: ceiling solves all; `current`/`integrated` are between floor and ceiling; stage 5 has unchanged/changed probes and both thresholds 0.8; stage 6 compares after-life with fresh/scratch/ceiling; C interaction is balanced hidden/flip; differences < 0.2 are inconclusive even when numerically positive. |
| 5 | Fair comparison: same worlds, seeds, streams, task/episode slices, action/tick/node budgets and stage settings for all variants; diagnostic differs only by the true model and is marked; experiences, updates, predictions, replays, CPU, state bytes, SF tables/options and memory reported apart; parallel-host CPU is not citable. |
| 6 | Generalization: held-out stage-1 pairs/tasks/episodes, disjoint C slices, changed-world target tasks/probes and new detour task family; only `val`, never `test`. |
| 7 | Outcomes/uncertainty: per-world/seed raw JSON rows and per-seed medians plus per-world ranges; 5 worlds, 8 C tasks and 4 detour tasks are small and flagged; recovery `n/a` when unreached; differences < 0.2 inconclusive; no statistical interval is claimed. |
| 8 | Lifelong/cost: one `Resident` object through stages 1-6 plus SF/option stages without reset; per-cause SF tables and option library stored in the same object; CPU mean/p95/p99/max, state bytes, continuity pickle round-trip, experiences/updates/replays/predictions and memory separated. |
| 9 | Next smallest test: if the diagnostic isolates planning/model failure, test the planner/budget on the same C slice; if mapping discovery still fails with a correct model and same limited planner, increase C task feedback or inspect the mapping/action pipeline; if integrated/current < 0.2 difference, do not claim integration benefit and keep the failure-cause split. |

## Registered decisions before running (what changes the verdict)

Criteria are fixed here before the `val` run and will not be changed after seeing results:

- **Integration benefit**: `integrated` vs `current` is claimed only if a primary stage-5/6 or
  interaction-C measure improves by >= 0.2 on medians (or a consistent per-seed direction with
  <= 0.2 uncertainty noted); any gap < 0.2 is inconclusive, not a win.
- **Correct hypothesis -> action**: if `final_hyp_correct` is true in the R2 7/9-like case but
  `plan_ok`/`exec_ok`/`success` columns are low, the bottleneck is plan/execution, not mapping
  discovery; if plan_ok is high and `exec_ok`/`success` drop with `hyp_true`, mapping/action
  selection is the bottleneck. A negative or inconclusive outcome is a valid result.
- **Diagnostic comparison**: if `diagnostic_correct_model` reaches >= `resident_discover` + 0.2
  success on the same 8 C tasks with the same MappingLearner and VOI, the missing transition
  knowledge/planning (not mapping discovery) is the main barrier; if the gap is < 0.2, mapping
  discovery/limited planner limitation remains unresolved.
- **Failure causes**: a cause is called dominant if it accounts for > 50% of failed attempts in that
  stage/source; otherwise the result is mixed. Counts are reported per attempt in JSON.
- **Fresh-learning control**: if a fresh resident learning during C ties or beats the resident
  (gap < 0.2), a prior-life advantage is not claimed.
- **Safety/validity**: `test` must be refused; any oracle/diagnostic must stay marked; existing
  results/thresholds must not change; timings on a shared/parallel host are not citable.

## Results on `val` (5 worlds x seeds 0,1,2 x 4 variants = 60 lives)

Tables below are rendered from the run JSON by `lab.i1_life.render_report_i1d` in the gate
container (command and settings: [i1d-val-manifest.txt](../results/i1d-val-manifest.txt)).
All values are medians over 5 worlds per seed; raw per-world/seed rows and all counters are in the
JSON (git-ignored). `int_*` are C-interaction success for delivered-rule, self-discovered,
fresh-learning-discover and marked diagnostic correct-model policies; `ch_*` are stage-5
unchanged/changed/recovery; `det_*` stage-6 after-life/fresh/recovery; `sf_*` known-feature SF
scores; `sk_*` learned option library/uses. `test` was never used. Measured replays are 0 in all
60 rows; stage-6 new experiences are 64 own/0 delivered in all rows; stage-1 self-acquisition is
32 own/0 delivered; the JSON keeps lived/own/delivered/updates/predictions/replays per stage
apart, and per-attempt failure causes for stages 2/4/5/6.

<!-- I1D_RESULTS -->

