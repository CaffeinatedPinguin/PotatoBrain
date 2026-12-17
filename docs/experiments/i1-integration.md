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
  no actions or a model-consistent path not reaching the goal. These labels are diagnostics, not
  causal proof: a missing prediction on the shortest path does not mean no alternative solution,
  so a bounded alternative-path check is recorded (`alt_known`) and such attempts are classified
  by the plan/budget/execution checks instead of no-knowledge. The resident never sees these
  evaluator labels.
- **Diagnostic comparison**: `diagnostic_correct_model` is a marked diagnostic policy (not an
  agent) using `I0Agent(TrueRules(env))` — correct transition model with the same limited planner
  budget/task limits — and the same `MappingLearner` and resident VOI copy. It is reported with
  `diagnostic: true`, `privileged: true`, `agent: false` and is excluded from agent claims.

Protocol variants in the new suite (`--suite i1d`): `integrated`, `current` (existing
`TrackedContext` + `LearnedVoiAgent` + `SelfAcquirer`, the strong control), ablations `no_sf`
(no SF tables/policy; all 120 need decisions fall back), `no_skills` (no option library/use) and
`no_gap_voi` (`SelfAcquirer` instead of gap VOI), `diagnostic_model` (marked diagnostic with
correct model and limited planner, same life) and `ceiling` (marked `TrueRules` +
`PrivilegedVoiAgent` oracle ceiling). SF tables drive need-choice decisions inside the shared
resident life and the SF vs fallback decision counts are recorded; `SkillI0Agent` shares one node
budget per tick and `learn_skills` uses `skill_options.reverify_options` for selective
invalidation of only changed options. The stage-4_r2 comparison also keeps the strong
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
| 4 | Discriminating difficulty: the marked ceiling policy reaches 1.000 on its own row, while the `ceiling` variant's other interaction-C policies are 0.875 (self-discovered/diagnostic) and 0.125 (fresh-learning), so not all ceiling rows are 1.0; `current`/`integrated` are between floor and ceiling; stage 5 has unchanged/changed probes and both thresholds 0.8; stage 6 compares after-life with fresh/scratch/ceiling; C interaction is balanced hidden/flip; differences < 0.2 are inconclusive even when numerically positive. |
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

### Effectiveness and stages 1-6 (medians over 5 worlds per seed)

`int_res/int_disc/int_fresh/int_diag/int_ceil` are stage-4 interaction success for delivered-rule,
self-discovered, fresh-learning-discover, marked diagnostic correct-model and marked ceiling
policies; `ch_*` stage 5; `det_*` stage 6; `sf_*` shared-life SF need-choice alive score;
`sk_lib/sk_uses` option library and uses. All non-timing numbers are deterministic from the JSON.

| variant | seed | k_acc | A_after | B_succ | int_res | int_disc | int_fresh | int_diag | int_ceil | ch_unch | ch_chg | ch_rec | det_after | det_fresh | det_after_rec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0 | 0.812 | 0.500 | 0.833 | 0.625 | 0.500 | 0.125 | 0.625 | 1.000 | 0.925 | 0.625 | 24 | 0.250 | 1.000 | 64 |
| integrated | 1 | 0.625 | 0.500 | 0.867 | 0.250 | 0.250 | 0.125 | 0.500 | 1.000 | 0.925 | 0.600 | 20 | 0.250 | 1.000 | n/a |
| integrated | 2 | 0.688 | 0.375 | 0.867 | 0.500 | 0.375 | 0.125 | 0.500 | 1.000 | 0.900 | 0.500 | n/a | 0.250 | 1.000 | 64 |
| current | 0 | 0.625 | 0.500 | 0.833 | 0.375 | 0.250 | 0.125 | 0.625 | 1.000 | 0.900 | 0.500 | 14 | 1.000 | 1.000 | 48 |
| current | 1 | 0.750 | 0.500 | 0.867 | 0.250 | 0.125 | 0.250 | 0.500 | 1.000 | 0.860 | 0.750 | 33 | 0.250 | 1.000 | 64 |
| current | 2 | 0.688 | 0.375 | 0.867 | 0.375 | 0.250 | 0.125 | 0.500 | 1.000 | 0.884 | 0.400 | n/a | 0.250 | 1.000 | 32 |
| no_sf | 0 | 0.812 | 0.500 | 0.833 | 0.625 | 0.500 | 0.125 | 0.625 | 1.000 | 0.925 | 0.625 | 24 | 0.250 | 1.000 | 64 |
| no_sf | 1 | 0.625 | 0.500 | 0.867 | 0.250 | 0.250 | 0.125 | 0.500 | 1.000 | 0.925 | 0.600 | 20 | 0.250 | 1.000 | n/a |
| no_sf | 2 | 0.688 | 0.375 | 0.867 | 0.500 | 0.375 | 0.125 | 0.500 | 1.000 | 0.900 | 0.500 | n/a | 0.250 | 1.000 | 64 |
| no_skills | 0 | 0.812 | 0.500 | 0.833 | 0.625 | 0.500 | 0.125 | 0.625 | 1.000 | 0.933 | 0.667 | 24 | 0.250 | 1.000 | 64 |
| no_skills | 1 | 0.625 | 0.500 | 0.867 | 0.250 | 0.250 | 0.125 | 0.500 | 1.000 | 0.925 | 0.600 | 20 | 0.250 | 1.000 | 64 |
| no_skills | 2 | 0.688 | 0.375 | 0.867 | 0.500 | 0.375 | 0.125 | 0.500 | 1.000 | 0.911 | 0.600 | n/a | 0.250 | 1.000 | 64 |
| no_gap_voi | 0 | 0.625 | 0.250 | 0.833 | 0.375 | 0.250 | 0.125 | 0.625 | 1.000 | 0.953 | 0.667 | 42 | 0.250 | 1.000 | n/a |
| no_gap_voi | 1 | 0.750 | 0.375 | 0.867 | 0.250 | 0.125 | 0.125 | 0.500 | 1.000 | 0.925 | 0.500 | 20 | 0.250 | 1.000 | n/a |
| no_gap_voi | 2 | 0.688 | 0.375 | 0.867 | 0.250 | 0.125 | 0.125 | 0.500 | 1.000 | 0.850 | 0.375 | n/a | 0.250 | 1.000 | n/a |
| diagnostic_model | 0 | 1.000 | 1.000 | 0.833 | 0.875 | 0.625 | 0.125 | 0.625 | 1.000 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 16 |
| diagnostic_model | 1 | 1.000 | 1.000 | 0.867 | 0.750 | 0.500 | 0.250 | 0.500 | 1.000 | 1.000 | 1.000 | 0 | 1.000 | 0.000 | 16 |
| diagnostic_model | 2 | 1.000 | 1.000 | 0.867 | 0.750 | 0.500 | 0.125 | 0.500 | 1.000 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 16 |
| ceiling | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 0.125 | 0.875 | 1.000 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 16 |
| ceiling | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 0.125 | 0.875 | 1.000 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 16 |
| ceiling | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 0.125 | 0.875 | 1.000 | 1.000 | 1.000 | 0 | 1.000 | 1.000 | 16 |

SF decisions in the shared life (`sf_dec_*` from the existing SF policy; `fb_dec_*` fallback
`select_need` plan): every stage ran 120 need-choice decisions per life. `sf_builds/reuses/...`
are per-cause versioned tables; `skill_nodes` is total option+I0 node usage, `max_tick` the
maximum used nodes in one tick (budget 16, never exceeded), `skill_dec/i0_fallback` option vs I0
planning decisions, `skill_inv/skill_rel` selective option invalidations/relearns from
`skill_options.reverify_options`.

| variant | seed | builds | reuses | switches | cached | sf_i | sf_c | sf_d | sf_dec_i | fb_dec_i | sf_dec_c | fb_dec_c | sf_dec_d | fb_dec_d | reuse_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0 | 3 | 1 | 1 | 2 | 0.017 | 0.025 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| integrated | 1 | 3 | 1 | 0 | 1 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| integrated | 2 | 3 | 1 | 1 | 2 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| current | 0 | 0 | 0 | 0 | 0 | 0.017 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| current | 1 | 0 | 0 | 0 | 0 | 0.017 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| current | 2 | 0 | 0 | 0 | 0 | 0.017 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| no_sf | 0 | 0 | 0 | 0 | 0 | 0.017 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| no_sf | 1 | 0 | 0 | 0 | 0 | 0.017 | 0.017 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| no_sf | 2 | 0 | 0 | 0 | 0 | 0.017 | 0.017 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| no_skills | 0 | 3 | 1 | 0 | 1 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| no_skills | 1 | 3 | 1 | 0 | 1 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| no_skills | 2 | 3 | 1 | 1 | 2 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| no_gap_voi | 0 | 3 | 1 | 0 | 1 | 0.017 | 0.025 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| no_gap_voi | 1 | 3 | 1 | 1 | 2 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| no_gap_voi | 2 | 3 | 1 | 1 | 2 | 0.017 | 0.017 | 0.017 | 120 | 0 | 120 | 0 | 120 | 0 | yes |
| diagnostic_model | 0 | 0 | 0 | 0 | 0 | 0.025 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| diagnostic_model | 1 | 0 | 0 | 0 | 0 | 0.025 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| diagnostic_model | 2 | 0 | 0 | 0 | 0 | 0.025 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| ceiling | 0 | 0 | 0 | 0 | 0 | 0.025 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| ceiling | 1 | 0 | 0 | 0 | 0 | 0.025 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |
| ceiling | 2 | 0 | 0 | 0 | 0 | 0.025 | 0.025 | 0.017 | 0 | 120 | 0 | 120 | 0 | 120 | n/a |

| variant | seed | sk_lib | sk_ops | sk_uses | sk_nodes | max_tick | sk_dec | i0_fallback | skill_inv | skill_rel |
|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0 | 7 | 35 | 6 | 1275 | 16 | 6 | 119 | 1 | 1 |
| integrated | 1 | 7 | 37 | 8 | 1173 | 16 | 8 | 121 | 1 | 1 |
| integrated | 2 | 6 | 29 | 4 | 1297 | 16 | 4 | 127 | 0 | 0 |

Remaining skill rows (same columns, seeds 0/1/2): `current` all zero; `no_sf` library 7/7/6, ops 35/37/29, uses 6/8/4, nodes 1275/1173/1297, max_tick 16, option decisions 6/8/4, I0 fallback 119/121/127, invalidations 1/1/0, relearned 1/1/0; `no_skills` library/ops/uses all 0, nodes 1202/1011/1122, max_tick 16, option decisions 0, fallback 123/121/127, invalidations 0; `no_gap_voi` library 5/6/7, ops 28/27/30, uses 4/4/5, nodes 1384/1117/1382, max_tick 16, option decisions 4/4/5, fallback 134/107/119, invalidations 0/1/1, relearned 0/1/1; `diagnostic_model` and `ceiling` all zero.

### Correct composition hypothesis -> plan -> execution -> result

Interaction C attempts over worlds (8 tasks x 5 worlds = 40 attempts per seed). Full 63-row
policy table is in the JSON renderer output; key rows:

| variant | seed | policy | final_best | hyp_correct | attempts | hyp_true | plan_ok | exec_ok | success | failure_causes |
|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0 | resident_discover | xor_flip | yes | 40 | 14 | 25 | 25 | 14 | wrong_hypothesis:17,no_plan:6,budget_limited:3 |
| integrated | 1 | resident_discover | const0 | no | 40 | 9 | 20 | 20 | 9 | wrong_hypothesis:15,no_plan:4,budget_limited:12 |
| integrated | 2 | resident_discover | xor_flip | yes | 40 | 15 | 22 | 22 | 15 | wrong_hypothesis:12,no_plan:4,budget_limited:9 |
| current | 0 | resident_discover | xor_flip | yes | 40 | 12 | 18 | 18 | 12 | wrong_hypothesis:18,no_plan:2,budget_limited:8 |
| current | 1 | resident_discover | xor_flip | yes | 40 | 7 | 20 | 20 | 7 | wrong_hypothesis:17,no_plan:5,budget_limited:11 |
| current | 2 | resident_discover | xor_flip | yes | 40 | 11 | 19 | 19 | 11 | wrong_hypothesis:12,no_plan:8,budget_limited:9 |

| no_sf | 0 | resident_discover | xor_flip | yes | 40 | 14 | 25 | 25 | 14 | wrong_hypothesis:17,no_plan:6,budget_limited:3 |
| no_sf | 1 | resident_discover | const0 | no | 40 | 9 | 20 | 20 | 9 | wrong_hypothesis:15,no_plan:4,budget_limited:12 |
| no_sf | 2 | resident_discover | xor_flip | yes | 40 | 15 | 22 | 22 | 15 | wrong_hypothesis:12,no_plan:4,budget_limited:9 |
| no_skills | 0 | resident_discover | xor_flip | yes | 40 | 14 | 25 | 25 | 14 | wrong_hypothesis:15,no_plan:7,budget_limited:4 |
| no_skills | 1 | resident_discover | const0 | no | 40 | 9 | 20 | 20 | 9 | wrong_hypothesis:14,no_plan:5,budget_limited:12 |
| no_skills | 2 | resident_discover | xor_flip | yes | 40 | 15 | 22 | 22 | 15 | wrong_hypothesis:12,no_plan:4,budget_limited:9 |
| no_gap_voi | 0 | resident_discover | xor_flip | yes | 40 | 10 | 16 | 16 | 10 | wrong_hypothesis:14,no_plan:6,budget_limited:10 |
| no_gap_voi | 1 | resident_discover | xor_flip | yes | 40 | 8 | 19 | 19 | 8 | wrong_hypothesis:17,no_plan:4,budget_limited:11 |
| no_gap_voi | 2 | resident_discover | xor_flip | yes | 40 | 7 | 17 | 17 | 7 | wrong_hypothesis:15,no_plan:8,budget_limited:10 |
| diagnostic_model | 0 | resident_discover | xor_flip | yes | 40 | 25 | 40 | 40 | 25 | wrong_hypothesis:15 |
| diagnostic_model | 1 | resident_discover | xor_flip | yes | 40 | 21 | 40 | 40 | 21 | wrong_hypothesis:19 |
| diagnostic_model | 2 | resident_discover | xor_flip | yes | 40 | 24 | 40 | 40 | 24 | wrong_hypothesis:16 |
| ceiling | 0 | resident_discover | xor_flip | yes | 40 | 35 | 40 | 40 | 35 | wrong_hypothesis:5 |
| ceiling | 1 | resident_discover | xor_flip | yes | 40 | 35 | 40 | 40 | 35 | wrong_hypothesis:5 |
| ceiling | 2 | resident_discover | xor_flip | yes | 40 | 35 | 40 | 40 | 35 | wrong_hypothesis:5 |
| integrated | 0 | fresh_learning_discover | inferred | no | 40 | 5 | 8 | 9 | 5 | wrong_hypothesis:7,no_plan:5,budget_limited:23 |
| integrated | 1 | fresh_learning_discover | xor_flip | yes | 40 | 7 | 11 | 11 | 7 | wrong_hypothesis:13,no_plan:4,budget_limited:16 |
| integrated | 2 | fresh_learning_discover | inferred | no | 40 | 8 | 11 | 12 | 8 | wrong_hypothesis:8,no_plan:2,budget_limited:22 |

### Diagnostic failure causes per attempt (stages 5 and 6; stage 2 in summary)

Labels are evaluator diagnostics, not causal proof: `alt_known` counts attempts where the active
model did not predict the shortest path but a bounded search still found an alternative predicted
path (so no-knowledge on the shortest path is not taken as no solution). Stage-2 attempts are all
20 per seed: `resident_discover`-relevant integrated/no_sf/no_skills success 11/9/7 and
no_gap_voi 8/11/11 (wrong_hypothesis mostly, budget 1-3, alt_known 1-4); current 9/13/10;
diagnostic/ceiling 20/20 success. Stage-6 and stage-5 rows below (attempts, alt_known, success,
no_knowledge, wrong_context, wrong_hypothesis, no_plan, wrong_plan_execution, budget_limited,
wrong_inference):

| variant | seed | source | att | alt | ok | no_k | wrong_ctx | wrong_hyp | no_plan | wrong_exec | budget | wrong_inf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0 | stage5 | 40 | 5 | 18 | 1 | 0 | 16 | 0 | 0 | 5 | 0 |
| integrated | 1 | stage5 | 40 | 5 | 25 | 0 | 0 | 12 | 0 | 0 | 3 | 0 |
| integrated | 2 | stage5 | 40 | 10 | 22 | 0 | 0 | 15 | 0 | 0 | 3 | 0 |
| current | 0 | stage5 | 40 | 7 | 10 | 0 | 1 | 24 | 0 | 0 | 5 | 0 |
| current | 1 | stage5 | 40 | 4 | 16 | 2 | 3 | 15 | 0 | 0 | 4 | 0 |
| current | 2 | stage5 | 40 | 8 | 14 | 0 | 0 | 24 | 0 | 0 | 2 | 0 |
| no_sf | 0 | stage5 | 40 | 5 | 18 | 1 | 0 | 16 | 0 | 0 | 5 | 0 |
| no_sf | 1 | stage5 | 40 | 5 | 25 | 0 | 0 | 12 | 0 | 0 | 3 | 0 |
| no_sf | 2 | stage5 | 40 | 10 | 22 | 0 | 0 | 15 | 0 | 0 | 3 | 0 |
| no_skills | 0 | stage5 | 40 | 4 | 18 | 0 | 0 | 18 | 0 | 0 | 4 | 0 |
| no_skills | 1 | stage5 | 40 | 5 | 25 | 0 | 0 | 12 | 0 | 0 | 3 | 0 |
| no_skills | 2 | stage5 | 40 | 10 | 22 | 0 | 0 | 15 | 0 | 0 | 3 | 0 |
| no_gap_voi | 0 | stage5 | 40 | 4 | 19 | 2 | 0 | 13 | 0 | 0 | 6 | 0 |
| no_gap_voi | 1 | stage5 | 40 | 5 | 19 | 0 | 0 | 13 | 0 | 0 | 8 | 0 |
| no_gap_voi | 2 | stage5 | 40 | 9 | 15 | 0 | 0 | 20 | 0 | 0 | 5 | 0 |
| diagnostic_model | 0 | stage5 | 40 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| diagnostic_model | 1 | stage5 | 40 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| diagnostic_model | 2 | stage5 | 40 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 0 | stage5 | 40 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 1 | stage5 | 40 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 2 | stage5 | 40 | 0 | 40 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| integrated | 0 | stage6_after | 20 | 1 | 6 | 9 | 0 | 4 | 0 | 0 | 1 | 0 |
| integrated | 1 | stage6_after | 20 | 4 | 4 | 12 | 0 | 0 | 0 | 0 | 4 | 0 |
| integrated | 2 | stage6_after | 20 | 0 | 10 | 6 | 0 | 4 | 0 | 0 | 0 | 0 |
| integrated | 0 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integrated | 1 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| integrated | 2 | stage6_fresh | 20 | 0 | 16 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| current | 0 | stage6_after | 20 | 3 | 16 | 0 | 0 | 2 | 0 | 0 | 2 | 0 |
| current | 1 | stage6_after | 20 | 6 | 10 | 3 | 1 | 0 | 0 | 0 | 6 | 0 |
| current | 2 | stage6_after | 20 | 3 | 6 | 0 | 0 | 6 | 0 | 0 | 8 | 0 |
| current | 0 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 1 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| current | 2 | stage6_fresh | 20 | 0 | 16 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| no_sf | 0 | stage6_after | 20 | 1 | 6 | 9 | 0 | 4 | 0 | 0 | 1 | 0 |
| no_sf | 1 | stage6_after | 20 | 4 | 4 | 12 | 0 | 0 | 0 | 0 | 4 | 0 |
| no_sf | 2 | stage6_after | 20 | 0 | 10 | 6 | 0 | 4 | 0 | 0 | 0 | 0 |
| no_sf | 0 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_sf | 1 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_sf | 2 | stage6_fresh | 20 | 0 | 16 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| no_skills | 0 | stage6_after | 20 | 8 | 7 | 4 | 0 | 1 | 0 | 0 | 8 | 0 |
| no_skills | 1 | stage6_after | 20 | 9 | 7 | 0 | 0 | 4 | 0 | 0 | 9 | 0 |
| no_skills | 2 | stage6_after | 20 | 3 | 10 | 0 | 0 | 3 | 0 | 0 | 7 | 0 |
| no_skills | 0 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_skills | 1 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_skills | 2 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| no_gap_voi | 0 | stage6_after | 20 | 1 | 4 | 12 | 1 | 3 | 0 | 0 | 0 | 0 |
| no_gap_voi | 1 | stage6_after | 20 | 4 | 4 | 12 | 0 | 0 | 0 | 0 | 4 | 0 |
| no_gap_voi | 2 | stage6_after | 20 | 0 | 3 | 9 | 0 | 4 | 0 | 0 | 4 | 0 |
| no_gap_voi | 0 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_gap_voi | 1 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_gap_voi | 2 | stage6_fresh | 20 | 0 | 16 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| diagnostic_model | 0 | stage6_after | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| diagnostic_model | 1 | stage6_after | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| diagnostic_model | 2 | stage6_after | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| diagnostic_model | 0 | stage6_fresh | 20 | 0 | 16 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| diagnostic_model | 1 | stage6_fresh | 20 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 12 | 0 |
| diagnostic_model | 2 | stage6_fresh | 20 | 0 | 12 | 0 | 0 | 8 | 0 | 0 | 0 | 0 |
| ceiling | 0 | stage6_after | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 1 | stage6_after | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 2 | stage6_after | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 0 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 1 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ceiling | 2 | stage6_fresh | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Cost, state and memory (medians over 5 worlds; shared/parallel host, not citable)

| variant | seed | cpu_us | cpu_mean | cpu_p95 | cpu_p99 | cpu_max | cpu_n | state_bytes | cont | replays | contexts | latent_causes | voi_counts | voi_mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0 | 851037.1 | 872.62 | 754.84 | 1293.18 | 306986.27 | 967 | 72877 | yes | 0 | 1.0 | 2.0 | 36 | 10.0 |
| integrated | 1 | 1035639.6 | 1055.62 | 752.38 | 1197.25 | 283140.12 | 968 | 65095 | yes | 0 | 1.0 | 1.0 | 32 | 10.0 |
| integrated | 2 | 955301.8 | 993.46 | 738.51 | 1246.44 | 316966.78 | 973 | 73479 | yes | 0 | 1.0 | 2.0 | 34 | 12.0 |
| current | 0 | 323558.6 | 328.15 | 743.56 | 1360.99 | 63762.64 | 986 | 40512 | yes | 0 | 2.0 | 0.0 | 36 | 10.0 |
| current | 1 | 271984.4 | 273.63 | 729.72 | 1327.92 | 43617.33 | 974 | 39430 | yes | 0 | 2.0 | 0.0 | 32 | 10.0 |
| current | 2 | 292646.9 | 291.19 | 724.89 | 1537.60 | 35856.35 | 1005 | 38787 | yes | 0 | 2.0 | 0.0 | 34 | 12.0 |
| no_sf | 0 | 275454.6 | 283.31 | 760.86 | 1290.71 | 37161.44 | 967 | 34002 | yes | 0 | 1.0 | 2.0 | 36 | 10.0 |
| no_sf | 1 | 354332.9 | 367.11 | 755.81 | 1190.12 | 65876.43 | 968 | 35274 | yes | 0 | 1.0 | 1.0 | 32 | 10.0 |
| no_sf | 2 | 270665.6 | 284.19 | 740.82 | 1263.58 | 36121.98 | 973 | 34006 | yes | 0 | 1.0 | 2.0 | 34 | 12.0 |
| no_skills | 0 | 1175927.8 | 1178.53 | 756.40 | 1531.26 | 340589.29 | 955 | 49932 | yes | 0 | 1.0 | 1.0 | 36 | 10.0 |
| no_skills | 1 | 1271658.0 | 1319.15 | 748.35 | 1370.28 | 363424.28 | 957 | 49709 | yes | 0 | 1.0 | 1.0 | 32 | 10.0 |
| no_skills | 2 | 1038281.2 | 1069.29 | 751.67 | 1433.72 | 322376.48 | 971 | 75864 | yes | 0 | 1.0 | 2.0 | 34 | 12.0 |

| no_gap_voi | 0 | 1000014.9 | 1010.43 | 749.67 | 1223.62 | 408953.29 | 989 | 52890 | yes | 0 | 1.0 | 1.0 | 36 | 10.0 |
| no_gap_voi | 1 | 853295.7 | 885.30 | 747.28 | 1295.92 | 319119.75 | 965 | 82462 | yes | 0 | 1.0 | 2.0 | 32 | 10.0 |
| no_gap_voi | 2 | 981990.6 | 1013.46 | 737.57 | 1240.65 | 281437.44 | 994 | 74689 | yes | 0 | 1.0 | 2.0 | 34 | 12.0 |
| diagnostic_model | 0 | 146763.3 | 168.31 | 29.25 | 183.47 | 34126.17 | 869 | 12971 | yes | 0 | 0.0 | 0.0 | 36 | 10.0 |
| diagnostic_model | 1 | 146933.9 | 169.08 | 28.54 | 184.35 | 34250.75 | 869 | 12973 | yes | 0 | 0.0 | 0.0 | 32 | 10.0 |
| diagnostic_model | 2 | 146480.3 | 168.76 | 28.74 | 184.01 | 34099.89 | 877 | 12976 | yes | 0 | 0.0 | 0.0 | 34 | 12.0 |
| ceiling | 0 | 145675.7 | 196.06 | 79.26 | 185.38 | 34635.48 | 739 | 9014 | yes | 0 | 0.0 | 0.0 | 0 | 1.0 |
| ceiling | 1 | 145686.7 | 196.08 | 79.76 | 187.96 | 34303.53 | 739 | 9036 | yes | 0 | 0.0 | 0.0 | 0 | 1.0 |
| ceiling | 2 | 145006.2 | 195.16 | 80.76 | 185.39 | 34142.21 | 739 | 9038 | yes | 0 | 0.0 | 0.0 | 0 | 1.0 |

### Per-world ranges (min..max over 5 worlds; no statistical interval claimed)

`ch_chg` stage-5 changed accuracy, `det_after`/`det_fresh` stage-6 solved, `det_after_rec` stage-6
recovery experiences, `sf_chg`/`sf_det` shared-life SF alive score.

| variant | seed | ch_chg | det_after | det_fresh | det_after_rec | sf_chg | sf_det |
|---|---|---|---|---|---|---|---|
| integrated | 0 | 0.333..1.000 | 0.000..1.000 | 1.000 | 64.00 | 0.017..0.042 | 0.017 |
| integrated | 1 | 0.200..1.000 | 0.000..0.250 | 1.000 | n/a | 0.017 | 0.017..0.033 |
| integrated | 2 | 0.333..0.600 | 0.000..1.000 | 0.000..1.000 | 64.00 | 0.017 | 0.017 |
| current | 0 | 0.250..0.800 | 0.250..1.000 | 1.000 | 32.00..64.00 | 0.017..0.175 | 0.017 |
| current | 1 | 0.250..1.000 | 0.000..1.000 | 1.000 | 64.00 | 0.017..0.025 | 0.017 |
| current | 2 | 0.000..0.625 | 0.000..1.000 | 0.000..1.000 | 16.00..64.00 | 0.017..0.025 | 0.017..0.033 |
| no_sf | 0 | 0.333..1.000 | 0.000..1.000 | 1.000 | 64.00 | 0.017..0.033 | 0.017 |
| no_sf | 1 | 0.200..1.000 | 0.000..0.250 | 1.000 | n/a | 0.017..0.250 | 0.017..0.033 |
| no_sf | 2 | 0.333..0.600 | 0.000..1.000 | 0.000..1.000 | 64.00 | 0.017 | 0.017..0.033 |
| no_skills | 0 | 0.375..1.000 | 0.000..1.000 | 1.000 | 64.00 | 0.017 | 0.017 |
| no_skills | 1 | 0.200..1.000 | 0.000..1.000 | 1.000 | 64.00 | 0.017 | 0.017 |
| no_skills | 2 | 0.500..0.667 | 0.000..1.000 | 1.000 | 64.00 | 0.017 | 0.017 |
| no_gap_voi | 0 | 0.250..0.800 | 0.000..0.250 | 1.000 | n/a | 0.017..0.042 | 0.017 |
| no_gap_voi | 1 | 0.333..1.000 | 0.000..0.250 | 1.000 | n/a | 0.017..0.033 | 0.017..0.033 |
| no_gap_voi | 2 | 0.200..0.600 | 0.000..0.250 | 0.000..1.000 | n/a | 0.017..0.025 | 0.017 |
| diagnostic_model | 0 | 1.000 | 1.000 | 0.000..1.000 | 16.00 | 0.025..0.175 | 0.017..0.025 |
| diagnostic_model | 1 | 1.000 | 1.000 | 0.000 | 16.00 | 0.025..0.175 | 0.017..0.025 |
| diagnostic_model | 2 | 1.000 | 1.000 | 0.000..1.000 | 16.00 | 0.025..0.175 | 0.017..0.025 |
| ceiling | 0 | 1.000 | 1.000 | 1.000 | 16.00 | 0.025..0.175 | 0.017..0.025 |
| ceiling | 1 | 1.000 | 1.000 | 1.000 | 16.00 | 0.025..0.175 | 0.017..0.025 |
| ceiling | 2 | 1.000 | 1.000 | 1.000 | 16.00 | 0.025..0.175 | 0.017..0.025 |

### Effectiveness summary (medians over seeds; fresh is a stage-4 control row)

| model | s1 k_acc | s2 A_after | s3 B_succ | s4 int_disc | s4 int_fresh | s4 int_diag | s4 int_ceil | s5 ch_unch | s5 ch_chg | s6 det_after | s6 det_fresh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| integrated | 0.688 | 0.500 | 0.867 | 0.375 | 0.125 | 0.500 | 1.000 | 0.925 | 0.600 | 0.250 | 1.000 |
| current | 0.688 | 0.500 | 0.867 | 0.250 | 0.125 | 0.500 | 1.000 | 0.884 | 0.500 | 0.250 | 1.000 |
| no_sf (ablation) | 0.688 | 0.500 | 0.867 | 0.375 | 0.125 | 0.500 | 1.000 | 0.925 | 0.600 | 0.250 | 1.000 |
| no_skills (ablation) | 0.688 | 0.500 | 0.867 | 0.375 | 0.125 | 0.500 | 1.000 | 0.925 | 0.600 | 0.250 | 1.000 |
| no_gap_voi (ablation) | 0.688 | 0.375 | 0.867 | 0.125 | 0.125 | 0.500 | 1.000 | 0.925 | 0.500 | 0.250 | 1.000 |
| diagnostic_model | 1.000 | 1.000 | 0.867 | 0.500 | 0.125 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ceiling | 1.000 | 1.000 | 1.000 | 0.875 | 0.125 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| fresh (stage-4, `fresh_learning_discover`) | - | - | - | 0.125 | 0.125 | - | - | - | - | - | - |

### What the run shows and does not show

- **Integration works mechanically but gives no consistent stage-4-6 benefit over `current`.**
  Shared objects are tested (same `LatentModel` for transition, gap VOI and per-cause SF; option
  library from own trajectories; selective `reverify_options`). `integrated` vs `current`: stage1
  k_acc 0.812/0.625/0.688 vs 0.625/0.750/0.688; A_after identical 0.500/0.500/0.375; B_succ
  0.833/0.867/0.867 both; stage-4 self-discovery 0.500/0.250/0.375 vs 0.250/0.125/0.250 (per-seed
  gains +0.25/+0.125/+0.25; median gain +0.125 < 0.2 -> inconclusive); stage5 unchanged
  0.933/0.925/0.911 vs 0.900/0.860/0.884, changed 0.667/0.600/0.600 vs 0.500/0.750/0.400; stage6
  after-life 0.250 on all seeds vs current 1.000/0.250/0.250, integrated fresh detour
  1.000/1.000/1.000. Any
  difference < 0.2 (including integrated-vs-no_sf/no_skills) is inconclusive or negative.
- **Ablations.** `no_sf` has identical stage 1-6 metrics to `integrated` (SF policy changes no
  transition decisions here; SF alive scores 0.017/0.025/0.017 etc are low for both). SF decisions
  are real: 120/120 per stage in integrated/no_skills/no_gap_voi (`policy_ready` true) vs 0 SF,
  120 fallback in no_sf/current/diagnostic/ceiling; fallback uses existing `select_need`
  plan. `no_skills` has 0 library/uses and identical stage-4/5 metrics (options did not improve
  outcomes under the shared budget; integrated uses 4-8 option decisions, 6/7/6 library), so the
  skills contribution is 0/inconclusive. `no_gap_voi` lowers stage-2 A_after (0.375 vs 0.500,
  -0.125 < 0.2) and interaction discovery (0.125 vs 0.375, -0.25 median; per-seed -0.25/-0.125/-0.25),
  while its stage-5/6 rates are near integrated; gap VOI is the only ablation with a >= 0.2 median
  direction, favouring integrated on C interaction (still seed 1 < 0.2).
- **Correct hypothesis -> plan -> execution.** `final_hyp_correct` (xor_flip) holds on 2/3
  integrated seeds (seed 1 final `const0`) and 3/3 current/diagnostic/ceiling seeds, yet
  `resident_discover` succeeds on only 14-15/40 attempts on integrated seeds 0/2 (7/40 seed1):
  plan/execution reaches the goal (`plan_ok=exec_ok=25/22/20...` attempts) while early attempts
  still use a wrong selected hypothesis (`hyp_true` 14/9/15, failures mostly wrong_hypothesis plus
  no_plan/budget). With the marked correct instrument model and the same limited planner
  (`diagnostic_correct_model`), plan_ok=exec_ok=40/40 on every seed and only wrong_hypothesis
  remains (success 25/21/24 of 40, final_best xor_flip); for current this raises success from
  12/7/11 to 25/21/24 (+0.375/+0.375/+0.250, >= 0.2), while versus integrated the median gain
  +0.125 is < 0.2 (inconclusive on seeds 0/2, +0.25 on seed 1). Thus missing transition knowledge/
  planning removes the plan/execution failures, but mapping selection still fails before enough
  reward feedback; this is diagnostic evidence, not causal proof.
- **Fresh-learning control is strong.** `fresh_learning_discover` reaches 0.125/0.125/0.125
  (integrated prior life +0.25 median, per-seed +0.375/+0.125/+0.250), and
  `fresh_learning_delivered` 0.000/0.250/0.000 on integrated; fresh residents learn during C
  (`updates > 0` tested). A prior-life advantage is supported by the median (+0.25) but seed 1 is
  < 0.2; ceiling is 1.000 and marked diagnostic is not an agent.
- **Failure causes (diagnostic labels, not causal proof).** Stage 2 is dominated by
  wrong_hypothesis (8-11 of 20 failed/attempted on integrated; 20/20 success for diagnostic and
  ceiling) with small budget counts; stage 5 by wrong_hypothesis plus budget/context cases (current
  also has no_knowledge 2 and wrong_context 3 on seed 1); stage 6 after-life has no_knowledge
  (integrated 9/12/6 and budget 1/4/0; current no_knowledge 0/1/0, wrong_hypothesis 2/0/6 and
  budget 2/6/8; `no_gap_voi` 12/12/9 no_knowledge), while fresh stage-6 success is 20/20/16 for
  integrated/no_sf (also 20/20/16 for current/no_gap_voi), 20/20/20 for no_skills and ceiling,
  and 16/0/12 for diagnostic (its fresh component lacks latent context). The
  alternative-path column `alt_known` is nonzero (e.g. integrated stage6 0/1/4, stage5 5/5/10),
  so missing shortest-path knowledge is not equated with no alternative plan; labels are
  heuristics. `wrong_plan_execution` is 0 in these rows (no matching failures observed).
- **SF and skills in one life / budget.** `SkillI0Agent` uses one shared node budget (option
  planning capped at existing `skill_options.BUDGET=3`, remaining for I0); per-row `max_tick_nodes`
  is 16 (= budget, never exceeded) and `used_nodes_total == skill_plan_nodes + thinker_nodes`
  (tested). Selective `reverify_options` keeps still-valid options and invalidates/relearns only
  changed ones (tested: 1 kept, 1 invalidated/relearned; stage-5 log invalidations 0-1). Whole-life
  CPU is ~0.85-1.04 s integrated (dominated by per-cause SF solves), ~0.27-0.32 s current,
  ~0.15 s diagnostic/ceiling, state ~65-73 KB integrated vs ~39-41 KB current; shared/parallel
  host timings are **not citable**; continuity is `yes` on all 105 lives; replays are 0.
- **Limits.** 5 worlds x 3 seeds x 7 variants, 8 C tasks and 4 detour tasks are small; no
  statistical interval is claimed, only per-world min..max ranges. Stage-6 after-life 0.250 is
  below the 0.5 target and below fresh 1.000 (recorded negative, not a cumulative gain); stage-5
  changed accuracy 0.500-0.667 is below 0.8, unchanged retention 0.85-0.95 is above 0.8. No model
  selection on `test` was performed; `test` is refused. Oracle/diagnostic components stay marked.

## Research validity (after)

| # | Check against the recorded runs |
|---|---|
| 0-1 | New knowledge: one shared-memory life (latent cause -> versioned SF tables, gap VOI, selective skills) with per-attempt diagnostics, ablations, and a marked diagnostic correct-model/limited-planner comparison. It shows mechanical SF/VOI/skill interplay and that the main C-interaction bottleneck is planning/execution plus early wrong mapping hypothesis, not lack of final stored mapping; stage-6 after-life remains negative/inconclusive. Scope is this controlled family on `val`; no `test`, no general intelligence claim. |
| 2-3 | Leakage/controls: resident sees observations/task reward only; diagnosis uses evaluator-only ground truth after attempts and reports alternative-path check; `current`, fresh-learning delivered/discover, `both_independent`, marked `ceiling`, marked `diagnostic_model`, and ablations `no_sf/no_skills/no_gap_voi`; mechanism tests assert shared model object, SF policy vs fallback counts, selective invalidation, one shared node budget (sum <= budget), and test refusal. |
| 4-5 | Difficulty/fairness: marked ceiling policy 1.000 and ceiling stage-6 1.000, but the `ceiling` variant's interaction-C medians are 0.875 (`int_disc/int_diag`) and 0.125 (`int_fresh`); floor weak, diagnostic/ceiling marked; same worlds/seeds/slices/budgets; experiences/updates/replays/SF/skill nodes/CPU/state/memory separate; differences < 0.2 called inconclusive; shared/parallel-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out pairs/tasks/episodes, disjoint C and detour slices; per-world/seed JSON rows and per-world ranges; one Resident through stages 1-6 plus needs/SF stage; continuity `yes` 105/105; SF tables/option library in same object; 5x3x7 pilot small and flagged. |
| 9 | Next smallest test: keep the same diagnostic labels with alternative-path/shortest-path split; test mapping feedback/choice ordering and a fair shared planning budget or stronger planner on the same C slice; if SF/skills still have zero contribution, do not attach more mechanisms; stage 5/6 need larger budgets/worlds before any positive claim. |

# I1e v1: fresh vs experienced, budgeted SF, reachable skills and simplest architecture (`val`, not citable)

This is a new section and manifest for the I1e continuation of the I1d integration. It keeps the
I1d results, thresholds, protocol, commands and manifest unchanged and uses only `val`; `test` is
refused by `lab.i1_life.evaluate_i1e` and the CLI. The I1e experiment adds no new algorithm: it
reuses the existing `Resident` (`lab/i1_life.py`), `LatentModel`/`_SFManager` with its budgeted
`BudgetSFJob` path (`lab/skill_latent_life.py`, `lab/skill_sf_i0.py`), `GapVoiAcquirer` and
`LearnedVoiAgent` (`lab/e5a_voi.py`), `SkillI0Agent` and `lab/skill_options.learn_options`/
`plan_with_options`, the public `lab/skill_options.selective_update` (`lab/skill_options.py`), and
the marked diagnostic/ceiling controls. Raw per-world/seed JSON rows are written by
`python -m lab.i1_life --suite i1e ...`; tables are rendered from that JSON by
`lab.i1_life.render_report_i1e` (command in
[i1e-val-manifest.txt](../results/i1e-val-manifest.txt)).

## Question and relation to existing experiments

Question: with the same resident architecture, configuration and per-tick budget, does an
experienced resident differ from a fresh resident only by earlier knowledge on the shared
interaction-C and detour comparisons? Second, after replacing I1d's synchronous SF call with the
budgeted SF mechanism and its synthetic-start `reverify_options` with the public reachable
`selective_update`, what do separate SF/fallback and verification-experience counters show?
Third, why can the marked correct model (`diagnostic_model`) execute a plan while the resident
still picks a wrong mapping hypothesis: separate knowledge quality, planning/execution and
availability of reward feedback per interaction-C attempt. Fourth, which components have shown
value in the ablations, so the default architecture is the simplest effective one and components
without demonstrated value stay only as options?

Existing experiments and how I1e differs: `i1-protocol.md` registers stages 1-6 and the first
pilot; `i1-continuation.md` (I1c/R2) adds stages 4-6, component ladder, self-discovered C mapping,
fresh-learning controls and gap VOI; this document's I1d section adds the one-memory integrated
resident, ablations `no_sf`/`no_skills`/`no_gap_voi`, marked `diagnostic_model`, per-attempt
failure labels and the hypothesis->plan->execution table, and is the accepted pilot preserved
here. I1e is qualitatively different from repeating another memory/planning/SF variant: it tests
same-architecture prior-knowledge transfer (fresh builder uses the exact same classes, config and
budget), replaces two known integration confounds (synchronous SF; synthetic verification start)
with the already-accepted budgeted SF and public `selective_update` paths, splits feedback
availability from knowledge/planning in the wrong-hypothesis diagnosis, and records the default
architecture chosen from the ablations. Single-mechanism sources are
`screening-latent-cause.md`, `screening-sf-i0.md`, `screening-e5a4.md` and
`screening-skill-discovery.md`.

### Sources actually read (2026-12-16)

- Value of information, [Wikipedia](https://en.wikipedia.org/wiki/Value_of_information): "Value of
  information (VOI or VoI) is the amount a decision maker would be willing to pay for information
  prior to making a decision"; "the value of information can never be less than zero since the
  decision-maker can always ignore the additional information". It cites Howard (1966),
  "Information Value Theory", IEEE Transactions on Systems Science and Cybernetics 2(1):22-26,
  doi:10.1109/TSSC.1966.300074 (the original paper was not read). This is the existing VOI
  component reused for plan-gap information choice in the shared resident.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  the models "discover the structure in ensembles of items if learning of each item is gradual and
  interleaved with learning about other items", while the hippocampal system "permits rapid
  learning of new items without disrupting this structure". This motivates comparing one
  experienced resident with a same-architecture fresh resident and reporting experiences,
  updates and memory separately; it is not claimed as a tested mechanism here.

## Selected mechanism, integration and controls

One mechanism: the existing `Resident` runs stages 1-6 in one uninterrupted life; variants differ
only in the components attached through the existing builders. The I1e default (`minimal`) is the
simplest effective architecture from the recorded ablations: `LatentModel` shared transition
memory (`I0Agent`), `GapVoiAcquirer` for knowledge-gap acquisition and `LearnedVoiAgent` for B/C,
with SF tables and option learning disabled by default. Components without demonstrated value
remain available as explicit options: `with_sf` attaches the shared per-cause budgeted SF manager
(`_SFManager("latent_sf", tick_budget=16)` sharing the same model; each needs tick advances the
active job within the remaining per-tick node budget and uses an SF policy only when the bundle is
ready, otherwise a counted fallback, never labelled SF) and `with_skills` attaches option learning
and verification through the public `skill_options.selective_update` from a real task start
state (every travel/test action is a real `env.apply` observation counted as own in stats and fed
to the matched fresh control). `no_gap_voi` replaces `GapVoiAcquirer` with `SelfAcquirer`;
`current` is the existing `TrackedContext`+`LearnedVoiAgent` strong control; `diagnostic_model`
is a marked, privileged, non-agent diagnostic using `I0Agent(TrueRules(env))` with the same
limited planner and `MappingLearner`; `ceiling` is the marked evaluator-only `TrueRules` +
`PrivilegedVoiAgent` oracle. Fresh controls use `_i1e_resident(name, ..., fresh=True)`, which
constructs exactly the same model/transition/voi/acquirer/component classes, configuration and
node/tick budgets with no earlier knowledge; the row stores and the tests compare these
architecture signatures. Stage-5 fresh receives the same task and skill-verification
observations as the experienced resident, with totals reported separately; stage-4 interaction-C
adds `resident_learning_discover` and `fresh_learning_discover` with the same learning setting so
only earlier knowledge differs; stage-6 fresh receives the same 64 new detour observations.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: tests whether the experienced resident's prior life helps over an identical-architecture fresh resident; removes I1d's synchronous-SF and synthetic-start confounds with the existing budgeted and public APIs; separates knowledge/planning/feedback in wrong-hypothesis attempts; picks the default architecture from recorded ablations. Small `val` pilot (3 worlds x seeds 0,1,2 x 7 variants = 63 lives) is low compute and changes which components stay on by default; it is not an architecture decision on `test`. |
| 1 | Claim: only this controlled 8-bit transition + VOI + needs/SF + option + interaction-C/detour family on `val`; diagnostic is not an agent and ceiling is marked; no claim about `test`, general intelligence or new algorithms. Negative/inconclusive outcomes are valid. |
| 2 | Shortcuts/leakage: resident sees observations, task reward and its own counters only; no rules, changed list, stage label, hidden object or cause label; probes/tasks/C slices are disjoint; `selective_update` starts from a real task state and its travel/test actions are real `env.apply` observations (no synthetic initiation-state shortcut); diagnostics use evaluator-only truth after attempts; `test` refused; only marked `ceiling`/`diagnostic_model` use `TrueRules`. |
| 3 | Controls: same-architecture fresh builder per agent variant (matched classes/config/budgets, checked signature), `current` strong control, `with_sf`/`with_skills`/`no_gap_voi` ablations on the minimal default, marked `diagnostic_model` with correct model + limited planner, marked `ceiling`; stale/fallback SF decisions counted separately from SF decisions; mechanism tests check budget/fallback/reachable-update/fresh-matching/refusal. |
| 4 | Discriminating difficulty: the marked ceiling policy reaches 1.000, but the `ceiling` variant's interaction-C policies are 0.875 (self-discovered/diagnostic) and 0.125 (fresh-learning), and stage-6 fresh median is 1.000 with per-world exceptions; interaction C is between floor and ceiling in I1d; stage-5 changed accuracy and stage-6 after-life are below targets while fresh detour median is at the ceiling, so stage 6 is treated as a diagnostic of prior-knowledge transfer, not a new positive claim; differences < 0.2 are inconclusive even when numerically positive; per-world min..max ranges show spread. |
| 5 | Fair comparison: same worlds, seeds, streams, task slices, action/tick/node budgets and stage settings; fresh uses the identical architecture builder/config/budget and matched new observations; skill-verification observations are included in stage-5 and matched fresh totals; SF decisions vs fallback and per-tick SF+plan nodes are separate; experiences, updates, predictions, replays, CPU, state bytes and memory are reported apart; shared/parallel-host CPU is not citable. |
| 6 | Generalization: held-out stage-1 pairs/tasks/episodes, disjoint C slices, changed-world target tasks/probes and a new detour task family; only `val`, never `test`. |
| 7 | Outcomes/uncertainty: per-world/seed raw JSON rows and per-seed medians plus per-world min..max ranges; 3 worlds, 8 C tasks and 4 detour tasks are small and flagged; no statistical interval is claimed; failing the 0.2 practical threshold is reported separately from statistical uncertainty (ranges). |
| 8 | Lifelong/cost: one `Resident` object through stages 1-6 plus SF/skill verification stages without reset; shared model/memory; pickle continuity round-trip; SF build/reuse/fallback nodes, skill verification steps, experiences/updates/replays/predictions, CPU and state bytes reported separately; fresh controls' new experiences/updates reported. |
| 9 | Next smallest test: if the same-architecture fresh ties the experienced resident (< 0.2), do not claim prior-life transfer and inspect which stage observations are missing; if `with_sf`/`with_skills` stay within 0.2 of `minimal`, keep them off by default and do not add mechanisms; if wrong-hypothesis attempts persist only when feedback is unavailable, test earlier/cheaper feedback; if they persist with feedback available, inspect the hypothesis learner; if budgeted SF never becomes ready under the shared 16-node budget, test an adequate SF budget only with a written question. |

## Registered decisions before running (what changes the verdict)

Criteria are fixed here before the `val` run and will not be changed after seeing results:

- **Simplest effective architecture**: the I1e default is `minimal` (shared latent-cause memory,
  gap VOI acquisition, learned VOI; no SF tables and no option library). A component is added back
  to the default only if its variant (`with_sf` or `with_skills`) improves a primary median measure
  (stage-4 interaction success, stage-2/5/6 task success, or stage-5 changed accuracy) by >= 0.2
  versus `minimal` without a worse budget/validity compromise. `no_gap_voi` is removed from the
  default only if `minimal` beats it by >= 0.2 on a primary measure; a gap < 0.2 is inconclusive
  and does not prove no value. Both SF and skills remain selectable options regardless.
- **Fresh vs experienced**: a prior-life advantage is claimed only if the experienced same-
  architecture policy beats the fresh same-architecture policy by >= 0.2 median success on
  interaction C or stage-6 detour with the same new experiences; a gap < 0.2 is inconclusive, not
  evidence of no effect. The comparison must use the stored architecture signatures (same classes,
  config and budgets).
- **Budgeted SF accounting**: fallback need choices are never counted as SF decisions
  (`sf_decisions` only when a ready policy is used; `fallback_decisions` separately), SF work +
  path planning per tick must stay <= 16 nodes, and the synchronous diagnostic path must not be
  called (`diagnostic_sync_calls == 0`). If SF never becomes ready under the shared budget, its
  contribution in this task is zero and it stays off by default; that is a valid negative result.
- **Reachable skill verification**: options are verified only through public `selective_update`
  from a real task start; every travel/test action is counted as an own experience and update
  where observed, and unmatched/unreachable skips are reported (`skipped_unreachable`). All
  verification experiences are included in stage-5 experiences/own/updates and in the matched
  fresh control's totals; if the matched fresh totals explain an apparent advantage, prior-life
  knowledge is not claimed from it.
- **Wrong hypothesis split**: for the C interaction attempts, knowledge quality is the attempt-
  start `knowledge_ok` (active model predicts the shortest path; alternative path separately),
  planning is `plan_reached` under the task/tick/action budget, feedback availability is whether
  the mapping learner actually observed a reward this attempt (`feedback_observed`), and the
  outcome is `hypothesis_correct`/success. If `diagnostic_model` has `plan_reached` and feedback
  available on all attempts while resident attempts lose feedback only when planning fails, the
  early wrong-hypothesis failures are attributed to missing knowledge/planning reducing feedback,
  not to a separate mapping-update bottleneck. If wrong hypotheses persist with feedback
  available, the bottleneck is in the hypothesis learner and the next test targets it. A negative
  or inconclusive outcome is a valid result.
- **Safety/validity**: `test` must be refused; any oracle/diagnostic must stay marked; existing
  I1d results/thresholds/manifest must not change; timings on a shared/parallel host are not
  citable; differences < 0.2 are inconclusive.

## Results on `val` (3 worlds x seeds 0,1,2 x 7 variants = 63 lives)

Tables below are rendered from the run JSON by `lab.i1_life.render_report_i1e` in the gate
container (command and settings: [i1e-val-manifest.txt](../results/i1e-val-manifest.txt)). All
effectiveness values are per-seed medians over 3 worlds unless stated; interaction-C tables sum
8 tasks x 3 worlds = 24 attempts per seed/policy. Raw per-world/seed rows, all attempts and
counters are in the git-ignored JSON. `test` was never used. CPU timing rows ran with `jobs=2` on
a shared host and are **not citable**. All 63 rows have `continuity.ok=true`, stage-5
`delivered=0`, stage-6 `delivered=0`, and experienced `architecture == fresh_architecture`
(same classes, configuration and per-tick budgets; fresh has no earlier knowledge).

### Effective summary (medians over seeds)

| variant | int_exp | int_fresh | int_diag | ch_chg | det_after | det_fresh | sf_dec_i | fb_dec_i | sk_ver_exp |
|---|---|---|---|---|---|---|---|---|---|
| minimal | 0.250 | 0.125 | 0.500 | 0.600 | 0.250 | 1.000 | 0 | 120 | 0 |
| with_sf | 0.250 | 0.125 | 0.500 | 0.600 | 0.250 | 1.000 | 0 | 120 | 0 |
| with_skills | 0.250 | 0.125 | 0.500 | 0.600 | 1.000 | 1.000 | 0 | 120 | 27 |
| no_gap_voi | 0.375 | 0.125 | 0.500 | 0.800 | 0.250 | 1.000 | 0 | 120 | 0 |
| current | 0.375 | 0.125 | 0.500 | 0.800 | 0.250 | 1.000 | 0 | 120 | 0 |
| diagnostic_model | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 0 | 120 | 0 |
| ceiling | 0.875 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 0 | 120 | 0 |

`int_exp` is `resident_learning_discover` success (experienced, same architecture, learns during
C), `int_fresh` is `fresh_learning_discover` success (same architecture, fresh, learns during C),
`int_diag` is the marked `diagnostic_correct_model` policy with correct model + limited planner,
`ch_chg` stage-5 changed accuracy, `det_after`/`det_fresh` stage-6 detour success after-life/fresh,
`sf_dec_i`/`fb_dec_i` initial needs SF vs fallback decisions, `sk_ver_exp` stage-5 skill
verification experiences.

### Per-world ranges (min..max over 3 worlds; no statistical interval claimed; differences < 0.2 inconclusive)

| variant | seed | int_exp | int_fresh | int_diag | ch_chg | det_after | det_fresh | det_after_rec | sk_ver_exp |
|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 0.125..0.375 | 0.000..0.250 | 0.375..0.750 | 0.400..0.800 | 0.250..1.000 | 1.000 | 64.00 | 0.00 |
| minimal | 1 | 0.000..0.625 | 0.125..0.375 | 0.375..0.625 | 0.200..1.000 | 0.000..0.250 | 1.000 | n/a | 0.00 |
| minimal | 2 | 0.375..0.500 | 0.125..0.250 | 0.375..0.750 | 0.600..0.667 | 0.000..1.000 | 1.000 | 64.00 | 0.00 |
| with_sf | 0 | 0.125..0.375 | 0.000..0.250 | 0.375..0.750 | 0.400..0.800 | 0.250..1.000 | 1.000 | 64.00 | 0.00 |
| with_sf | 1 | 0.000..0.625 | 0.125..0.375 | 0.375..0.625 | 0.200..1.000 | 0.000..0.250 | 1.000 | n/a | 0.00 |
| with_sf | 2 | 0.375..0.500 | 0.125..0.250 | 0.375..0.750 | 0.600..0.667 | 0.000..1.000 | 1.000 | 64.00 | 0.00 |
| with_skills | 0 | 0.125..0.375 | 0.000..0.250 | 0.375..0.750 | 0.333..0.800 | 0.250..1.000 | 1.000 | 32.00..64.00 | 0.00..15.00 |
| with_skills | 1 | 0.000..0.625 | 0.125..0.375 | 0.375..0.625 | 0.200..1.000 | 0.250..1.000 | 1.000 | 64.00 | 17.00..71.00 |
| with_skills | 2 | 0.375..0.500 | 0.125..0.250 | 0.375..0.750 | 0.333..0.600 | 0.250..1.000 | 1.000 | 64.00 | 16.00..45.00 |
| no_gap_voi | 0 | 0.375..0.500 | 0.000..0.250 | 0.375..0.750 | 0.600..1.000 | 0.000..0.500 | 1.000 | 32.00 | 0.00 |
| no_gap_voi | 1 | 0.250..0.375 | 0.125..0.375 | 0.375..0.625 | 0.400..1.000 | 0.000..0.250 | 0.000..1.000 | n/a | 0.00 |
| no_gap_voi | 2 | 0.250..0.750 | 0.125..0.250 | 0.375..0.750 | 0.200..0.600 | 0.000..0.500 | 1.000 | 16.00 | 0.00 |
| current | 0 | 0.250..0.625 | 0.000..0.125 | 0.375..0.750 | 0.333..0.800 | 0.750..1.000 | 1.000 | 32.00..64.00 | 0.00 |
| current | 1 | 0.250..0.375 | 0.000..0.250 | 0.375..0.625 | 0.600..1.000 | 0.250..1.000 | 1.000 | 64.00 | 0.00 |
| current | 2 | 0.375..0.750 | 0.125..0.250 | 0.375..0.750 | 0.000..0.400 | 0.000..0.250 | 0.000..1.000 | 16.00..32.00 | 0.00 |
| diagnostic_model | 0 | 0.375..0.750 | 0.375..0.750 | 0.375..0.750 | 1.000 | 1.000 | 1.000 | 16.00 | 0.00 |
| diagnostic_model | 1 | 0.375..0.625 | 0.375..0.625 | 0.375..0.625 | 1.000 | 1.000 | 1.000 | 16.00 | 0.00 |
| diagnostic_model | 2 | 0.375..0.750 | 0.250..0.625 | 0.375..0.750 | 1.000 | 1.000 | 1.000 | 16.00 | 0.00 |
| ceiling | 0 | 0.875 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 16.00 | 0.00 |
| ceiling | 1 | 0.875 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 16.00 | 0.00 |
| ceiling | 2 | 0.875 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 16.00 | 0.00 |

### Interaction-C attempts: knowledge, planning and feedback split (counts over 24 attempts per seed)

Columns: `k` = attempt-start `knowledge_ok` (active model predicts the shortest path),
`p` = `plan_reached`, `f` = `feedback_observed` by the mapping learner, `h` = `hypothesis_correct`,
`s` = success; `failures` counts non-successes by cause. Selected rows (all variants/attempts are
in JSON; `with_sf` matches `minimal` exactly, `with_skills` matches `minimal` except seed-2
`k=17` for resident learning):

| variant | seed | policy | best | k | p | f | h | s | failures |
|---|---|---|---|---|---|---|---|---|---|
| minimal | 0 | resident_learning_discover | xor_flip | 15 | 15 | 15 | 6 | 6 | wrong_hypothesis:12,no_plan:1,budget_limited:5 |
| minimal | 0 | fresh_learning_discover | inferred | 2 | 6 | 6 | 3 | 3 | wrong_hypothesis:6,no_plan:2,budget_limited:13 |
| minimal | 0 | diagnostic_correct_model | xor_flip | 24 | 24 | 24 | 15 | 15 | wrong_hypothesis:9 |
| minimal | 0 | ceiling | n/a | 24 | 24 | 0 | 0 | 24 | - |
| minimal | 1 | resident_learning_discover | xor_flip | 17 | 20 | 20 | 6 | 6 | wrong_hypothesis:16,no_plan:2 |
| minimal | 1 | fresh_learning_discover | xor_flip | 4 | 8 | 8 | 5 | 5 | wrong_hypothesis:7,no_plan:1,budget_limited:11 |
| minimal | 1 | diagnostic_correct_model | xor_flip | 24 | 24 | 24 | 11 | 11 | wrong_hypothesis:13 |
| minimal | 1 | ceiling | n/a | 24 | 24 | 0 | 0 | 24 | - |
| minimal | 2 | resident_learning_discover | xor_flip | 18 | 21 | 21 | 11 | 11 | wrong_hypothesis:11,no_plan:1,budget_limited:1 |
| minimal | 2 | fresh_learning_discover | inferred | 4 | 6 | 6 | 4 | 4 | wrong_hypothesis:6,no_plan:1,budget_limited:13 |
| minimal | 2 | diagnostic_correct_model | xor_flip | 24 | 24 | 24 | 13 | 13 | wrong_hypothesis:11 |
| minimal | 2 | ceiling | n/a | 24 | 24 | 0 | 0 | 24 | - |
| no_gap_voi | 0 | resident_learning_discover | xor_flip | 10 | 16 | 16 | 10 | 10 | wrong_hypothesis:10,no_plan:1,budget_limited:3 |
| no_gap_voi | 0 | fresh_learning_discover | inferred | 2 | 6 | 6 | 3 | 3 | wrong_hypothesis:6,no_plan:2,budget_limited:13 |
| no_gap_voi | 1 | resident_learning_discover | xor_flip | 17 | 20 | 20 | 8 | 8 | wrong_hypothesis:13,no_plan:1,budget_limited:2 |
| no_gap_voi | 1 | fresh_learning_discover | xor_flip | 4 | 8 | 8 | 5 | 5 | wrong_hypothesis:7,no_plan:1,budget_limited:11 |
| no_gap_voi | 2 | resident_learning_discover | xor_flip | 15 | 19 | 19 | 10 | 10 | wrong_hypothesis:10,no_plan:3,budget_limited:1 |
| no_gap_voi | 2 | fresh_learning_discover | inferred | 4 | 6 | 6 | 4 | 4 | wrong_hypothesis:6,no_plan:1,budget_limited:13 |
| current | 0 | resident_learning_discover | xor_flip | 13 | 16 | 16 | 10 | 10 | wrong_hypothesis:12,no_plan:1,budget_limited:1 |
| current | 0 | fresh_learning_discover | xor_flip | 1 | 4 | 4 | 2 | 2 | wrong_hypothesis:7,no_plan:1,budget_limited:14 |
| current | 1 | resident_learning_discover | xor_flip | 16 | 22 | 22 | 8 | 8 | wrong_hypothesis:14,no_plan:2 |
| current | 1 | fresh_learning_discover | inferred | 8 | 10 | 10 | 3 | 3 | wrong_hypothesis:10,budget_limited:11 |
| current | 2 | resident_learning_discover | xor_flip | 15 | 22 | 22 | 12 | 12 | wrong_hypothesis:11,no_plan:1 |
| current | 2 | fresh_learning_discover | xor_flip | 4 | 7 | 7 | 4 | 4 | wrong_hypothesis:8,no_plan:1,budget_limited:11 |
| diagnostic_model | 0 | resident_learning_discover | xor_flip | 24 | 24 | 24 | 15 | 15 | wrong_hypothesis:9 |
| diagnostic_model | 0 | fresh_learning_discover | inferred | 24 | 24 | 24 | 14 | 14 | wrong_hypothesis:10 |
| diagnostic_model | 0 | diagnostic_correct_model | xor_flip | 24 | 24 | 24 | 15 | 15 | wrong_hypothesis:9 |
| diagnostic_model | 1 | resident_learning_discover | xor_flip | 24 | 24 | 24 | 11 | 11 | wrong_hypothesis:13 |
| diagnostic_model | 1 | fresh_learning_discover | inferred | 24 | 24 | 24 | 12 | 12 | wrong_hypothesis:12 |
| diagnostic_model | 1 | diagnostic_correct_model | xor_flip | 24 | 24 | 24 | 11 | 11 | wrong_hypothesis:13 |
| diagnostic_model | 2 | resident_learning_discover | xor_flip | 24 | 24 | 24 | 13 | 13 | wrong_hypothesis:11 |
| diagnostic_model | 2 | fresh_learning_discover | inferred | 24 | 24 | 24 | 9 | 9 | wrong_hypothesis:15 |
| diagnostic_model | 2 | diagnostic_correct_model | xor_flip | 24 | 24 | 24 | 13 | 13 | wrong_hypothesis:11 |

### Experiences, updates and replays per stage (medians over 3 worlds)

Verification experiences are included in `s5_exp`/`s5_own`/`s5_upd` and equal `s5_ver`; matched
fresh totals (`fresh5_exp`, `fresh5_own`, `fresh5_upd`, `fresh6_exp`, `fresh6_own`,
`fresh6_upd`) include the same observations. Replays are 0 in every row.

| variant | seed | s1_own | s2_own | s2_upd | s3_exp | s5_exp | s5_own | s5_upd | s5_ver | fresh5_exp | fresh5_own | fresh5_upd | s6_own | s6_upd | fresh6_exp | fresh6_own | fresh6_upd | replays |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 32 | 25 | 23 | 65 | 43 | 43 | 40 | 0 | 43 | 43 | 43 | 64 | 58 | 64 | 64 | 43 | 0 |
| minimal | 1 | 32 | 20 | 17 | 62 | 39 | 39 | 35 | 0 | 39 | 39 | 35 | 64 | 52 | 64 | 64 | 52 | 0 |
| minimal | 2 | 32 | 18 | 17 | 63 | 38 | 38 | 34 | 0 | 38 | 38 | 36 | 64 | 59 | 64 | 64 | 40 | 0 |
| with_sf | 0 | 32 | 25 | 23 | 65 | 43 | 43 | 40 | 0 | 43 | 43 | 43 | 64 | 58 | 64 | 64 | 43 | 0 |
| with_sf | 1 | 32 | 20 | 17 | 62 | 39 | 39 | 35 | 0 | 39 | 39 | 35 | 64 | 52 | 64 | 64 | 52 | 0 |
| with_sf | 2 | 32 | 18 | 17 | 63 | 38 | 38 | 34 | 0 | 38 | 38 | 36 | 64 | 59 | 64 | 64 | 40 | 0 |
| with_skills | 0 | 32 | 25 | 23 | 65 | 55 | 55 | 46 | 5 | 55 | 55 | 46 | 64 | 58 | 64 | 64 | 43 | 0 |
| with_skills | 1 | 32 | 20 | 17 | 62 | 87 | 87 | 63 | 48 | 87 | 87 | 73 | 64 | 55 | 64 | 64 | 40 | 0 |
| with_skills | 2 | 32 | 18 | 17 | 63 | 59 | 59 | 40 | 27 | 59 | 59 | 42 | 64 | 59 | 64 | 64 | 51 | 0 |
| no_gap_voi | 0 | 32 | 23 | 21 | 65 | 47 | 47 | 43 | 0 | 47 | 47 | 44 | 64 | 60 | 64 | 64 | 54 | 0 |
| no_gap_voi | 1 | 32 | 17 | 15 | 62 | 42 | 42 | 38 | 0 | 42 | 42 | 38 | 64 | 52 | 64 | 64 | 46 | 0 |
| no_gap_voi | 2 | 32 | 14 | 13 | 63 | 37 | 37 | 35 | 0 | 37 | 37 | 36 | 64 | 59 | 64 | 64 | 58 | 0 |
| current | 0 | 32 | 21 | 19 | 65 | 48 | 48 | 46 | 0 | 48 | 48 | 47 | 64 | 60 | 64 | 64 | 55 | 0 |
| current | 1 | 32 | 19 | 19 | 62 | 38 | 38 | 37 | 0 | 38 | 38 | 37 | 64 | 52 | 64 | 64 | 49 | 0 |
| current | 2 | 32 | 14 | 13 | 63 | 37 | 37 | 36 | 0 | 37 | 37 | 37 | 64 | 51 | 64 | 64 | 51 | 0 |
| diagnostic_model | 0 | 32 | 16 | 0 | 65 | 32 | 32 | 0 | 0 | 32 | 32 | 0 | 64 | 0 | 64 | 64 | 0 | 0 |
| diagnostic_model | 1 | 32 | 16 | 0 | 62 | 32 | 32 | 0 | 0 | 32 | 32 | 0 | 64 | 0 | 64 | 64 | 0 | 0 |
| diagnostic_model | 2 | 32 | 16 | 0 | 63 | 32 | 32 | 0 | 0 | 32 | 32 | 0 | 64 | 0 | 64 | 64 | 0 | 0 |
| ceiling | 0 | 32 | 16 | 0 | 30 | 32 | 32 | 0 | 0 | 32 | 32 | 0 | 64 | 0 | 64 | 64 | 0 | 0 |
| ceiling | 1 | 32 | 16 | 0 | 30 | 32 | 32 | 0 | 0 | 32 | 32 | 0 | 64 | 0 | 64 | 64 | 0 | 0 |
| ceiling | 2 | 32 | 16 | 0 | 30 | 32 | 32 | 0 | 0 | 32 | 32 | 0 | 64 | 0 | 64 | 64 | 0 | 0 |

### Budgeted SF and reachable selective_update skills (medians over 3 worlds)

SF `builds/reuses` are per life; decisions are counted per stage (120 needs ticks each). `sf_ver_exp`
is the per-world range of stage-5 verification experiences. `sk_inv/sk_rel` are invalidations and
relearned options; `sk_ver_tests` and `sk_skipped` are selective_update real option tests and
unreachable skips.

| variant | seed | sf_builds_i | sf_reuses_i | sf_ready_i | sf_dec_i | fb_dec_i | sf_dec_c | fb_dec_c | sf_dec_d | fb_dec_d | tick_budget | sf_nodes_max | combined_max | sync_calls | sk_lib | sk_uses | sk_inv | sk_rel | sk_ver_exp | sk_ver_tests | sk_skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| minimal | 1 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| minimal | 2 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| with_sf | 0 | 1 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | 16 | 16 | 16 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| with_sf | 1 | 1 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | 16 | 16 | 16 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| with_sf | 2 | 1 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | 16 | 16 | 16 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| with_skills | 0 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 3 | 7 | 0 | 0 | 0.00..15.00 | 0 | 3 |
| with_skills | 1 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 7 | 9 | 0 | 0 | 17.00..71.00 | 6 | 3 |
| with_skills | 2 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 16.00..45.00 | 3 | 4 |
| no_gap_voi | 0 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| no_gap_voi | 1 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| no_gap_voi | 2 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| current | 0 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| current | 1 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| current | 2 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| diagnostic_model | 0 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| diagnostic_model | 1 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| diagnostic_model | 2 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| ceiling | 0 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| ceiling | 1 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |
| ceiling | 2 | 0 | 0 | no | 0 | 120 | 0 | 120 | 0 | 120 | n/a | 0 | 0 | 0 | 0 | 0 | n/a | n/a | 0.00 | n/a | n/a |

### Cost, state and memory (medians over 3 worlds; shared/parallel host, not citable)

| variant | seed | cpu_us_total | cpu_mean | cpu_p95 | cpu_p99 | cpu_max | cpu_n | state_bytes | cont | contexts | latent_causes | voi_counts | voi_mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 432342.9 | 438.48 | 764.14 | 1592.28 | 78145.63 | 986 | 28801 | yes | 1.0 | 1.0 | 35 | 10.0 |
| minimal | 1 | 355832.2 | 381.38 | 762.68 | 1385.83 | 64098.81 | 957 | 28914 | yes | 1.0 | 1.0 | 32 | 10.0 |
| minimal | 2 | 386204.9 | 401.88 | 762.24 | 1344.81 | 64417.87 | 971 | 33312 | yes | 1.0 | 2.0 | 33 | 12.0 |
| with_sf | 0 | 756220.7 | 754.71 | 761.81 | 1619.48 | 156277.21 | 986 | 43315 | yes | 1.0 | 1.0 | 35 | 10.0 |
| with_sf | 1 | 616234.0 | 660.49 | 755.34 | 1420.88 | 157599.75 | 957 | 58047 | yes | 1.0 | 1.0 | 32 | 10.0 |
| with_sf | 2 | 699247.0 | 727.62 | 762.01 | 1428.48 | 154811.35 | 971 | 67093 | yes | 1.0 | 2.0 | 33 | 12.0 |
| with_skills | 0 | 424150.9 | 435.94 | 773.77 | 1451.59 | 80758.01 | 977 | 36458 | yes | 1.0 | 2.0 | 35 | 10.0 |
| with_skills | 1 | 366767.4 | 433.40 | 794.91 | 1380.35 | 68687.88 | 964 | 37759 | yes | 1.0 | 2.0 | 32 | 10.0 |
| with_skills | 2 | 396817.5 | 431.22 | 769.58 | 1330.12 | 64394.46 | 973 | 35820 | yes | 1.0 | 2.0 | 33 | 12.0 |
| no_gap_voi | 0 | 461860.1 | 461.86 | 771.93 | 1350.45 | 84307.87 | 1000 | 34466 | yes | 1.0 | 2.0 | 35 | 10.0 |
| no_gap_voi | 1 | 388398.8 | 392.72 | 750.23 | 1401.27 | 65454.46 | 989 | 33347 | yes | 1.0 | 2.0 | 32 | 10.0 |
| no_gap_voi | 2 | 395824.2 | 403.80 | 744.68 | 1467.04 | 64534.00 | 986 | 33732 | yes | 1.0 | 2.0 | 33 | 12.0 |
| current | 0 | 449958.0 | 456.35 | 759.72 | 1389.18 | 84241.60 | 986 | 40586 | yes | 2.0 | 0.0 | 35 | 10.0 |
| current | 1 | 394784.9 | 397.17 | 737.18 | 1349.80 | 66006.16 | 994 | 39504 | yes | 2.0 | 0.0 | 32 | 10.0 |
| current | 2 | 382414.5 | 405.96 | 739.39 | 1504.65 | 63851.17 | 969 | 34435 | yes | 1.0 | 0.0 | 33 | 12.0 |
| diagnostic_model | 0 | 265243.9 | 305.93 | 32.07 | 184.19 | 63896.94 | 872 | 13037 | yes | 0.0 | 0.0 | 35 | 10.0 |
| diagnostic_model | 1 | 263934.3 | 305.48 | 32.31 | 187.04 | 63506.18 | 869 | 13039 | yes | 0.0 | 0.0 | 32 | 10.0 |
| diagnostic_model | 2 | 263897.9 | 300.91 | 51.03 | 187.75 | 63399.41 | 877 | 13042 | yes | 0.0 | 0.0 | 33 | 12.0 |
| ceiling | 0 | 263093.9 | 355.53 | 81.53 | 190.86 | 63860.38 | 740 | 9080 | yes | 0.0 | 0.0 | 0 | 1.0 |
| ceiling | 1 | 262642.5 | 354.92 | 80.49 | 188.84 | 64102.74 | 740 | 9102 | yes | 0.0 | 0.0 | 0 | 1.0 |
| ceiling | 2 | 262096.6 | 354.18 | 79.92 | 187.03 | 63442.95 | 740 | 9104 | yes | 0.0 | 0.0 | 0 | 1.0 |

### What the run shows and does not show

- **Same-architecture fresh vs experienced is inconclusive for the default `minimal` and
  `no_gap_voi`/`current` show a prior-life signal on interaction C.** All 63 rows store matching
  architecture signatures (model, transition, VOI, acquirer, budgets 16/16, SF/Skills options).
  On interaction C `minimal` experienced success is 6/24, 6/24, 11/24 per seed vs fresh 3/24,
  5/24, 4/24: median 0.250 vs 0.125, difference +0.125 < 0.2, with overlapping per-world ranges
  (seed 0 0.125..0.375 vs 0.000..0.250; seed 1 0.000..0.625 vs 0.125..0.375; seed 2
  0.375..0.500 vs 0.125..0.250), so a prior-life advantage for `minimal` is **not** claimed. For
  `no_gap_voi` (10/24, 8/24, 10/24 vs fresh 3/24, 5/24, 4/24) and `current` (10/24, 8/24, 12/24
  vs 2/24, 3/24, 4/24) the median gains are +0.25 (0.375 vs 0.125), with overlapping ranges on
  one seed; these are the only >= 0.2 prior-life directions. Stage-6 fresh median is 1.000, but
  not every row is at the ceiling: per-world ranges reach 0.000..1.000 for `no_gap_voi` seed 1
  and `current` seed 2, and 0.000 for `diagnostic_model` seed 1 (its seeds 0/2 are
  0.000..1.000), while `ceiling` is 1.000. Against those medians `minimal`/`no_gap_voi`/
  `current` after-life 0.250 is below fresh and is a recorded negative; `with_sf` matches
  `minimal`; `with_skills` fresh ranges are 1.000 and its median ties fresh at 1.000;
  `diagnostic_model` median also ties fresh at 1.000 but has the fresh exceptions above
  (inconclusive near ceiling, not a new positive claim). Stage-5 fresh controls
  received the exact same task and verification observations (`fresh5_exp == s5_exp`,
  `fresh5_own == s5_own` in every row); no distributional interval is claimed beyond per-world
  ranges.
- **Budgeted SF is honest but contributes nothing under the shared 16-node budget.** `with_sf`
  starts one resumable job (builds 1, reuses 0) and never reaches a ready policy in initial,
  changed or detour stages (`sf_ready_i=no`, `sf_decisions=0`, `fallback_decisions=120` each of
  3 seeds); fallback is never counted as SF. `tick_budget=16`, `sf_nodes_max=16`,
  `combined_nodes_max=16` (per-tick SF + plan nodes <= 16), and `diagnostic_sync_calls=0` prove
  the synchronous path is not used. Outcomes are identical to `minimal`, while CPU medians
  increase from 355-432k to 616-756k us total and state bytes from 29-33 KB to 43-67 KB (shared
  host, not citable). SF stays off the default and remains only the `with_sf` option.
- **Public reachable `selective_update` works and every extra experience is counted.** In
  `with_skills`, all verification entries use the `selective_update` mode (legacy
  `reverify_options` is not called in the I1e path; direct mechanism tests patch it to fail),
  with real task start states: medians of 0/6/3 option tests, 3/3/4 `skipped_unreachable`, and
  0 invalidations/relearned because stored options stayed valid; option library 3/7/6 and uses
  7/9/0. Verification experiences are 0..15, 17..71, 16..45 per-world ranges (medians 5/48/27)
  and are included in `s5_exp`/`s5_own`/`s5_upd`: stage-5 experiences rise from 43/39/38
  (`minimal`) to 55/87/59 (`with_skills`), while the matched fresh control receives the identical
  totals (`fresh5_exp` 55/87/59, `fresh5_own` 55/87/59) even though its updates differ
  (`fresh5_upd` 46/73/42 vs 46/63/40). Unreachable options are skipped, not forced into own
  experiences. `with_skills` outcomes match `minimal` on interaction C (0.250), stage-5 changed
  accuracy (0.600) and stage-2/3 counters; it raises stage-6 after-life detour median success
  from 0.250 to 1.000 (matching fresh) at the cost of the extra counted verification experiences
  and slightly larger state (36-38 KB vs 29-33 KB). Per-world detour ranges overlap in seeds
  0/2 (0.25..1.0 both) and are only slightly separated in seed 1 (0.25..1.0 vs 0..0.25); since
  the gain is only on the stage-6 ceiling-boundary diagnostic and costs extra experiences, skills
  stay an option rather than being added to the default.
- **Wrong-hypothesis diagnosis separates knowledge/planning from feedback availability.** In
  `minimal` resident-learning attempts, knowledge `k`, planning `p` and feedback `f` are
  15/15/15, 17/20/20, 18/21/21 (seeds 0/1/2); fresh is much lower (2/6/6, 4/8/8, 4/6/6) and
  the failures include wrong hypothesis plus no-plan/budget. In every row `f == p` when
  `inferred` exists: feedback is delivered only when the plan reaches the target, so missing
  model knowledge/planning removes feedback. The marked `diagnostic_model` (correct model +
  limited planner, privileged/diagnostic/not an agent) has `k=p=f=24/24` on every seed and
  variant policy, eliminating all no-plan/budget failures; its success is still only 15/11/13 of
  24 (resident learning) and 14/12/9 (fresh) with **all failures `wrong_hypothesis`** (9/13/11
  and 10/12/15). Thus feedback availability is necessary and its loss explains part of the
  resident gap, but even with complete feedback on every attempt the hypothesis learner still
  chooses a wrong mapping on early attempts; this is a hypothesis-update/early-sample issue, not
  missing plan execution. Marked `ceiling` policy success is 24/24 with all attempts known and
  planned. Labels are evaluator diagnostics, not causal proof; the 3-world pilot is small.
- **Simplest architecture and ablation decision.** SF is removed from the default (identical
  outcomes, never ready under shared budget, higher state/CPU); skills are kept as the
  `with_skills` option but not default (no gain on C/stage 5, stage-6-only gain with extra
  counted verification experiences and overlapping ranges). `no_gap_voi` is not worse than
  `minimal`: interaction-C median 0.375 vs 0.250 (+0.125 < 0.2 inconclusive) and stage-5 changed
  accuracy 0.800 vs 0.600 (+0.2 median, overlapping per-world ranges: seed 0 0.6..1.0 vs
  0.4..0.8, seed 1 0.4..1.0 vs 0.2..1.0, seed 2 0.2..0.6 vs 0.6..0.667); `current` matches
  `no_gap_voi` on those medians. The pre-registered default `minimal` (shared latent-cause
  memory, gap VOI acquisition, learned VOI; SF/skills off) is unchanged because the registered
  removal rule required `minimal` to beat `no_gap_voi` by >= 0.2, which did not happen; however
  i1e provides no positive evidence for gap VOI (removal is tied/slightly higher on medians with
  overlapping ranges) and it should be treated as an unvalidated option for the next larger test,
  not a demonstrated gain. `test` was never used; diagnostic/ceiling stay marked; existing I1d
  results/thresholds/manifest are unchanged.

## Research validity (after)

| # | Check against the recorded runs |
|---|---|
| 0-1 | New knowledge from 63 `val` lives: same-architecture fresh controls isolate prior-life knowledge (default `minimal` interaction-C median gain +0.125 < 0.2 inconclusive; `no_gap_voi`/`current` +0.25 direction; stage-6 fresh median 1.000, with per-world 0.000..1.000 exceptions for `no_gap_voi` seed 1 and `current` seed 2 and 0.000 for `diagnostic_model` seed 1, exposes a negative after-life transfer except `with_skills` tie), budgeted SF never becomes ready under the shared 16-node budget while fallback/SF counters stay separate, public reachable `selective_update` counts all verification experiences and gives them to matched fresh controls, wrong-hypothesis attempts separate knowledge/plan/feedback (fresh vs experienced vs `diagnostic_model`), and the ablation keeps SF/skills off the minimal default. Scope is this controlled family on `val`; no `test`, no general-intelligence claim. |
| 2-3 | Leakage/controls: resident sees observations/task reward only; `selective_update` uses real task starts and real `env.apply` actions with unreachable skips counted (tests patch out legacy `reverify_options`); resident checks have no rules; `test` refused; `current`, matched same-architecture fresh builders, `with_sf`/`with_skills`/`no_gap_voi` ablations, marked `diagnostic_model` and marked `ceiling`; per-tick combined SF+plan nodes <= 16 and `diagnostic_sync_calls=0` tested; mechanism tests assert architecture equality, fallback/SF separation, reachable accounting and `test` refusal. |
| 4-5 | Difficulty/fairness: marked ceiling policy 1.000 and ceiling stage-6 1.000, while the `ceiling` variant's interaction-C medians are 0.875 (`int_disc/int_diag`) and 0.125 (`int_fresh`); interaction C is between floor and ceiling; stage-6 fresh median is 1.000 with per-world 0.000..1.000 exceptions (`no_gap_voi` seed 1, `current` seed 2) and 0.000 for `diagnostic_model` seed 1, so the stage-6 after-life result is treated as a diagnostic; same worlds/seeds/slices/budgets and identical architecture signatures; fresh totals include matched stage-5 verification observations; experiences, updates, predictions, replays, CPU, state bytes and memory separate per stage and fresh; differences < 0.2 called inconclusive; parallel-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out pairs/tasks/episodes, disjoint C and detour slices; per-world/seed JSON rows, per-seed medians and per-world min..max ranges (3 worlds, 8 C tasks and 4 detour tasks are small and flagged, no statistical interval claimed); one `Resident` through stages 1-6 plus SF/selective-update stages without reset, continuity `yes` on all 63 lives; replays 0. |
| 9 | Next smallest test: if gap VOI is to be removed, run a larger-world comparison of `minimal` vs `no_gap_voi` on the same primary measures (both have no demonstrated loss/gain here); if `with_skills` stage-6 detour gain is pursued, test `with_skills` vs a matched extra-experience control that receives the same verification observations without options so the gain is attributed to options vs extra experience; if wrong-hypothesis attempts persist with feedback available as in `diagnostic_model`, test earlier/cheaper feedback or the `MappingLearner` hypothesis update on the same C slice; do not add new memory/planning mechanisms on this pilot. |

## I1e r2 follow-up (review fixes; `val`, not citable; old results above are historical)

This section addresses the owner review follow-up without editing the historical I1d or I1e numbers
above. The experiment is the same `val` suite and variants (`minimal`, `with_sf`, `with_skills`,
`no_gap_voi`, `current`, `diagnostic_model`, `ceiling`); `test` is still refused and no cognitive
mechanism is added. Code changes in `lab/i1_life.py` and `lab/tests/test_i1.py`:

1. `_stage5` recomputes the experienced checkpoint **after** optional skill verification
   (`curve[-1]` is a marked verification checkpoint and includes verification experiences).
2. Both before and after verification metrics are stored: changed/unchanged accuracy,
   recovery experiences, experiences, actions and ticks; matched/fresh before and after fields.
3. Verification actions and ticks enter the stage-5 accounting (`actions += verification_actions`,
   `ticks += verification_ticks`, `verification_*` and `*_before_verification` fields) and are
   reported per world/seed.
4. A matched control with **additional experiences without skills** is built for each
   `with_skills` life: a deep copy of the experienced resident immediately before verification,
   with its skill library cleared and `use_skills=False`, receives the identical verification
   observation stream. It is evaluated on the stage-5 before/after probes and on the same
   stage-6 detour observation stream (frozen detour task rate), with no skills available.
5. Identical observation streams for fresh controls are verified by ordered SHA-256 hashes:
   stage-5 experienced vs fresh combined stream, stage-6 experienced vs fresh stream, and both
   verification and detour streams experienced vs matched no-skills control. A mismatch raises
   `RuntimeError`; regression tests check the hash fields, hash sensitivity to stream changes and
   identical values in `val` rows.

### Research validity (before, r2)

Value: fixes the review-identified confounds (checkpoint taken before verification; missing
before/after pair; verification actions/ticks omitted from accounting; no matched extra-experience
control without skills; unchecked stream equality) and reruns the touched `val` pilot from JSON,
worth low compute. Claim remains limited to this controlled `val` family; no `test`, no new
mechanism. Shortcuts/leakage: matched control gets real env observations only, starts from the
same pre-verification model and has no oracle/privileged data; diagnostics stay marked; `test`
refused. Controls: recent `current`, fresh same-architecture controls, matched no-skills
extra-experience control, marked `diagnostic_model`, marked `ceiling`. Difficulty/fairness:
marked ceiling policy and ceiling stage-6 1.000 (ceiling interaction-C other policies 0.875/0.125),
interaction-C between floor/ceiling, stage-6 fresh median 1.0 but with per-world 0.000..1.000
exceptions (`no_gap_voi` seed 1, `current` seed 2) and 0.000 for `diagnostic_model` seed 1;
identical streams hash-checked; same worlds/seeds/budgets; experiences, actions, ticks, updates,
replays, CPU and memory reported apart; differences < 0.2 inconclusive; shared-host CPU
non-citable.
Uncertainty: 3 worlds x seeds 0,1,2, per-seed medians and min..max ranges, small pilot flagged.
Lifelong/cost: one resident life plus matched control snapshot; continuity checked. Next test:
if matched no-skills control matches `with_skills` stage-6 detour, attribute the gain to extra
experiences and do not claim skills; if it stays below, skills contribute; if gap VOI remains
< 0.2 ambiguous, do not add mechanisms.

Registered decisions (fixed before this r2 run): the matched no-skills control must have
`skills_library == 0` and identical hashes for its received verification and detour streams;
stage-5 hashes must match between experienced and fresh and stage-6 hashes between experienced and
fresh; any mismatch is a failure, not a result. If the matched-control stage-6 detour success is
within 0.2 of `with_skills` (median), the `with_skills` detour gain is attributed to additional
experiences rather than skills; if it is lower by >= 0.2, skills usage is supported on that
measure. Existing thresholds and historical numbers are unchanged; `test` remains refused.

### Results on `val` after review fixes (3 worlds x seeds 0,1,2 x 7 variants = 63 lives; new run, historical v1 above unchanged)

Rendered from the r2 JSON by `lab.i1_life.render_report_i1e` in the gate container (manifest
addendum: [i1e-val-manifest.txt](../results/i1e-val-manifest.txt)). `test` was never used; all 63
rows have continuity `yes`, stage-5/6 `delivered=0`, `replays=0`, and matching
experienced/fresh architecture signatures. CPU timings ran with `jobs=2` on a shared host and are
not citable; per-row JSON contains all counters incl. CPU/state and all hashes. The effective
medians over seeds are unchanged from the historical section: `minimal 0.250/0.125/0.500/0.600/
0.250/1.000` (`int_exp/int_fresh/int_diag/ch_chg/det_after/det_fresh`), `with_sf` identical,
`with_skills 0.250/0.125/0.500/0.600/1.000/1.000` with `sk_ver_exp=27`, `no_gap_voi` and
`current 0.375/0.125/0.500/0.800/0.250/1.000`, `diagnostic_model 0.500/0.500/0.500/1.000/
1.000/1.000`, `ceiling 0.875/0.875/0.875/1.000/1.000/1.000`; shared-host CPU medians remain
in the same ranges (e.g. `with_skills` 426.7k/369.7k/402.9k us total, state 36.5/37.8/35.8 KB
vs `minimal` 433.5k/358.2k/388.9k us, 28.8/28.9/33.3 KB for seeds 0/1/2).

Verification before/after checkpoint accounting (medians over worlds; selected `with_skills`
rows; all other variants have `ver_*=0` and `before == after`; every row has `hash5_match=yes`,
`hash6_match=yes`, `matched_stream5/6=yes` where applicable):

| variant | seed | chg_before | chg_after | fresh5_before | fresh5_after | exp_before | exp_after | act_before | act_after | tick_before | tick_after | ver_exp | ver_act | ver_tick | rec_before | rec_after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| with_skills | 0 | 0.400 | 0.400 | 0.800 | 0.800 | 43 | 55 | 43 | 55 | 100 | 104 | 5 | 5 | 5 | 18 | 18 |
| with_skills | 1 | 0.600 | 0.600 | 1.000 | 1.000 | 38 | 87 | 38 | 87 | 82 | 120 | 48 | 48 | 48 | 20 | 20 |
| with_skills | 2 | 0.600 | 0.600 | 1.000 | 1.000 | 38 | 59 | 38 | 59 | 89 | 116 | 27 | 27 | 27 | n/a | 84 |

Per-row equations hold and are tested: `experiences = experiences_before_verification +
verification_experiences`, `actions = actions_before_verification + verification_actions`,
`ticks = ticks_before_verification + verification_ticks`, with
`verification_experiences == verification_actions == verification_ticks` (for all variants;
verification actions/ticks are now in stage-5 accounting). The experienced checkpoint is
`curve[-1]` after verification; both before/after metrics are stored. In this pilot verification
episodes do not change probe accuracy at the reported medians, but seed-2 `recovery_experiences`
moves from `n/a` (before checkpoint) to `84` after the recomputed verification checkpoint.

Matched extra-experience control without skills (`with_skills` rows; other variants n/a):

| variant | seed | ver_exp | matched_own | matched_upd | matched_skills | matched_chg_before | matched_chg_after | matched_det_after | det_after | fresh_det_after | matched_own6 | matched_upd6 | stream5_match | stream6_match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| with_skills | 0 | 5 | 5 | 0 | 0 | 0.400 | 0.400 | 0.500 | 0.500 | 1.000 | 64 | 58 | yes | yes |
| with_skills | 1 | 48 | 48 | 28 | 0 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 64 | 55 | yes | yes |
| with_skills | 2 | 27 | 27 | 11 | 0 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 64 | 59 | yes | yes |

### What the r2 run shows and does not show

- **Review fixes 1-3 are implemented and measured.** Experienced stage-5 checkpoints are
  recalculated after verification (`curve[-1]` marked verification); both before and after
  changed/unchanged accuracy, recovery, experiences, actions and ticks are stored and rendered per
  world/seed; verification actions/ticks enter accounting (`ver_act=ver_tick=ver_exp`, equations
  tested on every row). In this pilot probe accuracy before/after stays equal (`0.400`/`0.600`),
  while seed-2 recovery moves `n/a -> 84`, showing why recomputation matters even when medians
  look unchanged. Verification experiences are `0..15`, `17..71`, `16..45` per-world ranges
  (medians 5/48/27) and matched fresh controls get equal total streams (`fresh5_exp == s5_exp`
  per row).
- **Review fix 4: matched no-skills control explains the stage-6 detour gain as extra
  experiences.** The deep-copied pre-verification control has `skills_library=0`, receives the
  identical verification stream (`matched_own` 5/48/27, `matched_upd` 0/28/11; stage-5 stream
  hash match yes on all worlds) and the identical 64 detour observations (`matched_own6=64`,
  `stream6_match=yes`). Its stage-5 after-probes equal the experienced before/after
  (`0.400/0.600/0.600`), and its stage-6 detour median is `0.5/1.0/1.0` per seed, identical to
  `with_skills` `det_after` `0.5/1.0/1.0` (difference `0.0 < 0.2` on every seed). By the
  pre-registered r2 rule this attributes the `with_skills` stage-6 detour improvement over
  `minimal` to the additional counted experiences, **not** to skill usage; `with_skills` remains
  an option, not default, and no new mechanism is added. Fresh detour median is still 1.000, but
  not in all rows: the I1e per-world tables include 0.000..1.000 for `no_gap_voi` seed 1 and
  `current` seed 2 and 0.000 for `diagnostic_model` seed 1 (selected `with_skills` fresh rows are
  1.000), so this is not a prior-life positive claim.
- **Review fix 5: observation streams are verified identical by ordered SHA-256 hash.** Stage-5
  experienced vs fresh combined streams, stage-6 experienced vs fresh streams, and verification
  and detour streams experienced vs matched no-skills control all have
  `observation_hash_match=yes` / `stream_hash_match=yes` on all 63 lives; a mismatch raises
  `RuntimeError`. Regression tests check the hash fields, hash sensitivity to stream changes,
  recomputed before/after checkpoint, accounting equations, matched-control `skills_library=0`
  and the `test` refusal. Historical I1d/I1e numbers above remain untouched; this 3-world pilot is
  still small, per-world spread remains the uncertainty measure, and shared-host CPU is not
  citable.

## Research validity (after, r2)

| # | Check against the r2 runs |
|---|---|
| 0-1 | New knowledge: verification checkpoints are now after verification with before/after pairs, verification actions/ticks counted, matched no-skills control with identical verification+detour streams shows the `with_skills` stage-6 detour gain is explained by extra experiences (difference 0.0 per seed < 0.2), and fresh/control observation hashes match on all 63 lives. Scope is this controlled `val` family; no `test`, no new mechanism, historical results unchanged. |
| 2-3 | Leakage/controls: matched no-skills control starts from the same pre-verification model with `skills_library=0`, real env observations only, no oracle; stream hashes verify identical fresh/control streams and raise on mismatch; `current`, fresh same-architecture, marked diagnostic/ceiling, ablation controls remain; mechanism + refusal tests cover recomputation, accounting, hash checks and matched control. |
| 4-5 | Difficulty/fairness: same worlds/seeds/slices/budgets; marked ceiling policy/stage-6 1.000, while the `ceiling` variant's interaction-C medians are 0.875 (`int_disc/int_diag`) and 0.125 (`int_fresh`); stage-6 fresh median 1.000 with per-world exceptions (`no_gap_voi` seed 1, `current` seed 2 0.000..1.000; `diagnostic_model` seed 1 0.000); interaction C between floor/ceiling; verification experiences/actions/ticks and matched extra experiences included in both sides; differences <0.2 inconclusive; parallel-host CPU non-citable; no distributional interval beyond per-world ranges. |
| 6-8 | Generalization/uncertainty/lifelong: held-out pairs/tasks/slices; per-world/seed JSON rows, per-seed medians and ranges (3 worlds, small pilot flagged); one resident life plus pre-verification deep-copy control, continuity yes all 63 lives, replays 0, state/CPU reported separately. |
| 9 | Next smallest test: if skills usage is pursued after extra experiences are matched, test skills with a matched experience-budget control on a harder stage-6 task family whose fresh detour median is below 1.0; if verification checkpoint effect matters, test a universe where verification observations actually change probe accuracy; do not add new mechanisms on this pilot. |

## I1e r3 methodological follow-up (review fixes; `val`, not citable; r1/r2 sections above are historical)

This section addresses `.task/feedback.r3.md` (AGENT B methodological fixes #171). Historical I1d/I1e
results and manifests above remain unchanged; `test` is still refused and the environment
difficulty and agent architectures are kept; the changes are measurement/control/accounting only.

1. **Equalized stage-5 checkpoints.** Experienced and fresh stage-5 checkpoints now share the
   same keys and measurement points (after task observations, before verification; after
   verification observations), both with stage-5-local observations/updates (fresh starts at
   zero). `checkpoint_before/after` and `fresh_checkpoint_before/after` carry experiences,
   actions, ticks, observations, updates, unchanged/changed accuracy and solved; regression
   tests assert equal keys and equal budgets/observation counts, while accuracy and updates may
   legitimately differ because fresh lacks prior knowledge.
2. **Before and after reported separately.** All stage-5 result fields keep explicit
   `*_before_verification` and `*_after_verification` values for both experienced and fresh
   controls; the new results section lists the before and after tables separately.
3. **Full verification accounting.** Verification now records actions, ticks, observations,
   updates, own/lived, predictions and CPU costs: active verification CPU (skill verification
   step), fresh-control verification feeding CPU, matched-control feeding CPU, and row total CPU
   include all three verification-related costs; `stage5.cpu_us` includes active verification CPU
   and row `cpu_us` includes all verification CPU; `verification_observations ==
   verification_actions == verification_ticks == verification_experiences` and before/after
   counters are shown per world/seed.
4. **Minimal + identical verification observations without active skills.** New `minimal_extra`
   variant uses the minimal architecture (`_i1e_resident("minimal_extra")` equals minimal
   signature: LatentModel, I0Agent, GapVoiAcquirer, LearnedVoiAgent, no SF, no skills), receives
   the exact verification observation stream generated by `with_skills` (same list/order) into
   its own model with no active skills; `with_skills` has its option library temporarily
   disabled during stage-5 task plays so its pre-verification stream matches minimal. The inline
   no-skills deepcopy control from r2 is retained as a second check.
5. **Identical observations, order and budgets (hash test).** Ordered SHA-256 hashes are
   recorded for stage-5 task, verification and combined streams and stage-6 streams; code raises
   `RuntimeError` if minimal/with_sf/with_skills/minimal_extra task streams or budgets differ, if
   with_skills and minimal_extra verification/full streams or budgets differ, or if compared
   stage-6 streams differ; regression tests assert hash equality across variants and fresh
   controls plus per-row equations.
6. **Rerun.** The touched I1e `val` screening is rerun from JSON (3 worlds x seeds 0,1,2 x 8
   variants = 72 lives, `jobs=2`; shared-host CPU non-citable) and recorded below.

### Research validity (before, r3)

Value: removes the remaining fresh/experienced checkpoint asymmetry, separates before/after
verification reporting, accounts all verification resources/costs, adds the literal minimal +
identical-verification-experiences no-skills control, and hash-checks identical streams/order/
budgets; low compute rerun on the same `val` family. Claim limits unchanged (controlled 8-bit
family, `val` only, marked diagnostic/ceiling, no general-intelligence claim). Controls include
minimal, `minimal_extra` no-skills control, `with_skills` active-skills treatment, `with_sf`,
`no_gap_voi`, `current`, fresh same-architecture, marked `diagnostic_model`, marked `ceiling`.
Fairness: identical deterministic task/verification streams and action/tick budgets hash-checked;
verification CPU reported separately for active/fresh/control and in totals; differences <0.2
inconclusive; per-world ranges and small 3-world pilot flagged. Next test: if `minimal_extra`
matches `with_skills` on the post-verification checkpoint/stage-6 detour, the gain is extra
experiences rather than active skills; if it is lower by >=0.2, active skills contribute.

Registered decisions (fixed before this r3 run): any stream/budget hash mismatch raises and is a
failure, not a result; checkpoint symmetry (same keys/positions and equal budgets/observations
fresh vs experienced) is required by regression tests; `minimal_extra` must have zero active
skills library; before/after verification metrics remain separate; all verification CPU counters
must be reported; existing I1d/r1/r2 historical numbers and thresholds stay untouched; `test`
remains refused.

### Results on `val` after r3 fixes (3 worlds x seeds 0,1,2 x 8 variants = 72 lives; new run, r1/r2 above unchanged)

Rendered from the r3 JSON by `lab.i1_life.render_report_i1e` in the gate container (manifest
addendum: [i1e-val-manifest.txt](../results/i1e-val-manifest.txt)). `test` was never used; all
72 rows have continuity `yes`, stage-5/6 `delivered=0`, `replays=0`, and matching experienced/fresh
architecture signatures. CPU timings ran with `jobs=2` on a shared host and are not citable;
per-row JSON contains all counters, per-world ranges and hashes. Effective medians over seeds:

| variant | int_exp | int_fresh | int_diag | ch_chg | det_after | det_fresh | sf_dec_i | fb_dec_i | sk_ver_exp |
|---|---|---|---|---|---|---|---|---|---|
| minimal | 0.250 | 0.125 | 0.500 | 0.600 | 0.250 | 1.000 | 0 | 120 | 0 |
| with_sf | 0.250 | 0.125 | 0.500 | 0.600 | 0.250 | 1.000 | 0 | 120 | 0 |
| with_skills | 0.250 | 0.125 | 0.500 | 0.600 | 1.000 | 1.000 | 0 | 120 | 27 |
| minimal_extra | 0.250 | 0.125 | 0.500 | 0.600 | 1.000 | 1.000 | 0 | 120 | 27 |
| no_gap_voi | 0.375 | 0.125 | 0.500 | 0.800 | 0.250 | 1.000 | 0 | 120 | 0 |
| current | 0.375 | 0.125 | 0.500 | 0.800 | 0.250 | 1.000 | 0 | 120 | 0 |
| diagnostic_model | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 0 | 120 | 0 |
| ceiling | 0.875 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 0 | 120 | 0 |

Verification before/after checkpoint accounting (medians over worlds; selected variants shown,
all variants hash-checked; `minimal`/`with_sf` have zero verification and before == after):

| variant | seed | chg_before | chg_after | fresh5_before | fresh5_after | exp_before | exp_after | act_before | act_after | tick_before | tick_after | obs_before | obs_after | upd_before | upd_after | ver_exp | ver_act | ver_tick | rec_before | rec_after | hash5_match | hash6_match | matched_stream5 | matched_stream6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minimal | 0 | 0.667 | 0.667 | 0.800 | 0.800 | 43 | 43 | 43 | 43 | 100 | 100 | 107 | 107 | 100 | 100 | 0 | 0 | 0 | 18 | 18 | yes | yes | n/a | n/a |
| minimal | 1 | 0.600 | 0.600 | 1.000 | 1.000 | 39 | 39 | 39 | 39 | 79 | 79 | 89 | 89 | 86 | 86 | 0 | 0 | 0 | 20 | 20 | yes | yes | n/a | n/a |
| minimal | 2 | 0.600 | 0.600 | 1.000 | 1.000 | 38 | 38 | 38 | 38 | 83 | 83 | 93 | 93 | 88 | 88 | 0 | 0 | 0 | n/a | n/a | yes | yes | n/a | n/a |
| with_sf | 0 | 0.667 | 0.667 | 0.800 | 0.800 | 43 | 43 | 43 | 43 | 100 | 100 | 107 | 107 | 100 | 100 | 0 | 0 | 0 | 18 | 18 | yes | yes | n/a | n/a |
| with_sf | 1 | 0.600 | 0.600 | 1.000 | 1.000 | 39 | 39 | 39 | 39 | 79 | 79 | 89 | 89 | 86 | 86 | 0 | 0 | 0 | 20 | 20 | yes | yes | n/a | n/a |
| with_sf | 2 | 0.600 | 0.600 | 1.000 | 1.000 | 38 | 38 | 38 | 38 | 83 | 83 | 93 | 93 | 88 | 88 | 0 | 0 | 0 | n/a | n/a | yes | yes | n/a | n/a |
| with_skills | 0 | 0.667 | 0.600 | 0.800 | 0.800 | 43 | 55 | 43 | 55 | 100 | 115 | 107 | 112 | 100 | 101 | 14 | 14 | 14 | 18 | 18 | yes | yes | yes | yes |
| with_skills | 1 | 0.600 | 0.600 | 1.000 | 1.000 | 39 | 88 | 39 | 88 | 79 | 118 | 89 | 137 | 86 | 115 | 48 | 48 | 48 | 20 | 20 | yes | yes | yes | yes |
| with_skills | 2 | 0.600 | 0.600 | 1.000 | 1.000 | 38 | 59 | 38 | 59 | 83 | 116 | 93 | 113 | 88 | 95 | 27 | 27 | 27 | n/a | 91 | yes | yes | yes | yes |
| minimal_extra | 0 | 0.667 | 0.600 | 0.800 | 0.800 | 43 | 55 | 43 | 55 | 100 | 115 | 107 | 112 | 100 | 101 | 14 | 14 | 14 | 18 | 18 | yes | yes | n/a | n/a |
| minimal_extra | 1 | 0.600 | 0.600 | 1.000 | 1.000 | 39 | 88 | 39 | 88 | 79 | 118 | 89 | 137 | 86 | 115 | 48 | 48 | 48 | 20 | 20 | yes | yes | n/a | n/a |
| minimal_extra | 2 | 0.600 | 0.600 | 1.000 | 1.000 | 38 | 59 | 38 | 59 | 83 | 116 | 93 | 113 | 88 | 95 | 27 | 27 | 27 | n/a | 91 | yes | yes | n/a | n/a |

Verification counters and CPU costs (medians over worlds; all verification actions/ticks/
observations/updates included; other variants have zero verification counters/CPU):

| variant | seed | ver_obs | ver_upd | ver_act | ver_tick | ver_exp | ver_cpu_us | fresh_ver_cpu_us | control_ver_cpu_us | cpu_before_ver | cpu_total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| with_skills | 0 | 14 | 11 | 14 | 14 | 14 | 20284.928 | 185.608 | 213.180 | 79113.186 | 107407.508 |
| with_skills | 1 | 48 | 28 | 48 | 48 | 48 | 44855.393 | 881.330 | 931.517 | 68845.448 | 106559.515 |
| with_skills | 2 | 27 | 11 | 27 | 27 | 27 | 28378.046 | 354.170 | 392.630 | 80706.569 | 115254.089 |
| minimal_extra | 0 | 14 | 11 | 14 | 14 | 14 | 206.588 | 181.785 | 0.000 | 86534.949 | 93213.228 |
| minimal_extra | 1 | 48 | 28 | 48 | 48 | 48 | 671.158 | 584.858 | 0.000 | 59943.577 | 66043.020 |
| minimal_extra | 2 | 27 | 11 | 27 | 27 | 27 | 354.529 | 337.017 | 0.000 | 78905.584 | 86215.751 |

Matched extra-control rows without active skills (`with_skills` carries the r2 inline no-skills
control; `minimal_extra` is the literal minimal architecture receiving the identical verification
stream):

| variant | seed | ver_exp | matched_own | matched_upd | matched_skills | matched_chg_before | matched_chg_after | matched_det_after | det_after | fresh_det_after | matched_own6 | matched_upd6 | stream5_match | stream6_match |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| with_skills | 0 | 14 | 14 | 11 | 0 | 0.667 | 0.600 | 0.500 | 0.500 | 1.000 | 64 | 58 | yes | yes |
| with_skills | 1 | 48 | 48 | 28 | 0 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 64 | 55 | yes | yes |
| with_skills | 2 | 27 | 27 | 11 | 0 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 64 | 59 | yes | yes |
| minimal_extra | 0 | 14 | 14 | 11 | 0 | 0.667 | 0.600 | 0.500 | 0.500 | 1.000 | 64 | 58 | yes | yes |
| minimal_extra | 1 | 48 | 48 | 28 | 0 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 64 | 55 | yes | yes |
| minimal_extra | 2 | 27 | 27 | 11 | 0 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 64 | 59 | yes | yes |

Compared variants: identical observation order and budgets (hash check per world; all nine
world/seed pairs show task/control-full/base-stage6/control-stage6 matches = yes):

| seed | world | task_match | control_full_match | base_stage6_match | control_stage6_match | task_hash | verification_hash | full_hash | stage6_hash | act_before | tick_before | exp_before | act_after | tick_after | exp_after |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | yes | yes | yes | yes | ca28883f8642 | 55d07d64bbf2 | f1f63f964580 | 3cc9a733fc53 | 35 | 115 | 35 | 49 | 129 | 49 |
| 0 | 1 | yes | yes | yes | yes | d008a2417320 | 49660a791a7e | e520265a5032 | 565d266ff7da | 50 | 81 | 50 | 55 | 86 | 55 |
| 0 | 2 | yes | yes | yes | yes | d8e035cbb42a | a3806dfb2ffa | 1ea527923ff2 | c206b063337b | 43 | 100 | 43 | 58 | 115 | 58 |
| 1 | 0 | yes | yes | yes | yes | a8db76f1895d | 73b99706f337 | a4156452dad9 | bce5db94adf4 | 40 | 70 | 40 | 88 | 118 | 88 |
| 1 | 1 | yes | yes | yes | yes | c1e7370e260a | f7724f959217 | 1e95e0c81c0d | 87a269e0a545 | 36 | 88 | 36 | 53 | 105 | 53 |
| 1 | 2 | yes | yes | yes | yes | 740a87b63c11 | e77365c9dbdb | 98b852099b71 | 760df2c5ae52 | 39 | 79 | 39 | 109 | 149 | 109 |
| 2 | 0 | yes | yes | yes | yes | 3d9fcb96c9dc | a2c1cb8bd8b0 | f4cd3aa1b52e | 34fb40a878d0 | 43 | 83 | 43 | 91 | 131 | 91 |
| 2 | 1 | yes | yes | yes | yes | 5f3bc5212b90 | 15229ad4ff61 | 84f76cee7153 | 9661ea60e472 | 38 | 71 | 38 | 54 | 87 | 54 |
| 2 | 2 | yes | yes | yes | yes | bfe428a36a04 | f3d15eb59be8 | 1a8f8a0a18bc | e915498fa198 | 32 | 89 | 32 | 59 | 116 | 59 |

### What the r3 run shows and does not show

- **Checkpoints, before/after reporting and full verification accounting are implemented and
  measured.** Fresh and experienced checkpoints share keys and stage-5 positions (equal
  actions/ticks/experiences/observations on every row, tested); before and after accuracies are
  reported separately for both, and fresh vs experienced accuracies differ where prior knowledge
  differs. Verification `actions == ticks == observations == experiences` on every row, while
  actual model updates are lower (`11` vs `14`, `28` vs `48`, `11` vs `27` medians) and are now
  counted separately; active, fresh-control and matched-control verification CPU and row totals
  are reported above. Seed 0 probe accuracy moves `0.667 -> 0.600` after verification (`-0.067`,
  below the `0.2` inconclusive threshold); other seeds are unchanged. Historical r2 numbers are
  not comparable row-for-row because r2 kept `with_skills`' library active during stage-5 task
  plays and had 7 variants; the historical sections remain untouched.
- **The literal minimal + identical-verification-observations control gives the same result as
  `with_skills`.** `minimal_extra` has the minimal architecture signature, no skills library
  (`skills=None`, `selective_skills` absent), receives the exact cached `with_skills`
  verification stream, and matches `with_skills` on reported post-verification outcomes,
  experience/update counters and stream hashes (active verification CPU and skills-library
  presence still differ):
  stage-5 changed accuracy `0.6/0.6/0.6`, recovery `18/20/91`, stage-6 detour `0.5/1.0/1.0`,
  verification experiences/actions/ticks/observations/updates, and full/stage-6 stream hashes
  (all per-seed differences `0.0 < 0.2`). Both are above `minimal` on stage-6 detour
  (`1.0` vs `0.25` median, per-seed `0.5/1.0/1.0` vs `0.25/0.25/0.25`), so the detour gain is
  attributable to the extra counted experiences, not active skill use; `with_skills` remains an
  option, not default. `with_sf` equals `minimal` on all effective medians (`0.250/0.125/...`,
  difference `0.0 < 0.2`), so budgeted SF adds no demonstrated advantage on this task.
- **Streams, order and budgets are verified identical.** All nine world/seed rows pass every
  compared-variant hash check (task streams `minimal/with_sf/with_skills/minimal_extra`, full and
  verification streams `with_skills` vs `minimal_extra`, stage-6 streams within each group) and
  code raises `RuntimeError` on mismatch; regression tests cover hash sensitivity, budget
  equalities, the no-skills minimal control and `test` refusal. Limits: 3-world `val` pilot only
  (small spread; per-world ranges in JSON/manifest), controlled 8-bit task family, marked
  diagnostic/ceiling rows, shared-host CPU non-citable, no `test` split and no general claim.
  Next smallest test: if active-skill contribution is still sought, use a stage-6 task family
  whose fresh detour median is below the 1.0 ceiling (these tables still have fresh detour
  medians 1.000, with per-world 0.000..1.000 exceptions for `no_gap_voi` seed 1 and `current`
  seed 2) where skills can change plan choices despite matched experience budgets; do not add
  new mechanisms on this pilot.

## Research validity (after, r3)

| # | Check against the r3 runs |
|---|---|
| 0-1 | New knowledge: symmetric stage-5 fresh/experienced checkpoints and separate before/after tables; all verification actions/ticks/observations/updates/CPU accounted; `minimal_extra` (minimal architecture, identical verification stream, no skills) equals `with_skills` per seed (difference 0.0 < 0.2), confirming extra counted experiences explain the detour gain; all hashes match on 72 lives. No `test`, no new mechanism, historical results untouched. |
| 2-3 | Leakage/controls: `minimal_extra` has `skills=None`, `selective_skills` absent, no oracle; receives exact cached stream only; `with_skills` library disabled during stage-5 task plays to equalize pre-verification streams; ordered SHA-256 hashes and runtime raises verify stream/order/budget equality; r2 inline no-skills deepcopy control retained as second check; marked diagnostic/ceiling and fresh same-architecture controls remain. |
| 4-5 | Difficulty/fairness: same worlds/seeds/slices/task and verification budgets, hash-checked; all verification spending and CPU reported separately for active/fresh/control and in totals; differences <0.2 inconclusive; per-world/seed JSON, per-seed medians and ranges, shared-host CPU non-citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out pairs/tasks/probe sets, 3 worlds x seeds 0,1,2, 8 variants incl. marked diagnostic model and ceiling (ceiling interaction-C medians 0.875, stage-6 1.000); small pilot spread flagged; continuity yes all 72 lives, delivered=0, replays=0; state/CPU reported separately per row. |
| 9 | Next smallest test: only if active-skill contribution matters, test a stage-6 task family where the fresh detour median is below 1.0 and skills can change plans under matched experience budgets; otherwise no new mechanism on this pilot. |
