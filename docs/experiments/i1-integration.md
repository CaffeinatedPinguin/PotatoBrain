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
  after-life 0.250 on all seeds vs current 1.000/0.250/0.250, fresh 1.000/1.000/1.000. Any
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
  (integrated 9/12/6 and budget 1/4/0; current 3/1/6 plus wrong_hypothesis 4/6/9; `no_gap_voi`
  12/12/9 no_knowledge), while fresh stage-6 is 20/20 success for integrated/no_sf/no_skills and
  16/0/12 for diagnostic (its fresh component lacks latent context) and 20/20 ceiling. The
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
| 4-5 | Difficulty/fairness: ceiling 1.0, floor weak, diagnostic/ceiling marked; same worlds/seeds/slices/budgets; experiences/updates/replays/SF/skill nodes/CPU/state/memory separate; differences < 0.2 called inconclusive; shared/parallel-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out pairs/tasks/episodes, disjoint C and detour slices; per-world/seed JSON rows and per-world ranges; one Resident through stages 1-6 plus needs/SF stage; continuity `yes` 105/105; SF tables/option library in same object; 5x3x7 pilot small and flagged. |
| 9 | Next smallest test: keep the same diagnostic labels with alternative-path/shortest-path split; test mapping feedback/choice ordering and a fair shared planning budget or stronger planner on the same C slice; if SF/skills still have zero contribution, do not attach more mechanisms; stage 5/6 need larger budgets/worlds before any positive claim. |
