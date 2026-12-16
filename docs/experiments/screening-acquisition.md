# Acquisition screening: valuable experiences, graded tasks and transfer (EXP1, `val`, not citable)

`val` screening, not citable. Raw JSON stays in git-ignored `lab/runs/`; the command, settings,
commit/dirty and compact per-world/seed rows are in
[acquisition-val-manifest.txt](../results/skill/acquisition-val-manifest.txt). This is a new
experiment; it keeps all previous protocols, thresholds and results unchanged. Only `val` is
evaluated; `train` is calibration-only and `test` is refused by the API and the CLI.

## Question and relation to existing experiments

Questions: (1) why did 48 diverse experiences solve the composition task in LL3 r2 while 48
repetitions of 4 pairs and 48 repetitions of the true held-path pairs did not; (2) which of model
rule generalization, experience distribution, the number of unique transitions and planner action
explains the gap; (3) which self-directed acquisition policy acquires the most useful experiences
under one equal experience/action budget (random, existing `SelfAcquirer`, existing `GapVOI`,
count-based state/transition diversity, prediction-uncertainty disagreement); and (4) does the
acquired model transfer to new task families (not only pair prediction accuracy)?

Existing work is complementary: [screening-long-life.md](screening-long-life.md) LL3 r2 had all-or-
nothing depth-8 held sets (fresh diverse 1.0 in three of four `val` worlds and 0 in one) and showed
diverse > repeat/coverage at identical B=48; its feedback asked for a graded task mix calibrated on
`train` with fresh strictly between 0 and 1 in every world. [i1-continuation.md](i1-continuation.md)
R2 and [i1-integration.md](i1-integration.md) introduced `SelfAcquirer`, random exploration and
`GapVoiAcquirer` inside the integrated resident and showed that components must share one model;
this experiment reuses those exact classes and `lab/long_life.py` helpers instead of adding a
parallel memory or planner. `lab/acquire.py` is the new thin experiment driver; no new dependency.

### Literature actually read this round

All pages below were fetched directly (no Web Search tool was called); claims are limited to the
abstracts/text shown on those pages.

- Active learning overview, [Wikipedia](https://en.wikipedia.org/wiki/Active_learning_(machine_learning)):
  it defines pool-based active learning and lists query strategies, including "Uncertainty
  sampling: label those points for which the current model is least certain", "Query by committee: a
  variety of models are trained on the current labeled data, and vote on the output for unlabeled
  data; label those points for which the 'committee' disagrees the most", and batch-mode diversity
  ("choosing the individually most uncertain points tends to produce redundant batches of similar
  examples"); it names the core-set approach and BADGE (uncertainty plus diversity). It also notes
  that choosing points actively can reduce examples needed but risks uninformative examples.
- Houlsby, Huszár, Ghahramani, Lengyel (2011), *Bayesian Active Learning for Classification and
  Preference Learning*, [arXiv:1112.5745](https://arxiv.org/abs/1112.5745): the abstract states "We
  propose an approach that expresses information gain in terms of predictive entropies" and makes
  minimal approximations to the full information-theoretic objective (BALD/information gain).
- Gal, Islam, Ghahramani (2017), *Deep Bayesian Active Learning with Image Data*,
  [arXiv:1703.02910](https://arxiv.org/abs/1703.02910): the abstract states that "many AL
  acquisition functions rely on model uncertainty, yet deep learning methods rarely represent such
  model uncertainty"; this motivates a model-internal uncertainty score, not a new network.
- Sener, Savarese (2018), *Active Learning for Convolutional Neural Networks: A Core-Set Approach*,
  [arXiv:1708.00489](https://arxiv.org/abs/1708.00489): the abstract defines active learning as
  core-set selection, "choosing set of points such that a model learned over the selected subset is
  competitive for the remaining data points", and selects a diverse subset by geometry.
- Ash et al. (2020), *Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds*,
  [arXiv:1906.03671](https://arxiv.org/abs/1906.03671): the abstract describes BADGE, which
  "samples groups of points that are disparate and high-magnitude when represented in a hallucinated
  gradient space, a strategy designed to incorporate both predictive uncertainty and sample
  diversity into every selected batch". This supports testing diversity and uncertainty separately
  before combining them.
- Bellemare et al. (2016), *Unifying Count-Based Exploration and Intrinsic Motivation*,
  [arXiv:1606.01868](https://arxiv.org/abs/1606.01868): the abstract states "we use density models
  to measure uncertainty, and propose a novel algorithm for deriving a pseudo-count from an
  arbitrary density model. This technique enables us to generalize count-based exploration
  algorithms"; we use count-based novelty only for experience selection, not as a curiosity reward.

### Single simplest mechanism, reuse and controls

The resident memory is the existing `I0Agent` + `ContextAgent`/feature model (`lab/skill_i0.py`,
`lab/skill_context.py`, `lab/skill_model.py`), unchanged. Each self-directed arm creates one
resident agent and one acquirer that holds only the agent reference (no copied transition memory);
the acquirer reads the same model's exact table (`_results`) or feature trees (`_flips`/`_trees`)
and every chosen observation updates that same resident through the existing
`i1_life._observe_source` path. Existing classes reused unchanged: `i1_life.RandomExplorer`
(`random`), `i1_life.SelfAcquirer` (`self`, our current solution/acquisition control) and
`i1_life.GapVoiAcquirer` (`gap_voi`, which calls existing `e5a_voi._voi_gain`).
Only two thin policy additions live in `lab/acquire.py`:

- `DiversityAcquirer`: count-based state/transition diversity using the shared model's observed
  exact pairs. At the current state it prefers an unobserved `(state, op)`; among candidates it
  prefers a predicted result state with the fewest observed incidents (counts computed from the
  shared model's `_results`; no private transition table). Ties use the seeded RNG.
- `DisagreementAcquirer`: prediction-uncertainty selection from the shared model's existing feature
  trees. For each candidate operation it computes a leaf-committee minority-vote score: the
  observed samples routed to the same feature-tree leaf vote on each output bit and the score is
  the sum of minority fractions; an unseen operation/branch gets the maximum score (2.0) and an
  already exact-observed pair gets 0.0. If all current predictions are certain it looks one step
  ahead to the predicted result state with the largest total leaf disagreement. No committee model
  is trained or stored; this is a minimal query-by-committee/vote uncertainty read of existing
  model data. No rewards, curiosity bonus, hidden rules or correct paths enter any resident arm.

Delivered diagnostic controls (marked `diagnostic: true`, not candidate residents) reproduce LL3
r2 under the same B=48 experience budget and same suite: `delivered_diverse` receives 48 distinct
`composition_practice` pairs; `delivered_repeat` cycles 4 practice pairs; `delivered_coverage`
(marked `privileged: true`) receives the true shortest-path pairs of the graded suite (at most 48
unique pairs by construction, so coverage is 1.0). They have 0 resident actions because observations
are delivered by the evaluator; this difference is reported, not hidden. Strong controls: existing
`SelfAcquirer` is the current acquisition component; `random` is a simple baseline; delivered
controls isolate experience distribution; marked `ceiling` uses existing `TrueRules` with the same
limited planner; all diagnostic probes run only on evaluator copies and are marked privileged.

### Graded task calibration (registered before running)

World family: `composition_world(split, index)` (two independent depth-4 detour gadgets). Candidate
graded suites, in registered selection order, are deterministic prefixes of existing `tasks(...,
env=composition_world)` with task keys disjoint from all three transfer families:

| candidate | depths x counts | tasks | sum of depths (<= 48) |
|---|---|---|---|
| `depth1x4_depth8x5` | 1x4 + 8x5 | 9 | 44 |
| `depth1x2_depth8x5` | 1x2 + 8x5 | 7 | 42 |
| `depth1x4_depth8x4_depth7x1` | 1x4 + 8x4 + 7x1 | 9 | 43 |
| `depth2x4_depth8x4` | 2x4 + 8x4 | 8 | 40 |
| `depth1x6_depth8x5` | 1x6 + 8x5 | 11 | 46 |
| `depth3x4_depth8x4` | 3x4 + 8x4 | 8 | 44 |

Calibration runs on `train` worlds 0..7, seed 0, with the fresh `context` resident given the fixed
48-pair `composition_practice(train, index, 48)` stream (fresh diverse baseline), frozen evaluation
with the existing limited planner budget 16 and task limits (`TASK_ACTIONS=8`, `TASK_TICKS=16`).
Registered criterion: select the first candidate suite in the table order whose fresh per-world
solved rate satisfies `0 < rate < 1` (strictly neither 0 nor 1) in **every** train world (this
prevents all-tasks-0 or all-tasks-1 per world). If none qualifies, select the suite with the fewest
worlds at 0/1 (ties: mean rate closest to 0.5, then table order), record `calibrated: false`, and
treat `val` method contrasts as descriptive only. No `val` or `test` data enters calibration;
calibration refuses `val`/`test`.

### Equal-budget acquisition comparison

On `val` worlds 0..5, seeds 0,1 (world-parallel `jobs=4`; timings under parallel load marked not
citable), every own acquisition arm (`random`, `self`, `gap_voi`, `diversity`, `disagreement`)
starts from the same public start item `composition_practice(split, index, 1)[0][0]`, takes exactly
B=48 sequential actions (= 48 real experiences, each action selects one operation at the current
state and the environment returns the observed result) into its one shared resident model, and sees
the same observations-only interface and same information access. No arm receives hidden rules,
task paths, correct results before observing, or a curiosity reward. The delivered diagnostic arms
receive B=48 observations (0 actions) with the streams above; their action difference is explicit.

For every world/seed/arm row we report: actions, experiences, own/delivered source, unique
`(state, op)` pairs, unique states, distinct operations, updates, predictions, replays (0), half-
budget (24) and final (48) graded solved rates and gain, model rule probe accuracy (256 deterministic
all-state pairs), path prediction accuracy on true graded shortest-path transitions,
`facts_in_state`/`facts_wrong`, observed path coverage, no-plan one-step rate (`_NoPlanAgent`),
large-planner-budget (256) rate, true-rules limited-planner ceiling rate, transfer rates, CPU
(total/acquisition/mean), persistent/planning/state bytes and model memory counters. Candidate
planner/model separation probes per row are: model from these experiences + same limited planner
(`final_rate`), model + large planner budget (`large_budget_rate`), model + one-step plan
(`no_plan_rate`), and the same limited planner with the full true model (`full_model_rate`, marked
privileged evaluator ceiling). A marked true-rules ceiling is also recorded per world and transfer
family.

### Transfer to new families

Each acquired model is evaluated zero-shot (no new experiences, solved task rates, not pair
accuracy) on three held-out task families disjoint from the graded suite: `chain` =
`composition_tasks(depth=8, count=4)` forced two-gadget chain tasks; `open` =
`composition_open_tasks(depth=6, count=4)` open two-gadget chain tasks; and `changed` = four
depth-8 tasks on the existing `long_life._changed_composition_world` (one rule differs from the
acquisition-world rules, a new partially shared rule family). The `changed` family is a
new-rule-family transfer check; if it floors for all arms it is reported as floor/inconclusive, not
as evidence for or against a method.

### Registered decisions before running (what each result changes)

- **Practical threshold vs statistical uncertainty:** differences below 0.2 are inconclusive; a
  difference at or above 0.2 is not automatically statistically established. We report per-world
  and per-seed rows, medians, per-world min..max and paired differences with a descriptive normal
  95% interval over independent world-seed pairs; with 6 worlds x 2 seeds (12 pairs) the interval is
  descriptive, no p-value/significance claim, and failure of the 0.2 practical threshold is kept
  distinct from statistical uncertainty (wide overlap).
- **Calibration:** if `calibrated` is false, no acquisition-method ranking on `val` is claimed; the
  failed calibration is recorded and the next test is a different train-calibrated task mix.
- **Distribution/coverage contrast on the graded suite:** if `delivered_diverse` beats
  `delivered_repeat` by >= 0.2 (median) and `delivered_coverage` differs from `delivered_diverse`
  by >= 0.2 with observed path coverage 1.0, this supports the LL3 r2 diversity/distribution effect
  (diverse > repeat and true-path coverage is not sufficient on graded tasks). If coverage matches
  diverse within 0.2, coverage of correct paths is sufficient for this graded suite and the earlier
  LL3 floor is attributed to its task set/floor, not to coverage scarcity; if diverse and repeat are
  within 0.2, no diversity/number contrast is claimed. If all delivered cells are at 0 or 1, the
  contrast is saturated/inconclusive.
- **Why coverage differs (model vs distribution vs unique transitions vs planner):** for each
  problematic arm, if `path_prediction` and `rule_probe_accuracy` are >= 0.8, `large_budget_rate`
  >= `final_rate` + 0.2 and `no_plan_rate` <= `final_rate` - 0.2, the limit is planner/budget
  interaction with exact/generalized model; if `rule_probe_accuracy` or `path_prediction` is below
  `final_rate` - 0.2 or below 0.8 while `large_budget_rate` also stays low, limited rule
  generalization is supported; if `full_model_rate` < 0.8, the task/planner/action budget itself is
  the limit (model-independent). Unique pairs/states and observed path coverage are compared
  directly at equal experiences; the arm with higher unique transitions but lower final rate keeps
  unique-transition count from being sufficient. A negative/inconclusive mapping is recorded as
  such.
- **Acquisition methods:** a method is preferred over current `SelfAcquirer` (`self`) only if its
  paired median `final_rate` advantage is >= 0.2 on the graded suite with per-world direction/spread
  reported. If `diversity` beats `self`/`random` by >= 0.2, count-based state/transition diversity
  is the next single component to test in the integrated resident; if `disagreement` wins, the
  leaf-committee uncertainty policy is the next test; if `gap_voi` beats `self` by >= 0.2, the
  existing `GapVoiAcquirer` is the candidate to integrate/keep; if no method reaches 0.2, no new
  acquisition mechanism is added and the result is negative/inconclusive (ties within 0.2 do not
  replace the current solution).
- **Transfer:** a method's transfer advantage is claimed only if it beats `self`/`random` by >= 0.2
  on a new family's solved rate without a >= 0.2 drop on the graded suite; all-floor or all-ceiling
  transfer cells are inconclusive. If no method transfers by >= 0.2, report transfer as
  unsupported on this pilot and do not add a mechanism.
- **Cost:** experiences, updates/replays, CPU and memory are reported separately; no architecture
  or mechanism is selected on a toy task; 100k/1M runs are not scheduled (no decision here depends
  on longer life).

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: resolves the LL3 r2 all-or-nothing difficulty confound with a train-calibrated graded suite, tests why true-path coverage vs diverse experience differs via equal-budget arms and rule/model/planner probes, compares five self-directed acquisition policies under one shared resident memory/action budget, and measures solved-rate transfer to new families; one small `val` pilot (6 worlds x 2 seeds x 8 arms, B=48), not a sweep. |
| 1 | Claim limits: only this toy 8-bit composition world, train-calibrated shallow/deep task mix, B=48 experiences, 6 `val` worlds x seeds 0,1, existing context/feature model and these five policies; supports no general intelligence, architecture ranking, `test`, publication, or a claim about other task families beyond the measured transfer cells. |
| 2 | Shortcuts/leakage: resident arms see only their own observed `(state, op, result)` transitions and task reward/state/goal; no hidden rules, true path pairs, task start hints beyond a public start state, change flag or curiosity reward reaches an arm; delivered controls and all probes/ceilings/coverage-path stream are evaluator-only, marked diagnostic/privileged; `test` refused by API/CLI, calibration refuses val/test. |
| 3 | Controls: current solution `SelfAcquirer` as strong acquisition control; existing `RandomExplorer`, `GapVoiAcquirer` (`e5a_voi._voi_gain`) reused unchanged; delivered diverse/repeat/coverage equal-B controls; per-row no-plan, large-budget, rule-probe and true-rules limited-planner diagnostics; marked true-rules ceiling; shared-model tests assert one model object, no private transition memory, deterministic seeded policy. |
| 4 | Discriminating difficulty: calibration registered on `train` only with strict per-world `0 < fresh diverse rate < 1` criterion (explicitly rejects all-0/all-1 worlds); if calibration fails reported as failed; `val` transfer/arms report per-world spread and floor/ceiling cells explicitly rather than claiming from saturation; differences <0.2 inconclusive. |
| 5 | Fair comparison: all own acquisition arms use the same world/seed/start/budget (48 actions = 48 observations), same current model/planner and same observation-only information; delivered diagnostic arms get the same 48 experiences but 0 actions (reported); experiences, own/delivered, unique transitions, updates, replays(0), predictions, CPU and memory reported separately; timings under `jobs=4` parallel load not citable. |
| 6 | Generalization: `val` only; graded suite and transfer task families are disjoint keys; transfer measures solved rates on `chain` depth-8, `open` depth-6 and a partially changed-rule `changed` family (7/8 rules shared); 6 independent world indices; no `test`/`train` evaluation. |
| 7 | Outcomes/uncertainty: raw per-world/seed rows in JSON and manifest; per-arm/per-seed medians, per-world min..max and descriptive normal 95% intervals for paired differences; failures/timeouts/calibration failure explicit; differences <0.2 kept separate from statistical uncertainty. |
| 8 | Lifelong/cost: one shared resident memory per arm with acquirers updating that same model (no copied transition dictionary); measures persistent/planning/state bytes, updates, experiences, replays and CPU at B=48; acquisition-only CPU separate; parallel-container timings not citable; no 100k/1M run. |
| 9 | Next smallest test: if a method/contrast reaches >=0.2, test that single winning acquisition policy or experience factor (e.g., diversity/coverage) in the existing integrated I1 resident on the same graded suite; if all contrasts stay <0.2 or floor/ceiling, stop adding acquisition mechanisms and record negative/inconclusive; no 100k/1M without a new question.

## Registered settings before run

Calibration: `train`, worlds 0..7, seed 0, B=48, candidate suites in the table above, jobs 4.
Evaluation: `val`, worlds 0..5, seeds 0,1, B=48, selected calibrated suite, arms
`random,self,gap_voi,diversity,disagreement,delivered_diverse,delivered_repeat,delivered_coverage`,
jobs 4, image `python:3.13.18-slim`, base commit `2ceae59`; the worker instruction forbids committing,
so the manifest records `dirty: yes` and this screening is not a clean-commit final proof.

### Calibration revision before rerun (train only)

The first registered calibration attempt (B=48, six suites, train worlds 0..7) returned
`calibrated: false`: train worlds 2 and 6 had fresh diverse rate 1.0 on every suite because the
fresh feature model already generalized perfectly enough to solve all graded tasks at depth <=8 in
those worlds (rate 1.0 in all six suite columns for both worlds; the remaining worlds were mostly
fractional, e.g. 0.333..0.667). That initial calibration failed its own criterion, so the initial
`val` pilot run under it is recorded only as a failed-calibration attempt and is not used for any
claim. Before the rerun we register an extension of the calibration search on **train only**:
for each experience budget B in registered order `(32, 24, 16)` appended after the failed B=48
block, evaluate the same six suites (original suite order) with the fresh diverse context model
trained on `composition_practice(train, index, B)`; select the first `(B, suite)` pair whose fresh
world rate is strictly between 0 and 1 in **every** train world. If none qualifies, keep the
fewest-extreme/mean-closest-0.5 fallback and record `calibrated: false`; if one qualifies, its B
becomes the identical experience/action budget for all acquisition and delivered arms and its suite
becomes the graded suite on `val`. The original per-world criterion, suite list, `train`-only
restriction, all acquisition arms, probes, transfer families and `>=0.2` decisions are unchanged;
no `val`/`test` data enters this revision.

## Results on `val`

Run 2026-12-16 in the full gate container (`timeout 900 bash .task/test.sh`), base commit
`2ceae59`, `dirty: yes` (worker instruction no-commit; the JSON's internal manifest field says
`commit: uncommitted`, `dirty: yes`), image `python:3.13.18-slim` (Python 3.13.18). Only `val` is
evaluated; calibration is `train` worlds 0..7, seed 0, jobs 4. The raw JSON stayed in process memory
in the read-only gate mount; the tables/summary and per-world/seed compact rows below were emitted
from that same report by the test/`render_report` path and copied to
[acquisition-val-manifest.txt](../results/skill/acquisition-val-manifest.txt). Timings are from the
parallel `jobs=4` container and are **not citable**. Replays are 0 in every row; row `predictions`
is 0 (planner probes run on copies, not counted into the row counter); memory contexts are 1 and
log 32 in every row; `observations` equals the unique exact pairs. Differences below 0.2 are
inconclusive.

### Train calibration result (registered criterion)

Initial registered block (B=48, all six suites) failed the per-world strict criterion: all six
`b48:*` summary entries have `all_between=false` (means 0.500-0.659, min 0.286-0.455, max 1.0;
train worlds at 1.0 in every suite; the initial `val` run under this failed calibration is not
used for any claim). The registered revision appended B=32,24,16 in that order and selected the
first passing pair: **budget B=32, suite `depth1x4_depth8x5`** (4 depth-1 and 5 depth-8 tasks,
9 graded tasks, sum of depths 44 <= 48). Selected train rates per world 0..7:
`0.3333, 0.2222, 0.3333, 0.4444, 0.4444, 0.3333, 0.8889, 0.4444` (mean 0.4306, all strictly between
0 and 1). Other B=32 passing suites were `depth1x2_depth8x5` (mean 0.339), `depth1x6_depth8x5`
(0.500) and `depth1x4_depth8x4_depth7x1` (0.444); `depth2x4_depth8x4` and `depth3x4_depth8x4`
failed at B=32 because some train world was 0.0. B=24 and B=16 also had passing suites recorded in
the manifest; B=32 was selected only because budgets are searched in registered order.

Marked ceilings (`privileged: true`, `TrueRules` with the same limited planner) are `1.0` on every
world for `graded`, `chain`, `open` and `changed`.

### Summary per arm (median over 12 world-seed rows; final range = min..max over rows)

| arm | source | final (range) | half | gain | rule | path | cov med | no_plan | large | transfer chain/open/changed | actions | exp | unique=updates | replays | cpu total us | pers/plan/state B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | own | .333 (.111..444) | .222 | .111 | .660 | .612 | 0.0 | .389 | .333 | 0/0/0 | 32 | 32 | 23.5 | 0 | 44221.9 | 9621/175/13731 |
| self (current) | own | .333 (.222..444) | .278 | .056 | .688 | .602 | 0.0 | .333 | .333 | 0/0/0 | 32 | 32 | 32 | 0 | 52253.0 | 9969/175/14078 |
| gap_voi | own | .444 (.222..667) | .333 | .111 | .701 | .705 | 0.0 | .444 | .444 | 0/0/0 | 32 | 32 | 32 | 0 | 56293.9 | 9977/175/14066 |
| diversity | own | .333 (.222..444) | .278 | .056 | .682 | .483 | .023 | .333 | .333 | 0/0/0 | 32 | 32 | 32 | 0 | 39349.0 | 10055/175/14179 |
| disagreement | own | .389 (.111..444) | .278 | .056 | .719 | .646 | 0.0 | .444 | .389 | 0/0/0 | 32 | 32 | 25 | 0 | 70741.4 | 9725/175/13831 |
| delivered_diverse | delivered | .333 (.111..444) | .333 | .056 | .822 | .812 | 0.0 | .444 | .333 | 0/0/0 | 0 | 32 | 32 | 0 | 44181.9 | 10294/175/14396 |
| delivered_repeat | delivered | .167 (0..333) | .167 | 0 | .252 | .091 | 0.0 | .167 | .167 | 0/0/0 | 0 | 32 | 4 | 0 | 10556.1 | 8609/175/12705 |
| delivered_coverage | delivered | .333 (.222..444) | .333 | 0 | .488 | 1.000 | .727 | .444 | .333 | 0/0/0 | 0 | 32 | 32 | 0 | 65408.2 | 10686/175/14788 |

Acquisition-only CPU medians for own arms were random 0.55, self 0.76, gap_voi 1.39, diversity
4.70, disagreement 23.5 ms; delivered controls' `cpu_acq` column includes their evaluation (0
actions by construction). Transfer cells are floor 0 medians; `open` had isolated non-zero rows
(self max .500, delivered_diverse max .500, disagreement max 1.000 in one world-seed), `chain` and
`changed` are 0.0 in every row. `observed_path_coverage` medians are .727 for coverage (range
.727-.781, because B=32 of the 44 graded path pairs were delivered, not all 44), 0.0 for delivered
diverse/repeat, and 0.023/0.0 for own arms (own arms acquire by their own actions, not by task-path
coverage). Raw per-world/per-seed rows for every arm (seeds 0 and 1, all counters, CPU, memory,
sequence-level results) are in the manifest lines `ACQ-WS`.

### What the run shows and does not show

- **Calibration worked on train and exposes the budget effect.** At B=48 all six graded suites were
  still saturated to 1.0 in some train world; B=32 with the first suite is strictly between 0 and 1
  in every train world (selected rates .222-.889), so the graded suite is not an all-or-none task set
  at this budget. The registered selection picked B=32 rather than the originally planned B=48; the
  acquisition comparison therefore uses B=32 for all own/delivered arms (same budget, actions for
  own, delivered controls explicitly 0 actions). This is a setting change caused by failed train
  calibration, recorded before the final `val` rerun, not a post-result threshold change.
- **Diversity vs repetition vs true-path coverage is below the practical threshold (0.2) on the
  graded suite, and coverage is only partial.** `delivered_diverse` final median .333 vs
  `delivered_repeat` .167: difference +.167 (paired median +.167, mean +.176, range 0..+.333,
  descriptive normal 95% CI [.119,.233], 12 world-seed pairs) is below the pre-registered 0.2
  practical threshold and its interval overlaps 0.2; `delivered_coverage` final .333 equals diverse
  (+0 median; mean +.009, range -.333..+.222) while path prediction is 1.000 and observed path
  coverage .727 (B=32 < 44 graded path pairs). Under the registered decision, no >=0.2
  coverage/distribution claim is made on this graded suite; the descriptive direction (rule probe
  .822/.252 and path prediction .812/.091 favor diverse over repeat, yet solved-rate gap is
  compressed by the easy depth-1 tasks and partial coverage) is kept separate from threshold and
  statistical uncertainty. It does not establish that coverage of all true paths is sufficient or
  insufficient; the coverage control could not cover all 44 graded path pairs at B=32, a limit of
  this pilot.
- **Why the coverage/diverse contrast is not explained by planner budget alone.** Across all eight
  arms `full_model_rate` is 1.0 (marked true-rules ceiling with the same limited planner) and
  `large_budget_rate` medians equal `final_rate` (difference 0.0; max per-row difference 0.0), while
  `no_plan_rate` is equal or slightly higher (e.g. coverage .444 vs .333, diverse .444 vs .333;
  differences <= .111 < 0.2). Thus changing the planner budget from 16 to 256 or using one-step
  action does not lift solved rates by >=0.2 in this pilot. Rule-probe accuracy separates arms
  strongly (repeat .252, coverage .488, diverse .822, own .660-.719), and delivered repeat has
  unique pairs 4 vs 32 for diverse/coverage; the solved-rate response stays compressed because of
  the graded mix and small task set (9 tasks; 4 easy depth-1 tasks give a common baseline). The
  model-generalization/rule-probe and path-prediction differences are large, but the registered
  causal mapping to solved rate is not met by a >=0.2 final-rate contrast, so the planner-vs-rule
  attribution remains descriptive/inconclusive.
- **No self-directed acquisition method beats the current `SelfAcquirer` by 0.2.** Paired final-rate
  medians vs `self` (.333): `gap_voi` .444 (difference +.111; paired median +.111, mean +.093,
  range -.111..+.333, descriptive normal 95% CI [.004,.181], n=12; upper bound below .2 but interval
  excludes zero only descriptively), `disagreement` .389 (+.056), `random` .333 (0), `diversity`
  .333 (0). All practical differences are <0.2, so per the registered decision no new acquisition
  mechanism is selected; keep the existing `SelfAcquirer`. `GapVoi` is numerically directionally
  positive but fails the 0.2 threshold; `disagreement` has the highest rule-probe accuracy (.719)
  but lower unique pairs (25) and higher CPU (70.7 ms total, acquisition 23.5 ms) without a 0.2
  solved-rate gain; `diversity` has the most unique states (12.5 median) and lowest CPU (39.3 ms)
  but not a 0.2 solved-rate gain and lower path prediction (.483).
- **Transfer to the three new families is at floor.** Every arm's zero-shot solved rate is 0.0 on
  `chain` (forced depth-8) and `changed` (one-rule-changed depth-8 tasks), and the median is 0.0 on
  `open` (depth-6 open) with only isolated nonzero rows (max .5/.5/1.0 for self/delivered_diverse/
  disagreement; all marked ceiling rates are 1.0). This is a floor/inconclusive transfer result,
  not evidence that prior acquisition cannot transfer; no method is claimed to transfer. No 100k/
  1M run is scheduled.
- **Limits.** 6 `val` worlds x 2 seeds, 9 graded tasks (4 depth-1 + 5 depth-8), B=32 selected by
  train calibration after the B=48 attempt failed, only one model class (current `ContextAgent`),
  delivered controls use 0 actions, coverage control only covers .727 of graded path pairs at B=32,
  timings are shared parallel-container and not citable, and the worktree is dirty (`dirty: yes`).

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: the registered train calibration failed at B=48 (all suites 1.0 in some world) and succeeded at B=32 with `depth1x4_depth8x5` (all worlds strictly between 0 and 1); at B=32 no acquisition method beats current `SelfAcquirer` by 0.2 (`gap_voi` paired median +.111 with descriptive CI [.004,.181]), delivered diverse vs repeat is +.167 (<.2, CI [.119,.233]) and coverage matches diverse (0, coverage only .727 of 44 path pairs), planner-budget/no-plan probes show no >=.2 lift, and transfer to `chain`/`changed`/`open` is at floor. Scope is this toy composition family, 6 `val` worlds x 2 seeds, B=32 and the recorded probes; it does not establish absence of an acquisition or transfer effect in general, and the negative/floor results are valid. |
| 2-3 | Leakage/controls: resident arms see their own observed `(state, op, result)` transitions only; no hidden rules, true paths, labels or curiosity rewards reach them; `SelfAcquirer`/`GapVoiAcquirer`/`RandomExplorer` reused unchanged, new diversity/disagreement policies read the same shared model and tests assert one model object/no private transition memory and determinism; delivered controls and coverage/true-rule ceilings/probes are marked diagnostic/privileged; `test` and `train` are refused by the evaluator, calibration refuses `val`/`test`, mechanism tests exercise choices and model sharing. |
| 4-5 | Difficulty/fairness: initial train calibration failure and B=32 revision are explicit; selected train per-world rates .222-.889 prove non-floor/non-ceiling per train world; on `val` the 9-task suite still contains easy tasks that compress gaps, reported as a limitation. Own arms share worlds/seeds/start/B=32/actions=32/observations=32/model/planner; delivered controls have B=32 observations and 0 actions (reported); experiences, own/delivered, unique pairs, updates, replays(0), predictions, CPU and persistent/planning/state bytes are separate; timings under `jobs=4` are not citable. |
| 6-7 | Generalization/uncertainty: `val` only; graded suite excludes transfer task keys; transfer evaluates solved rates on `chain`, `open` and partially changed-rule `changed` families and all are floor/inconclusive; per-world/seed rows and per-arm min..max ranges in manifest/summary; paired descriptive normal intervals kept separate from the 0.2 practical threshold; no `test`/`train` evaluation. |
| 8 | Lifelong/cost: one shared resident model per arm with no copied transition memory; experiences=32, updates equal unique pairs, replays=0, CPU totals and acquisition-only CPU, persistent/planning/state bytes and memories reported separately; parallel-container timings not citable; no 100k/1M run. |
| 9 | Next smallest test: because no acquisition contrast reaches 0.2, do not add a new acquisition mechanism; if revisiting the diversity/coverage question, use a graded suite whose easy-task baseline is smaller and B large enough to cover all graded path pairs, or test the existing GapVoi in an integrated I1 resident only if a larger-budget pilot shows a >=0.2 advantage; transfer remains floor and needs a different calibration/experience protocol before a mechanism test. |

# Review follow-up r2: seen/unseen rule accuracy and comparable acquisition CPU

`val` measurement correction, not a new cognitive mechanism. All previous sections, tables,
manifest rows and decisions above are kept unchanged as historical (r1). Owner feedback r2 asks
for two fixes only: (1) split rule accuracy into SEEN states, UNSEEN states and OVERALL, with
separate columns; (2) make acquisition CPU comparable: the same definition and scope of work for
every arm, stating what is included. No new thresholds, no new mechanism, no new world/seed/budget
tuning and no `test` split; the affected `val` pilot is rerun from JSON with the same registered
`val` worlds 0..5, seeds 0,1, B=32 and suite `depth1x4_depth8x5` (train calibration deterministic
and unchanged: B=32/suite selected; no calibration rule changed).

## Research validity (before) r2

| # | Answer |
|---|---|
| 0 | Value: makes the r1 rule-accuracy and acquisition-CPU columns interpretable and comparable without changing the resident, tasks, budgets or claims; worth one small measurement rerun of the affected `val` pilot, not a new experiment. |
| 1 | Claim: only corrected measurements for the same toy `val` composition pilot (6 worlds x seeds 0,1, B=32, 8 arms); old r1 results remain historical and are not rewritten. |
| 2 | Leakage: unchanged; all resident arms still see only their own observations; seen/unseen rule split and CPU timing are evaluator-side measurements, probes/ceilings remain marked privileged; `test` refused. |
| 3 | Controls: same current `SelfAcquirer` strong control, delivered diverse/repeat/coverage diagnostic controls, marked TrueRules ceiling and marked probes; no new mechanism. |
| 4 | Difficulty: unchanged calibrated B=32 suite; old r1 non-floor/non-ceiling train calibration retained; differences <0.2 remain inconclusive. |
| 5 | Fair comparison: acquisition CPU now uses one definition/scope for all arms (see below); experiences, updates, replays, CPU and memory remain separate; timings under jobs=4 parallel container are not citable. |
| 6 | Generalization: unchanged `val`-only worlds/seeds and transfer families; no `test`/`train` evaluation. |
| 7 | Outcomes: new per-world/seed rows and summary for seen/unseen/overall rule accuracy and comparable CPU; old r1 rows remain in the historical manifest section; no old numbers edited. |
| 8 | Lifelong/cost: comparable acquisition loop CPU excludes agent construction, half/final evaluation, probes, transfer and serialization; total CPU and memory definitions stated; no 100k/1M run. |
| 9 | Next experiment: unchanged r1 decision (no acquisition mechanism reaches >=0.2; do not add one); r2 only makes diagnostics clearer. |

### Registered measurement definitions (before rerun)

- **Rule accuracy split:** the new columns `rule_seen_state_accuracy`,
  `rule_unseen_state_accuracy` and `rule_overall_accuracy` are measured over the **full transition
  table** of `composition_world` (all 2^8 states x 8 operations = 2048 `(state, op)` pairs) for the
  frozen active model copy after the arm's observations. A state is **seen** (`rule_seen_states`)
  iff it appears as an input state or result state in that arm's B observations (the same state
  set used for `unique_states`; delivered controls use their delivered observations); all other
  states are **unseen** (`rule_unseen_states = 256 - rule_seen_states`). The three accuracies are
  consecutive fractions of correct predictions: seen-state pairs, unseen-state pairs, and all 2048
  pairs (`overall` is the pair-count-weighted combination of seen and unseen). `rule_probe_accuracy`
  (the r1 256-pair sample) is retained unchanged as a historical/compatibility column.
- **Comparable acquisition CPU:** `cpu_observe_update_us` is the time in `env.apply` + lived/stats
  bookkeeping + the shared resident model observation update (`_observe_source` for own arms,
  `_observe` for delivered controls), summed over the B experience steps; this is identical work
  scope for all arms. `cpu_policy_us` is the time in the acquisition policy's `choose(state)` call
  only (0 for delivered controls, which have no action choice). `cpu_acquire_us` (aliased to
  `cpu_us_acq`) is `cpu_policy_us + cpu_observe_update_us`: the B-step experience-acquisition loop.
  Explicitly excluded from acquisition CPU: agent construction, half/final task evaluation,
  diagnostic probes, transfer evaluation and memory serialization. Row `cpu_us_total` is agent
  construction + acquisition loop + half/final graded evaluation, excluding diagnostic probes,
  transfer and serialization; `cpu_us_mean` divides `cpu_us_total` by experiences. Own-arm
  `acquirer.observe` hooks are no-ops and are excluded from the update timer; the same report
  carries `cpu_definition` metadata. Timings measured in the parallel `jobs=4` gate container are
  **not citable**.
- **Decisions:** no threshold or claim changes; the r2 rerun is compared descriptively (per-world
  and per-seed medians/ranges) only to check whether seen-state accuracy differs from unseen-state
  accuracy and whether acquisition CPU is now on one common definition. Old r1 results are not
  edited.

## Results on `val` (r2 measurement rerun)

Run 2026-12-16 in the gate container with base commit `d88a27e` and r2 worktree uncommitted
(`dirty: yes`; worker no-commit instruction), image `python:3.13.18-slim` (Python 3.13.18), only
`val`, worlds 0..5, seeds 0,1, jobs 4, B=32, suite `depth1x4_depth8x5`; train calibration reran
deterministically with the same selected budget/suite (`calibrated: true`, selected train rates
unchanged) and marked true-rules ceilings are 1.0 in every world/family. The raw JSON stayed in
the read-only gate mount; compact summary/per-world-seed rows from that same report were copied to
the r2 addendum of [acquisition-val-manifest.txt](../results/skill/acquisition-val-manifest.txt).
The r1 final/half/transfer/no-plan/large-budget values are behavior-identical (deterministic); the
new columns are the seen/unseen/overall rule split and the comparable CPU timing. Timings are from
the parallel jobs=4 container and are **not citable**.

| arm | final (r1-identical) | rule_seen (states) | rule_unseen | rule_overall (2048) | old rule probe (256) | cpu_acquire_us | cpu_policy_us | cpu_observe_update_us | cpu_total_us |
|---|---|---|---|---|---|---|---|---|
| random | .333 (.111..444) | .8795 (9.0) | .6808 | .6875 | .6602 | 609.5 | 78.8 | 531.5 | 44808.2 |
| self (current) | .333 (.222..444) | .8824 (10.5) | .6802 | .6875 | .6875 | 841.7 | 316.8 | 527.4 | 54100.1 |
| gap_voi | .444 (.222..667) | .8951 (11.5) | .7120 | .7188 | .7012 | 1480.8 | 934.1 | 543.7 | 57182.5 |
| diversity | .333 (.222..444) | .8646 (12.5) | .6774 | .6875 | .6816 | 4774.9 | 4189.0 | 580.4 | 39590.4 |
| disagreement | .389 (.111..444) | .8750 (11.0) | .7119 | .7188 | .7188 | 23462.3 | 22851.2 | 629.5 | 70625.1 |
| delivered_diverse | .333 (.111..444) | .8750 (31.0) | .8045 | .8125 | .8223 | 482.4 | 0.0 | 482.4 | 44660.4 |
| delivered_repeat | .167 (0..333) | .5000 (2.0) | .2483 | .2500 | .2520 | 478.7 | 0.0 | 478.7 | 10053.3 |
| delivered_coverage | .333 (.222..444) | .5178 (39.0) | .4968 | .5000 | .4883 | 497.4 | 0.0 | 497.4 | 65084.0 |

- **Seen/unseen rule split (full 2048-pair table).** Every arm has higher rule accuracy on seen
  input states than on unseen states: e.g. self .882/.680 (seen states 10.5 median), diversity
  .865/.677, delivered_diverse .875/.805 (31 seen states), delivered_repeat .500/.248 (2 seen
  states), delivered_coverage .518/.497 (39 seen states). The high seen-minus-unseen gap for own
  arms and repeat is partly the exact observed pairs and the small visited-state set; coverage has
  39 seen states yet still only ~.50 rule accuracy and final .333 despite path prediction 1.000:
  exact/covered listed paths do not imply seen/unseen rule generalization. Overall (2048 pairs) is
  close to the old 256-pair `rule_probe_accuracy` column (r1 sample kept unchanged) and all arms
  preserve their r1 order; delivered_diverse is the only arm with unseen rule accuracy above .8.
- **Comparable acquisition CPU.** Under the one definition now applied to every arm,
  `cpu_observe_update_us` (env.apply + lived/stats + shared model observation update, 32 steps) is
  478.7-629.5 us median across all eight arms, including delivered controls: the update work is
  now on the same scope for own and delivered arms. `cpu_policy_us` is separate and 0 for delivered
  controls; it accounts for the acquisition overhead differences: random 78.8, self 316.8,
  gap_voi 934.1, diversity 4189.0, disagreement 22851.2 us. `cpu_acquire_us = policy + update`
  (609.5 / 841.7 / 1480.8 / 4774.9 / 23462.3 for own arms; 478.7-497.4 for delivered controls),
  excluding agent construction, half/final evaluation, diagnostic probes, transfer evaluation and
  serialization; `cpu_us_total` (same scope across own/delivered: construction + acquisition +
  half/final graded evaluation) is median 10.1-70.6 ms. The r1 `cpu_us_acq` values remain
  historical; r2 makes the definition/scope common and labels what is included. The actual
  wall/CPU differences for update work are small relative to policy overhead and are not citable
  under parallel container load.
- **No decision changes:** acquisition-method contrasts, transfer floor and the r1 choice not to
  add a mechanism are unchanged; old r1 tables/manifest rows are kept verbatim as historical.

## Research validity (after) r2

| # | Check against the recorded r2 rows |
|---|---|
| 0-1 | New knowledge: the separated full-table rule accuracies show seen > unseen in every arm, with delivered_diverse highest unseen (.805) and coverage around .50 seen/.50 unseen despite .727 path coverage; the comparable acquisition CPU shows update work 479-630 us across all arms and policy overhead 0.08-22.9 ms separating own policies from 0 for delivered controls. Scope is the same toy `val` pilot (6 worlds x seeds 0,1, B=32, 8 arms); no new mechanism or threshold claim. |
| 2-3 | Leakage/controls: unchanged resident boundary, one shared model per arm, existing current `SelfAcquirer` control, delivered diverse/repeat/coverage controls, marked true-rules ceiling 1.0, marked probes; regression tests check seen/unseen/overall partition relation and CPU timing decomposition/delivered policy=0; `test` still refused. |
| 4-5 | Difficulty/fairness: same calibrated B=32 train result and non-floor/non-ceiling train rates; differences <0.2 remain inconclusive; CPU definition/scope now identical for observe/update work across all arms, policy time reported separately, timings under jobs=4 parallel container not citable and what is included/excluded is documented. |
| 6-7 | Generalization/uncertainty: unchanged `val`-only worlds/seeds and transfer families; raw r2 per-world/seed rows in the manifest addendum, old r1 rows untouched; medians/ranges reported and no significance claim. |
| 8 | Lifelong/cost: comparable acquisition loop CPU excludes construction/evaluation/probes/transfer/serialization for all arms, memory/experiences/updates/replays remain separate; no 100k/1M run. |
| 9 | Next experiment unchanged: r1 found no acquisition contrast >=0.2 and floor transfer; do not add a mechanism. The corrected diagnostics can be reused if a future above-floor calibration makes rule generalization vs coverage separable. |
