# M1.5 gap update 1 after LOOP1 S0, CTX2, W8 and W9 (GAP2)

Date: 2026-12-18. Status: **documentation/analysis only** (spec gap2 v1). No implementation,
no new experiment, no new code/test/dependency and no edit to existing docs, results,
thresholds, commands, manifests or test blocks. All numbers below are quoted from existing
JSON-derived reports with path and section; no new number was produced. `val` only; the
`test` split is untouched.

## Sources and reading rules

- `docs/experiments/loop1-s0.md` (S0): sections "Recorded `val` integrity run",
  "I1e adapter mapping check and variants", "Research validity (after)".
- `docs/experiments/i1-ctx2.md` (CTX2): sections "Results on `val`", "Pooled condition rates
  at main 64", "Paired effects at main 64", "Fresh-rate strata", "Old-context diagnostic",
  "Retention and memory checks", "What the run shows and does not show (after)".
- `docs/experiments/i1-w8.md` (W8): sections "Calibration and results on `val`",
  "Per-seed medians/ranges", "What the run shows and does not show",
  "Research validity (after)".
- `docs/experiments/i1-w9.md` (W9): sections "Results on `val`", "Answers to the context
  questions", "Research validity (after)".
- `docs/experiments/m15-gap-matrix.md` (GAP1): section "Matrix" (old classes, baselines,
  decisions) and "Open issues without full coverage in the repo".
- `docs/experiments/m15-coverage-analysis.md` (COV1): sections 1, 3 and 4 (W1-W11 list,
  dependencies and decisions).
- Labels: `M:` = measured value reported in the cited document (rendered from run JSON where
  stated); `D:` = declared design/proposal/unit-only or static code check without a
  population/capability run; `X:` = floor/ceiling/saturated cell; `<0.2:` = difference below
  the 0.2 practical threshold = inconclusive. Shared-host/parallel CPU and RSS are
  **non-citable** in every source; `state_bytes` is structural. All marked ceilings,
  privileged diagnostics and copy probes are evaluator-side only and never agent arms.
- Existing results, hypotheses and thresholds are unchanged; `test` was never used and no new
  test block or manifest was added in this round.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: update the GAP1 matrix classes/evidence and the COV1 work list with the four new results (S0, CTX2, W8, W9), record what S0 shows about the I1e 2D adapter, list remaining class C gaps with the smallest resolving test and decision, and state the W1-W11 state/dependencies. Cost is documentation only; no new run. |
| 1 | Claim and limits: supports only an evidence/classification update over existing `val`/stub/unit results; not a new empirical result, architecture selection, implementation recommendation, M2-0 acceptance or `test` verdict. |
| 2 | Shortcuts and leakage: no new data. Each cited source is checked for oracle/separation statements: S0 whitelist/spy/RNG isolation and `test` refusal; CTX2 marked copy-only `diag_old_context` and old truth diagnostics; W8 marked privileged ceiling and identical stream hashes; W9 marked cleanup/capacity/ceiling copies with identical experience streams. |
| 3 | Controls: strong simple controls are reported per source (S0 deterministic/save/brain-swap stub checks; CTX2 `A_minimal`, `C_overwrite`, `B_fresh`, `steady`; W8 `overwrite`/`window`/`belief`/`context`/`minimal`, fresh twins, marked ceiling; W9 `overwrite`/`context`/`latent`, matched fresh twin, marked ceiling and copy probes). Weak or saturated controls are not treated as evidence. |
| 4 | Discriminating difficulty: floor/ceiling strata and `<0.2` differences are marked explicitly in every row; CTX2 change has 3 floor/9 ceiling/18 other, W8 has 19 floor/5 other/0 ceiling, W9 val world 1 fresh saturated (1.0), S0 stubs make no capability claim. No architecture conclusion is drawn from saturated cells. |
| 5 | Fair comparison: same-world/seed/stream/budget assertions and separate fields are cited per source; experiences/own/delivered/updates/replays/predictions/CPU/state/memory are kept apart; shared-host timings remain non-citable. |
| 6 | Generalization: S0 is an integrity harness on 3 `val` worlds x 3 seeds with 32 ticks and stub brains; CTX2 is frozen CAL7 `partial` 10 worlds x 3 seeds; W8 is 8 worlds x 3 seeds on one noisy sparse stream; W9 is 3 worlds x seed 0 on one unrelated changed-8 family. No cross-family generalization is claimed. |
| 7 | Outcomes and uncertainty: all cited documents carry per-world-seed rows and per-seed medians/ranges (or per-world/seed manifests); small samples, 0.125 task granularity and wide ranges are kept; no median-only superiority claim. |
| 8 | Lifelong residents and cost: one uninterrupted resident per arm/life where stated; state/model bytes, evictions, replays and CPU are reported separately; S0 state ~27.9 KB per stub snapshot, CTX2/W8/W9 state/model growth cited; no Wyse proof. |
| 9 | Next experiment: only the smallest resolving studies already named in GAP1/COV1 are repeated with their positive/negative decisions; no new mechanism, no broad tuning, no `test`, and no automatic next wave. |

## 1. GAP1 gaps touched by S0/CTX2/W8/W9: old class -> new class and evidence

GAP1 contains no class A rows. Touched rows below keep the GAP1 class where the new evidence
is negative/inconclusive/tradeoff or a harness-only result; no class change is claimed without
an acceptance-level discriminating result. Classes: A blocks mini-lab design; B verifiable in
mini-lab; C blocks architecture choice before M2; D deferrable; E sufficiently verified.

| Capability (GAP1 class) -> new class | Evidence (source, section; M/D; X/`<0.2`) | Limit / why class holds |
|---|---|---|
| Adaptation and rule change (C) -> **C** | `M:` CTX2 "Pooled condition rates": change `A_minimal` 12/120=0.100, `E_early_context` 40/120=0.333, `a_first_contradiction` 47/120=0.392, `c_no_log_context` 40/120=0.333, `C_overwrite` 18/120=0.150, `B_fresh` 72/120=0.600. "Paired effects": change `a-A`, `E-A`, `c-A` median **+0.250** [min..max -0.500..1.000], `a-E` 0.000, `c` identical to `E` in all 60 rows; `a/E/c - fresh` 0.000. "Fresh-rate strata": change floor n=3 diff 0.000, ceiling n=9 `a-A` +1.000/`E-A` +0.250, other n=18 `a-A`/`E-A`/`c-A` +0.250. Steady `E/c-A` 0.000, `E/c-fresh` +0.188 `<0.2:`, `a-fresh` +0.125 `<0.2:`. | `X:` 3 floor/9 ceiling change rows flagged inconclusive; early arms lose retention (-0.250 vs A) and show steady switches; CTX2 D5 rejects promotion (negative/tradeoff). GAP1's trained-GRU frozen/reset/plastic E4 + probabilistic-reward test (W7) was not run. |
| Retention, interference, consolidation (C) -> **C** | `M:` CTX2 "Retention and memory checks": change `old_loss_main` C 0.500, E/a/c 0.625; `probe_loss_main` C 0.306, E/a/c 0.588..0.598; E `comp_growth` 30/30 both scenarios (log 286..292 vs A 0), a/c/C 0/30; `state_bytes` ratios C 0.982, E 1.647, a 1.372, c 1.523; `c` removes E log at 41110 vs 44390 (change) / 36298 vs 39008 (steady). "Old-context diagnostic": change probe gain median **+0.239** [0.000..0.907] `>=0.2`, old-task gain median **0.000** [0.000..1.000]; seed 2 old task +0.250/probe +0.296; steady both 0.000. W8 "What the run shows": `return_unseen_accuracy` medians minimal 0.406, context 0.391, belief 0.422, overwrite 0.469, window 0.516, ceiling 1.000; paired vs overwrite -0.031/-0.094/-0.047/+0.047, vs window -0.094/-0.109/-0.062, all `<0.2:`; steady `current_knowledge_loss` median 0.000 (max 0.062..0.125). | `X:` CTX2 `diag_old_context`/diagnostic ceiling are marked privileged copies; all active arms fail change own-pre-B retention (A also loses); W8 strata floor 19/other 5/ceiling 0 and no arm reaches +0.2 primary gain (negative/inconclusive); consolidation/latent claims still deferred. |
| Robustness: noise, ambiguity, contradiction (C) -> **C** | `M:` CTX2 "What the run shows" D4: steady false prediction-change counters 0 for every arm/seed, but model context switches occur for E/c (return seed 2 median 1.0; B-phase conflict/context 1.0 seed 2) and a (return switches 0.5/1.0 seeds 0/2; creates 0.5 seed 2) vs A/C 0; steady solved diffs 0.000. W8 "Calibration and results": `val` stream noise=0.2, sporadic contradictions=2 per phase, changed=2/8, phase_length=48 selected on `train` (overwrite steady medians 0.375/0.359/0.453 for 24/32/48, selected 48); 24 world-seed lives, fresh strata floor 19/other 5/ceiling 0; primary paired diffs all `<0.2:`. | `X:` W8 floor-dominated (19/24 floor), no ceiling fresh stratum, `early_auc` paired diffs vs overwrite within [-0.117,+0.031] `<0.2`; 8x3 small; no arm reaches +0.2; result is negative/inconclusive, not proof of robustness. |
| Generalization: new families, limited observability, 2D (C) -> **C** | `M:` S0 "Recorded `val` integrity run": `rows=18`, `deterministic_rows=18`, `save_restore_rows=18`, `brain_swap_rows=18`, `all_integrity_rows=true`, `test_refusal_api=true`; `loop1_actions=6`, `loop1_patch_cells=25`, `existing_item_bits=8`, `existing_ops=8`, lower bound 70.1 bits, `injective_8bit_mapping_possible=false`, `thin_adapter_feasible=false`. `D:` S0 "I1e adapter mapping check and variants" lists V1-V4 costs (section 2). | `M:` only stub brains (`random`, `reactive`), 32 ticks, 3 worlds x 3 seeds; no S1/S2 capability test, no new-family difficulty calibration, no wall-follower/explicit-map/tabular-Q controls, no below-ceiling held-out setting frozen; `test` untouched. |
| Exploration under partial observability (C) -> **C** | `M:` S0 world/contract tests each of six flags (`partial_view`, `two_needs`, `exploration`, `delayed_consequence`, `availability_change`, `midlife_change`) one at a time with whitelisted observation; 18/18 deterministic/save/swap rows; `own_exp=32`, `delivered=32`, `updates=0`, `replays=0`, `predictions=0`, `decisions=32` per row. | `D:` no capability run, no `own_info_actions>0` before need, no causal info-action control, no matched pre-need probe-rate control, no delivered=False endpoint (still GAP1 C, W5). |
| Homeostatic motivation and decision making (B) -> **B** | `M:` S0 "Contract and minimal world": two needs (`NEED_MAX=64`, initial 40,40, decay 1/tick, refill +16 capped), two-need flag wired and tested; no score on needs. | `D:` no weighted_plan/SF arm comparison, no multi-need conflict/physiological consequence run; B remains mini-lab-verifiable, no new claim. |
| Integrated resident (I0-I1e, CAL6/7, NT1-NT3, RET1/2) (C) -> **C** | `M:` S0 adapter check: existing I1e default `LatentModel`+`I0Agent`+`GapVoiAcquirer`+`LearnedVoiAgent` assumes 8-bit `Item`/8 ops/probe schema; 2D patch lower bound 70.1 bits -> no thin no-loss adapter (`thin_adapter_feasible=false`). CTX2 D5: a/E/c gain +0.250 median on `other` but fail retention/steady; E rejected on component growth 30/30; a/c pass memory (ratios 1.372/1.523, comp growth 0/30) but fail retention/steady; no variant passes all constraints; no default promotion. W8 negative primary `<0.2`. W9 `inconclusive_fresh_saturation` with negative-transfer cleanup lift 0.25-1.0. | `M:` no component ablation shows a promotable default component on a below-ceiling 2D resident; S0 has no candidate run; W9 val world 1 saturated; S0/W8/W9 dirty `val` screens; no M2 claim. |
| Long-term and continual plasticity (C) -> **C** | `M:` W9 "Results on `val`": 3 worlds (seed 0) x lengths 1000/4000/10000 x variants context/overwrite/latent, frozen budget 32; train calibration means at budgets 8/16/24/32/48/64 = .0625/.09375/.40625/.5625/1.0/1.0, selected 32 (train world 3 fresh 1.0 saturation recorded); val fresh at 32 worlds 0/1/2 = .375/1.0/.75 -> world 1 fresh saturation failed (1.0>=0.8) -> registered decision **`inconclusive_fresh_saturation`**; median fresh@B .75 [.375..1], main@B 0 [0..0.125], gap .75 [.375..1], deficit >=.25 in all 3 worlds/variants; `plasticity_loss` 0/3 every variant; cleanup copy lift .25-1.0 (`negative_transfer` 3/3), conflict .625-.750; capacity lift 0 (`capacity_unavailable` 0/3); `ext_gap` overwrite/latent 1.0; old-A `ret_loss_life` median 0.25-0.75; model bytes grow context 38849/133157/301914, overwrite 13119/22369/22385, latent 13482/50054/80455; evictions 0 probes, life max 2 (latent w0 10000); CPU shared-host non-citable. | `X:` val world 1 fresh 1.0 saturated; only 3 worlds x seed 0; fresh spread .375-1.0 and gap .25-1.0; registered decision inconclusive, so no stability or #21 closure claim; cleanup/capacity/ceiling are marked privileged copies. |
| Continuity of life: save/resume (B) -> **B** | `M:` S0 "Recorded `val` integrity run": `save_restore_rows=18`, `brain_swap_rows=18`, `deterministic_rows=18`; world/body/brain/evaluator separate versioned snapshots, checksummed atomic save with `.prev` fallback and version refusal tested; state ~27,926-28,011 B per snapshot row. | `M/D:` only stub resident and 32-tick life; no all-component I1e/I1d integrated save/resume or new schema migration; brain swap is extra (GAP1 B, not required for single-resident mini-lab); `test` untouched. |
| State migration and schema/versioning (B) -> **B** | `M:` S0 contract tests versioned snapshots and refusal of incompatible versions/checksums; `test` refused by world/evaluate/CLI. | `D:` no realistic next schema/action-set migration, no multi-version chain or learned-weight/plan migration; GAP1 says deferrable until a second schema change; remains B. |
| Performance and resource boundedness (C) -> **C** | `M:` S0 per-row stub CPU 87.419..100.897 us/tick (shared container, **non-citable**), `state_bytes` 27,926..28,011, process-wide `peak_rss_kib=109812` (not per-resident); W9 model/state growth and CPU means 639-1689 us/tick (**non-citable**); CTX2/W8 CPU/RSS shared-host/parallel (**non-citable**). | `X:` no clean quiet-host baseline of current I1d/I1e (W1), no Wyse measurement; S0 stubs are not the integrated architecture; existing reference remains above 0.4 ms/tick target; class C unresolved. |
| Temporal credit assignment (B) -> **B** | `M:` S0 contract/tests include `delayed_consequence` toggle integrity and action-to-future-state determinism only; no online RL, no causal credit contrast. GAP1 row B/`Stream-X` feedforward negative kept. | `D:` GAP1 says B is No for planner/memory architecture and Yes only for an online-RL claim; no new evidence, deferred. |
| Autonomous information acquisition and VOI (C) -> **C** | `M:` S0 adapter probe: `GapVoiAcquirer` and `LearnedVoiAgent` expect 8-bit state/ops or E5a probe/cost schema; 2D observation lower bound 70.1 bits -> `injective_8bit_mapping_possible=false`, `thin_adapter_feasible=false`. CTX2 reports self-acquisition separately on copies (not mixed with matched comparisons); W8 uses delivered identical streams; W9 uses delivered pairs. | `D:` no `own_info_actions>0` before need, no `delivered_exp=0` endpoint, no causal control lowering out/info-action share >=0.2, no matched pre-need probe-rate control; W5 not run; remains C. |
| Experimental integrity (#45, splits, parity, reproducibility) (B) -> **B** | `M:` S0 adds `test` refusal by API and CLI (`test_refusal_api=true`), deterministic hashes, observation whitelist/spy tests and isolated RNG tests in `lab/tests/test_loop1_s0.py`; all 18 rows deterministic; CTX2/W8 report ordered stream SHA-256 equality and budget checks; W8 calibration `train` only; W9 `train` calibration and `val` only. | `D/M:` S0/W8/W9 runs recorded from dirty trees (`dirty: yes`; S0 commit unknown, W8/W9 base 9e3eb61) and shared hosts; #45 batch-vs-single parity mismatch, ledger trust limits and export check unresolved; no official test-based claim; remains B. |

Not touched by S0/CTX2/W8/W9 (classes unchanged from GAP1): basic learning E1/E2 (E; no new
run), skills/options/composition (C; W10 not done), planning/bounded search (B), causal
learning (D), individuality/private state (B), observation track (D), and the open issues
#11/#12/#13/#16/#18-#31/#32/#38-#41/#45/#82/#88-#92/#113 (COV1 section 6 dispositions remain).

## 2. What S0 actually showed about I1e adapter feasibility in 2D

### 2.1 Measured interface gap (`M:` loop1-s0.md "I1e adapter mapping check and variants")

- Existing interfaces probed from the same run JSON: `I0Agent.decide(item, goal)` over 8-bit
  `Item` and 8 ops (`existing_item_bits=8`, `existing_ops=8`); `LatentModel.observe(item, op,
  result)` exact discrete 8-bit transition; `GapVoiAcquirer.choose(state)` over 8-bit
  state/ops; `LearnedVoiAgent.act(observation)` on the E5a VOI probe/cost schema.
- The 2D resident contract has a 25-cell local patch over 5 cell codes plus two need levels
  (`NEED_MAX=64`); the measured lower bound is `25*log2(5)+2*log2(65)=70.1` bits versus 8
  bits for an existing item. The 2D action set has 6 spatial/special actions, goals are
  dynamic (need-dependent) rather than a given goal item, and partial observability requires
  spatial map/availability belief over time.
- Result: an injective mapping to the existing 8-bit `Item` is impossible and a thin no-loss
  adapter does not exist (`injective_8bit_mapping_possible=false`,
  `thin_adapter_feasible=false`). The S0 run therefore did not fork or rewrite the existing
  algorithms.
- Integrity side (`M:` "Recorded `val` integrity run"): 18/18 rows (3 worlds x seeds 0,1,2 x
  two stub brains) deterministic, save/restore-preserving and brain-swap-preserving; whitelist
  observation (`version`, `sensor_patch`, `own_needs`, `last_outcome`, `done`) passed spy and
  hidden-truth-outside-patch equality tests; evaluator separated; `test` refused by API and
  CLI. Row counters: `own_exp=32`, `delivered=32`, `updates=0`, `replays=0`, `predictions=0`,
  `decisions=32`, `state_bytes` 27,926..28,011, CPU 87.419..100.897 us/tick and process
  `peak_rss_kib=109812` (**non-citable**, shared container).

### 2.2 Variants, cost and risk (from S0; none implemented, no choice made here)

| Variant | What it is (`D:` S0 "I1e adapter mapping check and variants") | Cost | Risk/limit |
|---|---|---|---|
| V1 | Lossy observation/action wrapper around `I0Agent`/`LatentModel`, encoding only a small item proxy (current-cell code plus need bucket) | ~150-250 LOC; cheapest | Discards patch/need/availability information, violates no-loss mapping; valid only as a marked ablation/control, not as the S2 candidate |
| V2 | Generalise the existing 8-bit runtime (`skill_i0`, `skill_thinking`, `skill_latent_life`) to variable-size spatial state/actions | ~300-600+ LOC | Shared-runtime edits/fork risk; breaks no-parallel-algorithm/no-shared-runtime-change-without-coordinator rule; needs coordinator/owner approval and regression reruns |
| V3 | Reuse only memory/VOI primitives on an abstraction stream plus a new spatial controller/planner | ~400+ LOC new mechanism | Outside S0 and not justified without a registered hypothesis; risks duplicating planning algorithms |
| V4 | Defer the I1e candidate (S0 finding and `loop1-design.md` 4.1 defer instead of building a parallel mechanism) | Zero code now | S1 may calibrate simple controls/ceiling on the frozen 2D harness after owner acceptance; candidate decision waits owner's choice among V1-V3 |

S0's own "Research validity (after)" records a positive integrity check and a negative adapter
check, and says the next step is an owner decision on V4/S1 control calibration. This update
does not pick among V1-V4 and does not recommend implementation.

### 2.3 What S0 does NOT show

- No capability score, floor/ceiling calibration or architecture ranking: only two memoryless
  stub brains (`RandomBrain`, `ReactiveBrain`, `updates=replays=predictions=0`) on 32-tick
  lives, 3 `val` worlds x 3 seeds; no S1/S2 resident comparison.
- No wall-follower, explicit-map planner, tabular-Q or marked-ceiling capability run; no
  evidence that the 2D family is discriminating or below ceiling for any candidate.
- No evidence that V1-V3 work, preserve capability or meet cost; V1 is declared lossy by the
  measured 70.1-bit lower bound; V2-V4 are cost/risk declarations, not measured outcomes.
- No citable CPU/RSS/H4 or Wyse claim (shared container; process-wide RSS; stub only), no
  `test` result, no M2-0 readiness and no generalization beyond the tested contract.
- No learning, retention, adaptation, exploration or composition claim from S0; the later
  CTX2/W8/W9 results are on existing 8-bit/CAL7 families, not the 2D world.

## 3. Gaps remaining class C, smallest resolving study and decision changed

All C rows from GAP1 remain C after this update. The smallest study and the decision it
changes are repeated/updated from GAP1 and COV1; each is a proposal for owner registration,
not an automatic run. Differences `<0.2` are inconclusive and floor/ceiling cells do not
decide.

| C gap | Smallest currently resolving study | Decision changed by positive / negative result |
|---|---|---|
| Adaptation and rule change | W7: pre-registered E4/LAB-008 context-dependent rule plus probabilistic reward (e.g. 2 rules p=0.8), trained-GRU frozen/reset/plastic and scripted controls, same streams/seeds/budgets, per-seed rows | Positive `>=0.2` separation selects plastic/contextual arm as adaptation candidate; negative keeps simple win-stay/lose-shift and records trained-GRU/contextual claim unsupported. CTX2 negative/tradeoff does not replace W7. |
| Retention, interference, consolidation | W8 follow-up on a calibrated below-ceiling stream (or W6 reuse): fewer repeats, overlapping contexts, noise/sporadic contradictions, unseen/rare probes, arms minimal/overwrite/window/belief/context/latent, one primary endpoint fixed before run; train must select a non-saturated setting (W8's fresh strata were floor 19/other 5/ceiling 0) | Positive `>=0.2` primary gain over both overwrite and window with steady current-knowledge loss `<=0.1` and non-saturated strata -> keep winning mechanism; negative (no `>=0.2` or loss `>0.1`) -> keep simple window/overwrite, drop extra mechanism claims; floor/ceiling -> inconclusive, raise difficulty once on `train` or record stop. |
| Robustness: noise, ambiguity, contradiction | Same W8-style harder non-floor stream with unseen/rare contradictions and belief/context/latent vs overwrite/window, one primary endpoint and steady false-change guard; W8's current `val` stream had noise 0.2, sporadic 2, fresh floor 19/other 5 | Positive `>=0.2` primary gain with current-loss `<=0.1` and no steady false-change excess -> keep belief/context/latent candidate; negative -> keep simple window/overwrite, record negative; saturation/floor -> inconclusive, no architecture verdict. |
| Generalization: new families, limited observability, 2D | W3 (LOOP1 S1) control/toggle calibration after owner accepts S0 and picks adapter scope: random/reactive/wall-follower/explicit-map/tabular-Q and marked ceiling on held-out new 2D layouts/schedules, one-factor toggles, large jumps | Positive: frozen setting has strongest simple control `<0.8`, ceiling `>=0.8` and `>=0.2` over random, one-toggle variants give distinct failure patterns -> freeze for W4; negative after one difficulty change -> stop/re-scope, no candidate architecture conclusion. |
| Exploration under partial observability | W5: richer geometry/information actions on the frozen W3 family with `delivered_exp=0`, `own_info_actions>0` before need, causal control lowering `out`/info-action share `>=0.2`, matched pre-need probe-rate control | Positive: `out`/target-information action `>=0.2` over named ablation and causal drop `>=0.2` with the matched probe control -> keep/strengthen acquirer; negative -> record negative, drop free-acquisition benefit claim and simplify default. |
| Skills, options and composition | W10: standalone pre-registered stage-6 study on existing CAL7/partial or registered below-ceiling family (fresh `<1`, below ceiling, ungated macros unsafe or only one skill changes): active skills vs matched extra experiences (`minimal_extra`) plus fresh/scratch/given controls, same stream/budget | Positive `>=0.2` active-skill gain over matched extra experiences and controls -> keep/integrate selective skills; negative -> drop the skill layer from default and record negative. |
| Integrated resident (I0-I1e, CAL6/7, NT1-NT3, RET1/2) | W4 (LOOP1 S2) after W3: one existing candidate (subject to owner's S0 adapter choice) vs strongest simple control(s), random, fresh twin and marked ceiling on frozen 2D family, plus one-component ablations of `LatentModel`/`I0Agent`/`GapVoiAcquirer`/`LearnedVoiAgent`, matched streams/budgets; CTX2 supplies existing-interface ablation evidence only | Positive: candidate normalized `>=0.8` and `>=0.2` over strongest simple control with valid cost, and components whose ablation causes `>=0.2` loss are kept -> keep candidate/proceed W6; negative/inconclusive after one change -> freeze minimal, name failing representation/mechanism, require new mechanism or owner re-scope; no M2 claim. |
| Long-term and continual plasticity | W9 follow-up: first train-only recalibration of new-task budget/task so every `train` world fresh is `<0.8` (W9 selected 32 with train world 3 fresh 1.0, then val world 1 fresh 1.0), then the same 3+ world val screen with overwrite/context/latent, matched fresh twin and copy probes; no 100k/1M without a new question | Positive (fresh below 0.8, median gap `<0.2`, speed ratio `<=1.25`, life retention loss `<0.2`) -> keep minimal/no mitigation and close #21 for this scope; negative (gap `>=0.2`/ratio `>1.25`/loss `>=0.2`) -> justify/specify #21 intervention before architecture selection; saturation -> inconclusive, fix train calibration only. |
| Performance and resource boundedness | W1: clean quiet-host run alone of current I1d and I1e minimal, per-seed CPU mean/p95/p99, RSS, state, save/restore, 10k-tick life and world cost; then W11 final candidate package and owner Wyse run when available | Positive mean `<=0.4 ms/tick` per resident with simulation not waiting and practical RSS/state bounds -> keep current components/reference; negative -> profile/drop expensive components or record budget gap, do not claim Wyse compliance; shared-host timing never decides. |
| Autonomous information acquisition and VOI | W5 (same frozen family as W4) with primary endpoint `out`/information-action share `>=0.2` over named ablation, causal drop `>=0.2`, `own_info_actions>0` before need and matched pre-need probe-rate control; delivered-history/repeat controls | Positive -> keep/strengthen `GapVoi`/`LearnedVoi`/acquirer candidate; negative -> record negative, drop free-acquisition/VOI benefit claim and simplify default to delivered-history/simple controls. |

No new class A row exists; class B/D/E rows are handled in section 4/limitations and COV1
section 5 dispositions remain unchanged.

## 4. W1-W11 state, done/queued, dependencies and CTX2 ablations

| ID | State | Evidence/next step | Dependencies/reuse |
|---|---|---|---|
| W1 | **Queued** | Clean quiet-host baseline of current I1d and I1e minimal: CPU mean/p95/p99, RSS, state, save/restore, 10k-tick life and world cost; must run alone without our competing jobs; S0/W9 timings are non-citable | Independent; feeds W4 budget guidance and W11 final cost |
| W2 | **Done (S0)** | Positive integrity (18/18 deterministic/save/swap, whitelist/spy, RNG isolation, `test` refusal API+CLI); negative adapter (`thin_adapter_feasible=false`, 70.1-bit lower bound vs 8-bit item); no capability claim. Owner must accept V1-V4/V4 scope before W3 | Feeds W3; its brain-swap/versioned snapshot work covers optional B items; no new 2D capability result |
| W3 | **Queued** | LOOP1 S1 control/toggle calibration on held-out 2D layouts/schedules; random/reactive/wall-follower/explicit-map/tabular-Q + marked ceiling; one-factor toggles; must freeze setting with strongest simple control `<0.8` and ceiling `>=0.8`/`>=0.2` over random | Depends on W2 + owner acceptance; feeds W4/W5 |
| W4 | **Queued** | LOOP1 S2 candidate vs strongest simple controls/random/ceiling/fresh twin on frozen W3 family + one-component ablations of `LatentModel`/`I0Agent`/`GapVoiAcquirer`/`LearnedVoiAgent`; CTX2 ablation results on existing partial family are input but do not replace these | Depends on W3 and W1 budget; feeds W6 and W11 |
| W5 | **Queued** | Exploration/self-acquisition endpoint on same frozen family (`delivered_exp=0`, `own_info_actions>0` before need, causal drop `>=0.2`, matched pre-need probe-rate control, delivered-history/repeat controls) | Depends on W2/W3; can share W4 frozen setting/harness |
| W6 | **Queued** | LOOP1 S3 2D life A->B->A availability/rule change + steady, checkpoints 0/1k/10k/100k where feasible, fresh twin, retention loss `<=0.1`, recovery `<=8` experiments, further learning `<=1.25x` fresh, stream/hash checks; reuse W8/W9 protocols | Depends on W4 positive; W8/W9 negative/saturation do not unblock it; feeds W11 |
| W7 | **Queued** | Standalone pre-registered E4/LAB-008 trained-GRU frozen/reset/plastic + probabilistic reward/context rule vs scripted/strong controls | Independent of LOOP1; exact-existing E4 code; no new mechanism by default |
| W8 | **Done (negative/inconclusive on one stream)** | Frozen phase 48 (train selected 24/32/48 = 0.375/0.359/0.453), `val` 8 worlds x 3 seeds x 2 scenarios x 6 arms, 288 rows passed stream hash; fresh strata floor 19/other 5/ceiling 0; no arm `>=0.2` primary gain vs overwrite/window; paired diffs -0.109..+0.047 `<0.2`; steady current loss 0.000 (max 0.125). D5: keep simple window/overwrite, drop extra mechanism claims on this benchmark | Independent protocol; W6 may reuse; a harder non-floor stream is a new owner-approved question, not an automatic run |
| W9 | **Done (inconclusive, saturation + negative-transfer signal)** | Train calibration selected budget 32 (fresh means .0625/.09375/.40625/.5625/1.0/1.0 at 8..64; train world 3 saturated 1.0); val worlds 0/1/2 fresh .375/1.0/.75 -> registered `inconclusive_fresh_saturation`; deficit `>=.25` in all worlds/variants; cleanup copy lift .25-1.0, capacity lift 0, plasticity flags 0/3; old-A loss and model bytes grow; 3 worlds x seed 0 | Independent protocol; W6 may reuse; next is train-only recalibration before any val rerun; no #21 closure claim |
| W10 | **Queued** | Standalone pre-registered skills/composition study on existing CAL7/partial or registered below-ceiling family: active skills vs matched `minimal_extra`, fresh/scratch/given controls, same stream/budget | Independent of LOOP1; contributes to #25 and skills C |
| W11 | **Queued** | LOOP1 S4 cost/continuity/M2 evidence package: quiet-host candidate cost P1-P6-style per-seed table, save/restore (brain swap only if retained), manifest command/image/commit+dirty/seeds/JSON hash, owner Wyse run when available | Depends on W4, W6 and W1; M2-0 decision only after all C items W4-W10 resolved and owner accepts; shared-host timing never proof |
| CTX2 (ablation input, not a W ID) | **Done (negative/tradeoff ablations)** | Frozen CAL7 `partial`, fixed NT4 main checkpoint 64, 10 worlds x 3 seeds x 2 scenarios; arms A/B/C/E/a/c plus marked diagnostics; a/E/c gain median +0.250 on change `other` (n=18) but no variant beats fresh (0.000) and all active arms fail change retention; E fails component growth 30/30, a/c bounded memory but fail retention/steady switches; old-context copy probe gain +0.239 median vs old-task gain 0.000. D5: reject promotion, keep minimal default, no automatic next wave, `test` untouched | Supplies component/mechanism ablation evidence for W4/W6 on the existing family; does not substitute for per-component ablations in the 2D W4 candidate or for W8/W9 hard tests; no default-runtime change |

Dependency summary:

```text
W1 (quiet baseline) --+--> W4 budget context --> W11
                      +--> W11
W2 (S0 done, harness + negative adapter) + owner choice --> W3 --> W4 --> W6 --> W11
                                                           \--> W5 (shares W4 setting)
W8 (done negative, one floor-dominated stream) --reuse--> W6/W4 protocol only
W9 (done inconclusive saturation; train recalibration next) --reuse--> W6/W4 protocol only
W7, W10 independent; CTX2 (done ablations) --> W4/W6 input only
all C items (W4-W10) resolved + W11 evidence --> owner architecture/M2-0 decision
```

No W item is started or authorized by this update; W2/W8/W9/CTX2 are recorded as screening
results, not official citable registrations.

## 5. Reporting discipline in the cited runs (experiences, replays/updates, CPU, memory)

| Source | Per-seed rows | Experiences / delivered / updates / replays (separate) | CPU / memory / state (all non-citable unless structural) |
|---|---|---|---|
| S0 (`loop1-s0.md` "Recorded `val` integrity run") | 18 rows (3 worlds x 3 seeds x 2 stubs) plus per-seed median/min/max table | `own_exp=32`, `delivered=32`, `updates=0`, `replays=0`, `predictions=0`, `decisions=32` per row | CPU 87.419..100.897 us/tick, state_bytes 27,926..28,011 (structural), process `peak_rss_kib=109812`; shared host, non-citable |
| CTX2 (`i1-ctx2.md` "Results on `val`" and per-seed rows) | 60 world-seed rows x arms/diagnostics (raw rows in manifest; per-seed medians/ranges in doc) | All arms: `own == experiences`, `delivered == 0`, `replays == 0`, `evictions == 0`; updates 187-286, predictions 0/7474-9335 separately; self-acquisition separate copies | CPU 84k-688k us/row and `peak_rss` ~37072-37084 KiB; state bytes per arm 18332-45201 and memory components (contexts/pairs/log) separately; shared/parallel, non-citable |
| W8 (`i1-w8.md` "Per-seed medians/ranges" and mechanism/cost counters) | 24 world-seed lives x 2 scenarios x 6 arms = 288 rows in JSON/manifest; per-seed medians/ranges in doc | 96 experiences steady / 144 return for every arm; `delivered` equal, `own=0`; updates steady 28..68 minimal / 75..84 context / 43..50 window / 31..37 belief / 52..59 overwrite; return 49..76 / 107..123 / 48..67 / 37..44 / 67..80; replays 0 except context 32..94 steady and 68..171 return | State bytes steady minimal 18643, context 39090, window 13207, belief 11095, overwrite 10594; return minimal 21919, context 47699, window 13985, belief 11227, overwrite 10984, ceiling 4404 (structural); CPU ~0.2-2.0e6 us/row shared/`--jobs 2`, non-citable; evictions/decays/resets/rejections reported separately |
| W9 (`i1-w9.md` "Results on `val`" and manifest) | 27 per-world/per-seed rows (3 worlds x 3 variants x 3 lengths, seed 0) | Experiences, updates, replays (0), predictions, contexts/causes, evictions (life/probe) and conflict rate reported per row; all 32-pair/96-pair streams hash-matched to fresh twin | Model pickle bytes and state bytes per variant/length (context 38849/133157/301914, overwrite 13119/22369/22385, latent 13482/50054/80455), CPU interval mean/p99/max; shared/`--jobs 2`, non-citable |

No aggregate in this document replaces the per-seed rows; exact rows remain in the cited
documents/manifests.

## 6. Reliable limitations

- **Small samples and seed scope:** 3 seeds/3-10 worlds (S0 3x3; CTX2 10x3; W8 8x3; W9 only
  seed 0 on 3 worlds); deterministic stub brains in S0 repeat across seeds; task granularity
  is 0.125 (8 tasks) in W9; no >=10-seed final test block was run or registered.
- **Floor/ceiling dominance:** CTX2 change has ceiling 9/floor 3 of 30 and steady ceiling 4;
  W8 fresh strata are floor 19/other 5/ceiling 0; W9 train world 3 and val world 1 fresh are
  saturated (1.0), and marked diagnostic/oracle ceilings are 1.0 (not superiority evidence);
  all differences `<0.2` are inconclusive. S0 has no capability score/ceiling comparison.
- **No clean green local worker gate evidence:** cited worker runs are dirty/uncommitted
  (`dirty: yes`; S0 commit `unknown`, W8/W9 base `9e3eb61`, CTX2 base `9e3eb61`) and were
  executed from shared/parallel containers; they are screening/tradeoff evidence, not citable
  official results. No test was run or modified; existing thresholds/results/manifests are
  unchanged.
- **Timings under shared/parallel load are non-citable:** every CPU/RSS figure in S0, CTX2,
  W8 and W9 was measured with competing container load (`--jobs 2` or shared host); no clean
  quiet-host W1 or Wyse (H4) measurement exists. Only structural counters, state bytes and
  stream hashes are used as evidence.
- **Adapter and architecture risk:** the S0 adapter gap is real (`70.1` bits vs 8-bit item,
  `thin_adapter_feasible=false`); V1-V4 costs/risks are declared, not tested, and this update
  makes no architecture choice or recommendation. Any W4 candidate on the 2D family depends
  on an owner decision and W1/W3.
- **Memory and long-life growth:** CTX2 E grows a log in 30/30 rows; W9 model/state bytes
  grow with prior length; MEM2 remains mixed stabilization; no mitigation is implemented or
  selected.
- **Oracle/leakage boundary kept:** `diag_old_context`, `diag_remove_old_conflicting`,
  `diag_zero_old_knowledge`, `diag_diagnostic_model`, `diag_ceiling`, `TrueRules`, W9
  cleanup/capacity/ceiling copies and W8 ceiling are marked privileged evaluator-side
  diagnostics/copies only; no oracle or privileged field reaches a resident arm.

## Research validity (after, analysis round)

| # | Check against this update |
|---|---|
| 0-1 | No new empirical run; new knowledge is the updated evidence/class map and the S0 adapter/remaining-C/work-list synthesis. Claims are limited to existing `val`/stub/unit evidence; no architecture selection, implementation recommendation or M2-0 acceptance. |
| 2-3 | No new leakage or controls; each source's oracle/whitelist/stream-hash/refusal evidence is cited, marked diagnostics are copy-only, strong simple controls and `overwrite`/`window`/`fresh`/`steady` are kept, and weak/saturated cells are flagged. |
| 4-5 | Floor/ceiling and `<0.2` cases are marked per row (CTX2 3/9, W8 19/5/0, W9 saturation, S0 no score); I1e adapter gap and W1 cost gap are explicit; experiences/delivered/replays/updates/CPU/state are reported separately and shared-host timings are non-citable. |
| 6-8 | Scope is limited to the cited families/worlds/seeds and dirty screening runs; generalization, uncertainty and lifelong/cost limits are stated; no Wyse or clean final-architecture claim is made. |
| 9 | Next tests are the smallest W3/W4/W5/W6/W7/W8/W9/W10/W11 steps with positive/negative decisions, subject to owner approval; W2/W8/W9/CTX2 are recorded as done screens with their negative/tradeoff/inconclusive status; `test` stays untouched. |

## Test split

No `test` run, new test block, ledger row, result or manifest was created or modified for this
analysis. All cited `val`/stub/unit evidence is explicitly screening-only; existing thresholds,
hypotheses, results and `docs/experiments/test-ledger.tsv` are unchanged.
