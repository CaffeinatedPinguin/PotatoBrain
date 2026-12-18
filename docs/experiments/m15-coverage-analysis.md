# M1.5 coverage analysis after GAP1 and LOOP1 (COV1)

Date: 2026-12-18. Status: **documentation/analysis only** (spec cov1 v1); no implementation, no new
experiment, no new test block, no new dependency. All cited numbers are existing JSON-derived
manifests/screens from GAP1 and LOOP1; no new empirical result was produced. Existing results,
thresholds, commands and manifests are unchanged; `val` only, `test` untouched. This document does
not accept M2-0, select an architecture or authorize implementation. Decisions belong to the owner.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: one cross-check of every GAP1 gap against LOOP1 (what LOOP1 measures, controls or omits), a minimal ordered work list before architecture selection, explicit positive/negative decisions per proposed study and a disposition of B/D/E items. Cost is documentation only. |
| 1 | Claim and limits: supports only consistency/coverage of these two documents and a proposal list; it is not an empirical result, an architecture ranking, a new capability claim or a `test` verdict. A negative result in any future study listed here is a valid decision input. |
| 2 | Shortcuts and leakage: no new data or code. The audit flags where LOOP1's proof could be shortcut (no `own_info_actions`/causal control, no noisy contradiction stream, no active-skill vs matched-experience contrast) and where extra references could be misread as oracle (`best_with_same_history`). Oracle remains evaluator-only marked ceiling. |
| 3 | Controls: strong simple baselines required by GAP1 are named per work item (overwrite/window, explicit-map planner, reactive/greedy, wall-follower, scripted controls, tabular Q where relevant, matched fresh twin, marked ceiling); weak or missing controls are listed as gaps, not as negative results. |
| 4 | Discriminating difficulty: every proposed study must show strongest simple control below the 0.8 target and ceiling >=0.2 above random, and mark floor/ceiling and differences <0.2 inconclusive. One difficulty adjustment on `train`/`val` only. |
| 5 | Fair comparison: same world seed/start/actions/observations/budget; separate reporting of pre-life training (none by default), real experiences, delivered observations (`delivered_exp`), replays, updates, predictions, decisions, CPU, RSS and state bytes per seed. Existing shared-host timings are marked non-citable. |
| 6 | Generalization: held out seeds, parameter values, layouts/availability schedules and at least one new task configuration; no tuning on `test`; no cross-family claim from new seeds only. |
| 7 | Outcomes and uncertainty: per world-seed/model-seed rows, curves, failures/timeouts and `n/a` recovery; 3-seed `val` screening only; any final >=10-seed block requires owner registration and is never run in this round. |
| 8 | Lifelong residents and cost: one uninterrupted resident/body/brain, checkpoints on copies; separate world/body/brain snapshots only if retained; cost target <=0.4 ms/tick and Wyse 30-40/50 % shown only on quiet host/owner Wyse, never inferred from shared-host runs. |
| 9 | Next experiment: the owner decides whether to accept any item below; if accepted, W2 (integrity harness) and W1/W7/W8/W9/W10 (independent existing-interface/quiet cost baselines) can start first; no broad matrix. |

## 1. Coverage of GAP1 matrix rows by LOOP1

Status meanings: **C** = covered by LOOP1 design; **P** = partial (some measure/control exists, a
required GAP1 element is missing); **N** = not covered; **O** = explicitly omitted/non-goal or class
not requiring pre-selection work. GAP1 contains **no class A rows** (A-list is empty); its 20 rows
split into 1 E, 10 C, 7 B and 2 D. Classes in parentheses are GAP1 classes, not changed here.

| GAP1 capability (class) | LOOP1 status | What LOOP1 covers / what is missing | Pre-selection work |
|---|---|---|---|
| Basic learning E1/E2 (E) | O | LOOP1 has no supervised/RL GRU basic-learning run and states default pre-life training is none. GAP1 already defers capacity ladder to G-1; no E1/E2 repeat needed. | None (W-removed; only if a capacity claim is needed). |
| Adaptation and rule change (C) | P | LOOP1 has `midlife_change` A->B->A availability/rule change, `availability_change`, steady control and S3 recovery/retention. Missing GAP1's probabilistic-reward/context-dependent rule with trained GRU frozen/reset/plastic and scripted controls; LOOP1 candidate is I1e minimal, not trained GRU; `<0.2` and saturation rules are stated. | W7 (standalone E4 trained-GRU/context/probabilistic reward) + W6 (2D life change/adaptation). |
| Retention, interference, consolidation (C) | P | S3 measures retention loss <=0.1, A->B->A, checkpoints and fresh twin. Missing comparison of minimal/overwrite/window/belief/context arms on a harder/noisy sparse below-ceiling stream, the >=0.2 contextual-gain keep/drop decision, and consolidation/latent claims (still deferred). | W8 (RET1/RET2-style stream with arms) + W6 reuse; consolidation stays deferred. |
| Generalization: new families, limited observability, 2D (C) | C | LOOP1 is a structurally new 2D partial-view family with held-out layouts/schedules/new configuration, candidate vs same-architecture fresh/scratch, simple controls and marked ceiling. Condition: S1 must freeze a below-ceiling held-out setting (not just new seeds). | W3 -> W4 (new-family S2). |
| Exploration under partial observability (C) | P | `exploration` toggle (resource outside initial patch), `partial_view`, no scripted subgoals, random/reactive/wall-follower/explicit-map/tabular-Q/ceiling controls. Missing GAP1's matched pre-need probe-rate control, causal control lowering delivered/out share >=0.2, and explicit `own_info_actions>0` before need classification. | W5 (add counters/causal controls to LOOP1 S2). |
| Planning and bounded search (B) | P | LOOP1 uses explicit-map shortest-path planner as strong baseline and tries to reuse I0Agent via adapter; S4 cost. GAP1 B dynamic obstacles/stale plan/cancel-resume test is not included; B is not required before architecture choice. Adapter feasibility is a risk. | None standalone; planner only as control in W4; B follow-up deferred. |
| Homeostatic motivation and decision making (B) | P | LOOP1 has two competing needs, decay/refill, resource stock/recharge, `two_needs` toggle, delayed consequences; lacks GAP1 weighted_plan/SF arm comparison and SF default claim. B can be verified in mini-lab. | None extra; S1 `two_needs` toggle tests load-bearing and drops claim if <0.2. |
| Skills, options and composition (C) | N | LOOP1 mentions composition of learned consequences and a multi-step skill cost target, but has no skill acquisition/composition stage, no active-skills vs matched extra-experience control and no below-ceiling stage-6 family. | W10 (standalone skill/composition study on existing CAL7/partial or registered family). |
| Integrated resident (C) | P | S2-S4 one uninterrupted resident/body/brain, fresh same-architecture twin, controls, per-seed rows, marked ceiling and cost; memory_off/learning_off/frozen context. Missing one-component ablations of each I1e default component (LatentModel, I0Agent, GapVoiAcquirer, LearnedVoiAgent) and the keep/drop-per-component decision; stage-5/6/skill composition is in W10. | W4 (component ablations + keep/freeze decision) + W6 + W10. |
| Long-term and continual plasticity (C) | P | S3 checkpoints 0/1k/10k/100k "where feasible", further-learning <=1.25x fresh, retention loss <=0.1. Missing GAP1 pre-registered long-life run with fresh below 0.8 after new-task budget (10k+ ticks), comparison of overwrite/context/latent arms and the explicit rule "ratio >1.25 or loss >=0.2 -> justify #21, otherwise keep minimal/no mitigation"; S3 is gated on S2 positive. | W9 (standalone existing long-life interface) + W6 only for 2D life reuse. |
| Continuity of life: save/resume (B) | C | LOOP1 S0/S3/S4 includes save/restore continuity, state/action hash, separate world/body/brain snapshots and brain swap. GAP1 B says save/resume is not blocking the current single-resident mini-lab after whitelist coverage; brain swap/separate snapshots are beyond the named GAP1 gap (see section 3). | None standalone; minimal save/restore kept inside W2/W11; brain swap deferrable. |
| State migration and schema/versioning (B) | P | LOOP1 specifies versioned world/body/brain contract and explicit refusal if versions differ; no old-capability migration test. GAP1 B defers general migration until a second schema change/weight migration. | None before choice; migration test deferred. |
| Performance and resource boundedness (C) | P | S4 quiet-host cost/P1-P6 per-seed table and cost rejection; existing reference I1d is ~643 us/tick, above 0.4 ms target (non-citable), and LOOP1 candidate adapter may add cost. No clean quiet Ryzen baseline of I1d/minimal before S2 and no Wyse measurement yet. | W1 (clean quiet-host baseline, independent) + W11 (final candidate/package). |
| Temporal credit assignment (B) | O/P | LOOP1 has `delayed_consequence` and tabular-Q control, but no online-RL/GRU candidate. GAP1 says B is No for planner/memory architecture and Yes only for an online-RL claim. This LOOP1 element has no matching C gap. | None before choice (removed from minimum; optional only if online RL is activated). |
| Causal learning (D) | O | Not in LOOP1; GAP1 D says no work unless #20/#24 selected. | None (deferred). |
| Autonomous information acquisition and VOI (C) | P/N | LOOP1 has exploration toggle, `own_exp`/`delivered_exp` counters and includes GapVoiAcquirer/LearnedVoiAgent in candidate; missing `own_info_actions` before need, delivered_exp=0 endpoint, causal control lowering out/action share >=0.2 and matched pre-need probe-rate control; no visual-info-action VOI endpoint in 2D. | W5 (with W4 same frozen family). |
| Robustness: noise, ambiguity, contradiction (C) | N | Partial view/unknown cells is not observation noise, contradiction or ambiguity. LOOP1 has no noisy sensor, unseen/rare-change/contradiction probes, and no belief/context/latent vs window/overwrite arm comparison with primary endpoint. | W8 (existing RET1/RET2/change stream with noisy/sparse/contradictory probes and arms). |
| Individuality: private memory, RNG, learning state (B) | O | LOOP1 is one resident/body per world; no two-resident intervention/isolation test. GAP1 says No for single-resident mini-lab, Yes for multi-resident M2. | None before choice; defer to multi-resident M2. |
| Experimental integrity (#45, splits, parity, reproducibility) (B) | P | LOOP1 S0 requires determinism, leakage tests, `test` refusal API+CLI, state/hash and versioned contract; does not resolve batch-vs-single parity mismatch, ledger trust limits, dirty commits or export check. GAP1 B says No for val-only mini-lab; Yes before any official test-based claim/new test block. | None before choice; S0 refusal/leakage tests needed only if LOOP1 implementation is approved; #45 policy deferred. |
| Observation and analysis track (#82, #88-#92) (D) | O | LOOP1 references observation contract and resident/evaluator views only; no recorder/viewer/analyst/export/Gateway work. GAP1 D says observation does not block M1.5/M2-0. | None before choice. |

## 2. Gaps without coverage, coverage without gap, contradictions

### 2.1 Gaps without coverage (or only nominal coverage)

1. **Skills, options and composition (C)** — LOOP1 has no skill-learning/composition phase, no
   matched-extra-experience control and no below-ceiling stage-6 family. Only a cost target mentions
   "multi-step skill". Needs W10.
2. **Robustness: noise, ambiguity, contradiction (C)** — partial observability is not observation
   noise/contradiction; no unseen/rare-change probes, no contextual-mechanism arm comparison. Needs W8.
3. **Autonomous information acquisition/VOI (C)** and **exploration (C)** — LOOP1 lacks the GAP1
   causal control, matched pre-need probe-rate control, `own_info_actions>0` before need and
   delivered_exp=0 primary endpoint. Needs W5.
4. **Adaptation (C)** — LOOP1 lacks probabilistic reward/context-dependent rule and trained GRU
   frozen/reset/plastic arms; a 2D availability change does not separate credit/context learning from
   scripted controls. Needs W7.
5. **Retention (C)** — LOOP1 S3 lacks overwrite/window/belief/context arms, noisy/sparse stream and
   the >=0.2 contextual-gain keep/drop decision. Needs W8.
6. **Integrated resident (C)** — missing one-component ablation/keep-or-drop decision for each I1e
   default component; missing skill-composition check (W10). Needs W4/W6/W10.
7. **Long-term plasticity (C)** — missing below-0.8 fresh new-task budget at 10k+ ticks, arm
   comparison and explicit #21 justification rule; S3 depends on S2 positive. Needs W9.
8. **Performance (C)** — no clean quiet-host baseline of current I1d/minimal before candidate work
   and no Wyse evidence; current reference exceeds 0.4 ms/tick (non-citable). Needs W1/W11.

### 2.2 Coverage without a gap (LOOP1 elements not required by a class C gap)

- **Brain swap with fully separate world/body/brain snapshots (S0/S4)** — GAP1 continuity/save-resume
  is class B and requires only whitelist coverage/continuity/migration, not a new separate snapshot
  schema or brain-swap protocol. It adds engineering before capability evidence; defer unless the
  owner explicitly wants brain-swap evidence for M2. If kept, it must not fork the save logic.
- **`delayed_consequence` toggle and tabular-Q control as a pre-selection requirement** — they target
  temporal credit assignment (B, online-RL only). LOOP1 candidate is not online RL; keep only as an
  optional S1 difficulty control if needed to avoid saturation, not as a pre-selection gate.
- **`best_with_same_history` normalization reference (unlimited memory, evaluator-only)** — not in
  GAP1, not a marked oracle ceiling and its "same history" denominator is not fully specified.
  Either register its exact computation before any run or replace it with absolute/registered
  endpoints and the marked ceiling; it must never act as an agent or privileged source.
- **Full six-toggle matrix / separate homeostatic SF comparison** — LOOP1 already says one-factor
  only. `two_needs` (B) is tested by S1 and dropped if not load-bearing; weighted_plan/SF arm
  comparison is B and need not be added before choice. Do not run all toggles as a matrix.
- **Wall-follower/extra controls** — cheap and required by GAP1 as simple baseline in several rows;
  keep the strongest simple control per run, but no extra control earns a separate pre-selection
  study.

### 2.3 Contradictions and dissonances between GAP1 and LOOP1

1. **S4 readiness claim vs unresolved class C gaps.** LOOP1 S4 says positive integrity/swap/cost
   checks and owner acceptance make M2-0 readiness a decision for the owner. GAP1 class C also blocks
   skills/composition, robustness/noise-contradiction, adaptation probabilistic/trained-GRU,
   retention arm comparison and full acquisition causal controls; S0-S4 alone do not resolve them.
   S4 positive closes only LOOP1-family evidence, not all C gates; owner cannot treat it as M2-0
   readiness until W7-W10 (and W1/W5/W8/W9) also report.
2. **LOOP1 S2 candidate scope vs integrated-resident decision.** GAP1 requires any component with
   >=0.2 contribution to be kept and otherwise the minimal default frozen; LOOP1 S2 only compares
   the candidate to controls and names memory/learning-off ablations, not one ablation per default
   component. Add per-component ablations in W4.
3. **LOOP1 S3 order vs GAP1 long-term/retention tests.** LOOP1 gates S3 on S2 positive and uses
   "where feasible" checkpoints; GAP1 requires a pre-registered long-life/retention test with
   explicit arms and decisions even if a new 2D candidate fails S2. W8/W9 on existing interfaces
   must therefore be independent of W4 success, or the C gaps stay unresolved.
4. **Partial observability vs robustness.** LOOP1's unknown cells are not noisy/contradictory
   observations; GAP1 robustness C remains uncovered unless W8 is run. Treating partial view as
   noise robustness would be an unsupported claim.
5. **Save/resume and schema.** LOOP1 correctly says the existing `Resident(agent, env)` cannot be
   copied as one opaque object for brain swap, but GAP1 B does not require brain swap/migration
   before architecture selection. Keeping a second full snapshot schema in S0 risks new parallel
   machinery and extra pre-selection scope; minimal continuity can reuse existing save patterns.
6. **No new numbers claim.** LOOP1 quotes existing manifests and proposes thresholds; this COV1
   document adds no JSON/result and no new registered threshold. Any proposed threshold remains a
   proposal for owner registration before a run.

## 3. Minimal work before architecture selection (order, dependencies, decisions)

Only class C gaps and the LOOP1 elements necessary to resolve them are in the minimum; no class A
gap exists. Every proposed study has a positive/negative decision; all others are struck out in
section 5. Per-seed rows and separate own_exp/delivered_exp/replays/updates/predictions/decisions,
CPU mean/p95/p99, RSS and state bytes are mandatory reporting for every study; timings under shared
load are non-citable.

Order and dependencies:

```text
owner registration/decision (no implementation in this round)
  W1  clean quiet-host cost baseline (existing interfaces; run alone) --┐
  W7  adaptation E4 trained GRU/probabilistic reward (existing)         │ independent,
  W8  retention+robustness RET1 noisy/sparse stream (existing)          │ can start first
  W9  long-term plasticity existing long-life interface (existing)      │ under compute cap
  W10 skills/composition existing stage-6 family (existing)             │
  W2  LOOP1 S0 integrity harness (new family)                           │
       -> W3 LOOP1 S1 control/toggle calibration -----------------------┤
            -> W4 LOOP1 S2 candidate vs controls + component ablations ┤
            -> W5 LOOP1 S2 exploration/self-acquisition endpoint ------┤
                 (W5 can share W4 frozen setting/harness)
                 -> W6 LOOP1 S3 2D life adaptation/retention/plasticity ┤ (after W4 positive)
  W1 -> W4 (budget guidance) and W11 (final cost/package)
  W4 + W6 + W1 -> W11 LOOP1 S4 cost/continuity/evidence package
  all C items (W4-W10) resolved -> owner architecture/M2-0 decision
```

| ID | Minimal work (coverage) | Depends | Decision if positive / if negative |
|---|---|---|---|
| W1 | Clean quiet-host run of current I1d and I1e minimal: per-seed CPU mean/p95/p99, RSS, state, save/restore, 10k-tick life and world cost (Performance C). | None; must run alone without competing jobs (non-citable otherwise). | If positive (mean <=0.4 ms/tick per resident, simulation not waiting, practical RSS/state bounds) -> keep current components as the candidate baseline and record the reference; if negative (above target/budget) -> profile/drop expensive components or record the budget gap before integrating them, and do not claim Wyse compliance. |
| W2 | LOOP1 S0 integrity harness: world/body/brain contract, whitelist observation, determinism/world hash, `test` refusal API+CLI, leakage/same-public-behaviour tests, minimal save/restore continuity (no capability claim). | Owner acceptance; reuse existing seed/refusal/save patterns. | If positive (all integrity, leakage, refusal and continuity checks pass and no privileged field reaches the brain) -> freeze harness and permit W3; if negative (any leak, refusal, determinism or state mismatch) -> stop, fix harness, and allow no resident comparison or M2 claim. |
| W3 | LOOP1 S1 control/toggle calibration on `train`/`val`: random, reactive, wall-follower, explicit-map planner, tabular Q, marked ceiling; one-factor toggles; large difficulty jumps; held-out new layouts (Generalization C prerequisite). | W2. | If positive (at least one frozen setting has strongest simple control <0.8, ceiling >=0.8 and >=0.2 over random, one-toggle variants give distinct failure patterns) -> freeze setting for W4/W5; if negative (after one difficulty change controls saturate or ceiling cannot separate) -> record stop/re-scope and make no candidate architecture conclusion. |
| W4 | LOOP1 S2 candidate vs strongest simple control(s), random, marked ceiling and same-architecture fresh twin on the frozen new 2D partial family, plus one-component ablations of LatentModel/I0Agent/GapVoiAcquirer/LearnedVoiAgent and matched streams/budgets (Generalization C, Integrated resident C). | W3; W1 for budget context. | If positive (candidate reaches normalized >=0.8 and >=0.2 over strongest simple control on held-out tasks with valid cost; components whose ablation causes >=0.2 loss are kept, others dropped) -> keep candidate and proceed to W6; if negative/inconclusive (after one difficulty change) -> name the failing mechanism/representation gap, freeze minimal default, record negative/unresolved and require new mechanism/owner re-scope before M2. |
| W5 | LOOP1 S2 exploration/self-acquisition endpoint on the same frozen family: richer geometry/information actions, `delivered_exp=0`, `own_info_actions>0` before need, causal control lowering out/info-action share >=0.2, matched pre-need probe-rate control, delivered/repeat controls (Exploration C, Autonomous acquisition/VOI C). | W2/W3; can share W4 setting/harness. | If positive (`out`/target-information action >=0.2 over named ablation, causal drop >=0.2, own_info_actions>0 before need with matched pre-need probe rate) -> keep/strengthen GapVoi/LearnedVoi/acquirer in the candidate; if negative -> record negative, drop the free-acquisition/VOI benefit claim and simplify default to delivered-history/simple controls. |
| W6 | LOOP1 S3 2D life: uninterrupted resident A->B->A availability/rule change plus steady control, checkpoints 0/1k/10k/100k where feasible, fresh twin, retention loss <=0.1, recovery <=8 experiments, further-learning <=1.25x fresh, paired stream/hash checks (Adaptation/Retention/Long-term/Integrated C in new family). | W4 positive; reuse W8/W9 protocols to avoid duplicate tests. | If positive (retention loss <=0.1, simple change recovery <=8 experiments, further learning <=1.25x fresh, no leak/continuity failure) -> keep the closed-loop candidate for owner architecture review (only after all C items are resolved); if negative (any retention/adaptation/plasticity/continuity threshold fails) -> report the failing mechanism, do not recommend M2, and stop or target only that mechanism with owner approval. |
| W7 | Standalone pre-registered adaptation study on existing E4/LAB-008: context-dependent rule plus probabilistic reward (e.g. 2 rules p=0.8), trained GRU frozen/reset/plastic and scripted controls, same streams/seeds/budgets, per-seed rows (Adaptation C missing coverage). | Existing E4 code; independent of LOOP1. | If positive (>=0.2 separation selects the plastic/contextual arm over simple controls) -> keep that arm as an adaptation candidate for architecture review; if negative (no >=0.2 separation) -> keep simple win-stay/lose-shift as default and record the trained-GRU/contextual claim unsupported. |
| W8 | Standalone pre-registered retention+robustness study on existing RET1/RET2/change interface: harder/noisy sparse below-ceiling stream, fewer repeats/overlapping contexts, unseen/rare contradictions and probes, arms minimal/overwrite/window/belief/context/latent, one primary endpoint fixed before run (Retention C, Robustness C, latent part of #20). | Existing RET1/RET2 code; independent of LOOP1. | If positive (>=0.2 primary gain over window/overwrite with current-knowledge loss <=0.1) -> keep the winning contextual/belief/latent mechanism as candidate (and drop weaker ones); if negative (no >=0.2 gain or loss >0.1) -> keep simple window/overwrite, drop extra mechanism claims, and record negative/inconclusive if floor/ceiling. |
| W9 | Standalone pre-registered long-life plasticity study on existing LL/I0/LL2 interface: fresh below 0.8 after new-task budget, 10k+ ticks, overwrite/context/latent and current vs fresh twin, experiences to new task and retention, state growth/evictions (Long-term plasticity C). | Existing long-life code; independent of LOOP1. | If positive (no degradation: further-learning ratio <=1.25 and retention loss <0.2) -> keep minimal/no mitigation and close #21 for this scope; if negative (ratio >1.25 or loss >=0.2) -> justify and specify the #21 intervention before architecture selection rather than silently claiming stability. |
| W10 | Standalone pre-registered skills/composition study on existing CAL7/partial or registered below-ceiling family: fresh <1 and below ceiling, ungated macros unsafe or only one skill changes; active skills vs matched extra experiences (`minimal_extra`) plus fresh/scratch/given controls, same stream/budget (Skills C, contributes to #25). | Existing I1e/CAL7/skill code; independent of LOOP1. | If positive (>=0.2 active-skill gain over matched extra experiences and controls) -> keep/integrate selective skills as default candidate; if negative (no >=0.2 gain) -> drop the skill layer from default and record the negative result. |
| W11 | LOOP1 S4 cost/continuity/M2 evidence package: quiet-host candidate cost P1-P6-style per-seed table, save/restore (and brain swap only if owner retains it), manifest command/image/commit+dirty/seeds/JSON hash; owner Wyse run when available (Performance C final, continuity/evidence). | W4, W6, W1; M2-0 decision only after W4-W10 all C items resolved. | If positive (all integrity/cost checks pass on quiet host and within registered budgets; owner accepts evidence) -> submit the M2-0 readiness package to the owner, who decides; if negative (integrity/cost/Wyse budget fails) -> block the M2 proposal, fix or reject the tested architecture, and never use shared-host timing as proof. |

## 4. Risks and dependencies on existing code

- **Adapter gap:** existing I1e default (`LatentModel` + `I0Agent` + `GapVoiAcquirer` +
  `LearnedVoiAgent`) and planning assume 8-bit `Item`/`OPS` and known goal items
  (`lab/skill.py:18-53`, `lab/skill_thinking.py:50-205`). A spatial observation/action adapter may
  expose a real interface gap; do not fork algorithms or keep a parallel implementation — if it
  becomes a rewrite, stop and return the measured gap to the owner.
- **Save schema duplication:** `lab/skill_save.py:64-68` bundles agent and world in one `Resident`;
  LOOP1's separate world/body/brain snapshots require a new computed schema/whitelist. Reuse the
  checksum/atomic/version/refusal pattern; do not duplicate or edit existing save format/results.
  Brain swap/migration remains optional (section 2.2/5) and not a pre-selection dependency.
- **Shared/parallel host timing:** W1 must run alone; W7-W10 can run in parallel only within the
  owner's shared 12-core/31 GB budget (~1-2 processes/worker at normal load, max 4 if load <6 and
  RAM ample), single-threaded, separate output paths. Any timing under our own competing jobs is
  non-citable and cannot decide W1/W11.
- **Saturation/floor risk:** existing 3-seed/3-world screens are saturated or floored in many
  cells; LOOP1 S1 must prove discrimination before W4/W5, and W7-W10 must calibrate on `val`/`train`
  with one difficulty change only. Differences <0.2 are inconclusive, never support; deterministic
  controls can repeat across seeds — report model/world seeds separately.
- **Leakage/validity risk:** a spatial world can collapse to a visible-resource greedy policy or a
  hidden fixed schedule. W2's whitelist/same-public-behaviour tests, W3 one-factor toggles and W5
  causal/matched probe controls guard this. `best_with_same_history` must be specified or removed
  and must never become an oracle/agent; marked ceiling stays evaluator-only.
- **Unresolved memory/cost:** MEM2 round 2 is mixed stabilization (contexts at cap 4, pair table not
  reached); W9/W11 must report state growth and evictions per seed and must not infer Wyse fit from
  the development host. Existing I1d reference ~643 us/tick is above 0.4 ms/tick target
  (non-citable), so W1 may force dropping an expensive component before W4.
- **Ordering/decision risk:** W6/W11 depend on W4 positive; if W4 fails, 2D adaptation/retention/
  plasticity cannot be concluded from LOOP1, but W7-W10 still independently resolve their class C
  questions. W2 without owner approval would be implementation outside this analysis round; no new
  dependency, no `test` run, no registered threshold change is allowed.
- **Duplication risk:** W6 100k checkpoints could duplicate W9, and S3 retention could duplicate
  W8. Reuse the same protocols/arms and report once as the same study family; do not create
  parallel implementations of existing mechanisms.

## 5. Class B/D/E items not requiring work before architecture selection

- **B (deferred until mini-lab/M2 or conditional):** planning dynamic obstacles/stale-plan/
  cancel-resume (#12 LAB-009) — planner is used only as W4 strong control; homeostatic multi-need
  standalone SF/weighted_plan comparison — covered only by LOOP1 S1 `two_needs` toggle/claim drop;
  continuity/save-resume full whitelist and brain swap — keep minimal save pattern, defer swap;
  state migration framework — defer until a second schema/weight migration; temporal credit
  assignment — defer unless an online-RL architecture claim is activated (drop
  `delayed_consequence`/tabular-Q from the pre-selection gate); individuality cross-resident
  isolation — defer to multi-resident M2; #45 batch-vs-single parity/ledger/export policy — val-only
  mini-lab does not use a test block; apply only before an official test-based claim/new test block.
- **D (no work before selection):** causal learning carry/hidden-cause integration (#20/#24 only if
  selected), consolidation real-time/decay (#23), SF changed-structure default (#22), learned world
  models/imagination (#24/#26), alternatives to GRU/episodic memory (#19), capacity ladder G-1..G-4
  (#38-#41) unless a capacity claim is required, post-M1 real-world influences (#16),
  culture/cumulative innovation (#27), general heuristics (#30), Jev/Laya scorer (#31), observation
  analyst/live viewer/export/Gateway (#82/#88-#92), emergent cognitive styles (#113).
- **E:** basic E1/E2 already sufficiently verified at this scope; no new E1/E2 run and no capacity
  claim before G-1 (drop repeating E1 matrix, drop extra replay capacity claim).
- **Removed from the proposed-study list (no decision changed):** brain-swap-only study, save
  migration test, two-resident isolation study, temporal-credit/delayed-consequence study,
  observer/export studies, standalone basic-learning/capacity study and broad toggle matrix; each
  lacks a class A/C gap or a positive/negative decision that changes the architecture choice now.

## 6. Open issues from GAP1 — disposition

| Issue/group | Class | Disposition before architecture selection |
|---|---|---|
| #11 LAB-008 adaptation | C | W7 (trained-GRU/probabilistic/context) + W6 (2D change). |
| #13 LAB-010 final architecture evaluation | C | Requires all C items W4-W11 resolved plus owner decision; no final evaluation authorized here. |
| #32 M1.5 umbrella | C | W2-W6 + W10/W11 and standalone W7-W9 provide the missing evidence package. |
| #34 research planning | B/C | Checklist applied in this document; unresolved risks listed in section 4; no new audit beyond this analysis. |
| #25 E5/unknown object use | C | W5 (acquisition/VOI) + W10 (composition); no free-acquisition claim without >=0.2. |
| #20 memory rewriting/hidden causes | C/B | W8 latent/context/belief robustness + W9 long-term; hidden-cause integration deferred unless #20/#24 activated. |
| #21 lifelong plasticity preservation | D/C | W9 decides whether to justify #21; no mitigation implemented before W9. |
| #12 LAB-009 planning | B | Deferred; planner only as W4 control; dynamic obstacles/stale-plan not pre-selection. |
| #45 integrity/parity | B | Deferred for val-only mini-lab; S0 refusal/leakage tests if LOOP1 implementation starts; parity policy before test-based claim. |
| #38-#41 G-1..G-4 | D/C | Deferred; capacity ladder only if a capacity claim is needed (G-1 positive/negative decision already in GAP1). |
| #18 Stream-X/online RL | B/D | Feedforward negative kept; online recurrent/GRU only if online-RL architecture claim activated. |
| #16, #19, #22, #23, #24, #26, #27, #30, #31, #82/#88-#92, #113 | D/B | No work before architecture selection; follow GAP1 keep/drop/defer dispositions and owner priorities. |

## Research validity (after, analysis round)

| # | Check against this analysis round |
|---|---|
| 0 | No new empirical run or JSON was produced in COV1; the new knowledge is the cross-document coverage map, uncovered C gaps, unnecessary LOOP1 elements, contradictions and the ordered minimal work list with decisions. |
| 1 | Claims are limited to coverage/consistency of GAP1 and LOOP1; no capability, architecture or `test` claim; no threshold or result changed. |
| 2 | No new data/leakage; uncovered shortcut risks are recorded (causal/pre-need acquisition controls, noise/contradiction stream, `best_with_same_history` ambiguity, brain-swap extra scope). |
| 3 | Strong simple controls are required per work item; no weak control is treated as evidence; removed studies have no decision changed. |
| 4 | Saturation/floor and `<0.2` rules remain explicit; W3 must prove discrimination; no architecture conclusion from a saturated toy task. |
| 5 | Every proposed study requires separate per-seed own_exp/delivered_exp/replays/updates/predictions/decisions, CPU/RSS/state and fair same-stream/budget comparison; shared-host timings stay non-citable. |
| 6 | Generalization is held-out layouts/schedules/new configuration, not new seeds only; `test` untouched and never tuned. |
| 7 | No new per-seed results exist this round; future per-seed rows/curves/failures are mandatory; existing cited numbers keep their sample limits. |
| 8 | Lifelong continuity, checkpoints, separate snapshots and cost targets are recorded; brain swap/migration is marked optional extra; no Wyse claim is made. |
| 9 | Next step is an owner decision on the proposed scope; independent W1/W7-W10 can start first, then W2->W3->W4/W5->W6->W11; stop/re-scope on negative/inconclusive after one difficulty change. |

## Test split

No `test` run, new test block, result or manifest was created or modified for this analysis. All
existing thresholds, results and `docs/experiments/test-ledger.tsv` are unchanged; no missing or
unreported result is recorded because no new experiment was allowed in COV1.
