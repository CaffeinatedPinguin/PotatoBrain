# CTX1: LatentModel vs TrackedContext ablation of the NT3 `E_early_context` gain (`val`, pilot)

New experiment document and manifest for the I1 continuation. Existing protocols, thresholds,
commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md), [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md),
[i1-nt2.md](i1-nt2.md), [i1-nt3.md](i1-nt3.md), [i1-calibration-partial.md](i1-calibration-partial.md),
[i1-nt2b.md](i1-nt2b.md), [i1-retention.md](i1-retention.md) and [i1-ret2.md](i1-ret2.md) are
unchanged. Only `val` is used; `test` is refused by the API and the CLI. `lab/i1_ctx1.py` is a
thin runner/analysis layer over the existing NT3 protocol (`lab.i1_nt3`, reused unchanged through
a temporary condition/model patch), the frozen CAL7 `partial` family adapter reused from
`lab.i1_nt2b`, existing `LatentModel` (`lab.skill_latent_life`), existing `TrackedContext`
(`lab.skill_belief`) and existing `ModelAgent`/`I0Agent`/stages in `lab.i1_life`. No learner,
network, skill/SF feature, dependency or default-runtime change is added; the shared runtime
(`lab/i1_life.py`, `lab/skill_i0.py`, `lab/i1_nt3.py`) is not modified.

## Question and relation to existing experiments

Question: NT3 reported a large numeric gain of `E_early_context` (`TrackedContext`) over
`A_minimal` (`LatentModel`, capacity 4) on the `detour6`/`detour7` `change` scenario, but that
scenario had `B_fresh=1.0` in all 30 world-seeds (ceiling, inconclusive for NT3 mechanism claims).
CTX1 asks a qualitatively NEW causal question: **which single difference between `LatentModel`
and `TrackedContext` is sufficient to explain that adaptation difference?** It does not add or
promote a mechanism; it decomposes the existing two models into the registered axes
(a) switch moment, (b) context-creation/reuse rule, (c) observation history/log, (d) replay/source
repair, (e) old-context selection, and (f) memory limit (number of contexts), one change at a time,
on identical observation streams and the same uninterrupted minimal resident architecture.

Existing work is complementary and not repeated as a new mechanism: `lab/i1_nt3.py` /
[i1-nt3.md](i1-nt3.md) compared whole existing memory models on saturated detour levels and
already found the change scenario ceiling/inconclusive; `lab/i1_retention.py` /
[i1-retention.md](i1-retention.md) and `lab/i1_ret2.py` / [i1-ret2.md](i1-ret2.md) compared
`minimal`/`current`/`overwrite` on clean repeated-pair A->B->A streams and found no phase-end
difference; `lab/i1_nt2b.py` / [i1-nt2b.md](i1-nt2b.md) introduced the frozen CAL7 `partial`
family with genuine non-saturated per-world outcomes (val fresh 31/60) and negative transfer for
the minimal resident. Other memory screens in `lab/skill_latent.py`, `lab/skill_context.py`,
`lab/skill_belief.py` and `docs/experiments/` compare whole mechanisms on separate short streams.
CTX1 is the first experiment that isolates the cause of the `LatentModel` vs `TrackedContext`
difference inside one resident life on the frozen calibrated `partial` family.

### Sources actually read (2026-12-18)

- Gershman, Blei, Niv (2010), "Context, learning, and extinction", abstract read via
  [NCBI E-utilities PMID 20063968](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=20063968&retmode=text&rettype=abstract):
  "online Bayesian inference within a model that assumes an unbounded number of latent causes can
  characterize a diverse set of behavioral results" and "context dependence is absent in younger
  animals, or if hippocampal lesions are made prior to training. The authors suggest an
  explanation in terms of a restricted capacity to infer new causes." This motivates measuring
  bounded capacity (f), evidence-gated cause creation (a/b) and old-context selection (e) as
  separate axes; no biological mechanism is claimed to be simulated.
- Interference theory,
  [Wikipedia](https://en.wikipedia.org/wiki/Interference_theory): "Proactive interference is the
  interference of older memories with the retrieval of newer memories."; "Retroactive
  interference, also known as Retroactive inhibition, is the interference of newer memories with
  the retrieval of older memories."; Briggs's paired-associate A-B/A-C paradigm and spontaneous
  recovery are described. This motivates the A -> B -> A return stream and measuring retention and
  false switches, not assuming context memory is harmless.
- Rescorla-Wagner model,
  [Wikipedia](https://en.wikipedia.org/wiki/Rescorla%E2%80%93Wagner_model): "The change in the
  association between a CS and a US that occurs when the two are paired depends on how strongly
  the US is predicted on that trial - that is, informally, how 'surprised' the organism is by the
  US." and it lists spontaneous recovery as a failure of the simple model. This motivates treating
  prediction error/mismatch counting as a candidate ingredient (a) and keeping old-context
  retention and return measurements separate.
- No other external source was read this round; other literature is not cited.

### Code differences between LatentModel and TrackedContext (base `main`)

`LatentModel` (`lab/skill_latent_life.py:143-156`) is the existing `LatentCauseAgent`
(`lab/skill_latent.py:63-159`) with `capacity=4` (`lab/i1_life.py:2693-2694`); `TrackedContext`
(`lab/skill_belief.py:98-116`) is the existing `ContextAgent`
(`lab/skill_context.py:58-123`) with switch/replay counters and unchanged learning behaviour.

| Axis | `LatentModel` (A_minimal) | `TrackedContext` (E_early_context) |
|---|---|---|
| (a) switch moment | On an exact contradiction it increments `pending[(op,item)]`; switches/creates only when `m >= MIN_EVIDENCE=2` and `best_log > log(DECISION_ODDS=9)` with `ratio=log((1-0.1)/0.1)`, otherwise rejects the observation as noise (`lab/skill_latent.py:117-158`). | On the first exact contradiction (`stored is not None and stored != result`) it switches before observing (`lab/skill_context.py:88-96`). |
| (b) creation/reuse rule | Existing matching causes and a new cause compete by `log(weight/active_weight) + m*ratio` vs `log(alpha/active_weight) + m*ratio` with `alpha=4`; a new cause wins only if it beats old causes and the gate passes (`lab/skill_latent.py:136-155`, constants at `:36-37`). | If no other context stores the observed result it appends a new `ModelAgent(seed+len(models))`; if an old context matches, it selects it and moves/replays source observations that the target also explains (`lab/skill_context.py:100-123`). |
| (c) history/log | No observation log and no per-context histories; only per-cause pair models, weight, last tick (`lab/skill_latent.py:46-61`, `:89-92`). | Every observation is appended to `log`; `histories[i]` lists log indices of context `i`; `starts[i]` records selection index (`lab/skill_context.py:68-76`, `:88-98`). |
| (d) replay/repair | Never rebuilds a cause or replays observations; `replays` is zero/absent (`lab/i1_life.py:616-617`). | On a switch to an existing target, observations since `starts[source]` that the target also explains are moved; the source model is rebuilt by replaying its remaining history (`lab/skill_context.py:111-121`); `TrackedContext._switch` increments `replays` by `len(histories[source])` when a move occurs (`lab/skill_belief.py:105-116`). |
| (e) old-context selection | Among existing causes storing the result, the highest score is chosen (weight ratio; ties keep first cause order), else new (`lab/skill_latent.py:136-144`). | First existing context in creation order storing the result (`next(...)`, `lab/skill_context.py:103-104`). |
| (f) memory limit | `capacity=4` (`CAUSE_CAP=4`, `lab/skill_latent.py:37`, `lab/i1_life.py:2694`); when full it evicts the least-recently-used non-active cause (`lab/skill_latent.py:104-115`). | Unbounded `models` list (`lab/skill_context.py:68-76`, `:105-106`); no eviction. |

Both models wrap existing `ModelAgent`s for exact/feature predictions; both run inside the same
`I0Agent` limited planner, same `GapVoiAcquirer`, same stages 1/2/5, tasks, budgets and streams.
`LatentModel` has no `PlanningAgent` base (its observe does not reset an external plan); for
`TrackedContext`, `ContextAgent.observe` calls `PlanningAgent.observe` (`lab/skill_context.py:98`)
which only updates its own `tried`/plan fields not used by `I0Agent`; the ablation preserves that
call where present. NT3's measured `E_early_context` improvement on detour6/7 (`lab/i1_nt3.py`,
[i1-nt3.md](i1-nt3.md)) is numeric only under the fresh ceiling and is the phenomenon to explain,
not a superiority claim.

### Registered ablations (one factor at a time) and controls

All arms use the same minimal I1e resident builder (`_i1e_resident("minimal")` from
`lab/i1_life.py:2674-2713`) with only `resident.transition.model` replaced by the arm's existing
model or single-factor diagnostic subclass. `B_fresh` is the same fresh architecture receiving the
identical B and return streams. No agent arm reads rules, phase/scenario labels, task truth or
oracle fields.

| Condition | Agent? | Diagnostic? | Privileged? | Oracle? | What it changes relative to `A_minimal` / `E_early_context` |
|---|---|---|---|---|---|
| `A_minimal` | yes | no | no | no | Existing minimal resident: `LatentModel(seed, capacity=4)` (baseline and strong control `main`). |
| `B_fresh` | yes | no | no | no | Same minimal fresh architecture, no prior life, identical B and return streams (control). |
| `E_early_context` | yes | no | no | no | Existing `TrackedContext` (NT3 E, our current strong contextual control). |
| `a_first_contradiction` | yes | no | no | no | `AblationLatentModel(early=True)`: same latent model/selection/creation/capacity, but switches/creates on the first exact contradiction (removes the 2-evidence/odds gate). Isolates (a). |
| `b_old_before_new` | yes | no | no | no | `AblationLatentModel(old_before_new=True)`: same latent gate/capacity, but if an old cause already stores the result it is chosen without competing against the new-cause CRP prior (`alpha=4`). Isolates (b). |
| `c_no_log_context` | yes | no | no | no | `NoLogContext`: `TrackedContext` without `log`/`histories` (therefore no replay/repair and no log memory); same immediate switch, first-match old selection, creation and unbounded contexts. Isolates (c) and the replay consequence. |
| `d_no_replay_context` | yes | no | no | no | `NoReplayContext`: `TrackedContext` keeps `log`/`histories` length, but `_switch` skips moved/rebuild/replay and `replays=0`; same switch moment, creation, old selection, unbounded contexts. Isolates (d) from (c) memory. |
| `e_weighted_old_context` | yes | no | no | no | `WeightedOldContext`: `TrackedContext` keeps log/replay/immediate switch/creation/unbounded contexts, but chooses the matching old context with highest usage weight instead of first index. Isolates (e). |
| `f_large_capacity` | yes | no | no | no | `LatentModel(seed, capacity=64)`: same latent mechanism, effectively removes the 4-context eviction limit (isolates (f)). |
| `diag_remove_old_conflicting` | no | yes | yes | yes | Existing NT3 copy ablation: remove stored exact entries contradicting target after 128 B observations. |
| `diag_zero_old_knowledge` | no | yes | yes | no | Existing NT3 privileged diagnostic copy: fresh minimal model replaying the 128 B observations. |
| `diag_diagnostic_model` | no | yes | yes | yes | Existing NT3 copy with `TrueRules(target)` and same limited planner. |
| `diag_ceiling` | no | yes | yes | yes | Marked evaluation-only `I0Agent(TrueRules(target))` ceiling. |

Diagnostic/oracle rows are analyses of copies, never agent arms. `c_no_log_context` and
`d_no_replay_context` are behaviourally identical by construction when the log is unused without
replay; comparing them isolates the memory cost of history/log (c) from the behavioural effect of
replay/repair (d).

### Frozen family, protocol and streams

- Frozen family: CAL7 `partial` (`partial_gadgets`, two independent depth-4 composition gadgets,
  two tasks per gadget, `NEW_TASKS=4`), calibrated on `train` and verified on `val` in
  [i1-calibration-partial.md](i1-calibration-partial.md); `lab.i1_nt3` is run with its `cal`
  adapter pointing at `lab.i1_nt2b`'s existing partial adapter (plus the reused NT3 Wilson
  helper). No new calibration, no val tuning, no `test`.
- Protocol: NT3 unchanged — one uninterrupted resident per arm through prior stages 1, 2 and 5 on
  the old I1 world, then 128-observation B stream, checkpoints `0/16/32/64/128`, then 64-observation
  return A stream; two scenarios: `change` (B target = frozen partial world/tasks; return = old I1
  world) and `steady` (no environment-change control; both B and return are the old I1 world).
  B and return streams are generated once per world-seed by the neutral fresh minimal `gap_voi`
  acquirer and fed identically to every arm and `B_fresh`; ordered SHA-256 equality is required,
  any mismatch raises `RuntimeError`. Self-directed acquisition copies are recorded separately
  and never mixed into matched causal contrasts. Existing NT2 copy diagnostics are reused on
  deep copies of `A_minimal` at 128 observations.
- Registered sample before any run: `val`, **6 worlds (`0..5`) × 3 seeds (`0,1,2`) = 18
  world-seed lives per scenario**, two scenarios, 4 frozen partial tasks per world, 128 B + 64
  return observations, 4 diagnostics; `jobs=2` parallel world workers (independent processes,
  single-threaded, separate output path). This is a small pilot (slightly larger than NT2b's 5
  worlds) chosen to keep compute low while giving per-world/seed spread and not repeating the
  saturated detour6/7 change scenario. No `test`.
- Measures per world-seed: target task frozen solved rate, recovery curve at 0/16/32/64/128 and
  recovery experiences to `NEW_TARGET=0.5`, shortest-path prediction rate/missing/wrong, frozen
  prediction mismatch/missing, planner nodes, old skill-A task rate before/after B/return,
  unchanged/changed probes, forgetting, acquisition wrong predictions/conflicts/context changes,
  false prediction changes, model counters (`switches`, `creates`, `evictions`, `rejected`,
  `decays`, `changes`), CPU phases, state bytes and memory components (`contexts`, `causes`,
  `pairs`, `log`, `beliefs`, `pending`), peak RSS (process-level, shared host, non-citable),
  per-condition metadata. Tables are rendered/derived from the run JSON by a small script;
  experiences, own/delivered, updates, predictions, replays, CPU and memory are reported
  separately; CPU under shared/parallel load is marked non-citable.

### Registered criteria and decisions before the run

Fixed here before any run and not changed after seeing results:

- **Practical threshold and uncertainty**: a paired solved-rate difference
  `condition - reference` is practically relevant only when its magnitude is `>= 0.2` on the
  paired per-world-seed differences; differences `< 0.2` are inconclusive, not a positive or
  negative mechanism claim. We report every world-seed row, per-seed medians and per-world
  min..max ranges, and descriptive pooled Wilson 95% intervals over tasks (world-correlated, not a
  significance test). Failure to reach 0.2 is kept apart from statistical uncertainty
  (ranges/intervals are reported as uncertainty). A 100% result needs a harder control and is not
  taken as superiority.
- **Strata**: each world-seed is classified by its `B_fresh` solved rate in that scenario as
  `floor` (`fresh=0`), `ceiling` (`fresh=1`) or `other` (`0<fresh<1`). Paired differences are
  reported overall, per seed, per scenario and per stratum with n; floor/ceiling rows are reported
  as inconclusive for causal comparisons and only the `other` rows support a causal adaptation
  claim. If a stratum is empty it is reported as n=0.
- **D1 (reference gain on the frozen partial family)**: if `E_early_context - A_minimal` paired
  median over 18 world-seeds in `change` is `>= +0.2`, the NT3 adaptation difference is replicated
  on the non-saturated partial family and ablations can explain it; if `< +0.2` (including
  negative), the partial family shows no practical improvement to explain and the result is
  recorded as negative/inconclusive on this family (no detour6/7 tuning).
- **D2 (single-factor sufficiency)**: an ablation arm X shows a practical adaptation effect
  relative to `A_minimal` if the paired `X - A_minimal` median in `change` is `>= +0.2`; it
  explains the E gain toward A if `X` is within `< 0.2` of `E_early_context` (`E - X < 0.2`).
  If `X - A < +0.2`, that single redesign is not sufficient (negative result for that factor,
  not for the whole mechanism).
- **D3 (factor necessity on the E endpoint)**: for E-derived ablations `c_no_log_context`,
  `d_no_replay_context`, `e_weighted_old_context`, a factor is required for the E gain if the
  paired median `E_early_context - X` in `change` is `>= +0.2`; if `< 0.2`, that factor does not
  explain the E gain on this family. For `A_minimal`-derived arms `a_first_contradiction`,
  `b_old_before_new`, `f_large_capacity`, the analogous test is `X - A >= +0.2` and
  `E - X < 0.2`.
- **D4 (retention and no-change constraint)**: retention loss is declared for a condition if at
  128 B observations or after return its old skill-A task rate or old unchanged-probe accuracy is
  `>= 0.2` below its own pre-B value, or old-task retention is `>= 0.2` below `A_minimal` at that
  checkpoint. In `steady` the no-change control must not show false context switches or false
  creates above `A_minimal` by `>= 0.2` of the paired difference in switch/change counters; any
  such false change is reported as a failure of that ablation. Memory growth is reported
  separately (`state_bytes`, contexts, pairs, log, etc.) with `>= 2x` baseline or large excess
  flagged; the log/replay cost of `E`/`d_no_replay_context` vs `c_no_log_context` is quantified.
- **D5 (what the result changes — decisions fixed before the run)**:
  - If D1 holds and `a_first_contradiction` alone passes D2 (X-A >= 0.2 and within 0.2 of E), the
    switch-moment/evidence gate is identified as sufficient; the next step is a written proposal
    to expose a single `min_evidence`/odds knob on the existing `LatentModel` (owner approval; no
    new mechanism in default runtime) and test on a harder control.
  - If `d_no_replay_context` or `c_no_log_context` drops E by >= 0.2 (D3), replay/repair (with
    its history/log) is identified as necessary for the E gain; the next step is a written
    question on a bounded-history replay variant reusing existing `ContextAgent`, not adding a
    mechanism now. If they stay within 0.2 of E, history/replay is not the solved-rate cause and
    its cost is recorded as memory/CPU only (do not add replay).
  - If `b_old_before_new` or `f_large_capacity` produces >= 0.2 over A and closes E, creation
    competition or the capacity-4 limit is identified; the next step is a written question about
    that single existing parameter/rule only. If `e_weighted_old_context` drops E by >= 0.2,
    old-context selection is identified; otherwise selection rule is not the cause.
  - If D1 holds but no single ablation reaches the 0.2 threshold or closes the E gap, the gain is
    an interaction of several differences; record the negative single-factor result, do not add
    mechanisms, and the next smallest test is a pre-registered 2×2 combination of the two largest
    single-factor arms (only after a written question).
  - If D1 fails, record a negative/inconclusive result on the frozen partial family: do not tune
    on detour6/7 (saturated ceiling) and keep the minimal default unchanged; the next step is a
    written harder non-saturated context/transfer question or stop.
  - Regardless of outcome: no mechanism is promoted to the default runtime, no automatic next
    wave, existing results/thresholds/manifests are untouched, `test` stays unused, and all
    diagnostics/oracles remain marked and copy-only.
- **Safety checks**: all arms must have identical ordered SHA-256 B/return streams and matching
  budgets; any mismatch raises and invalidates the run; experiments report raw per-world-seed
  rows from the JSON; timings under parallel shared load are not citable; no local paths/user names
  in committed text.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: discovers which single ingredient of `TrackedContext` (switch moment, creation/reuse rule, history/log, replay/repair, old-context selection, capacity limit) versus `LatentModel` is sufficient/necessary for the NT3 `E_early_context` adaptation difference, on the non-saturated frozen CAL7 `partial` family (NT3's detour change was a fresh ceiling). A small 6-world × 3-seed val pilot (~9 arms × 2 scenarios) reuses NT3 unchanged and can decide whether to keep the minimal default unchanged, expose one existing parameter, or write a targeted 2×2 / bounded-history question; worth the low compute versus repeating saturated detour screens. |
| 1 | Claim: only the controlled 8-bit CAL7 two-gadget `partial` family and old I1 world on `val`, existing minimal I1e resident/planner/budgets, 128+64 matched observations, 4 tasks per world-seed, 9 agent arms + 4 marked diagnostics; no `test`, no general intelligence, no new algorithm, no mechanism promotion and no biological claim. |
| 2 | Shortcuts/leakage: agents see only `(item, op, result)` transition observations, planner state and task rewards; no rules, phase/scenario/family label, hidden state, oracle/diagnostic label or curiosity reward reaches an agent arm. B/return streams are generated once by a neutral fresh acquirer and checked by ordered SHA-256 across all arms and `B_fresh`; diagnostics/ceiling use truth only on marked deep copies; `test` refused by API and CLI. |
| 3 | Controls: `A_minimal` is the strong current minimal solution; `B_fresh` same architecture/streams without prior life; `E_early_context` existing strong contextual control; each ablation changes one factor of A or E with identical architecture/streams/budgets; `steady` no-change control for false switches/creates/retention; marked privileged copy diagnostics + marked true-model/ceiling; identical stream hash/budget checks. |
| 4 | Discriminating difficulty: CAL7 `partial` was calibrated on train and verified on val with genuine partial outcomes (val fresh 31/60 = 0.517 in CAL7; NT2b 28/60 = 0.467 with its gap_voi stream), so the family is not a fresh ceiling/floor; per-world floor/ceiling/other strata and n=0 are reported explicitly; a 100% arm is flagged as needing a harder control; differences `< 0.2` are inconclusive and floor/ceiling rows do not support causal comparisons. |
| 5 | Fair comparison: same worlds, seeds, task slices, observation order, checkpoints, action/tick/node budgets, resident components and evaluation for all arms; only the named model/rule is changed. Experiences, own/delivered, updates, predictions, replays, organism vs diagnostic CPU, state bytes/RSS and memory components are reported separately; shared/parallel-host CPU is not citable. |
| 6 | Generalization: frozen CAL7 `partial` task slices and old I1 held-out skill-A tasks/probes; held-out probe pairs and tasks; only new `val` world-seeds; no tuning on val, no `test`, not a new task-family generalization claim. |
| 7 | Outcomes/uncertainty: per-world-seed rows and per-seed medians/ranges, checkpoint curves, pooled descriptive Wilson intervals, stratum counts, paired differences and failures/floor/ceiling flagged; 6×3×4 tasks is small, so failure to reach the 0.2 practical threshold is kept apart from statistical uncertainty (spread/intervals reported, no CI/p-value claim). |
| 8 | Lifelong/cost: one uninterrupted `Resident` per arm carries stages 1→2→5→B→return A; all diagnostics/self-acquisition are copies; experiences, updates, predictions, replays, CPU, state bytes and memory components (log/contexts/pairs) and memory limit/eviction counters reported separately; default experience acquisition, minimal architecture and runtime are unchanged. |
| 9 | Next smallest test: decided by D1–D5 before the run — if a single ablation is sufficient/necessary, write a targeted question on that one existing parameter/rule; if none closes the gap despite D1, pre-register a 2×2 combination of the two largest factors; if D1 fails on partial, record negative/inconclusive and do not repeat saturated detour screens; no automatic next wave and `test` stays unused. |

## Results on `val` (6 worlds x seeds 0,1,2 = 18 world-seed lives per scenario)

Run on 2026-12-18 in `python:3.13.18-slim` (Python 3.13.18), base commit `17285df` with
`dirty: yes` (task worktree changes; the worker harness does not commit), exact settings,
command and per-world/seed records in
[i1-ctx1-manifest.txt](../results/i1-ctx1-manifest.txt). The registered design, criteria and
D1-D5 decisions above were not changed after the run. The run executed in the gate container via
a temporary probe in `lab/tests/test_i1_ctx1.py` (removed before the final gate) that called
`lab.i1_ctx1.evaluate`, round-tripped the report to JSON and rendered compact tables from it;
raw JSON is git-ignored and not committed. Only `val` was used; `test` refused. All 36
world-seed rows (18 per scenario) passed the ordered SHA-256 B/return stream checks across every
agent arm and `B_fresh` and the 128+64 observation budget. CPU was measured with `jobs=2` on a
shared host and is **not citable**; `peak_rss_kib` is process-level (92,548..92,570 KiB in the
summary rows) and also not citable. Condition order in the per-world table:
`A=A_minimal`, `B=B_fresh`, `E=E_early_context`, `a=a_first_contradiction`,
`b=b_old_before_new`, `c=c_no_log_context`, `d=d_no_replay_context`,
`e=e_weighted_old_context`, `f=f_large_capacity`; marked diagnostics/oracles are
`roc=diag_remove_old_conflicting`, `zok=diag_zero_old_knowledge`,
`dm=diag_diagnostic_model`, `ceil=diag_ceiling` (never agent arms).

### Per-world-seed condition solved rates (4 frozen partial tasks per world-seed)

| scenario | world | seed | stratum | fresh | A | B | E | a | b | c | d | e | f | roc | zok | dm | ceil |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| change | 0 | 0 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 0 | other | 0.250 | 0.875 | 0.250 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 1.000 | 0.500 | 1.000 | 1.000 |
| change | 0 | 1 | ceiling | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 1 | other | 0.250 | 0.875 | 0.250 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 0 | 2 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 2 | other | 0.250 | 0.875 | 0.250 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 1 | 0 | ceiling | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 0 | ceiling | 1.000 | 0.875 | 1.000 | 1.000 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 1 | 1 | ceiling | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 1 | ceiling | 1.000 | 0.875 | 1.000 | 1.000 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 1 | 2 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 2 | 0 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 0 | ceiling | 1.000 | 0.750 | 1.000 | 0.250 | 0.250 | 0.750 | 0.250 | 0.250 | 0.250 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 2 | 1 | ceiling | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 1 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 2 | 2 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 0.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 3 | 0 | ceiling | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 0 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 3 | 1 | ceiling | 1.000 | 0.500 | 1.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 1 | other | 0.750 | 0.750 | 0.750 | 0.875 | 0.875 | 0.750 | 0.875 | 0.875 | 0.875 | 0.750 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 3 | 2 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 0 | ceiling | 1.000 | 0.250 | 1.000 | 1.000 | 0.500 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 4 | 0 | ceiling | 1.000 | 1.000 | 1.000 | 0.625 | 0.625 | 1.000 | 0.625 | 0.625 | 0.625 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 1 | ceiling | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 4 | 1 | ceiling | 1.000 | 0.875 | 1.000 | 0.375 | 0.875 | 0.875 | 0.375 | 0.375 | 0.375 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 2 | ceiling | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 4 | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 5 | 0 | other | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 0.250 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 5 | 0 | other | 0.750 | 0.750 | 0.750 | 0.875 | 0.875 | 0.750 | 0.875 | 0.875 | 0.875 | 0.750 | 0.750 | 0.750 | 1.000 | 1.000 |
| change | 5 | 1 | ceiling | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 5 | 1 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 5 | 2 | ceiling | 1.000 | 0.250 | 1.000 | 0.250 | 1.000 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 5 | 2 | other | 0.875 | 0.750 | 0.875 | 0.625 | 0.625 | 0.750 | 0.625 | 0.625 | 0.625 | 0.750 | 1.000 | 0.875 | 1.000 | 1.000 |

### Pooled rates and paired differences (median [min..max] over 18 world-seed lives)

Descriptive Wilson 95% intervals are world-correlated, not a significance test.

| scenario | condition | solved/tasks | rate | Wilson 95% | world med | world min..max |
|---|---|---|---|---|---|---|
| change | A_minimal | 15/72 | 0.208 | 0.131..0.316 | 0.250 | 0.000..0.500 |
| change | B_fresh | 70/72 | 0.972 | 0.904..0.992 | 1.000 | 0.500..1.000 |
| change | E_early_context | 65/72 | 0.903 | 0.813..0.952 | 1.000 | 0.250..1.000 |
| change | a_first_contradiction | 62/72 | 0.861 | 0.763..0.923 | 1.000 | 0.000..1.000 |
| change | b_old_before_new | 15/72 | 0.208 | 0.131..0.316 | 0.250 | 0.000..0.500 |
| change | c_no_log_context | 65/72 | 0.903 | 0.813..0.952 | 1.000 | 0.250..1.000 |
| change | d_no_replay_context | 65/72 | 0.903 | 0.813..0.952 | 1.000 | 0.250..1.000 |
| change | e_weighted_old_context | 65/72 | 0.903 | 0.813..0.952 | 1.000 | 0.250..1.000 |
| change | f_large_capacity | 15/72 | 0.208 | 0.131..0.316 | 0.250 | 0.000..0.500 |
| change | diag_remove_old_conflicting (privileged/oracle) | 70/72 | 0.972 | 0.904..0.992 | 1.000 | 0.500..1.000 |
| change | diag_zero_old_knowledge (diagnostic) | 70/72 | 0.972 | 0.904..0.992 | 1.000 | 0.500..1.000 |
| change | diag_diagnostic_model (privileged/oracle) | 72/72 | 1.000 | 0.949..1.000 | 1.000 | 1.000..1.000 |
| change | diag_ceiling (privileged/oracle) | 72/72 | 1.000 | 0.949..1.000 | 1.000 | 1.000..1.000 |
| steady | A_minimal | 130/144 | 0.903 | 0.843..0.941 | 0.875 | 0.750..1.000 |
| steady | B_fresh | 121/144 | 0.840 | 0.772..0.891 | 1.000 | 0.250..1.000 |
| steady | E_early_context | 122/144 | 0.847 | 0.780..0.897 | 0.938 | 0.250..1.000 |
| steady | a_first_contradiction | 120/144 | 0.833 | 0.764..0.885 | 0.875 | 0.250..1.000 |
| steady | b_old_before_new | 130/144 | 0.903 | 0.843..0.941 | 0.875 | 0.750..1.000 |
| steady | c_no_log_context | 122/144 | 0.847 | 0.780..0.897 | 0.938 | 0.250..1.000 |
| steady | d_no_replay_context | 122/144 | 0.847 | 0.780..0.897 | 0.938 | 0.250..1.000 |
| steady | e_weighted_old_context | 122/144 | 0.847 | 0.780..0.897 | 0.938 | 0.250..1.000 |
| steady | f_large_capacity | 130/144 | 0.903 | 0.843..0.941 | 0.875 | 0.750..1.000 |
| steady | diag_remove_old_conflicting (privileged/oracle) | 142/144 | 0.986 | 0.951..0.996 | 1.000 | 0.750..1.000 |
| steady | diag_zero_old_knowledge (diagnostic) | 123/144 | 0.854 | 0.787..0.903 | 1.000 | 0.250..1.000 |
| steady | diag_diagnostic_model (privileged/oracle) | 144/144 | 1.000 | 0.974..1.000 | 1.000 | 1.000..1.000 |
| steady | diag_ceiling (privileged/oracle) | 144/144 | 1.000 | 0.974..1.000 | 1.000 | 1.000..1.000 |

| scenario | condition | vs A_minimal | vs E_early_context | vs B_fresh |
|---|---|---|---|---|
| change | B_fresh | 0.750[0.250..1.000] | 0.000[0.000..0.750] | 0.000 |
| change | E_early_context | 0.750[0.000..1.000] | 0.000 | 0.000[-0.750..0.000] |
| change | a_first_contradiction | 0.750[-0.250..1.000] | 0.000[-1.000..0.750] | 0.000[-1.000..0.000] |
| change | b_old_before_new | 0.000[-0.000..0.000] | -0.750[-1.000..0.000] | -0.750[-1.000..-0.250] |
| change | c_no_log_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] | 0.000[-0.750..0.000] |
| change | d_no_replay_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] | 0.000[-0.750..0.000] |
| change | e_weighted_old_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] | 0.000[-0.750..0.000] |
| change | f_large_capacity | 0.000[0.000..0.000] | -0.750[-1.000..0.000] | -0.750[-1.000..-0.250] |
| change | diag_remove_old_conflicting (privileged/oracle) | 0.750[0.250..1.000] | 0.000[0.000..0.750] | 0.000[0.000..0.000] |
| change | diag_zero_old_knowledge (diagnostic) | 0.750[0.250..1.000] | 0.000[0.000..0.750] | 0.000[0.000..0.000] |
| change | diag_diagnostic_model (privileged/oracle) | 0.750[0.500..1.000] | 0.000[0.000..0.750] | 0.000[0.000..0.500] |
| change | diag_ceiling (privileged/oracle) | 0.750[0.500..1.000] | 0.000[0.000..0.750] | 0.000[0.000..0.500] |
| steady | B_fresh | 0.000[-0.625..0.250] | 0.000[-0.625..0.750] | 0.000 |
| steady | E_early_context | 0.000[-0.500..0.125] | 0.000 | 0.000[-0.750..0.625] |
| steady | a_first_contradiction | 0.000[-0.500..0.125] | 0.000[-0.500..0.500] | 0.000[-0.750..0.625] |
| steady | b_old_before_new | 0.000[0.000..0.000] | 0.000[-0.125..0.500] | 0.000[-0.250..0.625] |
| steady | c_no_log_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] | 0.000[-0.750..0.625] |
| steady | d_no_replay_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] | 0.000[-0.750..0.625] |
| steady | e_weighted_old_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] | 0.000[-0.750..0.625] |
| steady | f_large_capacity | 0.000[0.000..0.000] | 0.000[-0.125..0.500] | 0.000[-0.250..0.625] |
| steady | diag_remove_old_conflicting (privileged/oracle) | 0.062[0.000..0.250] | 0.000[-0.125..0.750] | 0.000[0.000..0.750] |
| steady | diag_zero_old_knowledge (diagnostic) | 0.000[-0.625..0.250] | 0.000[-0.625..0.750] | 0.000[0.000..0.250] |
| steady | diag_diagnostic_model (privileged/oracle) | 0.125[0.000..0.250] | 0.062[0.000..0.750] | 0.000[0.000..0.750] |
| steady | diag_ceiling (privileged/oracle) | 0.125[0.000..0.250] | 0.062[0.000..0.750] | 0.000[0.000..0.750] |

Strata by `B_fresh` rate: change `ceiling=17`, `other=1` (world 5 seed 0, fresh 0.500),
`floor=0`; steady `ceiling=12`, `other=6`, `floor=0`. Only the single change `other` row
(world 5 seed 0: A=0.250, B=0.500, E=0.500, a=0.500, b=0.250, c=0.500, d=0.500, e=0.500,
f=0.250; E-A +0.25, a-A +0.25) and the 6 steady `other` rows support causal comparisons; the
17 change ceiling rows are reported as inconclusive for mechanism claims. Per-stratum paired
medians [min..max] (all 8 agent ablations; floor n=0 in both scenarios omitted):

| scenario | stratum | n | condition | vs A_minimal | vs E_early_context |
|---|---|---|---|---|---|
| change | ceiling | 17 | B_fresh | 0.750[0.500..1.000] | 0.000[0.000..0.750] |
| change | ceiling | 17 | E_early_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] |
| change | ceiling | 17 | a_first_contradiction | 0.750[-0.250..1.000] | 0.000[-1.000..0.750] |
| change | ceiling | 17 | b_old_before_new | 0.000[0.000..0.000] | -0.750[-1.000..0.000] |
| change | ceiling | 17 | c_no_log_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] |
| change | ceiling | 17 | d_no_replay_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] |
| change | ceiling | 17 | e_weighted_old_context | 0.750[0.000..1.000] | 0.000[0.000..0.000] |
| change | ceiling | 17 | f_large_capacity | 0.000[0.000..0.000] | -0.750[-1.000..0.000] |
| change | other | 1 | B_fresh | 0.250 | 0.000 |
| change | other | 1 | E_early_context | 0.250 | 0.000 |
| change | other | 1 | a_first_contradiction | 0.250 | 0.000 |
| change | other | 1 | b_old_before_new | 0.000 | -0.250 |
| change | other | 1 | c_no_log_context | 0.250 | 0.000 |
| change | other | 1 | d_no_replay_context | 0.250 | 0.000 |
| change | other | 1 | e_weighted_old_context | 0.250 | 0.000 |
| change | other | 1 | f_large_capacity | 0.000 | -0.250 |
| steady | ceiling | 12 | B_fresh | 0.000[0.000..0.250] | 0.000[0.000..0.750] |
| steady | ceiling | 12 | E_early_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] |
| steady | ceiling | 12 | a_first_contradiction | 0.000[-0.500..0.000] | 0.000[-0.500..0.500] |
| steady | ceiling | 12 | b_old_before_new | 0.000[0.000..0.000] | 0.000[-0.125..0.500] |
| steady | ceiling | 12 | c_no_log_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] |
| steady | ceiling | 12 | d_no_replay_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] |
| steady | ceiling | 12 | e_weighted_old_context | 0.000[-0.500..0.125] | 0.000[0.000..0.000] |
| steady | ceiling | 12 | f_large_capacity | 0.000[0.000..0.000] | 0.000[-0.125..0.500] |
| steady | other | 6 | B_fresh | -0.312[-0.625..0.125] | -0.375[-0.625..0.250] |
| steady | other | 6 | E_early_context | 0.000[-0.125..0.125] | 0.000[0.000..0.000] |
| steady | other | 6 | a_first_contradiction | 0.000[-0.125..0.125] | 0.000[0.000..0.000] |
| steady | other | 6 | b_old_before_new | 0.000[0.000..0.000] | 0.000[-0.125..0.125] |
| steady | other | 6 | c_no_log_context | 0.000[-0.125..0.125] | 0.000[0.000..0.000] |
| steady | other | 6 | d_no_replay_context | 0.000[-0.125..0.125] | 0.000[0.000..0.000] |
| steady | other | 6 | e_weighted_old_context | 0.000[-0.125..0.125] | 0.000[0.000..0.000] |
| steady | other | 6 | f_large_capacity | 0.000[0.000..0.000] | 0.000[-0.125..0.125] |

### Per-seed summary (medians over 6 worlds; shared-host CPU not citable)

`c0..c128` are solved-rate checkpoint medians; `old`/`probe` are old skill-A task rate and
unchanged-probe accuracy at 128 B observations; counters are `exp/upd/pred/rep`; `state/mem` are
state bytes, contexts, pairs, log, switches, creates, rejected after return. Per-seed raw
checkpoints and counters for every arm are in the manifest; per-seed retention medians/ranges
(`old_b`, `old_128`, `old_ret`, `probe_loss`, `recovery`) are reported in the results text and
manifest summary.

| scenario | seed | arm | c64 | c128 | old | probe | exp | upd | pred | rep | org_cpu_us | state_bytes | log | switches | creates | rejected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| change | 0 | A_minimal | 0.000 | 0.250 | 0.125 | 0.610 | 290 | 262 | 10400 | 0 | 345257.4 | 26326 | 0 | 0 | 0 | 11 |
| change | 0 | B_fresh | 0.750 | 1.000 | 0.000 | 0.310 | 192 | 189 | 0 | 0 | 106222.1 | 18217 | 0 | 0 | 0 | 1 |
| change | 0 | E_early_context | 0.750 | 1.000 | 0.000 | 0.310 | 290 | 284 | 8080 | 0 | 163558.2 | 41674 | 290 | 2 | 0 | 0 |
| change | 0 | a_first_contradiction | 0.750 | 1.000 | 0.000 | 0.322 | 292 | 282 | 9778 | 0 | 183539.0 | 35571 | 0 | 2 | 2 | 0 |
| change | 0 | b_old_before_new | 0.000 | 0.250 | 0.125 | 0.610 | 290 | 262 | 10400 | 0 | 350261.6 | 26391 | 0 | 0 | 0 | 11 |
| change | 0 | c_no_log_context | 0.750 | 1.000 | 0.000 | 0.310 | 290 | 284 | 8080 | 0 | 162098.3 | 39669 | 0 | 2 | 0 | 0 |
| change | 0 | d_no_replay_context | 0.750 | 1.000 | 0.000 | 0.310 | 290 | 284 | 8080 | 0 | 162417.8 | 43264 | 290 | 2 | 0 | 0 |
| change | 0 | e_weighted_old_context | 0.750 | 1.000 | 0.000 | 0.310 | 290 | 284 | 8080 | 0 | 163640.1 | 41692 | 290 | 2 | 0 | 0 |
| change | 0 | f_large_capacity | 0.000 | 0.250 | 0.125 | 0.610 | 290 | 262 | 10400 | 0 | 347454.1 | 26326 | 0 | 0 | 0 | 11 |
| change | 1 | A_minimal | 0.000 | 0.000 | 0.125 | 0.613 | 284 | 262 | 9112 | 0 | 340787.3 | 26958 | 0 | 0 | 0 | 8 |
| change | 1 | B_fresh | 0.500 | 1.000 | 0.000 | 0.310 | 192 | 190 | 0 | 0 | 111990.0 | 18150 | 0 | 0 | 0 | 2 |
| change | 1 | E_early_context | 0.500 | 1.000 | 0.000 | 0.314 | 286 | 282 | 9695 | 0 | 142227.7 | 44539 | 286 | 2 | 0 | 0 |
| change | 1 | a_first_contradiction | 0.500 | 1.000 | 0.000 | 0.299 | 284 | 278 | 9112 | 0 | 140827.4 | 36801 | 0 | 2 | 2 | 0 |
| change | 1 | b_old_before_new | 0.000 | 0.000 | 0.125 | 0.613 | 284 | 262 | 9112 | 0 | 346854.1 | 27024 | 0 | 0 | 0 | 8 |
| change | 1 | c_no_log_context | 0.500 | 1.000 | 0.000 | 0.314 | 286 | 282 | 9695 | 0 | 145710.7 | 41104 | 0 | 2 | 0 | 0 |
| change | 1 | d_no_replay_context | 0.500 | 1.000 | 0.000 | 0.314 | 286 | 282 | 9695 | 0 | 147196.3 | 44535 | 286 | 2 | 0 | 0 |
| change | 1 | e_weighted_old_context | 0.500 | 1.000 | 0.000 | 0.314 | 286 | 282 | 9695 | 0 | 142783.7 | 44558 | 286 | 2 | 0 | 0 |
| change | 1 | f_large_capacity | 0.000 | 0.000 | 0.125 | 0.613 | 284 | 262 | 9112 | 0 | 347967.9 | 26958 | 0 | 0 | 0 | 8 |
| change | 2 | A_minimal | 0.000 | 0.250 | 0.250 | 0.612 | 278 | 261 | 10126 | 0 | 387315.4 | 26637 | 0 | 0 | 0 | 8 |
| change | 2 | B_fresh | 0.500 | 1.000 | 0.000 | 0.310 | 192 | 188 | 0 | 0 | 107175.1 | 18549 | 0 | 0 | 0 | 0 |
| change | 2 | E_early_context | 0.375 | 1.000 | 0.000 | 0.310 | 294 | 292 | 9816 | 0 | 201142.3 | 43776 | 294 | 2 | 0 | 0 |
| change | 2 | a_first_contradiction | 0.500 | 1.000 | 0.000 | 0.299 | 283 | 276 | 10126 | 0 | 188368.3 | 35208 | 0 | 2 | 2 | 0 |
| change | 2 | b_old_before_new | 0.000 | 0.250 | 0.250 | 0.612 | 278 | 261 | 10126 | 0 | 394294.9 | 26702 | 0 | 0 | 0 | 8 |
| change | 2 | c_no_log_context | 0.375 | 1.000 | 0.000 | 0.310 | 294 | 292 | 9816 | 0 | 188524.4 | 40192 | 0 | 2 | 0 | 0 |
| change | 2 | d_no_replay_context | 0.375 | 1.000 | 0.000 | 0.310 | 294 | 292 | 9816 | 0 | 189644.7 | 43772 | 294 | 2 | 0 | 0 |
| change | 2 | e_weighted_old_context | 0.375 | 1.000 | 0.000 | 0.310 | 294 | 292 | 9816 | 0 | 188592.4 | 43794 | 294 | 2 | 0 | 0 |
| change | 2 | f_large_capacity | 0.000 | 0.250 | 0.250 | 0.612 | 278 | 261 | 10126 | 0 | 392321.5 | 26637 | 0 | 0 | 0 | 8 |
| steady | 0 | A_minimal | 0.875 | 0.875 | 0.875 | 0.964 | 290 | 274 | 10400 | 0 | 227983.4 | 25790 | 0 | 0 | 0 | 1 |
| steady | 0 | B_fresh | 0.750 | 1.000 | 1.000 | 1.000 | 192 | 191 | 0 | 0 | 80563.5 | 18434 | 0 | 0 | 0 | 0 |
| steady | 0 | E_early_context | 0.875 | 0.875 | 0.875 | 0.988 | 290 | 282 | 8080 | 0 | 195171.4 | 39422 | 290 | 1 | 0 | 0 |
| steady | 0 | a_first_contradiction | 0.875 | 0.875 | 0.875 | 0.976 | 292 | 277 | 9778 | 0 | 191525.9 | 32124 | 0 | 1 | 1 | 0 |
| steady | 0 | b_old_before_new | 0.875 | 0.875 | 0.875 | 0.964 | 290 | 274 | 10400 | 0 | 229674.7 | 25855 | 0 | 0 | 0 | 1 |
| steady | 0 | c_no_log_context | 0.875 | 0.875 | 0.875 | 0.988 | 290 | 282 | 8080 | 0 | 193684.3 | 37156 | 0 | 1 | 0 | 0 |
| steady | 0 | d_no_replay_context | 0.875 | 0.875 | 0.875 | 0.988 | 290 | 282 | 8080 | 0 | 194039.7 | 40808 | 290 | 1 | 0 | 0 |
| steady | 0 | e_weighted_old_context | 0.875 | 0.875 | 0.875 | 0.988 | 290 | 282 | 8080 | 0 | 194493.7 | 39439 | 290 | 1 | 0 | 0 |
| steady | 0 | f_large_capacity | 0.875 | 0.875 | 0.875 | 0.964 | 290 | 274 | 10400 | 0 | 227500.3 | 25790 | 0 | 0 | 0 | 1 |
| steady | 1 | A_minimal | 0.875 | 0.875 | 0.875 | 1.000 | 284 | 274 | 9112 | 0 | 227839.4 | 25895 | 0 | 0 | 0 | 0 |
| steady | 1 | B_fresh | 0.625 | 1.000 | 1.000 | 1.000 | 192 | 192 | 0 | 0 | 81792.1 | 18304 | 0 | 0 | 0 | 0 |
| steady | 1 | E_early_context | 0.938 | 0.938 | 0.938 | 0.988 | 286 | 278 | 9695 | 0 | 208838.3 | 34876 | 286 | 0 | 0 | 0 |
| steady | 1 | a_first_contradiction | 0.875 | 0.875 | 0.875 | 1.000 | 284 | 274 | 9112 | 0 | 213983.9 | 26082 | 0 | 0 | 0 | 0 |
| steady | 1 | b_old_before_new | 0.875 | 0.875 | 0.875 | 1.000 | 284 | 274 | 9112 | 0 | 227300.0 | 25960 | 0 | 0 | 0 | 0 |
| steady | 1 | c_no_log_context | 0.938 | 0.938 | 0.938 | 0.988 | 286 | 278 | 9695 | 0 | 208846.7 | 31474 | 0 | 0 | 0 | 0 |
| steady | 1 | d_no_replay_context | 0.938 | 0.938 | 0.938 | 0.988 | 286 | 278 | 9695 | 0 | 208906.6 | 34872 | 286 | 0 | 0 | 0 |
| steady | 1 | e_weighted_old_context | 0.938 | 0.938 | 0.938 | 0.988 | 286 | 278 | 9695 | 0 | 211949.6 | 34891 | 286 | 0 | 0 | 0 |
| steady | 1 | f_large_capacity | 0.875 | 0.875 | 0.875 | 1.000 | 284 | 274 | 9112 | 0 | 228620.9 | 25895 | 0 | 0 | 0 | 0 |
| steady | 2 | A_minimal | 0.938 | 1.000 | 1.000 | 1.000 | 278 | 265 | 10126 | 0 | 238737.2 | 25562 | 0 | 0 | 0 | 1 |
| steady | 2 | B_fresh | 0.562 | 1.000 | 1.000 | 1.000 | 192 | 190 | 0 | 0 | 78796.7 | 18292 | 0 | 0 | 0 | 0 |
| steady | 2 | E_early_context | 0.625 | 1.000 | 1.000 | 1.000 | 294 | 287 | 9816 | 0 | 176933.7 | 40906 | 294 | 1 | 0 | 0 |
| steady | 2 | a_first_contradiction | 0.812 | 0.938 | 0.938 | 0.956 | 283 | 274 | 10126 | 0 | 199406.9 | 31360 | 0 | 1 | 1 | 0 |
| steady | 2 | b_old_before_new | 0.938 | 1.000 | 1.000 | 1.000 | 278 | 265 | 10126 | 0 | 243969.1 | 25628 | 0 | 0 | 0 | 1 |
| steady | 2 | c_no_log_context | 0.625 | 1.000 | 1.000 | 1.000 | 294 | 287 | 9816 | 0 | 177287.2 | 37316 | 0 | 1 | 0 | 0 |
| steady | 2 | d_no_replay_context | 0.625 | 1.000 | 1.000 | 1.000 | 294 | 287 | 9816 | 0 | 177737.1 | 40902 | 294 | 1 | 0 | 0 |
| steady | 2 | e_weighted_old_context | 0.625 | 1.000 | 1.000 | 1.000 | 294 | 287 | 9816 | 0 | 178008.2 | 40923 | 294 | 1 | 0 | 0 |
| steady | 2 | f_large_capacity | 0.938 | 1.000 | 1.000 | 1.000 | 278 | 265 | 10126 | 0 | 236557.1 | 25562 | 0 | 0 | 0 | 1 |

Checkpoint curves at 0/16/32/64/128 (median over worlds): change `B_fresh`/`E`/`a`/`c`/`d`/`e`
start 0.000 and reach 0.375..1.000 at 64 and 1.000 at 128, while `A`/`b`/`f` stay 0.000 at
0/16/32/64 and reach only 0.000..0.250 at 128 (per-seed values in manifest). Steady all arms
are near saturation at 0/16/32/64/128 (e.g. `A` 0.812..1.000 at c0 and 0.875..1.000 at c128;
`E` 0.375..0.688 at c0 and 0.875..1.000 at c128), with `B_fresh` lower at c0/c32. Recovery to
0.5 in change: `B_fresh` 48..64 (seed0/1/2 medians 64/64/48), `E`/`a`/`c`/`d`/`e` 64..64
(range 32..128), `A`/`b`/`f` none or 96..128 (seed1 A/b/f 96, seed2 A/b/f 128, seed0 none).
Experiences per world-seed 278..294 (A/context) vs 192 (B_fresh), own=experiences, delivered=0
for all arms; updates/predictions differ as in the table; replays reported by
`i1_life._replays` are 0 for every arm (TrackedContext repair/replay never triggered; see
`replays` limitation below). `log` is 286..294 entries for `E`/`d`/`e`, 0 for `A`/`b`/`f` and
`c`; state bytes at return are 25.6..26.7 KB (`A`/`b`/`f`), 39.7..41.7 KB (`E`/`c`/`d`/`e`),
31.4..36.8 KB (`a`). Context counts/creations: `A`/`b`/`f` keep 1 cause with 0 switches/0
creates/0 evictions (change rejected 8..11) and `f_large_capacity` shows identical behavior;
`E`/`c`/`d`/`e` have 2..3 contexts with 1..2 switches (and `a_first_contradiction` 2..3
causes/2 switches/2 creates), with 0 evictions in every arm. Old-skill-A task retention in
change is not preserved by any arm: `A` old_b 0.812/0.438/0.812 -> old_ret 0.438/0.250/0.438,
`E` 0.375/0.688/0.500 -> 0.250/0.312/0.438, `a` 0.500/0.438/0.688 -> 0.250/0.312/0.438, and
probe_loss medians 0.253..0.626 (drop >=0.2; `B_fresh` improves, probe_loss -0.310), so D4
retention constraint fails in change for all active arms; in steady old-task/probe median
losses are <0.2 (probe_loss -0.114..0.000, old_ret 0.938..1.000 for E/a/c/d/e and
0.875..1.000 for A/b/f) with at most 1 total non-stage switch in seeds 0/2 (0 in seed1) for
E/a/c/d/e and 0 for A/b/f, and steady E-A median solved difference 0.000 [-0.500..0.125].

## What the run shows and does not show (after)

- **D1 (reference gain)**: `E_early_context - A_minimal` paired median in change is +0.750
  [0.000..1.000], but 17 of 18 change world-seeds are `ceiling` (`B_fresh=1.000`; only world 5
  seed 0 is `other` with fresh 0.500). By the registered strata rule those 17 ceiling rows are
  inconclusive for causal architecture claims and only the single `other` row (E-A +0.25,
  a-A +0.25) supports the gain causally; steady E-A median is 0.000 [-0.500..0.125]. Thus the
  registered numerical D1 threshold is met, but the non-saturated evidence is thin (n=1 change
  other row) and a ceiling/100% control is still required; it is not a general superiority claim.
- **D2/D3 (which single factor)**: `a_first_contradiction` reproduces the gain by median
  (`a - A` change median +0.750 [-0.250..1.000], `E - a` median 0.000 [-1.000..0.750]; pooled
  62/72 vs E 65/72; on the single `other` row a=E=0.500). All E-derived single-factor
  ablations have **exactly identical solved rates to E in every one of the 36 rows**
  (`E - c = E - d = E - e = 0.000`): removing the observation log/history (`c`), disabling
  source repair/replay (`d`), or changing old-context selection to highest weight (`e`) does
  not change solved rate; they differ only in memory (`c` saves ~2 KB/log=0, `d`/`e` keep log
  ~290 entries; `replays=0` in E in every row so repair never fired). `b_old_before_new` and
  `f_large_capacity` are **exactly identical to A in every row** (`b - A = f - A = 0.000`),
  because the baseline latent gate never switches/creates on this family (0 switches, 0
  creates, 0 evictions, 1 context; rejected 8..11), so creation competition (b) and the
  capacity-4 limit (f) are dormant here. The factor that accounts for the gain is therefore
  the **switch moment/evidence-odds gate (a)**; history/log, replay, old selection, creation
  competition and capacity are not causal on this family (negative/inconclusive for those
  factors). Residual differences between `a` and `E` on two change world-seeds (E-a -0.75 at
  5/2 and +0.50 at 4/0, spread -1.000..0.750) show the early-switch latent is not bit-identical
  to `TrackedContext`; the median difference is <0.2 and the single change `other` row ties.
- **Marked diagnostics/oracles**: `diag_remove_old_conflicting` and
  `diag_zero_old_knowledge` solve 70/72 = 0.972 in change (matching `B_fresh` 70/72) and
  142/144 vs 123/144 in steady; marked `diag_diagnostic_model` and `diag_ceiling` solve 1.000
  in both scenarios. They are privileged analyses, never agent arms; the 1.000 ceiling is
  expected and not superiority evidence.
- **Retention/false changes/uncertainty**: In change every active arm loses old skill-A task
  rate and unchanged-probe accuracy by >=0.2 relative to pre-B (D4 fails for A and E alike;
  E does not preserve old task performance better than A by >=0.2; old_ret medians 0.25..0.438,
  probe_loss 0.253..0.626), while steady shows no >=0.2 loss and no solved difference (median
  0.000). Differences <0.2 are reported as inconclusive, not negative; failure to reach 0.2 is
  kept apart from statistical uncertainty (wide per-world ranges and Wilson intervals reported;
  small 6-world x 3-seed sample, no CI/p-value claim). Shared-host parallel CPU is not citable;
  experiences/updates/predictions/replays/state bytes/memory components are reported separately
  per seed and per world above and in the manifest.
- **Limits**: 6 worlds x 3 seeds x 4 tasks is small; change fresh is saturated (`ceiling` 17/18)
  so the main causal support is one `other` row plus the ceiling-consistent directional result;
  the `partial` family with NT3's 128 B observations reaches fresh 70/72 = 0.972 (CAL7
  calibrated at 64 observations with fresh 0.517), so a lower-budget/harder non-saturated
  control is the next requirement before any generalization or promotion claim; baseline
  latent's zero-switch behavior means (b)/(f) ablations did not exercise their rules and are
  untested outside the dormant regime; `TrackedContext` repair/replay never triggered
  (`replays=0`), so (d) is tested only as a no-op on this protocol; diagnostic labels/conflicts
  are evaluator diagnostics, not causal proof; `test` was never used and remains refused.
- **Decision (D5)**: No mechanism is promoted to the default runtime, no automatic next wave,
  existing results/thresholds/manifests untouched. The switch-moment/evidence-odds gate (a) is
  the single factor reproducing the E gain within 0.2 by median and on the single change
  `other` row; the next smallest test (only after owner approval/written proposal) is a
  non-saturated lower-B-budget/harder partial control comparing `A_minimal`, `E_early_context`
  and `a_first_contradiction` (the existing parameter/rule change only, no new algorithm), to
  confirm the gate effect outside the fresh ceiling; history/log/replay/old-selection/capacity
  are not pursued as causes on this evidence (log cost is recorded).

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: on frozen CAL7 partial with reused NT3 protocol, the E-over-A solved-rate gain is reproduced numerically in change (E-A median +0.75[0..1]; pooled 0.903 vs 0.208) but 17/18 change rows are fresh ceiling and only one `other` row (E-A +0.25) is non-saturated causal evidence; `a_first_contradiction` alone reaches the same median (+0.75 vs A; E-a median 0.000[-1..0.75]; pooled 0.861) and ties E on that other row; `b_old_before_new`/`f_large_capacity` equal A exactly (baseline latent never switches/creates; 0 evictions), while `c_no_log_context`/`d_no_replay_context`/`e_weighted_old_context` equal E exactly (replays 0; log is memory cost ~2 KB/290 entries only). Scope is this controlled 6-world val protocol; no `test`, no general-intelligence/mechanism-promotion claim. |
| 2-3 | Leakage/controls: agent arms saw only `(item,op,result)` observations/planner state/task rewards; all 36 rows passed ordered SHA-256 B/return stream checks across every arm and `B_fresh` and 128+64 budget; diagnostics use truth only on marked deep copies/ceiling; `test` refused by API and CLI; mechanism tests execute real sequences, check early-switch/old-before-new/no-log/no-replay/weighted-old/capacity differences, end-to-end schema/hashes/render and refusal. |
| 4-5 | Difficulty/fairness: change `B_fresh` 70/72=0.972 (ceiling 17/18, other 1/18, floor 0) is saturated; per the registered rule ceiling rows are inconclusive and only the one `other` row supports causal comparison; steady has 12 ceiling/6 other, no floor, and E-A median 0.000. Same worlds/seeds/tasks/streams/budgets; experiences/own/delivered/updates/predictions/replays/CPU/state/memory separate; differences <0.2 inconclusive; shared-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out old I1 skill-A tasks/probes and frozen partial tasks; 6x3x4 small sample, per-world/seed rows, per-seed ranges and descriptive Wilson intervals, no CI/p-value; one uninterrupted Resident per arm, all diagnostics/self-acquisition on copies; all arms own=experiences, delivered=0; `replays=0` in every arm and E log 286..294 entries vs c 0, state bytes 25.6..44.6 KB; change retention loss >=0.2 for all active arms (A and E alike), steady no >=0.2 loss. |
| 9 | Next smallest test: because 17/18 change rows are ceiling and baseline latent never switches, the smallest discriminating test is a pre-registered non-saturated lower-B-budget (e.g. <=64 observations) or harder partial control comparing only `A_minimal`, `E_early_context` and `a_first_contradiction`, with the single existing switch-moment/evidence-gate change proposed to the owner; do not add replay/log/selection/capacity mechanisms or promote anything to the default runtime; negative/inconclusive factors recorded and `test` stays unused. |
