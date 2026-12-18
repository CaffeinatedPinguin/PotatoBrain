# CTX2: early reaction to contradiction on frozen CAL7 `partial` with retention and memory checks (`val`)

New experiment document and manifest for the I1 continuation. Existing protocols,
thresholds, commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md), [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md),
[i1-nt2.md](i1-nt2.md), [i1-nt3.md](i1-nt3.md), [i1-calibration-partial.md](i1-calibration-partial.md),
[i1-nt2b.md](i1-nt2b.md), [i1-retention.md](i1-retention.md), [i1-ret2.md](i1-ret2.md),
[i1-ctx1.md](i1-ctx1.md) and [i1-nt4.md](i1-nt4.md) are unchanged. Only `val` is used; `test`
is refused by the API and the CLI. `lab/i1_ctx2.py` is a thin adapter over the existing NT4
runner/protocol (`lab.i1_nt4` reusing `lab.i1_nt3`), the frozen CAL7 `partial` adapter
(`lab.i1_nt2b`/`lab.i1_calibration_partial`), existing `LatentModel`/`ModelAgent`/
`TrackedContext` and the existing CTX1 single-factor models (`AblationLatentModel` early switch
and `NoLogContext`). No learner, network, skill/SF feature, dependency or default-runtime change
is added; the shared runtime (`lab/i1_life.py`, `lab/skill_i0.py`, `lab/i1_nt3.py`,
`lab/i1_nt4.py`, `lab/i1_ctx1.py`) is not modified.

## Question and relation to existing experiments

Question: on the frozen CAL7 `partial` family at the NT4 train-selected main checkpoint 64, does
an **earlier reaction to contradiction** improve adaptation while preserving retention and
bounded memory cost, and is any retention gap caused by lost knowledge or by temporary lack of
access to the stored old context? CTX1 found on a saturated 128-observation pilot (17/18 change
world-seeds fresh ceiling) that `a_first_contradiction` reproduced the `E_early_context` median
gain and that `c_no_log_context` matched `E` behaviour without its observation log, while
`b_old_before_new` and `f_large_capacity` equalled `A_minimal`. NT4 then established a
majority-`other` main checkpoint 64 on `train` and replicated a partial `E` gain over `A` on
`val` (`+0.250` median, never beating fresh) but failed retention/memory checks. CTX2 is the
decisive follow-up on that non-saturated NT4 protocol: it compares only the arms needed to
answer the question (`A_minimal`, `B_fresh`, `C_overwrite`, `E_early_context`,
`a_first_contradiction`, `c_no_log_context`), keeps checkpoint 64 fixed from NT4 (not chosen on
`val`), separates matched streams from self-acquisition, reports `change`, `steady` and the
`A -> B -> A` return, and adds one marked privileged copy diagnostic with the old context active
to separate knowledge loss from temporary access failure.

### Sources actually read (2026-12-18)

- Local [research-validity.md](research-validity.md) checklist, [i1-ctx1.md](i1-ctx1.md) and
  [i1-nt4.md](i1-nt4.md) results/limits were read this round; existing local model code
  (`lab/skill_belief.py`, `lab/skill_context.py`, `lab/skill_latent.py`,
  `lab/skill_latent_life.py`) and runner code (`lab/i1_nt3.py`, `lab/i1_nt4.py`,
  `lab/i1_ctx1.py`, `lab/i1_nt2.py`) were inspected.
- No external source was read this round; no other literature is cited.

### Reused code and the new diagnostic

- `A_minimal`: existing minimal I1e resident with `LatentModel(seed, capacity=4)`.
- `B_fresh`: same minimal fresh architecture receiving the identical B and return streams.
- `C_overwrite`: existing `ModelAgent` (last result overwrites immediately).
- `E_early_context`: existing `TrackedContext` (immediate switch/create on exact contradiction).
- `a_first_contradiction`: CTX1 `AblationLatentModel(seed, capacity=4, early=True)` (same latent
  model/selection/creation/capacity; switches/creates on the first exact contradiction).
- `c_no_log_context`: CTX1 `NoLogContext` (`TrackedContext` without `log`/`histories`, so no
  replay/repair and no observation-log memory; same immediate switch/creation).
- `diag_old_context` (NEW, marked privileged/oracle copy): a deep copy of `E_early_context`
  captured at the main checkpoint 64; the stored context with the most exact predictions matching
  the old world truth on the old held-out probe pairs is made active, then the normal frozen
  evaluation is run on that copy. It never runs as an agent arm. If the old-context copy restores
  old skill-A task/probe performance by `>= 0.2` over actual `E`, the old knowledge is present but
  was not accessed; if not, the old knowledge is not recoverable by old-context selection.
- Existing NT4 diagnostics are kept marked and copy-only: `diag_remove_old_conflicting`
  (privileged/oracle), `diag_zero_old_knowledge` (privileged non-oracle),
  `diag_diagnostic_model` (privileged/oracle) and the evaluation-only `diag_ceiling`
  (privileged/oracle).

### Protocol, streams and separate measures

- Frozen family: CAL7 `partial` (`partial_gadgets`, two independent depth-4 composition gadgets,
  two tasks per gadget, `NEW_TASKS=4`) verified on `val` by CAL7; no new calibration or val
  tuning. NT4 protocol is reused unchanged: prior stages 1, 2 and 5 of one uninterrupted minimal
  `Resident` per arm on the old I1 world, then 128-observation B stream with checkpoints
  `0/16/32/64/128`, then 64-observation return A stream (`A -> B -> A`).
- Scenarios: `change` (B target is the frozen CAL7 partial world/tasks, return is the old I1
  world) and `steady` (no-change control with the old I1 world for both B and return).
- **Main checkpoint 64** is fixed from the NT4 train-only pre-registered rule (13/24 train
  `other` rows, pooled fresh 0.562) and is not chosen or changed on `val`; full curves remain
  descriptive.
- B and return streams are generated once per world-seed by the neutral fresh minimal `gap_voi`
  acquirer and fed identically to every arm and `B_fresh`; ordered SHA-256 equality is required
  (`RuntimeError` on mismatch). Self-directed acquisition is assessed separately on deep copies
  of each mechanism arm with its own stream hash and is never mixed into matched comparisons.
- Registered sample before any run: `val`, **10 worlds (`0..9`) × 3 seeds (`0,1,2`) = 30
  world-seed lives per scenario**, two scenarios, 4 frozen partial tasks per world (8 old skill-A
  assessment tasks), 128 B + 64 return observations, 6 agent arms + 5 marked diagnostics;
  `jobs=2` parallel world workers on the shared host. No `test`.
- Measures per world-seed: target frozen solved rate at checkpoints and main 64, recovery
  experiences to `NEW_TARGET=0.5`; path/prediction mismatch and nodes; old skill-A task rate and
  unchanged/changed probe accuracy before B, at main and after return; acquisition wrong
  predictions/conflicts/context changes/false changes; model counters (`switches`, `creates`,
  `evictions`, `rejected`, `decays`, `changes`); state bytes and memory components (`contexts`,
  `pairs`, `log`, `beliefs`, `pending`); experiences, own/delivered, updates, predictions,
  replays, organism vs diagnostic CPU and peak RSS separately; condition role metadata. CPU and
  RSS under shared/parallel load are **not citable**.

### Registered criteria and decisions before the run

Fixed here before any run and not changed after seeing results:

- **Practical threshold and uncertainty**: a paired solved-rate difference
  `condition - reference` is practically relevant only when its magnitude is `>= 0.2` on paired
  per-world-seed differences; differences `< 0.2` are inconclusive, not positive or negative
  claims. Report every world-seed row, per-seed medians/ranges and descriptive pooled Wilson 95%
  intervals over tasks (world-correlated, not a significance test). Failure to reach 0.2 is kept
  apart from statistical uncertainty. A 100% result requires a harder control and is not taken as
  superiority.
- **Fresh-rate strata and saturation control**: each world-seed is classified by its `B_fresh`
  solved rate at main 64 in that scenario as `floor` (`fresh=0`), `ceiling` (`fresh=1`) or
  `other` (`0<fresh<1`). Paired differences are reported overall, per seed, per scenario and per
  stratum with `n`; floor/ceiling rows are reported as inconclusive for causal architecture
  claims and only `other` rows support a causal adaptation claim. Because CTX1's 128-observation
  change pilot was fresh-saturated (`ceiling` 17/18), saturation is controlled here by the
  majority-other main 64 from NT4, explicit stratum counts for every summary, and recording
  ceiling/floor dominance if it occurs rather than claiming a mechanism result; no val retuning.
- **D1 (adaptation by earlier reaction)**: an arm improves adaptation if the paired median
  `X - A_minimal` solved rate in `change` at main 64 is `>= +0.2` (reported overall, per seed and
  in `other` rows); `a_first_contradiction` (and `E_early_context`) is compared with `A_minimal`
  and with each other (`|a - E| < 0.2` means equivalent on this family; `>= 0.2` is a practical
  difference). `C_overwrite - A_minimal` and `X - B_fresh` are reported as controls; exceeding
  fresh by `>= +0.2` needs replication on a harder control. In `steady` no adaptation gain is
  expected; solved changes are reported as no-change control data.
- **D2 (retention)**: retention is measured by old skill-A task rate and old unchanged-probe
  accuracy at main and after return relative to own pre-B and relative to `A_minimal`. Retention
  loss is declared if own loss from pre-B is `>= 0.2`, or the arm is `>= 0.2` below `A_minimal`
  at that checkpoint; an arm preserves retention only if no such loss occurs. All arms are
  reported separately with medians/ranges; failure on own pre-B of all arms (including A) is
  recorded as such, not hidden.
- **D3 (knowledge loss vs temporary access failure, privileged copy)**: on the marked
  `diag_old_context` copy of E at main 64, if its old-task rate or unchanged-probe accuracy is
  `>= 0.2` above actual E at main, the old knowledge is stored and retained but not accessed
  (temporary lack of access to the right context); if the gain is `< 0.2` (including zero/negative)
  old-context selection does not recover it and the loss is recorded as knowledge not recovered
  from the stored old context. This diagnostic is a privileged copy analysis only, never an agent
  arm and never a superiority claim.
- **D4 (memory cost, steady false changes)**: memory growth is flagged if return state bytes are
  `> 2x` baseline `A_minimal`, or any model component (`contexts`, pairs, `log`, `beliefs`,
  `pend`) exceeds `2x` baseline with `> 64` absolute excess (for contexts: `> max(4, 2x
  baseline)`). Memory cost is "limited" for an arm only if no flag is raised; state bytes,
  contexts, pairs, log and the `c_no_log_context` vs `E` log cost are reported separately. In the
  `steady` no-change control, a false-change failure is recorded if false context/cause switches,
  creates or changes exceed `A_minimal` by `>= 0.2` in paired differences; counters/medians are
  reported per seed.
- **D5 (what the result changes — decisions fixed before the run)**:
  - If `a_first_contradiction` (or `E`) reaches D1 (`+0.2` over A on the median, with
    non-saturated `other` support) and preserves retention (D2) and limited memory (D4) without
    steady false changes, record earlier reaction to contradiction as the effective ingredient
    on the frozen partial family; if `c_no_log_context` matches its adaptation within 0.2 with
    lower memory, the observation log/history is unnecessary cost and the no-log early-switch
    variant is the sufficient representation. The next step is only a written proposal to the
    owner to expose the single existing switch-moment/evidence-gate parameter on `LatentModel`
    and test it on a harder control; no new mechanism and no default-runtime change now.
  - If an arm gains adaptation but fails retention (D2) or memory (D4) or shows steady false
    changes, record the tradeoff and reject that mechanism as self-limiting; keep the minimal
    default. D3 `diag_old_context` separates access-only retention gaps from lost knowledge.
  - If D1 fails (`< +0.2` median or dominated by floor/ceiling strata), record a
    negative/inconclusive result on this family, do not tune on `val`, keep the minimal default
    and do not imply a mechanism gain; the next smallest test would be a written harder/lower-
    budget non-saturated control only after owner approval.
  - Regardless of outcome: no mechanism is promoted to the default runtime, no automatic next
    wave, existing results/thresholds/manifests are untouched, `test` stays unused, and all
    diagnostics/oracles remain marked copy-only.
- **Safety checks**: identical ordered SHA-256 B/return streams and budgets across every arm and
  `B_fresh`; any mismatch raises and invalidates the run; raw per-world-seed rows come from the
  JSON; timings under shared/parallel load are not citable; no local paths/user names in
  committed text.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: CTX1 identified the switch-moment/evidence gate as the single factor reproducing the `E` median gain, but on a fresh-saturated 128-observation pilot and with `c_no_log_context` equal to `E` only behaviourally. CTX2 decides on the NT4 non-saturated main checkpoint 64 whether earlier contradiction reaction really improves adaptation, whether old knowledge is lost or only inaccessible when retention drops, and whether the observation log can be removed at limited memory cost. This low-compute 10-world x 3-seed val pilot decides whether a written proposal for one existing switch-gate parameter is justified or the result stays negative/inconclusive; worth the compute instead of more saturated CTX1 screens. |
| 1 | Claim and limits: only the frozen CAL7 `partial_gadgets` family and old I1 world on `val`, existing minimal resident/planner/budgets, 128 B + 64 return observations, 4 partial tasks and 8 old skill-A assessment tasks per world-seed, 6 agent arms + 5 marked diagnostics; no `test`, no general intelligence, no new algorithm/mechanism, no default-runtime promotion, no biological claim. |
| 2 | Shortcuts/leakage: agent arms see only `(item, op, result)` observations, planner state and task outcomes; no rules, phase/scenario/family/gadget label, hidden state, reward-as-curiosity or diagnostic label reaches an agent arm. Matched B/return streams are generated once by a neutral fresh acquirer and checked by ordered SHA-256 across every arm and `B_fresh`; self-acquisition is separate; diagnostics use old/target truth only on marked deep copies and the marked ceiling; `test` is refused by API and CLI. |
| 3 | Controls: `A_minimal` is the strong current minimal baseline; `B_fresh` same architecture/streams without prior life; `C_overwrite` simple memory control; `E_early_context` current contextual control; `a_first_contradiction` and `c_no_log_context` single-factor ablations; `steady` no-change control; `diag_old_context` privileged copy tests old context access vs loss; marked NT4 copy diagnostics and true-model/ceiling; stream/budget equality checks. |
| 4 | Discriminating difficulty: main checkpoint 64 was selected on `train` by NT4's non-saturation rule and on NT4 `val` change had 18/30 `other`, 9 ceiling, 3 floor rows (steady 26/30 `other`); CTX2 still measures every row's fresh stratum, reports floor/ceiling/other counts and only treats `other` rows as causal support, recording saturation if it dominates instead of claiming a gain; differences `< 0.2` are inconclusive and a 100% result needs a harder control. |
| 5 | Fair comparison: same worlds, seeds, frozen tasks, prior life, observation order for matched comparisons, action/tick/node budgets and resident components except the named existing memory model/rule; experiences, own/delivered, updates, predictions, replays, organism/diagnostic CPU, state bytes/RSS and memory components reported separately; shared-host CPU/RSS not citable. |
| 6 | Generalization: only `val` world-seeds of the frozen CAL7 partial family plus old held-out skill-A tasks/probes; checkpoint 64 fixed from NT4 train selection, not chosen on val; no `test`; not a new task-family generalization claim. |
| 7 | Outcomes and uncertainty: per-world-seed rows, per-seed medians/ranges, checkpoint curves 0/16/32/64/128, descriptive pooled Wilson intervals, fresh-rate strata, paired differences, and failures/floor/ceiling flagged; 10x3x4 is small, so failure to reach 0.2 is kept apart from statistical uncertainty; no CI/p-value claim. |
| 8 | Lifelong/cost: one uninterrupted `Resident` per arm carries stages 1,2,5 then B and return A; diagnostics and self-acquisition run only on deep copies; experiences/own/delivered/updates/predictions/replays/CPU/state bytes/memory components reported apart; old-context diagnostic quantifies stored-vs-accessed old knowledge; default experience acquisition and runtime are unchanged. |
| 9 | Next smallest test: decided by D1-D5 before the run - if early reaction passes adaptation, retention and memory with no-log variant matching, only a written proposal for the single existing switch-gate parameter (owner approval, harder control) follows; a retention/memory tradeoff rejects the mechanism; failure of D1 or saturation dominance records negative/inconclusive and stops val tuning; no automatic next wave and `test` stays unused. |

## Results on `val` (10 worlds 0..9 x seeds 0,1,2 = 30 world-seed lives per scenario)

Run on 2026-12-18 in the `python:3.13.18-slim` gate container (`python 3.13.18`), base
commit `9e3eb61` with `dirty: yes` (worker harness does not commit). The canonical CLI is
`python -m lab.i1_ctx2 --split val --worlds 10 --seeds 0,1,2 --jobs 2 --level partial
--main-checkpoint 64 --commit 9e3eb61 --dirty yes --image python:3.13.18-slim --out
lab/runs/i1-ctx2-val.json`; the run was executed through a temporary probe in
`lab/tests/test_i1_ctx2.py` (removed before the final gate) under `timeout 900 bash
.task/test.sh fast` that called `lab.i1_ctx2.evaluate`, round-tripped the report to JSON and
printed compact tables derived from it. Raw JSON is git-ignored and not committed. All 60
world-seed rows passed the runner's ordered SHA-256 B/return stream and 128+64 budget checks
across every arm and `B_fresh`. Wall time was 245..279 s for repeated identical probe runs;
CPU/RSS are shared-host/parallel and **not citable**. Only `val` was used; `test` refused.

Strata at main 64: change `floor=3`, `ceiling=9`, `other=18`; steady `floor=0`,
`ceiling=4`, `other=26`. The registered criteria and D1-D5 decisions above were not changed.

### Pooled condition rates at main 64 (descriptive Wilson 95%, world medians/ranges)

| scenario | condition | solved/tasks | rate | Wilson95 | world med | world min..max |
|---|---|---|---|---|---|---|
| change | A_minimal | 12/120 | 0.100 | 0.058..0.167 | 0.000 | 0.000..0.750 |
| change | B_fresh | 72/120 | 0.600 | 0.511..0.683 | 0.500 | 0.000..1.000 |
| change | C_overwrite | 18/120 | 0.150 | 0.097..0.225 | 0.000 | 0.000..0.500 |
| change | E_early_context | 40/120 | 0.333 | 0.255..0.422 | 0.375 | 0.000..1.000 |
| change | a_first_contradiction | 47/120 | 0.392 | 0.309..0.481 | 0.500 | 0.000..1.000 |
| change | c_no_log_context | 40/120 | 0.333 | 0.255..0.422 | 0.375 | 0.000..1.000 |
| change | diag_remove_old_conflicting | 74/120 | 0.617 | 0.527..0.699 | 0.500 | 0.000..1.000 |
| change | diag_zero_old_knowledge | 72/120 | 0.600 | 0.511..0.683 | 0.500 | 0.000..1.000 |
| change | diag_diagnostic_model | 120/120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 |
| change | diag_ceiling | 120/120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 |
| change | diag_old_context | 30/120 | 0.250 | 0.181..0.334 | 0.000 | 0.000..1.000 |
| steady | A_minimal | 213/240 | 0.887 | 0.841..0.922 | 0.875 | 0.500..1.000 |
| steady | B_fresh | 150/240 | 0.625 | 0.562..0.684 | 0.688 | 0.250..1.000 |
| steady | C_overwrite | 214/240 | 0.892 | 0.846..0.925 | 1.000 | 0.375..1.000 |
| steady | E_early_context | 197/240 | 0.821 | 0.767..0.864 | 0.938 | 0.375..1.000 |
| steady | a_first_contradiction | 202/240 | 0.842 | 0.790..0.882 | 0.875 | 0.250..1.000 |
| steady | c_no_log_context | 197/240 | 0.821 | 0.767..0.864 | 0.938 | 0.375..1.000 |
| steady | diag_remove_old_conflicting | 236/240 | 0.983 | 0.958..0.994 | 1.000 | 0.750..1.000 |
| steady | diag_zero_old_knowledge | 152/240 | 0.633 | 0.571..0.692 | 0.625 | 0.250..1.000 |
| steady | diag_diagnostic_model | 240/240 | 1.000 | 0.984..1.000 | 1.000 | 1.000..1.000 |
| steady | diag_ceiling | 240/240 | 1.000 | 0.984..1.000 | 1.000 | 1.000..1.000 |
| steady | diag_old_context | 190/240 | 0.792 | 0.736..0.838 | 0.875 | 0.125..1.000 |

### Paired effects at main 64 (median [min..max] over 30 world-seeds)

| scenario | pair | solved diff | retention (old task) diff |
|---|---|---|---|
| change | B_fresh-A | +0.500 [0.000..1.000] | -0.250 [-1.000..0.000] |
| change | C_overwrite-A | 0.000 [-0.500..0.500] | 0.000 [-0.375..0.375] |
| change | E_early_context-A | +0.250 [-0.500..1.000] | -0.250 [-1.000..0.000] |
| change | a_first_contradiction-A | +0.250 [-0.500..1.000] | -0.250 [-1.000..0.000] |
| change | c_no_log_context-A | +0.250 [-0.500..1.000] | -0.250 [-1.000..0.000] |
| change | diag_remove_old_conflicting-A | +0.500 [0.000..1.000] | -0.250 [-1.000..0.000] |
| change | diag_zero_old_knowledge-A | +0.500 [0.000..1.000] | -0.250 [-1.000..0.000] |
| change | diag_diagnostic_model-A | +1.000 [0.250..1.000] | -0.250 [-1.000..0.000] |
| change | diag_ceiling-A | +1.000 [0.250..1.000] | -0.250 [-1.000..0.000] |
| change | diag_old_context-A | 0.000 [-0.500..1.000] | 0.000 [-1.000..0.625] |
| change | C_overwrite-fresh | -0.500 [-1.000..0.500] | - |
| change | E_early_context-fresh | 0.000 [-1.000..0.000] | - |
| change | a_first_contradiction-fresh | 0.000 [-1.000..0.000] | - |
| change | c_no_log_context-fresh | 0.000 [-1.000..0.000] | - |
| steady | B_fresh-A | -0.250 [-0.750..0.250] | -0.250 [-0.750..0.250] |
| steady | C_overwrite-A | 0.000 [-0.500..0.500] | 0.000 [-0.500..0.500] |
| steady | E_early_context-A | 0.000 [-0.500..0.250] | 0.000 [-0.500..0.250] |
| steady | a_first_contradiction-A | 0.000 [-0.750..0.125] | 0.000 [-0.750..0.125] |
| steady | c_no_log_context-A | 0.000 [-0.500..0.250] | 0.000 [-0.500..0.250] |
| steady | diag_remove_old_conflicting-A | +0.125 [0.000..0.375] | +0.125 [0.000..0.375] |
| steady | diag_zero_old_knowledge-A | -0.250 [-0.750..0.250] | -0.250 [-0.750..0.250] |
| steady | diag_diagnostic_model-A | +0.125 [0.000..0.500] | +0.125 [0.000..0.500] |
| steady | diag_ceiling-A | +0.125 [0.000..0.500] | +0.125 [0.000..0.500] |
| steady | diag_old_context-A | 0.000 [-0.875..0.250] | 0.000 [-0.875..0.250] |
| steady | C_overwrite-fresh | +0.250 [-0.375..0.750] | - |
| steady | E_early_context-fresh | +0.188 [-0.375..0.750] | - |
| steady | a_first_contradiction-fresh | +0.125 [-0.125..0.750] | - |
| steady | c_no_log_context-fresh | +0.188 [-0.375..0.750] | - |

`a_first_contradiction` and `c_no_log_context` have exactly the same solved rate as
`E_early_context` on all 18 change `other` rows (and `c` equals `E` in every one of the 60
rows); overall change `a-E` median is 0.000 [-0.500..1.000] and steady `a-E` median 0.000
[-0.500..0.500]. Per-world-seed solved rates for all 11 conditions and old/probe values for
`A,C,E,a,c,diag_old_context` are in the raw rows of
[i1-ctx2-manifest.txt](../results/i1-ctx2-manifest.txt).

### Fresh-rate strata (paired solved median [min..max])

| scenario | stratum | n | a-A | E-A | C-A | c-A | a-fresh | E-fresh | c-fresh | diag_old-A |
|---|---|---|---|---|---|---|---|---|---|---|
| change | floor | 3 | 0.000 [0..0] | 0.000 [0..0] | 0.000 [0..0.5] | 0.000 [0..0] | 0.000 [0..0] | 0.000 [0..0] | 0.000 [0..0] | 0.000 [0..0] |
| change | ceiling | 9 | +1.000 [-0.5..1] | +0.250 [-0.5..1] | 0.000 [-0.5..0.25] | +0.250 [-0.5..1] | 0.000 [-1..0] | -0.750 [-1..0] | -0.750 [-1..0] | 0.000 [-0.5..1] |
| change | other | 18 | +0.250 [-0.25..0.5] | +0.250 [-0.25..0.5] | 0.000 [-0.25..0.25] | +0.250 [-0.25..0.5] | 0.000 [-0.5..0] | 0.000 [-0.5..0] | 0.000 [-0.5..0] | 0.000 [-0.25..0.5] |
| steady | ceiling | 4 | 0.000 [0..0] | 0.000 [-0.25..0.125] | 0.000 [-0.25..0] | 0.000 [-0.25..0.125] | -0.062 [-0.125..0] | 0.000 [-0.375..0] | 0.000 [-0.375..0] | -0.125 [-0.25..0] |
| steady | other | 26 | 0.000 [-0.75..0.125] | 0.000 [-0.5..0.25] | 0.000 [-0.5..0.5] | 0.000 [-0.5..0.25] | +0.250 [-0.125..0.75] | +0.250 [-0.375..0.75] | +0.250 [-0.375..0.75] | 0.000 [-0.875..0.25] |

### Old-context diagnostic (privileged copy of E at main 64)

All 10/10 worlds per seed had an available old context. Change median context count was 2
(seed medians; range 2..3), steady 1..2; the selected old-context index median was 1/1/0
(seeds 0/1/2) in change and 0 in steady. `gain = diag_old_context - E_actual`.

| scenario | seed | E_old_task | diag_old_task | gain_old_task | E_probe | diag_probe | gain_probe | diag_solved | diag_idx | diag_ctx |
|---|---|---|---|---|---|---|---|---|---|---|
| change | 0 | 0.000 | 0.000 | 0.000 | 0.337 | 0.420 | 0.000 | 0.500 | 1.0 | 2.0 |
| change | 1 | 0.000 | 0.000 | 0.000 | 0.301 | 0.531 | 0.163 | 0.000 | 1.0 | 2.0 |
| change | 2 | 0.000 | 0.250 | 0.250 | 0.325 | 0.625 | 0.296 | 0.000 | 0.0 | 2.0 |
| steady | 0 | 0.938 | 0.938 | 0.000 | 1.000 | 1.000 | 0.000 | 0.938 | 0.0 | 1.0 |
| steady | 1 | 1.000 | 0.938 | 0.000 | 0.966 | 0.976 | 0.000 | 0.938 | 0.0 | 1.0 |
| steady | 2 | 0.750 | 0.750 | 0.000 | 0.897 | 0.943 | 0.000 | 0.750 | 0.0 | 1.0 |

Overall across 18 change rows the probe gain median is +0.239 [0.000..0.907] (`>= 0.2`),
while the old-task gain median is 0.000 [0.000..1.000]; in steady both medians are 0.000.
Thus old-context selection recovers unchanged-probe knowledge on average above the 0.2
threshold (and both old task and probe in seed 2), but does not generally recover old
skill-A task rate; the retention gap is a mixture of partly stored-but-not-accessed old
knowledge and knowledge not recovered by old-context selection, not one uniform loss.

### Retention and memory checks (main/return deltas; median [min..max])

| scenario | arm | old_loss_main | old_loss_return | probe_loss_main | probe_loss_return | main_bytes | return_bytes | ratio | state_2x | comp_growth |
|---|---|---|---|---|---|---|---|---|---|---|
| change | C_overwrite | 0.500 [-0.5..0.75] | 0.312 [-0.5..0.75] | 0.306 [0.1..0.465] | 0.205 [0..0.372] | 20239 | 26326 | 0.982 | 0/30 | 0/30 |
| change | E_early_context | 0.625 [0..1] | 0.188 [-0.875..1] | 0.598 [0..0.925] | 0.186 [-0.295..0.698] | 31390 | 44390 | 1.647 | 0/30 | 30/30 |
| change | a_first_contradiction | 0.625 [0..1] | 0.312 [-0.75..1] | 0.588 [-0.045..0.884] | 0.188 [-0.477..0.698] | 25868 | 36946 | 1.372 | 0/30 | 0/30 |
| change | c_no_log_context | 0.625 [0..1] | 0.188 [-0.875..1] | 0.598 [0..0.925] | 0.186 [-0.295..0.698] | 29772 | 41110 | 1.523 | 0/30 | 0/30 |
| steady | C_overwrite | -0.250 [-0.75..0.25] | -0.375 [-0.75..0.125] | 0.000 [-0.182..0.05] | -0.024 [-0.182..0.025] | 19690 | 25442 | 0.986 | 0/30 | 0/30 |
| steady | E_early_context | -0.312 [-0.875..0.25] | -0.375 [-0.875..0.625] | -0.011 [-0.477..0.225] | -0.025 [-0.568..0.372] | 26394 | 39008 | 1.442 | 0/30 | 30/30 |
| steady | a_first_contradiction | -0.250 [-0.875..0.5] | -0.250 [-0.875..0.875] | -0.059 [-0.75..0.341] | -0.050 [-0.75..0.489] | 20185 | 31173 | 1.109 | 0/30 | 0/30 |
| steady | c_no_log_context | -0.312 [-0.875..0.25] | -0.375 [-0.875..0.625] | -0.011 [-0.477..0.225] | -0.025 [-0.568..0.372] | 24680 | 36298 | 1.310 | 0/30 | 0/30 |

`A_minimal` also loses old tasks on change (per-seed old pre/main medians 0.812/0.188,
0.562/0.250, 0.750/0.312) and probes (0.943/0.650, 0.938/0.610, 0.929/0.662), so every
active arm fails absolute own-pre-B retention on change; early arms E/a/c are additionally
-0.250 below A old-task retention at main (pair median), while C matches A (0.000). In steady
no arm has >=0.2 own loss. Memory: E fails component growth in 30/30 rows both scenarios
(log 286..292 vs A 0; state-bytes ratio 1.647/1.442 < 2x); C, a and c pass both state-bytes
and component checks (c removes E's log: state bytes 41110 vs 44390 change, 36298 vs 39008
steady, log 0). `diag_old_context` is a marked privileged copy only.

Acquisition/no-change counters (per-seed medians): change conflicts/context changes
B-phase: A/C `b_conf` 5.0..5.5, `b_ctx` 0; E/a/c `b_conf` 1.0, `b_ctx` 1.0; `b_false` 0
everywhere; model switches main/return E/a/c 1.0/1.0..2.0, creates for a 1.0/1.0..2.0.
Steady: B-phase conflicts/context changes are 0 for all arms/seeds except E and c seed 2
(1.0/1.0), false_changes 0 everywhere; model switches during return are 1.0 for E and c
seed 2, 0.5/1.0 for a seed 0/2 (a creates 0.5 seed 2), 0 for A and C; steady solved
difference is 0.000 for all arms. All arms have replays=0, delivered=0, own=experiences.

### Per-seed rows (medians over 10 worlds; CPU/RSS not citable)

| scenario | seed | arm | main | self_main | rec | self_rec | old pre/main/ret | probe pre/main/ret |
|---|---|---|---|---|---|---|---|---|
| change | 0 | A_minimal | 0.000 | 0.000 | 128 | 128 | 0.812/0.188/0.438 | 0.943/0.650/0.753 |
| change | 0 | B_fresh | 0.500 | 0.500 | 64 | 64 | 0.000/0.000/0.188 | 0.000/0.337/0.488 |
| change | 0 | C_overwrite | 0.125 | 0.125 | 128 | 128 | 0.625/0.188/0.375 | 0.977/0.651/0.707 |
| change | 0 | E_early_context | 0.500 | 0.000 | 64 | 128 | 0.562/0.000/0.438 | 0.955/0.337/0.728 |
| change | 0 | a_first_contradiction | 0.500 | 0.000 | 64 | 128 | 0.688/0.000/0.500 | 0.918/0.349/0.688 |
| change | 0 | c_no_log_context | 0.500 | 0.000 | 64 | 128 | 0.562/0.000/0.438 | 0.955/0.337/0.728 |
| change | 1 | A_minimal | 0.000 | 0.250 | 96 | 64 | 0.562/0.250/0.250 | 0.938/0.610/0.743 |
| change | 1 | B_fresh | 0.500 | 0.500 | 64 | 64 | 0.000/0.000/0.062 | 0.000/0.301/0.506 |
| change | 1 | C_overwrite | 0.125 | 0.250 | 64 | 128 | 0.750/0.125/0.375 | 0.955/0.637/0.740 |
| change | 1 | E_early_context | 0.125 | 0.250 | 128 | 96 | 0.562/0.000/0.250 | 0.952/0.301/0.676 |
| change | 1 | a_first_contradiction | 0.500 | 0.125 | 64 | 128 | 0.562/0.000/0.188 | 0.938/0.298/0.676 |
| change | 1 | c_no_log_context | 0.125 | 0.250 | 128 | 96 | 0.562/0.000/0.250 | 0.952/0.301/0.676 |
| change | 2 | A_minimal | 0.000 | 0.125 | 128 | 128 | 0.750/0.312/0.438 | 0.929/0.662/0.738 |
| change | 2 | B_fresh | 0.500 | 0.500 | 48 | 48 | 0.000/0.000/0.125 | 0.000/0.310/0.530 |
| change | 2 | C_overwrite | 0.000 | 0.125 | 128 | 64 | 0.625/0.312/0.438 | 0.940/0.659/0.723 |
| change | 2 | E_early_context | 0.125 | 0.250 | 128 | 128 | 0.625/0.000/0.438 | 0.907/0.325/0.635 |
| change | 2 | a_first_contradiction | 0.250 | 0.000 | 64 | 128 | 0.688/0.000/0.438 | 0.920/0.325/0.670 |
| change | 2 | c_no_log_context | 0.125 | 0.250 | 128 | 128 | 0.625/0.000/0.438 | 0.907/0.325/0.635 |
| steady | 0 | A_minimal | 0.875 | 1.000 | 0 | 0 | 0.812/0.875/1.000 | 0.943/0.976/1.000 |
| steady | 0 | B_fresh | 0.750 | 0.750 | 64 | 64 | 0.000/0.750/1.000 | 0.000/0.839/1.000 |
| steady | 0 | C_overwrite | 1.000 | 0.875 | 0 | 0 | 0.625/1.000/1.000 | 0.977/1.000/1.000 |
| steady | 0 | E_early_context | 0.938 | 0.875 | 0 | 0 | 0.562/0.938/1.000 | 0.955/1.000/1.000 |
| steady | 0 | a_first_contradiction | 0.875 | 0.875 | 0 | 0 | 0.688/0.875/1.000 | 0.918/0.988/0.988 |
| steady | 0 | c_no_log_context | 0.938 | 0.875 | 0 | 0 | 0.562/0.938/1.000 | 0.955/1.000/1.000 |
| steady | 1 | A_minimal | 0.875 | 0.875 | 0 | 0 | 0.562/0.875/1.000 | 0.938/1.000/1.000 |
| steady | 1 | B_fresh | 0.625 | 0.625 | 64 | 64 | 0.000/0.625/1.000 | 0.000/0.882/1.000 |
| steady | 1 | C_overwrite | 0.938 | 1.000 | 0 | 0 | 0.750/0.938/1.000 | 0.955/0.976/0.988 |
| steady | 1 | E_early_context | 1.000 | 0.938 | 0 | 0 | 0.562/1.000/1.000 | 0.952/0.966/0.988 |
| steady | 1 | a_first_contradiction | 0.875 | 0.875 | 0 | 0 | 0.562/0.875/1.000 | 0.938/0.988/1.000 |
| steady | 1 | c_no_log_context | 1.000 | 0.938 | 0 | 0 | 0.562/1.000/1.000 | 0.952/0.966/0.988 |
| steady | 2 | A_minimal | 0.938 | 0.875 | 0 | 0 | 0.750/0.938/1.000 | 0.929/0.977/1.000 |
| steady | 2 | B_fresh | 0.438 | 0.438 | 64 | 64 | 0.000/0.438/1.000 | 0.000/0.800/1.000 |
| steady | 2 | C_overwrite | 1.000 | 1.000 | 0 | 0 | 0.625/1.000/1.000 | 0.940/0.989/1.000 |
| steady | 2 | E_early_context | 0.750 | 1.000 | 0 | 0 | 0.625/0.750/1.000 | 0.907/0.897/1.000 |
| steady | 2 | a_first_contradiction | 0.812 | 0.875 | 0 | 0 | 0.688/0.812/1.000 | 0.920/0.975/1.000 |
| steady | 2 | c_no_log_context | 0.750 | 1.000 | 0 | 0 | 0.625/0.750/1.000 | 0.907/0.897/1.000 |

| scenario | seed | arm | exp | upd | pred | rep | org_cpu_us | eval_cpu_us | bytes | ctx | pairs | log | sw | cr | rej |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| change | 0 | A_minimal | 287 | 265 | 7474 | 0 | 406720 | 687466 | 26430 | 1 | 265 | 0 | 0 | 0 | 11 |
| change | 0 | B_fresh | 192 | 188 | 0 | 0 | 115056 | 366933 | 18365 | 1 | 188 | 0 | 0 | 0 | 2 |
| change | 0 | C_overwrite | 285 | 277 | 8132 | 0 | 400154 | 683570 | 26148 | 1 | 270 | 0 | 0 | 0 | 0 |
| change | 0 | E_early_context | 288 | 282 | 8132 | 0 | 171339 | 468194 | 43982 | 3 | 282 | 288 | 2 | 0 | 0 |
| change | 0 | a_first_contradiction | 288 | 279 | 8570 | 0 | 165327 | 502026 | 37345 | 3 | 279 | 0 | 2 | 2 | 0 |
| change | 0 | c_no_log_context | 288 | 282 | 8132 | 0 | 158019 | 444346 | 41248 | 3 | 282 | 0 | 2 | 0 | 0 |
| change | 1 | A_minimal | 282 | 262 | 8114 | 0 | 383858 | 648143 | 26924 | 1 | 262 | 0 | 0 | 0 | 7 |
| change | 1 | B_fresh | 192 | 190 | 0 | 0 | 129982 | 399300 | 18605 | 1 | 190 | 0 | 0 | 0 | 1 |
| change | 1 | C_overwrite | 284 | 276 | 8888 | 0 | 407838 | 614447 | 26411 | 1 | 270 | 0 | 0 | 0 | 0 |
| change | 1 | E_early_context | 286 | 282 | 9335 | 0 | 191116 | 466844 | 45201 | 3 | 282 | 286 | 2 | 0 | 0 |
| change | 1 | a_first_contradiction | 282 | 278 | 8876 | 0 | 149490 | 447709 | 37156 | 3 | 278 | 0 | 2 | 2 | 0 |
| change | 1 | c_no_log_context | 286 | 282 | 9335 | 0 | 179309 | 480109 | 41746 | 3 | 282 | 0 | 2 | 0 | 0 |
| change | 2 | A_minimal | 278 | 261 | 9218 | 0 | 410751 | 692915 | 26530 | 1 | 261 | 0 | 0 | 0 | 8 |
| change | 2 | B_fresh | 192 | 188 | 0 | 0 | 123356 | 422815 | 18421 | 1 | 188 | 0 | 0 | 0 | 1 |
| change | 2 | C_overwrite | 286 | 278 | 8425 | 0 | 418562 | 607429 | 26140 | 1 | 270 | 0 | 0 | 0 | 0 |
| change | 2 | E_early_context | 292 | 286 | 9092 | 0 | 208525 | 497250 | 41484 | 2 | 286 | 292 | 2 | 0 | 0 |
| change | 2 | a_first_contradiction | 280 | 274 | 9218 | 0 | 191955 | 439658 | 32928 | 2 | 274 | 0 | 2 | 1 | 0 |
| change | 2 | c_no_log_context | 292 | 286 | 9092 | 0 | 201120 | 530467 | 37867 | 2 | 286 | 0 | 2 | 0 | 0 |
| steady | 0 | A_minimal | 287 | 276 | 7474 | 0 | 242339 | 325823 | 25790 | 1 | 276 | 0 | 0 | 0 | 1 |
| steady | 0 | B_fresh | 192 | 191 | 0 | 0 | 83952 | 333942 | 18386 | 1 | 191 | 0 | 0 | 0 | 0 |
| steady | 0 | C_overwrite | 285 | 277 | 8132 | 0 | 240582 | 367777 | 25454 | 1 | 276 | 0 | 0 | 0 | 0 |
| steady | 0 | E_early_context | 288 | 280 | 8132 | 0 | 238944 | 452022 | 36775 | 2 | 279 | 288 | 1 | 0 | 0 |
| steady | 0 | a_first_contradiction | 288 | 276 | 8570 | 0 | 203077 | 370737 | 31524 | 2 | 276 | 0 | 1 | 1 | 0 |
| steady | 0 | c_no_log_context | 288 | 280 | 8132 | 0 | 217164 | 417975 | 33450 | 2 | 280 | 0 | 1 | 0 | 0 |
| steady | 1 | A_minimal | 282 | 267 | 8114 | 0 | 228172 | 361734 | 25759 | 1 | 267 | 0 | 0 | 0 | 0 |
| steady | 1 | B_fresh | 192 | 192 | 0 | 0 | 84790 | 287342 | 18332 | 1 | 192 | 0 | 0 | 0 | 0 |
| steady | 1 | C_overwrite | 284 | 276 | 8888 | 0 | 245729 | 307728 | 25531 | 1 | 274 | 0 | 0 | 0 | 0 |
| steady | 1 | E_early_context | 286 | 278 | 9335 | 0 | 214071 | 395798 | 37072 | 2 | 278 | 286 | 1 | 0 | 0 |
| steady | 1 | a_first_contradiction | 282 | 272 | 8876 | 0 | 228776 | 380283 | 26082 | 1 | 272 | 0 | 0 | 0 | 0 |
| steady | 1 | c_no_log_context | 286 | 278 | 9335 | 0 | 221403 | 367669 | 34028 | 2 | 278 | 0 | 1 | 0 | 0 |
| steady | 2 | A_minimal | 278 | 268 | 9218 | 0 | 242801 | 330786 | 25459 | 1 | 268 | 0 | 0 | 0 | 1 |
| steady | 2 | B_fresh | 192 | 190 | 0 | 0 | 83265 | 345992 | 18344 | 1 | 190 | 0 | 0 | 0 | 0 |
| steady | 2 | C_overwrite | 286 | 274 | 8425 | 0 | 248428 | 306562 | 25342 | 1 | 272 | 0 | 0 | 0 | 0 |
| steady | 2 | E_early_context | 292 | 278 | 9092 | 0 | 204842 | 417932 | 40456 | 2 | 278 | 292 | 1 | 0 | 0 |
| steady | 2 | a_first_contradiction | 280 | 272 | 9218 | 0 | 214709 | 344062 | 31182 | 2 | 272 | 0 | 1 | 1 | 0 |
| steady | 2 | c_no_log_context | 292 | 278 | 9092 | 0 | 207696 | 381584 | 36914 | 2 | 278 | 0 | 1 | 0 | 0 |

All arms: `own == experiences`, `delivered == 0`, `replays == 0`, `evictions == 0`;
`peak_rss_kib` was 37072..37084 process-level and not citable. Experiences/updates/
predictions and CPU/memory are reported apart; shared-host CPU is **not citable**.

## What the run shows and does not show (after)

- **D1 (adaptation)**: `a_first_contradiction`, `E_early_context` and `c_no_log_context`
  all have median `+0.250` solved rate over `A_minimal` in change at main 64 (paired
  ranges -0.500..1.000), including `+0.250` on the 18 non-saturated `other` rows
  (range -0.250..0.500); `C_overwrite - A` is 0.000. This meets the 0.2 practical
  threshold on the median and on `other` rows, but none beats `B_fresh` (median 0.000,
  range -1..0; pooled 40..47/120 vs fresh 72/120) and floor (3) / ceiling (9) rows remain
  flagged inconclusive. `a` and `E` are equivalent by median (`a - E` 0.000; identical
  solved rates on all 18 `other` rows); `c` has exactly `E`'s solved rates in all 60 rows.
  Earlier reaction to contradiction helps adaptation partially on this family, not as a
  general superiority claim and not above fresh.
- **D2 (retention)**: on change every active arm fails own pre-B retention (`old_loss_main`
  and `probe_loss_main` medians >= 0.2 for C/E/a/c, and A loses similarly), and the early
  arms E/a/c are additionally `-0.250` below A old-task retention at main; C matches A
  (0.000). In steady no arm has >= 0.2 own loss and all paired retention differences are
  0 or negative (no loss). So the adaptation gain is not accompanied by preserved absolute
  retention on change; the arm-level retention criterion fails, while the no-change
  control is clean on retention.
- **D3 (knowledge loss vs temporary access)**: the privileged `diag_old_context` copy of
  E at main recovers unchanged-probe accuracy by median `+0.239` [0.000..0.907] across
  change rows (`>= 0.2`) and old task rate by `+0.25`/`+0.296` (old task/probe) in seed 2
  and probe `+0.163` in seed 1; overall old-task median gain is 0.000 [0.000..1.000], and
  in steady the diagnostic matches E (gain 0.000). Thus part of the change retention gap is
  temporary lack of access to a stored old context (especially probe knowledge and seed 2),
  but old skill-A task recovery is not general: knowledge is partly stored-but-not-accessed
  and partly not recoverable by selecting the old context. E's `diag_old_context` solved
  rate on target tasks is 30/120 = 0.250 (median 0.000), confirming it is a copy analysis,
  not an adaptation arm.
- **D4 (memory and steady no-change)**: `E_early_context` fails component growth in 30/30
  rows in both scenarios (log 286..292 vs A 0; state-bytes ratio 1.647/1.442 < 2x).
  `a_first_contradiction` and `c_no_log_context` pass both state-byte and component checks
  (0/30; ratios 1.372/1.109 and 1.523/1.310), and `c` removes E's log at ~2.7..3.3 KB
  lower return state bytes with identical behaviour. `C_overwrite` is also clean (0.982/
  0.986). In steady, false prediction-change counters are 0 for every arm/seed, but model
  context switches occur for E/c (return seed 2 median 1.0; B-phase conflict/context
  change 1.0 seed 2) and for a (return switches 0.5/1.0 seed 0/2, creates 0.5 seed 2)
  while A and C have 0; this is recorded as a steady false-change failure for E/c/a on
  that counter, even though steady solved differences are 0.000.
- **D5 (marked diagnostics/oracles)**: change `diag_remove_old_conflicting` +0.500
  (74/120 = 0.617), `diag_zero_old_knowledge` +0.500 (72/120 = 0.600 = fresh),
  `diag_diagnostic_model` and marked `diag_ceiling` 120/120 = 1.000; steady deltas
  +0.125/-0.250/+0.125/+0.125. The 1.000 ceiling is expected and not superiority evidence;
  all diagnostics/oracles are marked deep copies, never agent arms.
- **Self-acquisition (separate copies)**: change self-main medians per seed 0/1/2 are
  A 0.000/0.250/0.125, C 0.125/0.250/0.125, E 0.000/0.250/0.250, a 0.000/0.125/0.000,
  c 0.000/0.250/0.250 (matched E main 0.500/0.125/0.125, a 0.500/0.500/0.250); steady
  self-main medians are A 1.000/0.875/0.875, C 0.875/1.000/1.000, E 0.875/0.938/1.000,
  a 0.875/0.875/0.875, c 0.875/0.938/1.000. They are never mixed into matched contrasts.
- **Decision (D5/D6)**: The earlier-reaction arms gain `+0.250` median adaptation over
  minimal on non-saturated `other` rows and `a`/`c` have limited memory, with `c` removing
  the log cost of `E`; but all active arms fail retention on change (early arms also
  `-0.250` below A; old-context diagnostic shows only partial access recovery, overall
  probe +0.239, old task 0.000) and E/c/a show steady context-switch/create activity vs
  A/C. Record a negative/tradeoff result: do not promote any mechanism to the default
  runtime, keep the minimal default, add no mechanism and run no automatic next wave.
  `E` is rejected on component growth; `c` and `a` match the adaptation median with bounded
  memory but fail retention and steady no-change checks. The log/history cost is
  unnecessary for the solved-rate gain (behaviourally identical to `c`), but no variant
  passes all constraints on this family; no val tuning. Next smallest test only after the
  owner's written approval: a harder/lower-budget non-saturated control of the remaining
  open retention/access question, not a mechanism promotion and not on `test`.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: on frozen CAL7 partial with NT4 main checkpoint 64 (change strata 3 floor/9 ceiling/18 other; steady 0/4/26), `a_first_contradiction`, `E_early_context` and `c_no_log_context` each gain median +0.250 solved over `A_minimal` in change (other +0.250; pooled 47/40/40 vs 12/120, fresh 72/120), a and c match E (a-E 0; c identical all 60 rows), none beats fresh; all active arms fail change retention and E/c/a show steady model switches; privileged old-context diagnostic recovers probe +0.239 median (old task 0.000, seed2 +0.25/+0.296), distinguishing partial access failure from lost knowledge. Scope is this controlled val protocol; no test, no general-intelligence/mechanism-promotion claim. |
| 2-3 | Leakage/controls: agent arms saw only observations/planner state/task outcomes; all 60 rows passed ordered SHA-256 B/return checks across all arms and `B_fresh` and 128+64 budget; old-context diagnostic uses old-world truth only on a marked privileged copy of E; marked diagnostics/ceiling never act as agents; steady is no-change control; test refused by API and CLI; tests execute real arm/model/old-context mechanisms and end-to-end schema/hash/render. |
| 4-5 | Difficulty/fairness: main 64 is fixed from NT4 train selection; val change is majority-other (18/30) with 9 ceiling and 3 floor rows flagged inconclusive; steady other 26/30; same worlds/seeds/tasks/streams/budgets and components except the named existing model; experiences/own/delivered/updates/predictions/replays/CPU/state bytes/memory separate; CPU/RSS shared-host non-citable; differences <0.2 inconclusive. |
| 6-8 | Generalization/uncertainty/lifelong: frozen val partial world-seeds plus old held-out skill-A/probes; 10x3x4 small sample with per-world raw rows and per-seed medians/ranges, descriptive Wilson intervals, no CI/p-value claim; one uninterrupted Resident per arm, diagnostics/self-acquisition on copies; all arms replays=0, delivered=0, own=experiences; memories/states reported apart. |
| 9 | Next smallest test: D1 gain +0.250 median is accompanied by D2 failure on change and steady false-switch counters (and E D4 log growth), while `c` removes only log cost without fixing retention/steady; record negative/tradeoff, keep minimal default, no mechanism promotion, no automatic next wave, no val tuning; only a written owner-approved harder/lower-budget non-saturated control of retention/access remains, `test` stays unused. |

