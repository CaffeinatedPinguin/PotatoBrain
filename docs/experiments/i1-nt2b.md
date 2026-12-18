# NT2b negative transfer on the frozen CAL7 `partial` family (`val`)

New experiment document for the I1 continuation. Existing protocols, thresholds,
commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md),
[i1-transfer-diagnosis.md](i1-transfer-diagnosis.md),
[i1-nt2.md](i1-nt2.md) and
[i1-calibration-partial.md](i1-calibration-partial.md) are unchanged. Only
`val` is used for the pilot; `test` is refused by the API and the CLI. The new
module `lab/i1_nt2b.py` is a thin runner over `lab/i1_nt2.py` (NT2 protocol)
and `lab/i1_calibration_partial.py` (frozen CAL7 `partial` family): it adds no
learner, forgetting/reset policy or task generator, and does not modify the
shared runtime (`lab/i1_life.py`, `lab/skill_i0.py`, `lab/i1_nt2.py`,
`lab/i1_calibration_partial.py`).

## Question and relation to existing experiments

Question: on the **frozen CAL7 `partial` family** (two independent depth-4
composition gadgets, four tasks = two per gadget), does the experienced
minimal I1e resident still show negative transfer against a fresh individual
(1), does removing old conflicting exact knowledge help (privileged
diagnostic/oracle) (2), does zeroing old knowledge help (3), do active skills
give any advantage over minimal plus the identical extra observations (4), and
does a correct world model (privileged diagnostic) still solve the problem (5)?

Existing work is complementary and not repeated as a new mechanism:
- `lab/i1_nt2.py` / [i1-nt2.md](i1-nt2.md) (NT2) asked the same cumulative
  learning questions on the frozen CAL6 `detour6` family, which is
  all-or-nothing per world-seed (9/15 fresh-floor rows, 6/15 fresh-ceiling
  rows, no `other` rows).
- `lab/i1_calibration_partial.py` / [i1-calibration-partial.md](i1-calibration-partial.md)
  (CAL7) diagnosed that all-or-nothing structure and verified the new
  `partial` family only for fresh/scratch/oracle (no after-life resident, no
  negative transfer, no copy ablations, no skills comparison).
- `lab/i1_transfer_diag.py` (NT1), `lab/i1_calibration.py` (CAL6) and
  `lab/i1_life.py` provide the existing resident builders, stages, frozen
  evaluation, copy diagnostics and counters reused here.
- The memory/planning/SF screens change or compare single components; NT2b is
  the qualitatively new check of whether the NT2 negative-transfer pattern
  survives on a calibrated family with genuine partial per-world outcomes.

### Sources actually read (2026-12-17)

- Interference theory, [Wikipedia](https://en.wikipedia.org/wiki/Interference_theory):
  "Proactive interference is the interference of older memories with the
  retrieval of newer memories." and "Proactive interference build-up occurs
  with memories being learned in similar contexts." This motivates keeping old
  exact/rule entries and measuring conflicts on a new world with the same
  item/operation space; no biological mechanism is claimed to be simulated.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  "The hippocampal system permits rapid learning of new items without
  disrupting this structure, and reinstatement of new memories interleaves
  them with others to integrate them into structured neocortical memory
  systems." This motivates comparing fresh rapid acquisition against an old
  structured resident given identical new observations; it is not claimed as a
  simulated mechanism.
- Local [research-validity.md](research-validity.md) checklist read this round:
  saturated/floor tasks cannot compare conditions; report per-seed/per-world
  outcomes, uncertainty and controls separately.
- No other external source was read; other literature is not cited.

## Selected mechanism, conditions and controls

One simplest mechanism: reuse the existing I1e minimal architecture
(`LatentModel` + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`) through
stages 1, 2 and 5 (`lab.i1_life._stage1/_stage2/_stage5`), then run the frozen
CAL7 `partial` world/tasks (`partial.task_world(split, index)`,
`partial.tasks_for_level(split, index, NEW_TASKS)`) with the same
`GapVoiAcquirer` (`NEW_LEARN=64`, chunks 16/32/64, `NEW_TASKS=4` tasks,
`NEW_TARGET=0.5`). Active skills use the existing `with_skills` builder
(`SkillI0Agent`, option learning from stage-2 trajectories and public
`selective_update` verification in stage 5); the identical-experience
no-skills control is the existing `minimal_extra` builder receiving the exact
cached verification stream from `with_skills`; `fresh` is the same-architecture
builder with no prior life receiving the same 64 stage-6 observations. No
oracle is present in any agent condition; `remove_old_conflicting`,
`diagnostic_model` and `ceiling` are marked privileged diagnostic/oracle
conditions, and `zero_old_knowledge` is a marked diagnostic copy.

| Condition | Agent? | Diagnostic? | Privileged? | What it is |
|---|---|---|---|---|
| `fresh` | yes | no | no | same-architecture minimal fresh resident given the same 64 partial-family observations |
| `experienced_minimal` | yes | no | no | minimal resident after stages 1,2,5 and 64 new partial-family observations |
| `minimal_extra` | yes | no | no | minimal resident plus the identical `with_skills` verification observation stream (no active skills) |
| `with_skills` | yes | no | no | minimal resident with learned/verified option library and identical verification stream |
| `remove_old_conflicting` | no | yes | yes (oracle) | copy of `experienced_minimal` with stored exact entries contradicting the partial world removed |
| `zero_old_knowledge` | no | yes | no | copy of `experienced_minimal` with a fresh same-type model replaying the same 64 observations |
| `diagnostic_model` | no | yes | yes (oracle) | copy of `experienced_minimal` with `TrueRules(partial world)` and the same limited planner |
| `ceiling` | no | yes | yes (oracle) | marked evaluation-only `I0Agent(TrueRules(partial world))` ceiling |

Frozen family: CAL7 `partial` (`family=partial_gadgets`, two independent
depth-4 composition gadgets, starts from existing `_spare_items` outside
composition practice, balanced two tasks per gadget, `NEW_TASKS=4`,
`NEW_LEARN=64`), calibrated on train (fresh 46/96 = 0.479, criterion met) and
verified on val (fresh 31/60 = 0.517, criterion met) with the default `Resident`
and `SelfAcquirer`. NT2b uses the NT2 `gap_voi` acquisition stream and its
same-architecture fresh control, so its pooled fresh rate here can differ from
CAL7's `SelfAcquirer` value; the family parameters are frozen and unchanged.
The adapter in `lab/i1_nt2b.py` maps only `partial` to CAL7; `detour6` stays
available through the unchanged `lab.i1_calibration` functions.

Measured separately per world-seed: solved rate and true-shortest-path
prediction before and after adaptation, recovery curve at 0/16/32/64 new
observations, `recovery_experiences` to `NEW_TARGET=0.5` and
`match_fresh_experiences`, retention of earlier skill-A tasks and stage-5
probes, wrong predictions/path wrong, conflicts and acquisition conflicts,
planner nodes, skill uses/library/fallback decisions, CPU phases, updates,
predictions, replays and state bytes/memory. Identical observation order and
budgets are checked by ordered SHA-256 hashes (task, verification, full and
stage-6 streams) and a mismatch raises. Diagnostic ablations run on deep copies
and replace only `agent.model`; all other state (thinker/plan/cache/RNG/stats/
budget/skills) is kept.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: tells whether NT2's negative transfer, old-conflict/zero-knowledge recovery and skills/extra-experience result replicate on a calibrated family that has genuine partial per-world outcomes (0/4, 2/4, 3/4, 4/4 in CAL7) instead of detour6 floor/ceiling rows; low-compute 5-world x 3-seed val pilot that decides whether skills stay optional and what to diagnose next. |
| 1 | Claim: only the controlled 8-bit two-gadget `partial` family on `val`, minimal I1e resident, 4 frozen tasks, 64 `gap_voi` observations; diagnostic copies are analyses of one resident, not agents; no `test`, no general-intelligence or new algorithm claim. |
| 2 | Shortcuts/leakage: agents see only transition observations, planner state and task outcomes; no rules, gadget label, frozen family metadata or diagnostic label reaches agent conditions. `fresh` gets exactly the same 64 observations as experienced; `minimal_extra` gets exactly the cached `with_skills` verification stream; diagnostic ablations use truth only on marked copies/evaluation; `test` refused. |
| 3 | Controls: same-observation same-architecture fresh; floor at zero new experience (before rate); minimal current solution as strong control; `minimal_extra` matched no-skills experience control; `with_skills` active-skills treatment; copy ablations `remove_old_conflicting`/`zero_old_knowledge`; marked `diagnostic_model` and marked `ceiling`; hash checks. |
| 4 | Discriminating difficulty: CAL7 `partial` is non-saturated on val (fresh 0.517, 11/15 intermediate rows) and has genuine `other` rows; `scratch`/before is 0 and `ceiling` solves 1.0; floor worlds (fresh=0) and ceiling worlds (fresh=1) are reported separately and are not used as causal proof; differences < 0.2 are inconclusive. |
| 5 | Fair comparison: same worlds, seeds, frozen task slices, verification/task streams, observation order, action/tick/node budgets and components except the named skills/extra/diagnostic intervention; experiences, updates, predictions, replays, CPU, state and memory reported apart; shared/parallel-host CPU is not citable. |
| 6 | Generalization: held-out stage-1 pairs, stage-2 tasks, stage-5 probes/tasks and frozen CAL7 `partial` tasks; only `val`, never `test`; no tuning on val. |
| 7 | Outcomes/uncertainty: per-world-seed rows, per-seed medians and per-world min..max ranges, no CI claimed; 5 worlds x 3 seeds x 4 tasks is small; failure to meet the 0.2 practical threshold is kept apart from statistical uncertainty. |
| 8 | Lifelong/cost: one uninterrupted `Resident` per life variant carries stage 1 -> 2 -> 5 -> stage-6 acquisition; all diagnostics are copies; counters, CPU, memory/state bytes and replays reported separately; stages 3-4 omitted as VOI/copy-only (no VOI claim). |
| 9 | Next smallest test: if skills and extra experiences stay within 0.2 of minimal, keep skills optional and do not add them to the default; if `remove_old_conflicting`/`zero_old_knowledge` recover >= 0.2 while `diagnostic_model` closes the gap, target one memory/context update only after a written question; if the partial family removes floor collapse and still shows negative transfer on non-floor worlds, use it for the after-life vs fresh comparison instead of detour6; if a difference is < 0.2 or near floor/ceiling, record it as inconclusive and inspect per-gadget acquisition/knowledge first. |

## Registered criteria and decisions before the run

Criteria are fixed here before the run and are not changed after seeing results:

- **D1 (negative transfer replication)**: if `experienced_minimal - fresh` paired
  per-world difference is <= -0.2 on a world, negative transfer is replicated
  there; a gap > -0.2 (including 0 or floor ties) is inconclusive, not a
  positive or negative claim. Floor (`fresh=0`), ceiling (`fresh=1`) and
  `other` (0<fresh<1) worlds are reported separately; floor worlds where both
  fail are inconclusive for a transfer claim.
- **D2 (extra experiences)**: if `minimal_extra - experienced_minimal >= +0.2`,
  the added verification experiences explain part of the change; if the median
  is < +0.2 (including negative), they do not provide a demonstrated gain and
  are a negative/conclusive result.
- **D3 (active skills beyond matched experiences)**: if `with_skills -
  minimal_extra >= +0.2`, active skills contribute; if < +0.2 (including 0), no
  skill contribution is demonstrated and skills remain optional, not default.
- **D4 (old conflicting exact knowledge)**: if `remove_old_conflicting -
  experienced_minimal >= +0.2`, removing old contradictory exact entries is
  associated with recovery in this diagnostic configuration; otherwise not
  sufficient. This condition is a marked privileged diagnostic/oracle and is
  never an agent arm.
- **D5 (whole prior model/context)**: if `zero_old_knowledge -
  experienced_minimal >= +0.2` and `zero_old_knowledge` matches fresh, replacing
  the prior model/context state is associated with recovery in this
  configuration; otherwise old model state alone is not sufficient.
- **D6 (correct world model vs planner)**: if `diagnostic_model -
  experienced_minimal >= +0.2` with the same limited planner and marked ceiling
  1.0, replacing the learned model is associated with recovery in this
  configuration; if `< +0.2`, the diagnostic does not separate planner/budget
  from model on these tasks. `diagnostic_model`/`ceiling` are privileged
  diagnostics/oracles, not agent results.
- **D7 (what the result changes)**: these outcomes decide whether skills stay
  an optional feature (D3/D2), whether the next work targets old-conflict
  cleanup/context selection or planner/budget (D4-D6), and whether the frozen
  `partial` family is usable for the after-life vs fresh comparison instead of
  detour6 or its remaining floor/ceiling rows must be inspected first (D1). A
  negative/inconclusive result is recorded as valid and stops broad tuning.
- **Recovery and stream safety**: recovery curve at 0/16/32/64;
  `recovery_experiences` is the first checkpoint reaching `NEW_TARGET=0.5`
  (None if never); `match_fresh_experiences` is the first checkpoint reaching
  fresh final rate. Any task/verification/full/stage-6 hash mismatch or budget
  inequality raises `RuntimeError` and is a failure, not a result. `test` is
  refused; all oracle/diagnostic conditions stay marked; existing results and
  thresholds are untouched; shared-host CPU is not citable; differences < 0.2
  are inconclusive and kept apart from statistical uncertainty (per-seed
  medians and per-world ranges, no CI claimed).

## Results on `val` (5 worlds x seeds 0,1,2 = 15 world-seed lives, 3 life variants each)

Run on 2026-12-17 in the `python:3.13.18-slim` container (Python 3.13.18),
base commit `4cf639c48cfe45c9e953d607392e22c126428fee` with `dirty: yes`
(task worktree changes), command and settings in
[i1-nt2b-manifest.txt](../results/i1-nt2b-manifest.txt). Tables below were
derived from the run JSON by a small script (temporary probe in the gate
container; removed before the final gate) and cross-checked with the reused
NT2 renderer (`lab.i1_nt2b.render_report`); raw JSON is git-ignored and not
committed. Only `val` was used; `test` is refused. CPU was measured on a
shared host with `workers=2` and is **not citable**.

All 15 world-seeds pass every required stream/budget check (`required_ok`,
`task_match`, `pre_budget_match`, `verification_match`,
`verification_budget_match`, `stage6_skills_extra_match`, `stage6_budget_match`,
`fresh_hash_match`, `fresh_budget_match` all yes); only the informational
`stage6_minimal_skills_match`/`stage6_minimal_extra_match` flags are NO on
rows 2/1 and 3/1. Every life variant has `before=0.000`, `own=64`,
`delivered=0`, `replays=0`, and identical fresh-control stream counts.
Condition roles: `fresh`, `experienced_minimal`, `minimal_extra` and
`with_skills` are the only agent arms; `remove_old_conflicting`,
`diagnostic_model` and `ceiling` are marked privileged diagnostic/oracle
conditions; `zero_old_knowledge` is a diagnostic copy only.

### Condition solved rate per world-seed (4 frozen partial tasks)

Stratum: `floor` fresh=0, `ceiling` fresh=1, `other` 0<fresh<1. Floor and
ceiling rows are flagged `(inconclusive)` for D1 causal support; only the 10
`other` rows are causal D1 evidence (ceiling row 0/1 is explicitly excluded).

| world | seed | stratum | fresh (agent) | exp_min (agent) | minimal_extra (agent) | with_skills (agent) | remove_conflict (privileged/oracle) | zero_old (diagnostic) | diag_model (privileged/oracle) | ceiling (privileged/oracle) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | other | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 |
| 0 | 1 | ceiling (inconclusive) | 1.000 | 0.500 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 |
| 0 | 2 | floor (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 1 | 0 | other | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 |
| 1 | 1 | ceiling (inconclusive) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 | 2 | other | 0.500 | 0.250 | 0.250 | 0.250 | 0.500 | 0.500 | 1.000 | 1.000 |
| 2 | 0 | other | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 |
| 2 | 1 | floor (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| 2 | 2 | other | 0.500 | 0.250 | 0.250 | 0.250 | 0.500 | 0.500 | 1.000 | 1.000 |
| 3 | 0 | other | 0.500 | 0.250 | 0.250 | 0.250 | 0.500 | 0.500 | 1.000 | 1.000 |
| 3 | 1 | other | 0.500 | 0.250 | 0.250 | 0.250 | 0.500 | 0.500 | 1.000 | 1.000 |
| 3 | 2 | other | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| 4 | 0 | other | 0.500 | 0.250 | 0.250 | 0.250 | 0.500 | 0.500 | 1.000 | 1.000 |
| 4 | 1 | other | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 |
| 4 | 2 | floor (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

Pooled over all 60 tasks: fresh 28/60 = 0.467, experienced minimal 11/60 =
0.183, minimal_extra 11/60 = 0.183, with_skills 11/60 = 0.183,
remove_old_conflicting 22/60 = 0.367, zero_old_knowledge 28/60 = 0.467,
diagnostic_model 60/60 = 1.000, ceiling 60/60 = 1.000.

### Paired differences per world-seed (condition minus baseline)

`em-f` = experienced_minimal - fresh; `me-em` = minimal_extra - experienced_minimal;
`ws-me` = with_skills - minimal_extra; `ws-em` = with_skills - experienced_minimal;
`roc-em` (privileged/oracle), `zok-em` (diagnostic copy), `dm-em`
(privileged/oracle) = the marked diagnostics minus experienced_minimal; floor
and ceiling strata are `(inconclusive)` for D1 causal support.

| world | seed | stratum | em-f | me-em | ws-me | ws-em | roc-em (privileged/oracle) | zok-em (diagnostic) | dm-em (privileged/oracle) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | other | -0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 |
| 0 | 1 | ceiling (inconclusive) | -0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 |
| 0 | 2 | floor (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 0 | other | -0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 |
| 1 | 1 | ceiling (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 1 | 2 | other | -0.250 | 0.000 | 0.000 | 0.000 | 0.250 | 0.250 | 0.750 |
| 2 | 0 | other | -0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 |
| 2 | 1 | floor (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| 2 | 2 | other | -0.250 | 0.000 | 0.000 | 0.000 | 0.250 | 0.250 | 0.750 |
| 3 | 0 | other | -0.250 | 0.000 | 0.000 | 0.000 | 0.250 | 0.250 | 0.750 |
| 3 | 1 | other | -0.250 | 0.000 | 0.000 | 0.000 | 0.250 | 0.250 | 0.750 |
| 3 | 2 | other | -0.500 | 0.000 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 |
| 4 | 0 | other | -0.250 | 0.000 | 0.000 | 0.000 | 0.250 | 0.250 | 0.750 |
| 4 | 1 | other | -0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 |
| 4 | 2 | floor (inconclusive) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

### Minimal-resident adaptation, recovery and retention per world-seed

`curve` = solved rate at 0/16/32/64 new observations; `rec` = recovery
experiences to 0.5; `old` = earlier skill-A task before/after; `probe`
unchanged/changed probes after; `conf` active exact conflicts before/after;
`mis` frozen-play prediction mismatch before/after; `path/nodes/su` after.

| world | seed | before | after | fresh | curve | rec | old b/a | probe u b/a | probe c b/a | conf b/a | mis b/a | path | nodes | su |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.000 | 0.000 | 0.500 | 0,0,0,0 | n/a | 0.625/0.000 | 0.933/0.222 | 0.667/0.333 | 54/0 | 6/23 | 0.000 | 12 | 0 |
| 0 | 1 | 0.000 | 0.500 | 1.000 | 0,0,0,.5 | 64 | 0.875/0.000 | 0.956/0.467 | 1.000/0.333 | 67/0 | 14/32 | 1.000 | 186 | 0 |
| 0 | 2 | 0.000 | 0.000 | 0.000 | 0,0,0,0 | n/a | 1.000/0.000 | 0.911/0.444 | 0.667/0.333 | 71/0 | 14/32 | 0.500 | 166 | 0 |
| 1 | 0 | 0.000 | 0.000 | 0.500 | 0,0,0,0 | n/a | 0.875/0.000 | 0.977/0.233 | 0.400/0.000 | 81/0 | 20/29 | 0.000 | 176 | 0 |
| 1 | 1 | 0.000 | 1.000 | 1.000 | 0,0,0,1 | 64 | 0.500/0.000 | 0.907/0.093 | 0.600/0.000 | 67/0 | 0/32 | 1.000 | 36 | 0 |
| 1 | 2 | 0.000 | 0.250 | 0.500 | 0,0,.25,.25 | n/a | 0.750/0.125 | 0.930/0.535 | 0.600/0.400 | 69/69 | 25/32 | 0.000 | 125 | 0 |
| 2 | 0 | 0.000 | 0.000 | 0.500 | 0,0,0,0 | n/a | 0.875/0.000 | 0.953/0.279 | 0.800/0.000 | 69/0 | 12/16 | 0.500 | 92 | 0 |
| 2 | 1 | 0.000 | 0.000 | 0.000 | 0,0,0,0 | n/a | 1.000/0.250 | 0.953/0.721 | 0.200/0.200 | 65/65 | 11/15 | 0.000 | 631 | 0 |
| 2 | 2 | 0.000 | 0.250 | 0.500 | 0,0,0,.25 | n/a | 1.000/0.875 | 0.977/0.814 | 0.600/0.200 | 59/59 | 4/26 | 0.250 | 597 | 0 |
| 3 | 0 | 0.000 | 0.250 | 0.500 | 0,0,0,.25 | n/a | 0.750/0.125 | 0.909/0.727 | 1.000/0.750 | 66/66 | 17/22 | 0.250 | 288 | 0 |
| 3 | 1 | 0.000 | 0.250 | 0.500 | 0,0,0,.25 | n/a | 0.000/0.000 | 0.250/0.341 | 0.250/0.000 | 3/3 | 10/7 | 0.250 | 79 | 0 |
| 3 | 2 | 0.000 | 0.000 | 0.500 | 0,0,0,0 | n/a | 0.625/0.500 | 0.864/0.591 | 0.500/0.000 | 70/70 | 19/32 | 0.000 | 485 | 0 |
| 4 | 0 | 0.000 | 0.250 | 0.500 | 0,0,0,.25 | n/a | 1.000/0.125 | 0.925/0.800 | 0.375/0.250 | 70/70 | 13/19 | 0.250 | 510 | 0 |
| 4 | 1 | 0.000 | 0.000 | 0.500 | 0,0,0,0 | n/a | 0.250/0.000 | 0.925/0.225 | 0.625/0.250 | 70/0 | 23/8 | 0.000 | 160 | 0 |
| 4 | 2 | 0.000 | 0.000 | 0.000 | 0,0,0,0 | n/a | 0.125/0.000 | 0.900/0.550 | 0.500/0.750 | 62/62 | 17/16 | 0.250 | 624 | 0 |

`with_skills` and `minimal_extra` have the same before/after/fresh solved
rates as minimal on every world-seed (before 0.000 everywhere; after 0.000..1.000;
fresh 0.000..1.000). Recovery to 0.5 occurs at 64 observations only on 0/1 and
1/1 for all three variants; `match_fresh_experiences=64` only on 1/1 (and
`match_fresh_experiences=0` on the three floor rows where both are 0). Earlier
skill-A task accuracy drops or stays at 0.000 on every row; unchanged and
changed probe accuracy ranges are 0.093..0.814 and 0.000..0.750 after stage 6.

### Per-seed condition medians and per-world ranges (5 worlds per seed)

| seed | condition (privileged/oracle if marked) | solved med | solved range | path med | path range | conflicts med | conflicts range | nodes med | nodes range | skill uses med | diag cpu med |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | fresh | 0.500 | 0.500 | 0.500 | 0.500 | 0 | 0 | 110.0 | 42..324 | 0.0 | 9149.3 |
| 0 | experienced_minimal | 0.000 | 0.000..0.250 | 0.250 | 0.000..0.500 | 0 | 0..70 | 176.0 | 12..510 | 0.0 | 14752.4 |
| 0 | minimal_extra | 0.000 | 0.000..0.250 | 0.250 | 0.000..0.500 | 0 | 0..110 | 176.0 | 12..686 | 0.0 | 14695.5 |
| 0 | with_skills | 0.000 | 0.000..0.250 | 0.250 | 0.000..0.500 | 0 | 0..110 | 290.0 | 44..684 | 0.0 | 19782.7 |
| 0 | remove_old_conflicting (privileged/oracle) | 0.000 | 0.000..0.500 | 0.500 | 0.000..0.500 | 0 | 0 | 176.0 | 12..396 | 0.0 | 13605.3 |
| 0 | zero_old_knowledge (diagnostic) | 0.500 | 0.500 | 0.500 | 0.500 | 0 | 0 | 160.0 | 42..370 | 0.0 | 11839.5 |
| 0 | diagnostic_model (privileged/oracle) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 36.0 | 34..38 | 0.0 | 989.7 |
| 0 | ceiling (privileged/oracle) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 36.0 | 34..38 | 0.0 | 953.5 |
| 1 | fresh | 0.500 | 0.000..1.000 | 0.500 | 0.500..1.000 | 0 | 0 | 206.0 | 36..370 | 0.0 | 12923.6 |
| 1 | experienced_minimal | 0.250 | 0.000..1.000 | 0.250 | 0.000..1.000 | 0 | 0..65 | 160.0 | 36..631 | 0.0 | 13561.7 |
| 1 | minimal_extra | 0.250 | 0.000..1.000 | 0.250 | 0.000..1.000 | 0 | 0..94 | 160.0 | 36..843 | 0.0 | 13918.8 |
| 1 | with_skills | 0.250 | 0.000..1.000 | 0.250 | 0.000..1.000 | 0 | 0..94 | 232.0 | 74..880 | 6.0 | 17254.0 |
| 1 | remove_old_conflicting (privileged/oracle) | 0.500 | 0.000..1.000 | 1.000 | 0.000..1.000 | 0 | 0 | 78.0 | 36..186 | 0.0 | 10326.1 |
| 1 | zero_old_knowledge (diagnostic) | 0.500 | 0.000..1.000 | 0.500 | 0.500..1.000 | 0 | 0 | 78.0 | 36..288 | 0.0 | 7641.5 |
| 1 | diagnostic_model (privileged/oracle) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 36.0 | 34..38 | 0.0 | 982.8 |
| 1 | ceiling (privileged/oracle) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 36.0 | 34..38 | 0.0 | 947.1 |
| 2 | fresh | 0.500 | 0.000..0.500 | 0.500 | 0.500..1.000 | 0 | 0 | 100.0 | 56..292 | 0.0 | 8574.5 |
| 2 | experienced_minimal | 0.000 | 0.000..0.250 | 0.250 | 0.000..0.500 | 62 | 0..70 | 485.0 | 125..624 | 0.0 | 44264.9 |
| 2 | minimal_extra | 0.000 | 0.000..0.250 | 0.250 | 0.000..0.500 | 70 | 0..99 | 262.0 | 125..624 | 0.0 | 35335.6 |
| 2 | with_skills | 0.000 | 0.000..0.250 | 0.250 | 0.000..0.500 | 70 | 0..99 | 342.0 | 125..700 | 6.0 | 39703.7 |
| 2 | remove_old_conflicting (privileged/oracle) | 0.500 | 0.000..0.500 | 0.500 | 0.500..0.750 | 0 | 0 | 166.0 | 40..394 | 0.0 | 13581.0 |
| 2 | zero_old_knowledge (diagnostic) | 0.500 | 0.000..0.500 | 0.500 | 0.500..1.000 | 0 | 0 | 100.0 | 56..394 | 0.0 | 8607.9 |
| 2 | diagnostic_model (privileged/oracle) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 36.0 | 34..38 | 0.0 | 988.0 |
| 2 | ceiling (privileged/oracle) | 1.000 | 1.000 | 1.000 | 1.000 | 0 | 0 | 36.0 | 34..38 | 0.0 | 950.7 |

### Per-seed paired effects (median and range over 5 worlds)

| seed | em-f | me-em | ws-me | ws-em | roc-em (privileged/oracle) | zok-em (diagnostic) | dm-em (privileged/oracle) |
|---|---|---|---|---|---|---|---|
| 0 | -0.500 (-0.500..-0.250) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000..0.250) | 0.500 (0.250..0.500) | 1.000 (0.750..1.000) |
| 1 | -0.250 (-0.500..0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000..1.000) | 0.250 (0.000..0.500) | 0.750 (0.000..1.000) |
| 2 | -0.250 (-0.500..0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.250 (0.000..0.500) | 0.250 (0.000..0.500) | 1.000 (0.750..1.000) |

### Per-seed paired effects by stratum (n = worlds in stratum)

| seed | stratum | n | em-f | me-f | ws-f | roc-f (privileged/oracle) | zok-f (diagnostic) | dm-f (privileged/oracle) |
|---|---|---|---|---|---|---|---|---|
| 0 | other | 5 | -0.500 (-0.500..-0.250) | -0.500 (-0.500..-0.250) | -0.500 (-0.500..-0.250) | -0.500 (-0.500..0.000) | 0.000 (0.000) | 0.500 (0.500) |
| 0 | floor | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 0 | ceiling | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 1 | floor | 1 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 1.000 (1.000) | 0.000 (0.000) | 1.000 (1.000) |
| 1 | ceiling | 2 | -0.250 (-0.500..0.000) | -0.250 (-0.500..0.000) | -0.250 (-0.500..0.000) | -0.250 (-0.500..0.000) | 0.000 (0.000) | 0.000 (0.000) |
| 1 | other | 2 | -0.375 (-0.500..-0.250) | -0.375 (-0.500..-0.250) | -0.375 (-0.500..-0.250) | -0.250 (-0.500..0.000) | 0.000 (0.000) | 0.500 (0.500) |
| 2 | floor | 2 | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 1.000 (1.000) |
| 2 | ceiling | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| 2 | other | 3 | -0.250 (-0.500..-0.250) | -0.250 (-0.500..-0.250) | -0.250 (-0.500..-0.250) | 0.000 (0.000) | 0.000 (0.000) | 0.500 (0.500) |

Per-seed paired effects vs experienced minimal by stratum (same keys as above,
baseline = experienced_minimal; `fresh-em`, `me-em`, `ws-em`,
`roc-em` (privileged/oracle), `zok-em` (diagnostic), `dm-em` (privileged/oracle)):
seed 0 other n=5: fresh 0.500 (0.250..0.500), me/ws 0.000,
roc 0.000 (0.000..0.250), zok 0.500 (0.250..0.500), dm 1.000 (0.750..1.000);
seed 1 floor n=1: fresh/me/ws/zok 0.000, roc/dm 1.000; ceiling n=2: fresh
0.250 (0.000..0.500), me/ws/roc 0.000, zok/dm 0.250 (0.000..0.500); other n=2:
fresh 0.375 (0.250..0.500), me/ws 0.000, roc 0.125 (0.000..0.250), zok 0.375
(0.250..0.500), dm 0.875 (0.750..1.000); seed 2 floor n=2: fresh/me/ws/roc/zok
0.000, dm 1.000; other n=3: fresh 0.250 (0.250..0.500), me/ws 0.000, roc/zok
0.250 (0.250..0.500), dm 0.750 (0.750..1.000).

### Per-seed life counters and costs (medians over worlds; shared-host CPU not citable)

| seed | variant | before/after/fresh | exp | upd | pred | rep | org cpu us | diag cpu us | total cpu us | state bytes | recovery | match fresh | old task after | skills lib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | minimal | 0/0..0.25/0.5 | 149..171 | 140..163 | 6468..13975 | 0 | 128595.4 | 167569.5 | 316849.0 | 34217 | n/a | n/a | 0.000..0.125 | 0 |
| 0 | with_skills | 0/0..0.25/0.5 | 162..226 | 151..185 | 9713..15495 | 0 | 174347.9 | 181776.4 | 352444.4 | 35868 | n/a | n/a | 0.000..0.375 | 0..4 |
| 0 | minimal_extra | 0/0..0.25/0.5 | 162..226 | 151..185 | 6516..14023 | 0 | 148592.9 | 165767.3 | 326243.6 | 34342 | n/a | n/a | 0.000..0.375 | 0 |
| 1 | minimal | 0/0..1/0..1 | 152..164 | 146..157 | 5718..12475 | 0 | 105731.9 | 86410.6 | 167532.8 | 34300 | 64 | 0..64 | 0.000..0.250 | 0 |
| 1 | with_skills | 0/0..1/0..1 | 169..228 | 151..179 | 6022..14374 | 0 | 124926.8 | 101252.4 | 226179.2 | 36042 | 64 | 0..64 | 0.000..0.250 | 1..3 |
| 1 | minimal_extra | 0/0..1/0..1 | 169..228 | 151..179 | 5766..12523 | 0 | 110322.0 | 87011.5 | 172563.6 | 34807 | 64 | 0..64 | 0.000..0.250 | 0 |
| 2 | minimal | 0/0..0.25/0..0.5 | 145..161 | 138..154 | 8480..14353 | 0 | 154149.5 | 158401.9 | 302539.4 | 29046 | n/a | 0 | 0.000..0.875 | 0 |
| 2 | with_skills | 0/0..0.25/0..0.5 | 148..205 | 138..175 | 11583..16784 | 0 | 176034.0 | 182057.1 | 376870.0 | 30856 | n/a | 0 | 0.000..0.750 | 0..3 |
| 2 | minimal_extra | 0/0..0.25/0..0.5 | 148..205 | 138..175 | 8528..14401 | 0 | 166184.3 | 182179.4 | 352602.6 | 29858 | n/a | 0 | 0.000..0.750 | 0 |

All variants have `own=experiences`, `delivered=0`, `replays=0`; per-world-seed
experiences range 145..228, updates 138..185, predictions 5718..16784, state
bytes 28897..37617, memory contexts 1 and latent causes 2 in every row;
with_skills library 0..4 with 0 life-time skill uses, while condition
diagnostic skill uses median is 0 (seed 0) or 6 (seeds 1,2).

## What the run shows and does not show

- **Negative transfer is replicated on the partial family on non-floor worlds.**
  Fresh solves 28/60 tasks (0.467; 10 `other` rows at 0.500, 2 `ceiling` rows
  at 1.000, 3 `floor` rows at 0.000). Experienced minimal solves 11/60 (0.183)
  and is worse on all 10 `other` rows (5 at -0.500, 5 at -0.250; all <= -0.2).
  Ceiling row 0/1 also shows -0.500, but it is flagged `(inconclusive)` for D1
  causal support and reported separately; ceiling row 1/1 (both 1.000) and all
  3 floor rows (both 0.000) are ties/inconclusive. Pooled difference is -0.283;
  per-seed median `em-f` is -0.500 / -0.250 / -0.250. By D1 negative transfer
  is supported only on the 10 `other` rows; floor and ceiling rows (including
  0/1) are not used as causal D1 evidence.
- **Removing old conflicting exact entries is associated with partial recovery
  in this privileged diagnostic configuration.** `remove_old_conflicting`
  solves 22/60 (0.367); paired gain `roc-em` is >= +0.2 on 7/15 rows (0.25 on
  five rows, 0.50 on 3/2, 1.00 on floor row 2/1) and 0 on the other 8 rows;
  per-seed medians 0.000 / 0.000 / 0.250, ranges 0.000..0.250, 0.000..1.000,
  0.000..0.500. It matches fresh on 6 `other` rows but not on 4 `other` rows
  (0/0, 1/0, 2/0, 4/1) or ceiling 0/1 (ceilings inconclusive for D1), so by D4
  it is associated with recovery
  but not sufficient on all rows. This condition is privileged/oracle and not
  an agent arm.
- **Zeroing old knowledge matches fresh exactly on every world-seed.**
  `zero_old_knowledge` solves 28/60 (0.467), `zok-fresh` is 0.000 on all 15
  rows, and `zok-em` is +0.25/+0.50 on all 10 other rows and ceiling 0/1
  (ceilings inconclusive for D1), 0 on floor rows and ceiling 1/1; per-seed
  medians 0.500 / 0.250 / 0.250.
  By D5 replacing the prior model state is associated with recovery here.
- **Skills and extra verification experiences show no measured contribution.**
  `with_skills - minimal_extra` is exactly 0.000 on every row and
  `minimal_extra - experienced_minimal` is exactly 0.000 on every row (all
  three life variants have identical solved rates); pooled rates are 11/60 for
  each. Extra experiences and active skills raised costs (experiences/updates/
  predictions/CPU/state) without solved gain; by D2/D3 no contribution is
  demonstrated and skills remain optional, not default. Life-time skill uses
  are 0 everywhere (frozen-condition skill uses median 0/6/6 by seed).
- **The correct-model diagnostic solves every task with the same limited
  planner.** Marked `diagnostic_model` and marked `ceiling` both solve 60/60
  (1.000 on every row; per-seed `dm-em` medians 1.000 / 0.750 / 1.000, ranges
  0.750..1.000, 0.000..1.000, 0.750..1.000). By D6 replacing the learned model
  is associated with recovery on this family; both are privileged
  diagnostics/oracles, not agent results.
- **Before/after, recovery and retention.** All variants start at 0.000 before
  stage-6 acquisition; after 64 observations minimal reaches 0.500 on 0/1 and
  1.000 on 1/1 (recovery 64 on those two rows) and 0.000..0.250 elsewhere;
  all 16 checkpoints are 0.000 and only 1/2 reaches 0.250 at 32; on the 10
  `other` rows the 0.5 target is never reached. Earlier skill-A task accuracy
  drops or stays at 0.000 on every row, and unchanged/changed probe accuracy
  after stage 6 spans 0.093..0.814 / 0.000..0.750.
- **Streams, budgets, costs and limits.** All 15 world-seeds pass every
  required stream/budget hash check; only the informational minimal-vs-skills/
  extra stage-6 flags differ on rows 2/1 and 3/1. Every variant has 64 own
  experiences, delivered=0, replays=0; per-world-seed experiences 145..228,
  updates 138..185, predictions 5718..16784, state bytes 28897..37617; CPU is
  shared-host/parallel and **not citable**. Limits: 5 worlds x 3 seeds x 4
  tasks is small; 10 other rows have only fresh=0.500 and the two ceiling rows
  and three floor rows remain inconclusive for comparisons; the fresh control
  uses the NT2 `gap_voi` stream (pooled 0.467) while CAL7 fresh used
  `SelfAcquirer` (0.517); stages 3-4 were omitted as VOI/copy-only; diagnostic
  labels/conflicts are evaluator diagnostics, not causal proof; `test` was
  never used and remains refused.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: on frozen CAL7 `partial`, negative transfer replicates on all 10 `other` rows (em-f -0.25/-0.50; ceiling row 0/1 also shows -0.50 but is flagged inconclusive for D1 causal support, while floor rows and ceiling 1/1 are ties/inconclusive); pooled fresh 0.467 vs minimal 0.183. `with_skills - minimal_extra` and `minimal_extra - minimal` are exactly 0 everywhere; `remove_old_conflicting` (privileged/oracle) recovers partially (7/15 rows >= +0.2), `zero_old_knowledge` (diagnostic) matches fresh exactly, and marked `diagnostic_model`/`ceiling` (privileged/oracle) solve 1.000. Scope is this controlled partial family on `val`; no `test`, no general-intelligence claim. |
| 2-3 | Leakage/controls: agent arms see only observations/planner state/task outcomes; fresh gets the same 64 observations; minimal_extra gets the exact cached verification stream without active skills; only marked diagnostic copies/ceiling use truth; all 15 required stream/budget hash checks match and mismatch raises; `test` refused by API and CLI; mechanism tests execute real partial tasks/adapters/conditions and check metadata/refusal. |
| 4-5 | Difficulty/fairness: partial fresh is non-saturated (10 other rows at 0.500, 2 ceiling, 3 floor); floor/ceiling/other reported separately; same worlds/seeds/tasks/streams/budgets; experiences/updates/predictions/replays/CPU/state/memory separate; differences <0.2 inconclusive; shared-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out stage slices and frozen CAL7 partial tasks; 5x3x4 small sample, per-world/seed rows and per-seed medians/ranges, no CI; one uninterrupted Resident per life variant, diagnostics on copies; delivered=0/replays=0 and hash equality recorded. |
| 9 | Next smallest test: keep skills optional and do not add mechanisms; the partial family removes detour6's floor collapse and shows negative transfer on the 10 `other` rows (floor/ceiling inconclusive), so the smallest discriminating next step is one targeted old-conflict/memory-update change (only after a written question) on the partial family, or a larger world sample for tighter per-world uncertainty; `test` stays unused. |

## r2 review follow-up (feedback #189; same run JSON, numbers unchanged)

No code, test or experiment change was made in r2; all numbers/tables are the
same single `val` JSON run recorded above (base commit
`4cf639c48cfe45c9e953d607392e22c126428fee`, dirty yes). These corrections are
labels/interpretation only, with old numbers preserved as historical:

- **D1 causal support:** floor and ceiling rows (including ceiling row 0/1,
  fresh=1.000, em-f=-0.500) are flagged `(inconclusive)` in the tables and are
  not used as causal D1 support; only the 10 `other` rows support D1 negative
  transfer (em-f -0.25/-0.50). Raw per-row numbers remain in the tables.
- **Privileged/oracle labels:** `remove_old_conflicting`, `diagnostic_model`
  and `ceiling` are marked `(privileged/oracle)` in every condition/paired
  table header/cell and in the manifest; `zero_old_knowledge` is marked
  `(diagnostic)`; agent arms are marked `(agent)`.
- Registered criteria and pre-run decisions above are unchanged; `test` was
  never used and remains refused.
