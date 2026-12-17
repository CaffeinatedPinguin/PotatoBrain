# NT2 negative transfer on calibrated stage-6 tasks (`val`, not citable)

This is a new experiment document and manifest for the I1 continuation. It keeps the
existing protocols, thresholds, commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md) and [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md)
unchanged. Only `val` is used; `test` is refused by the API and the CLI. The new module
`lab/i1_nt2.py` is a thin runner/analysis layer over existing `lab/i1_life.py` builders and
stage functions, `lab/i1_calibration.py` frozen levels and `lab/i1_transfer_diag.py` copy
diagnostics. It adds no learner, forgetting/reset policy or adaptation mechanism; all
diagnostic ablations run on deep copies of the experienced minimal resident.

## Question and relation to existing experiments

Question: on the **frozen calibrated** stage-6 level (`detour6` from cal6, not the old
depth-4 ceiling), does the experienced minimal I1e resident still lose to a fresh
individual, how much of the difference comes from active skills versus the extra
verification experiences, and which prior-knowledge component explains it? The #171
`det_fresh` values are re-verified here rather than assumed to be 1.0 everywhere: on val
the calibrated level has per-world all-or-nothing fresh outcomes and a pooled fresh rate
below 1.0.

Existing work is complementary and not repeated as a new mechanism:
[i1-protocol.md](i1-protocol.md) registers stages 1-6; [i1-integration.md](i1-integration.md)
(I1e, #171) measured the same minimal/with_skills/minimal_extra comparison at depth-4
stage 6 where fresh was at the 1.0 ceiling; [i1-calibration.md](i1-calibration.md) (CAL6)
selected `detour6` on train and verified fresh 0.467 on val; [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md)
(NT1) diagnosed the depth-4 negative transfer with copy ablations and first divergence;
the memory/planning/SF screens (`screening-latent-cause.md`, `screening-i0.md`,
`screening-skill-discovery.md`) change or compare single components. NT2 is qualitatively
different because it asks the cumulative-learning question on a **non-ceiling calibrated
task family** and separates active skills from extra experiences and from old conflicting
knowledge with matched streams and budgets. The minimal architecture remains the default;
experimental skills/SF and the default experience-acquisition strategy are not changed.

### Sources actually read (2026-12-17)

- Interference theory, [Wikipedia](https://en.wikipedia.org/wiki/Interference_theory):
  "Proactive interference is the interference of older memories with the retrieval of newer
  memories." and "Proactive interference build-up occurs with memories being learned in
  similar contexts." This motivates keeping old exact/rule entries and measuring conflicts
  on a new world with the same item/operation space; it is not claimed as a tested
  mechanism here.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  "The hippocampal system permits rapid learning of new items without disrupting this
  structure, and reinstatement of new memories interleaves them with others to integrate
  them into structured neocortical memory systems." This motivates comparing fresh
  rapid acquisition against an old structured resident given identical new observations;
  no biological mechanism is claimed to be simulated.

## Selected mechanism, conditions and controls

One simplest mechanism: reuse the existing I1e minimal architecture
(`LatentModel` + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`) through stages 1, 2
and 5 (`lab.i1_life._stage1/_stage2/_stage5`; stages 3-4 are VOI/copy-only and do not
mutate the transition resident, so they are omitted), then run the calibrated stage-6
world/tasks from `lab.i1_calibration.task_world/tasks_for_level` with the same
`GapVoiAcquirer` (`NEW_LEARN=64`, chunks 16/32/64, frozen `NEW_TASKS=4` tasks). Active
skills use the existing `with_skills` builder (`SkillI0Agent`, option learning from
stage-2 trajectories and public `selective_update` verification in stage 5); the
identical-experience no-skills control is the existing `minimal_extra` builder receiving
the exact cached verification stream from `with_skills`; fresh is the same-architecture
builder with no prior life receiving the same 64 observations. No oracle is present in
any agent condition; `diagnostic_model` and `ceiling` are marked privileged diagnostics.

| Condition | Agent? | Diagnostic? | Privileged? | What it is |
|---|---|---|---|---|
| `fresh` | yes | no | no | same-architecture minimal fresh resident given the same 64 stage-6 observations |
| `experienced_minimal` | yes | no | no | minimal resident after stages 1,2,5 and 64 new observations |
| `minimal_extra` | yes | no | no | minimal resident plus the identical `with_skills` verification observation stream (no active skills) |
| `with_skills` | yes | no | no | minimal resident with learned/verified option library and identical verification stream |
| `remove_old_conflicting` | no | yes | yes | copy of `experienced_minimal` with stored exact entries contradicting the detour world removed |
| `zero_old_knowledge` | no | yes | no | copy of `experienced_minimal` with a fresh same-type model replaying the same 64 observations |
| `diagnostic_model` | no | yes | yes | copy of `experienced_minimal` with `TrueRules(detour)` and the same limited planner |
| `ceiling` | no | yes | yes | marked evaluation-only `I0Agent(TrueRules(detour))` ceiling |

Frozen level: `detour6` selected by cal6 on train (fresh 0.667) and verified on val
(fresh 0.467 in [0.30, 0.80]); the engine marks `level_calibrated=true`. The NT2 fresh
control uses the #171 `gap_voi` acquisition stream, so its pooled fresh rate here is
0.400 (still in [0.30, 0.80]) and differs from the cal6 `SelfAcquirer` verification; the
world/tasks are frozen and unchanged.

Measured separately per world-seed: solved rate and true-shortest-path prediction
before and after adaptation, recovery curve at 0/16/32/64 new observations, number of
experiences to reach `NEW_TARGET=0.5` (`recovery_experiences`) and to match fresh final
(`match_fresh_experiences`), retention of earlier skill-A tasks and stage-5 probes,
wrong predictions/path wrong, conflicts and acquisition conflicts, planner nodes,
skill uses/library/fallback decisions, CPU phases, updates, predictions, replays and
state bytes. Identical observation order and budgets are checked by ordered SHA-256
hashes (task, verification, full and stage-6 streams) and a mismatch raises.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: tells whether the stage-6 negative transfer persists on a calibrated non-ceiling level and whether active skills, extra verification experiences or old knowledge cause it; low-compute 5-world x 3-seed val pilot that decides whether to keep skills optional and what to diagnose next. |
| 1 | Claim: only the controlled 8-bit detour6 family on `val`, minimal I1e resident, 4 frozen tasks, 64 `gap_voi` observations; diagnostic copies are analyses of one resident, not agents; no `test`, no general intelligence or new algorithm claim. |
| 2 | Shortcuts/leakage: agents see only transition observations, planner state and task outcomes; no rules, level label, hidden detour truth or diagnostic label reaches agent conditions. `fresh` gets exactly the same 64 observations as experienced; `minimal_extra` gets exactly the cached `with_skills` verification stream; diagnostic ablations use truth only on marked copies/evaluation; `test` refused. |
| 3 | Controls: same-observation same-architecture fresh; floor at zero new experience (before rate); minimal current solution as strong control; `minimal_extra` matched no-skills experience control; `with_skills` active-skills treatment; copy ablations `remove_old_conflicting`/`zero_old_knowledge`; marked `diagnostic_model` and marked `ceiling`; hash checks. |
| 4 | Discriminating difficulty: detour6 fresh is not saturated (pooled 0.400, per-world 0.000..1.000) and scratch/floor is 0; `ceiling` solves 1.0; differences < 0.2 are inconclusive, so floor worlds where both fail and ceiling worlds are not used as causal proof. |
| 5 | Fair comparison: same worlds, seeds, frozen task slices, verification/task streams, observation order, action/tick/node budgets and components except the named skills/extra/diagnostic intervention; experiences, updates, predictions, replays, CPU, state and memory reported apart; shared/parallel-host CPU is not citable. |
| 6 | Generalization: held-out stage-1 pairs, stage-2 tasks, stage-5 probes/tasks and frozen calibrated detour6 tasks; only `val`, never `test`; no tuning on val. |
| 7 | Outcomes/uncertainty: per-world-seed rows, per-seed medians and per-world min..max ranges, no CI claimed; 5 worlds x 3 seeds x 4 tasks is small and all-or-nothing per world; failure to meet the 0.2 practical threshold is kept apart from statistical uncertainty. |
| 8 | Lifelong/cost: one uninterrupted `Resident` per life variant carries stage 1 -> 2 -> 5 -> stage-6 acquisition; all diagnostics are copies; counters, CPU, memory/state bytes and replays reported separately; stages 3-4 omitted as VOI/copy-only (no VOI claim). |
| 9 | Next smallest test: if skills and extra experiences stay within 0.2 of minimal, keep skills optional and do not add them to the default; if `remove_old_conflicting`/`zero_old_knowledge` recover >= 0.2 while `diagnostic_model` closes the gap, target one memory/context update only after a written question; if fresh and experienced both fail on most worlds, treat detour6 floor worlds as inconclusive for architecture comparison and select a harder/easier calibrated slice before adding mechanisms. |

## Registered criteria and decisions before the run

Criteria are fixed here before the run and are not changed after seeing results:

- **D1 (negative transfer replication)**: if `experienced_minimal - fresh` median/per-world
  paired difference is <= -0.2 on a world, negative transfer is replicated there; a gap
  > -0.2 (including 0 or floor ties) is inconclusive, not a positive or negative claim.
  The #171 depth-4 fresh value is re-verified on this calibrated level rather than assumed.
- **D2 (extra experiences)**: if `minimal_extra - experienced_minimal >= +0.2`, the added
  verification experiences explain part of the change; if the median is < +0.2 (including
  negative), they do not provide a demonstrated gain and are a negative/conclusive result.
- **D3 (active skills beyond matched experiences)**: if `with_skills - minimal_extra >= +0.2`,
  active skills contribute; if < +0.2 (including 0), no skill contribution is demonstrated
  and skills remain optional, not default.
- **D4 (old conflicting exact knowledge)**: if `remove_old_conflicting - experienced_minimal
  >= +0.2`, old contradictory exact entries are a main cause; otherwise not sufficient.
- **D5 (whole prior model/context)**: if `zero_old_knowledge - experienced_minimal >= +0.2`
  and `zero_old_knowledge` matches fresh, the prior model/context state as a whole is the
  main cause; otherwise old model state alone does not explain the gap.
- **D6 (correct world model vs planner)**: if `diagnostic_model - experienced_minimal >= +0.2`
  with the same limited planner and marked ceiling 1.0, wrong learned world knowledge is a
  necessary cause; if `< +0.2`, planner/budget remains unresolved.
- **D7 (what the result changes)**: these outcomes decide whether skills stay an optional
  feature (D3/D2), whether the next work targets old-conflict cleanup/context selection or
  planner/budget (D4-D6), and whether the calibrated level is usable for the after-life vs
  fresh comparison or its floor worlds must be replaced by a different calibrated slice
  (D1). A negative/inconclusive result is recorded as valid and stops broad tuning.
- **Recovery and stream safety**: recovery curve at 0/16/32/64; `recovery_experiences` is
  the first checkpoint reaching `NEW_TARGET=0.5` (None if never); `match_fresh_experiences`
  is the first checkpoint reaching fresh final rate. Any task/verification/full/stage-6
  hash mismatch or budget inequality raises `RuntimeError` and is a failure, not a result.
  `test` is refused; all oracle/diagnostic conditions stay marked; existing results and
  thresholds are untouched; shared-host CPU is not citable.

## Results on `val` (5 worlds x seeds 0,1,2 = 15 world-seed lives, 3 life variants each)

Run in `python:3.13.18-slim` with the command and settings in
[i1-nt2-manifest.txt](../results/i1-nt2-manifest.txt); tables below are rendered from
the run JSON by `lab.i1_nt2.render_report` (raw JSON is git-ignored and not committed).
`test` was never used. All 15 world-seeds pass every hash/budget check: task streams,
verification/full streams, stage-6 streams, fresh controls and compared budgets match
(all `task_match`, `verification_match`, `stage6_match`, `fresh_hash_match` = yes).
Every life variant has `before=0.000` on the calibrated tasks before stage-6 acquisition,
`delivered=0`, `replays=0`, and identical fresh control stream counts (64 own experiences).

### Condition solved rate per world-seed (4 frozen detour6 tasks)

| world | seed | fresh | exp_minimal | minimal_extra | with_skills | remove_old_conflicting | zero_old_knowledge | diagnostic_model | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 0 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 0 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 1 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 1 | 2 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 0 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 2 | 1.000 | 0.250 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 3 | 1 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| 4 | 0 | 1.000 | 0.250 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| 4 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |

Pooled rates over all 60 tasks: fresh 0.400 (24/60; 6 world-seeds solve all 4),
experienced minimal 0.083 (5/60), minimal_extra 0.050 (3/60), with_skills 0.050 (3/60),
remove_old_conflicting 0.467 (28/60; 7 world-seeds), zero_old_knowledge 0.400 (24/60),
diagnostic_model 1.000 (60/60), ceiling 1.000 (60/60).

### Before/after adaptation, recovery, retention and counters per world-seed

`b/a/fr` = before/after/fresh after rate; `c` = recovery curve 0,16,32,64; `rec` = recovery
experiences to 0.5; `ret` = old skill-A task before/after, old unchanged probe after, old
changed probe after; `conf` = active exact conflicts before/after; `mis` = frozen play
prediction mismatch before/after; `path/nodes/su` = after path rate, planner nodes, skill
uses; `tot` = experiences, updates, predictions, replays, CPU us, state bytes.

| world | seed | variant | b/a/fr | c | rec | ret(otb/ota/oua/oca) | conf b/a | mis b/a | path/nodes/su | tot(exp/upd/pred/rep/cpu/bytes) | ver/upd | sk lib/uses/fb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | minimal | 0/0/0 | 0,0,0,0 | - | .625/.25/.711/.667 | 64/64 | 14/7 | 0/863/0 | 149/142/13975/0/903374/29425 | 0/0 | - |
| 0 | 0 | with_skills | 0/0/0 | 0,0,0,0 | - | .625/.25/.711/.667 | 75/75 | 11/5 | 0/860/0 | 163/153/15495/0/955588/31112 | 14/11 | 2/0/152 |
| 0 | 0 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .625/.25/.711/.667 | 75/75 | 14/7 | 0/863/0 | 163/153/14023/0/929793/30107 | 14/11 | - |
| 0 | 1 | minimal | 0/0/0 | 0,0,0,0 | - | .875/.5/.711/1 | 82/82 | 16/17 | 0/781/0 | 153/150/7409/0/803378/29827 | 0/0 | - |
| 0 | 1 | with_skills | 0/0/0 | 0,0,0,0 | - | .875/.5/.733/.667 | 110/110 | 14/10 | 0/854/0 | 201/178/11881/0/950496/33341 | 48/28 | 3/0/104 |
| 0 | 1 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .875/.5/.733/.667 | 110/110 | 16/15 | 0/826/0 | 201/178/7457/0/870008/32027 | 48/28 | - |
| 0 | 2 | minimal | 0/0/0 | 0,0,0,0 | - | 1/0/.378/.333 | 76/76 | 20/1 | 0/132/0 | 157/150/9032/0/488643/34589 | 0/0 | - |
| 0 | 2 | with_skills | 0/0/0 | 0,0,0,0 | - | 1/0/.378/.333 | 98/98 | 26/1 | 0/228/0 | 205/172/13907/0/625121/37663 | 48/22 | 3/0/119 |
| 0 | 2 | minimal_extra | 0/0/0 | 0,0,0,0 | - | 1/0/.378/.333 | 98/98 | 29/1 | 0/132/0 | 205/172/9080/0/501147/36109 | 48/22 | - |
| 1 | 0 | minimal | 0/0/0 | 0,0,0,0 | - | .875/0/.279/.6 | 76/76 | 10/3 | 0/384/0 | 171/160/6593/0/530231/34058 | 0/0 | - |
| 1 | 0 | with_skills | 0/0/0 | 0,0,0,0 | - | .75/0/.279/.6 | 76/76 | 2/3 | 0/528/0 | 176/160/9713/0/624416/35611 | 5/0 | 2/0/112 |
| 1 | 0 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .875/0/.279/.6 | 76/76 | 10/3 | 0/384/0 | 176/160/6641/0/551502/34126 | 5/0 | - |
| 1 | 1 | minimal | 0/0/0 | 0,0,0,0 | - | .5/.125/.349/.6 | 65/65 | 9/8 | 0/72/0 | 152/133/12475/0/570498/33392 | 0/0 | - |
| 1 | 1 | with_skills | 0/0/0 | 0,0,0,0 | - | .75/.125/.349/.6 | 70/70 | 8/8 | 0/168/0 | 169/138/14374/0/650475/35209 | 17/5 | 1/0/144 |
| 1 | 1 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .75/.125/.349/.6 | 70/70 | 10/8 | 0/72/0 | 169/138/12523/0/587064/33812 | 17/5 | - |
| 1 | 2 | minimal | 0/0/1 | 0,0,0,0 | - | .75/.125/.605/.4 | 69/69 | 6/8 | 0/696/0 | 161/152/9403/0/739943/28435 | 0/0 | - |
| 1 | 2 | with_skills | 0/0/1 | 0,0,0,0 | - | .75/.125/.651/.4 | 73/73 | 6/9 | .25/715/0 | 177/156/11583/0/814775/30128 | 16/4 | 0/0/127 |
| 1 | 2 | minimal_extra | 0/0/1 | 0,0,0,0 | - | .75/.125/.651/.4 | 73/73 | 6/9 | .25/715/0 | 177/156/9451/0/781275/28736 | 16/4 | - |
| 2 | 0 | minimal | 0/.25/1 | 0,0,0,.25 | - | .875/.125/.651/.4 | 72/72 | 16/6 | .25/700/0 | 171/164/10643/0/860097/30192 | 0/0 | - |
| 2 | 0 | with_skills | 0/.25/1 | 0,0,0,.25 | - | 1/.125/.721/.6 | 83/83 | 16/10 | .25/590/0 | 186/177/13688/0/928882/31850 | 15/13 | 0/0/136 |
| 2 | 0 | minimal_extra | 0/.25/1 | 0,0,0,.25 | - | 1/.125/.721/.6 | 83/83 | 16/10 | .25/590/0 | 186/177/10691/0/947225/31139 | 15/13 | - |
| 2 | 1 | minimal | 0/0/1 | 0,0,0,0 | - | 1/.5/.744/.4 | 66/66 | 8/6 | 0/753/0 | 158/147/9683/0/637413/29511 | 0/0 | - |
| 2 | 1 | with_skills | 0/0/1 | 0,0,0,0 | - | 1/.375/.767/.2 | 94/94 | 17/7 | 0/757/0 | 228/176/13158/0/836140/32936 | 70/29 | 2/0/126 |
| 2 | 1 | minimal_extra | 0/0/1 | 0,0,0,0 | - | 1/.375/.767/.2 | 94/94 | 17/9 | 0/701/0 | 228/176/9731/0/711394/31727 | 70/29 | - |
| 2 | 2 | minimal | 0/.25/1 | 0,0,0,.25 | - | 1/.375/.674/1 | 61/61 | 22/17 | 0/422/0 | 146/141/14353/0/735289/29609 | 0/0 | - |
| 2 | 2 | with_skills | 0/0/1 | 0,0,0,0 | - | 1/.25/.558/1 | 72/72 | 22/21 | 0/571/0 | 173/152/16784/0/788196/31253 | 27/11 | 0/0/153 |
| 2 | 2 | minimal_extra | 0/0/1 | 0,0,0,0 | - | 1/.25/.558/1 | 72/72 | 22/21 | 0/571/0 | 173/152/14401/0/791238/30469 | 27/11 | - |
| 3 | 0 | minimal | 0/0/0 | 0,0,0,0 | - | .75/0/.386/.25 | 62/62 | 10/1 | 0/84/0 | 150/133/10156/0/315688/33257 | 0/0 | - |
| 3 | 0 | with_skills | 0/0/0 | 0,0,0,0 | - | .75/0/.386/.25 | 69/69 | 13/1 | 0/180/0 | 162/141/15204/0/418804/34960 | 12/8 | 3/0/123 |
| 3 | 0 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .75/0/.386/.25 | 69/69 | 10/1 | 0/84/0 | 162/141/10204/0/338184/33787 | 12/8 | - |
| 3 | 1 | minimal | 0/.5/1 | 0,0,0,.5 | 64 | 0/0/.341/.25 | 2/2 | 4/5 | .5/140/0 | 164/156/5718/0/287357/34432 | 0/0 | - |
| 3 | 1 | with_skills | 0/0/1 | 0,0,0,0 | - | 0/0/.364/.25 | 6/6 | 14/9 | 0/403/0 | 169/139/6022/0/362761/34820 | 5/5 | 2/0/96 |
| 3 | 1 | minimal_extra | 0/0/1 | 0,0,0,0 | - | 0/0/.364/.25 | 6/6 | 14/9 | 0/282/0 | 169/139/5766/0/319753/33566 | 5/5 | - |
| 3 | 2 | minimal | 0/0/0 | 0,0,0,0 | - | .625/.125/.705/.25 | 70/70 | 6/9 | 0/833/0 | 145/137/8480/0/856583/28682 | 0/0 | - |
| 3 | 2 | with_skills | 0/0/0 | 0,0,0,0 | - | .625/.25/.614/.5 | 95/95 | 14/10 | 0/856/0 | 191/169/14273/0/1041560/32026 | 46/32 | 3/0/107 |
| 3 | 2 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .625/.25/.614/.5 | 95/95 | 14/12 | 0/773/0 | 191/169/8528/0/922655/30634 | 46/32 | - |
| 4 | 0 | minimal | 0/.25/1 | 0,0,0,.25 | - | 1/.125/.725/.75 | 64/64 | 23/21 | .25/389/0 | 154/144/6468/0/660250/28945 | 0/0 | - |
| 4 | 0 | with_skills | 0/0/1 | 0,0,0,0 | - | .875/.25/.7/.75 | 102/102 | 19/21 | 0/690/0 | 226/186/12528/0/845142/33486 | 72/42 | 4/0/98 |
| 4 | 0 | minimal_extra | 0/0/1 | 0,0,0,0 | - | .875/.25/.7/.75 | 102/102 | 23/22 | 0/601/0 | 226/186/6516/0/698088/31807 | 72/42 | - |
| 4 | 1 | minimal | 0/0/0 | 0,0,0,0 | - | .25/.375/.8/.5 | 73/73 | 26/5 | 0/739/0 | 163/151/8541/0/770944/29214 | 0/0 | - |
| 4 | 1 | with_skills | 0/0/0 | 0,0,0,0 | - | .25/.375/.75/.5 | 92/92 | 23/8 | 0/737/2 | 205/171/11472/0/813442/31970 | 42/20 | 1/0/121 |
| 4 | 1 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .25/.375/.75/.5 | 92/92 | 26/10 | 0/728/0 | 205/171/8589/0/776695/30741 | 42/20 | - |
| 4 | 2 | minimal | 0/0/0 | 0,0,0,0 | - | .125/0/.3/.5 | 57/0 | 26/0 | 0/240/0 | 148/135/13778/0/423681/33761 | 0/0 | - |
| 4 | 2 | with_skills | 0/0/0 | 0,0,0,0 | - | .125/0/.3/.5 | 57/0 | 25/0 | 0/366/0 | 148/135/15618/0/413269/34636 | 0/0 | 1/0/150 |
| 4 | 2 | minimal_extra | 0/0/0 | 0,0,0,0 | - | .125/0/.3/.5 | 57/0 | 26/0 | 0/240/0 | 148/135/13826/0/330868/33767 | 0/0 | - |

All curves are 0.000 at 16 and 32 for every world-seed; only world 3 seed 1 minimal
reaches 0.500 at 64 (recovery 64). Acquisition wrong predictions range 11..38, acquisition
conflicts 0..3, context changes 0..1; `skill_plan_decisions` is 0 in every `with_skills`
row, fallback decisions 96..153, and skill uses during frozen play are 0 except 2 on
world 4 seed 1 (no solved gain). State bytes are 28.4-37.7 KB, updates 133-186,
predictions 5,718-16,784, replays 0 everywhere.

### Per-seed medians and per-world ranges (condition metrics)

| seed | condition | solved median | solved range | conflicts median | nodes median | skill_uses median |
|---|---|---|---|---|---|---|
| 0 | fresh | 0.000 | 0.000..1.000 | 0 | 108 | 0 |
| 0 | experienced_minimal | 0.000 | 0.000..0.250 | 64 | 389 | 0 |
| 0 | minimal_extra | 0.000 | 0.000..0.250 | 75 | 590 | 0 |
| 0 | with_skills | 0.000 | 0.000..0.250 | 75 | 590 | 0 |
| 0 | remove_old_conflicting | 0.000 | 0.000..1.000 | 0 | 84 | 0 |
| 0 | zero_old_knowledge | 0.000 | 0.000..1.000 | 0 | 84 | 0 |
| 0 | diagnostic_model | 1.000 | 1.000..1.000 | 0 | 50 | 0 |
| 0 | ceiling | 1.000 | 1.000..1.000 | 0 | 50 | 0 |
| 1 | fresh | 0.000 | 0.000..1.000 | 0 | 60 | 0 |
| 1 | experienced_minimal | 0.000 | 0.000..0.500 | 66 | 739 | 0 |
| 1 | minimal_extra | 0.000 | 0.000..0.000 | 92 | 701 | 0 |
| 1 | with_skills | 0.000 | 0.000..0.000 | 92 | 737 | 0 |
| 1 | remove_old_conflicting | 0.000 | 0.000..1.000 | 0 | 72 | 0 |
| 1 | zero_old_knowledge | 0.000 | 0.000..1.000 | 0 | 54 | 0 |
| 1 | diagnostic_model | 1.000 | 1.000..1.000 | 0 | 50 | 0 |
| 1 | ceiling | 1.000 | 1.000..1.000 | 0 | 50 | 0 |
| 2 | fresh | 0.000 | 0.000..1.000 | 0 | 120 | 0 |
| 2 | experienced_minimal | 0.000 | 0.000..0.250 | 61 | 422 | 0 |
| 2 | minimal_extra | 0.000 | 0.000..0.000 | 72 | 571 | 0 |
| 2 | with_skills | 0.000 | 0.000..0.000 | 72 | 571 | 0 |
| 2 | remove_old_conflicting | 1.000 | 0.000..1.000 | 0 | 36 | 0 |
| 2 | zero_old_knowledge | 0.000 | 0.000..1.000 | 0 | 132 | 0 |
| 2 | diagnostic_model | 1.000 | 1.000..1.000 | 0 | 50 | 0 |
| 2 | ceiling | 1.000 | 1.000..1.000 | 0 | 50 | 0 |

### Per-seed paired effects (condition minus baseline, median and range over worlds)

| seed | neg_transfer minimal-fresh | extra minimal_extra-minimal | skills with_skills-minimal_extra | with_skills-minimal | remove conflicting-minimal | zero old-minimal | diagnostic model-minimal |
|---|---|---|---|---|---|---|---|
| 0 | 0.000 (-0.750..0.000) | 0.000 (-0.250..0.000) | 0.000 (0.000..0.000) | 0.000 (-0.250..0.000) | 0.000 (0.000..0.750) | 0.000 (0.000..0.750) | 1.000 (0.750..1.000) |
| 1 | 0.000 (-1.000..0.000) | 0.000 (-0.500..0.000) | 0.000 (0.000..0.000) | 0.000 (-0.500..0.000) | 0.000 (0.000..1.000) | 0.000 (0.000..1.000) | 1.000 (0.500..1.000) |
| 2 | 0.000 (-1.000..0.000) | 0.000 (-0.250..0.000) | 0.000 (0.000..0.000) | 0.000 (-0.250..0.000) | 0.750 (0.000..1.000) | 0.000 (0.000..1.000) | 1.000 (0.750..1.000) |

### Per-seed life counters (medians over worlds; shared-host CPU not citable)

| seed | variant | before/after/fresh | experiences | updates | predictions | replays | cpu_us | state_bytes | recovery | skills lib |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | minimal | 0/0/0 | 154 | 144 | 10156 | 0 | 660249.8 | 30192 | n/a | 0 |
| 0 | with_skills | 0/0/0 | 176 | 160 | 13688 | 0 | 845142.2 | 33486 | n/a | 2 |
| 0 | minimal_extra | 0/0/0 | 176 | 160 | 10204 | 0 | 698087.5 | 31807 | n/a | 0 |
| 1 | minimal | 0/0/0 | 158 | 150 | 8541 | 0 | 637412.8 | 29827 | 64 | 0 |
| 1 | with_skills | 0/0/0 | 201 | 171 | 11881 | 0 | 813442.2 | 33341 | n/a | 2 |
| 1 | minimal_extra | 0/0/0 | 201 | 171 | 8589 | 0 | 711394.3 | 32027 | n/a | 0 |
| 2 | minimal | 0/0/0 | 148 | 141 | 9403 | 0 | 735289.3 | 29609 | n/a | 0 |
| 2 | with_skills | 0/0/0 | 177 | 156 | 14273 | 0 | 788195.6 | 32026 | n/a | 1 |
| 2 | minimal_extra | 0/0/0 | 177 | 156 | 9451 | 0 | 781275.1 | 30634 | n/a | 0 |

All variants have delivered=0 and replays=0; every row has `hash=True` for the
task/budget/verification/stage-6/fresh stream checks.

## What the run shows and does not show

- **Negative transfer is replicated on the non-ceiling calibrated level, but only on
  worlds where fresh succeeds.** Fresh solves 24/60 tasks (0.400; 6/15 world-seeds solve
  all four, 9/15 solve none; per-world range 0.000..1.000), so #171's `det_fresh=1.0`
  is indeed not universal at detour6. Experienced minimal solves 5/60 (0.083) and loses
  on all 6 fresh-success worlds: differences -1.000 on two, -0.750 on three and -0.500 on
  one (world-seeds 1/2, 2/0, 2/1, 2/2, 3/1, 4/0). On the 9 floor worlds both fresh and
  experienced solve 0, so those worlds are inconclusive for a transfer claim; per-seed
  medians are 0 with ranges up to -1.000, and the sample is small with all-or-nothing
  tasks. By D1 the negative transfer is supported on these 6 worlds, not on the floor set.
- **Skills contribute nothing beyond matched experiences; extra experiences do not help
  (negative result).** `with_skills` equals `minimal_extra` on every world-seed (paired
  difference exactly 0.000 everywhere; D3 not supported), and `minimal_extra` is equal to
  or worse than `minimal` (difference 0, -0.250 on world-seeds 2/2 and 4/0, -0.500 on
  3/1; D2 not supported). The added verification experiences raised conflicts (for
  example 69->73 or 64->102 exact active contradictions) and state/CPU, and active
  options were not planned (`skill_plan_decisions=0` everywhere, fallback decisions
  96..153, only 2 skill uses in one frozen evaluation) because the learned depth-4
  option initiation/effects rarely match the calibrated depth-6 tasks. Skills remain an
  optional feature and are not added to the default.
- **Old conflicting knowledge and the whole prior model are the main causes.** Removing
  old exact entries that contradict the detour world recovers 7 world-seeds (paired
  median gains 0.000/0.000/0.750 over seeds 0/1/2, ranges 0.000..1.000; pooled 0.467,
  even solving one fresh-floor world 3/2) and `zero_old_knowledge` matches fresh exactly
  on all 15 world-seeds (pooled 0.400; gains 0..1.000; D4/D5 supported on the fresh-success
  worlds). Old conflicting exact entries remain in the active cause (2..110 conflicts;
  minimal 57..82 before/after acquisition, diagnostics 0), wrong predictions are 11..38
  during acquisition and up to 26 before/after frozen play. Floor worlds remain at 0 for
  every non-privileged condition, so old-knowledge removal does not create knowledge the
  new 64 observations do not contain.
- **Correct model eliminates the gap with the same limited planner; planner budget is not
  the bottleneck.** Marked `diagnostic_model` solves 60/60 (paired gain median 1.000 per
  seed, ranges 0.750..1.000, 0.500..1.000, 0.750..1.000) and marked `ceiling` solves 60/60
  with 0 conflicts and path rate 1.0. By D6 the learned world model, not the planner, is
  the necessary cause; because `diagnostic_model` is marked privileged it is not an agent
  result.
- **Before/after, recovery and retention.** All life variants start at 0.000 before
  stage-6 acquisition; after 64 observations only minimal reaches 0.500 on one world
  (3/1, recovery 64) while all 16/32 checkpoints are 0.000 for every variant and
  `with_skills`/`minimal_extra` never reach the 0.5 target. Earlier skill-A task
  accuracy drops for every variant (before 0.000..1.000, after 0.000..0.500), unchanged
  probes after stage 6 span 0.279..0.800 and changed probes 0.200..1.000. This is a
  negative result for adaptation/recovery on detour6 within the 64-observation budget.
- **Streams, budgets, costs and limits.** All 15 world-seeds pass the hash/budget checks;
  every variant enters stage 6 with 64 own observations, delivered=0 and replays=0;
  totals are 133..186 updates, 5,718..16,784 predictions, 28.4..37.7 KB state, and
  shared/parallel-host CPU is **not citable**. Limits: 5 worlds x 3 seeds x 4 tasks is
  small and all-or-nothing per world; the fresh control uses the #171 `gap_voi`
  acquisition (pooled fresh 0.400) rather than cal6's `SelfAcquirer` (0.467); stages 3-4
  were omitted as VOI/copy-only; detour6 floor worlds (9/15) cannot separate conditions;
  diagnostic labels/conflicts are evaluator diagnostics, not causal proof; `test` was
  never used and remains refused.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: on frozen calibrated detour6 (fresh 0.400, not the depth-4 1.0 ceiling), experienced minimal loses on all 6 fresh-success worlds (pooled 0.083 vs 0.400; differences -0.5..-1.0), while `with_skills - minimal_extra = 0.000` everywhere and extra experiences are equal/worse than minimal; old conflicting removal/zero-old-knowledge and correct-model diagnostics identify old model/conflicts and not planning/skills as the cause. Scope is this controlled 8-bit family on `val`; no `test`, no general-intelligence claim. |
| 2-3 | Leakage/controls: resident conditions see only observations/planner state/task outcomes; fresh gets the same 64 observations; minimal_extra gets the exact cached verification stream without active skills; only marked diagnostic copies/ceiling use truth; all 15 stream/budget hash checks match and mismatch raises; `test` refused by API and CLI; mechanism tests execute filtering/zeroing/measurement on real detour6 tasks and check metadata/refusal. |
| 4-5 | Difficulty/fairness: fresh is intermediate (0.400; per-world 0..1), ceiling 1.0 and scratch/floor 0; 9 floor worlds and all-or-nothing tasks are flagged inconclusive; same worlds/seeds/tasks/streams/budgets; experiences/updates/predictions/replays/CPU/state/memory separate; differences <0.2 inconclusive; shared-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out stage slices and frozen detour6; 5x3x4 small sample, per-world/seed rows and per-seed medians/ranges, no CI; one uninterrupted Resident per life variant, diagnostics on copies; delivered=0/replays=0 and hash equality recorded. |
| 9 | Next smallest test: keep skills optional and do not add mechanisms; because detour6 has 9/15 floor worlds and 6/15 negative-transfer worlds, the smallest discriminating next step is a calibrated slice/level that separates success without floor collapse (or report per-world ranges with a larger world sample), then one targeted old-conflict/memory-update change only after a written question; `test` stays unused. |
