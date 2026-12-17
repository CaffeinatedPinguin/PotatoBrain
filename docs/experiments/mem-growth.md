# Memory growth of the current resident (MEM1)

Status: `val` screening on a dirty worktree (the worker cannot commit); not final proof and
not citable timings. New module `lab/mem_growth.py`, tests `lab/tests/test_mem_growth.py`,
manifest [mem-growth-manifest.txt](../results/mem-growth-manifest.txt). No resident
algorithm, shared runtime or existing result was changed.

## Design

Question: during one uninterrupted long life of the current resident (default I1e
`minimal`: shared `LatentModel`, `GapVoiAcquirer`, `LearnedVoiAgent`), which memory
structures grow without a bound at 1x/4x/16x life in stable, cyclic and variable
environments, how does state/save/restore/prediction/CPU cost grow, and can persistent
memory be separated from temporary planning state? This is qualitative measurement of the
existing organism, not a new mechanism and not a capability comparison.

Difference from existing files: `docs/experiments/perf-life.md` (pf4) measured 1x/2x/4x
state, RSS and separated CPU on the I1d integrated resident in one fixed stage sequence,
without stable/cyclic/variable regimes and without per-structure entries or slopes with
per-world intervals; `docs/experiments/screening-long-life.md` (LL2 r2) split
`persistent_bytes` (model) from `planning_bytes` (Thinker/search/plan) but on the I0
context/latent stream, not on the I1e default organism and not at 1x/4x/16x;
`docs/experiments/i1-integration.md` (I1e) established `minimal` as default and `current`
(`TrackedContext` + `LearnedVoiAgent`) as the existing strong control. `lab/perf_life.py`
and `lab/long_life.py` measurement helpers and the existing stage functions are reused;
`lab/i1_life.py`, `lab/skill_i0.py` and `lab/perf_life.py` are not modified.

Literature actually read (abstract pages only, 2026-12-17; no full text fetched):
- G. I. Parisi, R. Kemker, J. L. Part, C. Kanan, S. Wermter, "Continual Lifelong Learning
  with Neural Networks: A Review", arXiv:1802.07569v4, https://arxiv.org/abs/1802.07569.
  Abstract: "the continual acquisition of incrementally available information from
  non-stationary data distributions generally leads to catastrophic forgetting or
  interference"; it reviews approaches including "structural plasticity, memory replay".
  It motivates measuring boundedness and interference under non-stationary streams rather
  than assuming either storage or stability.
- M. De Lange et al., "A continual learning survey: Defying forgetting in classification
  tasks", arXiv:1909.08383v3, https://arxiv.org/abs/1909.08383. Abstract: the survey
  "qualitatively compare[s] methods in terms of required memory, computation time, and
  storage" and studies "the influence of model capacity". It supports reporting memory,
  compute and storage separately as primary learner costs; it is a classification survey,
  so our resident structures are a different object and this citation is motivation only.

Single simplest mechanism: none added. The existing I1e `minimal` resident is the current
organism under test; the existing `current` (`TrackedContext` + `LearnedVoiAgent`) is the
strong control, because it deliberately keeps a full observation `log` and opens contexts
on contradictions. The existing true-rules `ceiling` (`I0Agent(TrueRules)` +
`PrivilegedVoiAgent`) is a marked privileged fixed-knowledge reference: it measures the
task ceiling and the no-learning memory floor, and is never an agent candidate. Its
true-rules environment is rebound to each cycle's base world by the evaluator because the
shared stages leave that oracle env at changed/detour at cycle end; this touches only the
marked ceiling control. No oracle or privileged field reaches `minimal` or `current`.

Life cycle and environments: one cycle is one existing I1e/I1d stage life executed by
`lab.perf_life._I1DRunner.run` on the same persistent `Resident` object (no reset between
cycles); only the runner's base world index changes. `stable` reuses one world index,
`cyclic` alternates two world indices A/B, and `variable` uses a new world index per cycle.
Because the requested lengths were 1x/4x/16x and the optional 64x was considered, `64x` is
skipped by a recorded decision before the run: it would repeat 16x cost four times
(about 4 x 288 = 1152 stage cycles) and exceed the 900 s gate budget; 16x already reaches
about 13k cumulative ticks per resident.

Measurements per checkpoint (every cycle; stored at 1x/4x/16x and compact trace):
- `state_bytes` full resident pickle on disk via `perf_life._save_state_bytes_i1d`
  (save/restore CPU and wall seconds, `restore_ok`); `persistent_bytes` model pickle via
  `long_life._model_bytes`; `voi_bytes`; `planning_bytes` temporary Thinker/search/plan
  state via `long_life._planning_bytes`; `plan_entries` counts active plan/search entries.
- Per-structure entries: `contexts` (causes or contexts), `log`, `model_entries` (exact
  pairs), `model_pending`, `cache` (SF cache), `plan_entries`, `stage_log`
  (`resident.stages`, harness bookkeeping), `skills`, `trajectories`, `voi_memory_size`;
  counters separate: `experiences`, `delivered`, `own`, `updates`, `replays`,
  `predictions`, `model_tick`, `cause_weight`, `switches`, `creates`, `rejections`.
- Memory: RSS current/peak/delta from `/proc/self/status` through `perf_life._rss` and
  `_reset_peak`, separately from Python object size (`sys.getsizeof` traversal of the
  resident, current/peak); `tracemalloc` was disabled after a timing check showed about
  5x slowdown that would exceed the 900 s budget, so no tracemalloc number is claimed.
- CPU: existing runner stage-meter samples through `perf_life._cpu_stats`
  (mean/p95/p99/max) and resident-only CPU per real tick from the existing resident timer;
  prediction cost on a 64-pair deterministic probe against a deep copy of the model
  (mean/p95/max; does not modify the resident); save/restore cost as above.
- Task diagnostic: last-cycle stage2/stage3/stage5/stage6 rates, plus marked ceiling.

Registered before the run (val only, never `test`; worlds 0 and 1, seed 0; regimes
stable, cyclic, variable; variants minimal, current, ceiling; lengths 1,4,16; jobs 2;
exact command and commit/dirty flag in the manifest):
- Operational growth rule, empirical up to 16x and not a proof of infinite boundedness:
  fit slope per 1000 experiences (ticks if no experience growth) over cycles 1..4
  (first interval) and 4..max (second interval). Verdict from medians over worlds:
  second slope <= 0 -> `bounded`; otherwise if first slope <= 0 or
  second/first >= 0.5 -> `unbounded_linear`, else `unbounded_sublinear`; mixed world
  classes are reported with per-world min..max, and `unclear` is used only by the
  classification helper when mixed sign is inspected; per-world classes are counted.
- Decisions that results change (recorded before running): (1) if any minimal learned
  structure (`log`, `contexts`, `model_entries`, `model_pending`, `cache`,
  `state_bytes`, `persistent_bytes`) has a positive median second slope and a linear or
  sublinear verdict across worlds, list it and open a follow-up boundedness task; if all
  are bounded, keep `minimal` as default and do not add a memory mechanism; (2) if the
  `current` control's `log`/`contexts` do not grow, treat the measurement as invalid
  until diagnosed; (3) if `stage_log` grows it is reported separately as harness
  bookkeeping, not learned memory; (4) if minimal resident CPU/tick grows more than 2x
  from 4x to 16x, flag a long-life cost risk; if flat/bounded, record no CPU growth
  concern; (5) if ceiling task rates are not ~1.0 or ceiling `updates` are nonzero, fix
  the control before interpreting cells; (6) if minimal save/restore cost grows with
  state, record a persistence cost limit, otherwise none beyond its bounded state.
- Differences < 0.2 are inconclusive for any capability rate; memory slopes and bytes are
  not compared with the 0.2 capability threshold. Timings are marked non-citable because
  the host is shared; no CPU performance claim is made.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: bounds the memory/CPU/save cost of the current default resident over long uninterrupted lives in three regime types, separates persistent from planning memory, names each growing structure and flags whether 64x needs a different measurement; cheap enough for one bounded pilot, no tuning and no new mechanism. |
| 1 | Claim and limits: supports statements only about the I1e `minimal` and `current` residents in this toy I1 world family, two `val` worlds, seed 0, 16 stage cycles (about 13k ticks), the tested regimes and the operational slope rule; not infinite boundedness, general intelligence, `test`, or architecture ranking. |
| 2 | Shortcuts and leakage: resident agents see only observations/task rewards; no phase/regime/world label, no oracle, no privileged field in `minimal` or `current`; the `ceiling` true-rules/privileged VOI arm is marked and excluded from agent variants. The prediction probe runs on a copy and never feeds the resident; state/log/harness counters are evaluator-only reads. |
| 3 | Controls: existing `current` `TrackedContext` strong control with explicit unbounded log/contexts; marked privileged true-rules `ceiling` as task ceiling and fixed-knowledge memory floor; disabled `cache` on minimal reported explicitly; same worlds, cycles, seed, stage functions and probes; no algorithm copy. |
| 4 | Discriminating difficulty: task scores are a diagnostic, not the target; the target is structure growth, where `current` log/contexts are expected to grow and `minimal` learned memory is expected to be bounded; if both are bounded the measurement is inconclusive for detecting unbounded structures; ceiling task rates check the privileged reference and are not a resident ranking. |
| 5 | Fair comparison: same worlds, seed, life lengths, stage runner and probe pairs; variants differ only by the existing resident builder; experiences, delivered/own updates, replays, predictions, model/planning/state bytes, RSS, Python object size and CPU are reported separately; timings non-citable under shared host. |
| 6 | Generalization: `val` worlds 0 and 1 only, deterministic model seed 0, one toy hidden-rule world family; held out only new world indices across stable/cyclic/variable regimes; no new task family and no `test` selection. |
| 7 | Outcomes and uncertainty: raw per-world/per-seed rows at 1x/4x/16x, per-cycle trace, per-world slopes and min..max intervals across worlds; failures/restore_ok recorded; model seed 0 is one seed, so seed variance is not measured; differences < 0.2 rule applies to rates, not memory slopes. |
| 8 | Lifelong residents and cost: one uninterrupted `Resident` object across 16 cycles without reset; persistent model versus temporary planning state split; save/restore bytes/time, prediction cost, per-tick CPU and RSS/Python object size separated; 64x deferred by cost decision. |
| 9 | Next experiment: only if a minimal learned structure is unbounded or CPU >2x from 4x to 16x, test that specific structure/limit at 64x or a bounded variant; otherwise record the bounded finding for the default and move to a capability question rather than another memory-growth screen. |

## Results on `val`

Run 2026-12-17 on `val`, commit `c257bfa` (`dirty: yes`; worktree screening, not final
proof), image `python:3.13.18-slim`, worlds 0-1, seed 0, regimes stable/cyclic/variable,
variants minimal/current/ceiling, lengths 1/4/16, jobs 2. Command: the val evaluator
inside the gate container (`python -m lab.mem_growth` equivalent through
`mem_growth.evaluate`, recorded log `lab/runs/mem-growth-val.log`, ignored). Report JSON
sha256 `965371a12ae098b06044195b43bc51fb315079ceaae941a3ed888b42b6b33d20`, 520443 bytes,
wall 179.47 s; all 54 checkpoints `restore_ok=true`; `replays=0` for minimal and ceiling
in every row. Timings are from a shared host and are non-citable.

### Final 16x values (median [min..max] over 2 worlds) and verdicts

Abbreviations: lin = `unbounded_linear`, sub = `unbounded_sublinear`, bnd = `bounded`
(operational slope rule; empirical up to 16x, not infinite proof).

| regime | variant | state B | persist B | plan B | ctx | log | model | cache | plans | stage log | exp | upd | repl | resid CPU us/tick | Python B | RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stable | minimal | 66376 lin [57307..75445] | 52389 lin [43227..61551] | 175 bnd | 1.5 [1..2] | 0 bnd | 713 lin [633..793] | 0 bnd | 0 bnd | 96 lin | 10186 | 1305 | 0 bnd | 367 sub [287..447] | 390438 [313374..467502] | 39830 [39780..39880] |
| stable | current | 156010 lin [149161..162860] | 141544 lin [134850..148239] | 175 bnd | 4.5 sub [4..5] | 2509.5 lin [2470..2549] | 916 lin [855..977] | 0 bnd | 0 bnd | 96 lin | 10189.5 | 1765 | 6962 lin [0..13924] | 210 lin [164..255] | 940379 [872819..1007939] | 40486 [40424..40548] |
| stable | ceiling | 9239 lin [9238..9240] | 313 bnd | 175 bnd | 0 bnd | 0 bnd | 0 bnd | 0 bnd | 0 bnd | 96 lin | 9984 | 0 bnd | 0 bnd | 12.3 bnd | 16536 | 39830 |
| cyclic | minimal | 121840 sub [119836..123844] | 108175 sub [106266..110085] | 175 bnd | 4 sub [4..4] | 0 bnd | 1216 sub [1195..1237] | 0 bnd | 0 bnd | 96 lin | 10207 | 2249.5 | 0 bnd | 545 sub [524..567] | 790492 sub [762698..818286] | 40164 [40032..40296] |
| cyclic | current | 233928 sub [217941..249915] | 219144 sub [202847..235442] | 175 bnd | 12.5 sub [10..15] | 2573.5 lin [2545..2602] | 1527 lin [1498..1556] | 0 bnd | 0 bnd | 96 lin | 10253.5 | 2443.5 | 2885 lin [2275..3495] | 271 bnd [189..354] | 1352561 sub [1286019..1419103] | 40818 [40752..40884] |
| cyclic | ceiling | 9239 lin [9238..9240] | 313 bnd | 175 bnd | 0 bnd | 0 bnd | 0 bnd | 0 bnd | 0 bnd | 96 lin | 9984 | 0 bnd | 0 bnd | 11.6 lin | 16536 | 39754 |
| variable | minimal | 71270 sub [66736..75805] | 57831 sub [53433..62229] | 175 bnd | 4 sub [4..4] | 0 bnd | 472 sub [405..539] | 0 bnd | 0 bnd | 96 lin | 10190 | 2854.5 | 0 bnd | 254 sub [212..297] | 368764 sub [327426..410102] | 40204 [40192..40216] |
| variable | current | 335837 lin [306748..364927] | 320430 lin [291187..349673] | 175 bnd | 18 lin [16..20] | 2527.5 lin [2497..2558] | 2311 lin [2244..2378] | 0 bnd | 0 bnd | 96 lin | 10207.5 | 3003.5 | 2703 lin [299..5107] | 154 lin [150..158] | 2129889 lin [1954171..2305607] | 41040 [40780..41300] |
| variable | ceiling | 9240 lin [9240..9240] | 313 bnd | 175 bnd | 0 bnd | 0 bnd | 0 bnd | 0 bnd | 0 bnd | 96 lin | 9984 | 0 bnd | 0 bnd | 12.8 lin | 16536 | 39956 |

The `state_bytes` of ceiling grows only by the harness `stage_log` entries: 9 080 B at 1x
to 9 239-9 240 B at 16x (96 stage names); its persistent model stays 313 B, contexts/log/
model/cache/plan entries are 0 and updates/replays are 0. Its task diagnostic rates are
1.0 in every stage2/stage3/stage5/stage6 cell on both worlds (ceiling control valid after
rebinding its privileged env per cycle). `stage_log` is 6 entries/cycle for every variant
(linear); it is harness bookkeeping, not learned memory, and is the linear structure in
the default organism together with scalar counter values. `skills`, `trajectories` and
`plan_entries` are 0 everywhere; `planning_bytes` stays 175 B at task-free checkpoints
(live Thinker/search state is separate and temporary; test `test_planning_state...`).
`model_pending` for minimal is small/sublinear (final 4 [1..7] stable, 0-1 elsewhere);
`voi_bytes` is bounded around 4 021-4 050 B and `voi_memory_size` 10-12.

### Cost and save/restore at 16x (medians; shared-host timings non-citable)

| regime | variant | cpu samples mean/p95/max us | save/restore ms | predict mean/max us |
|---|---|---|---|---|
| stable | minimal | 526/2186/46383 | 1.25/1.22 | 6.1/15.8 |
| stable | current | 397/1175/45386 | 2.50/2.61 | 7.1/19.0 |
| stable | ceiling | 247/86.8/43299 | 0.48/0.24 | 1.4/4.4 |
| cyclic | minimal | 790/2703/76674 | 2.23/2.28 | 7.5/22.0 |
| cyclic | current | 548/1322/79543 | 3.69/4.05 | 7.2/18.2 |
| cyclic | ceiling | 382/81.9/67390 | 0.48/0.25 | 1.4/4.4 |
| variable | minimal | 582/944/92344 | 1.35/1.32 | 5.8/15.0 |
| variable | current | 482/810/89157 | 5.60/6.04 | 7.5/18.6 |
| variable | ceiling | 433/85.0/79164 | 0.49/0.25 | 1.4/4.4 |

CPU/tick for minimal is sublinear in stable/cyclic (final median 367/545 us per resident
tick; 4x->16x ratio <=1.81, below the registered 2x flag rule) and not growing in
variable; current resident CPU/tick is flat/bounded in cyclic/variable and small-slope in
stable. CPU samples follow existing `perf_life._I1DRunner` stage-meter samples, so mean/
p95/max are per stage action/decision/episode, not exact tick percentiles; timings are
non-citable. Save/restore grows with state bytes (minimal up to ~2.3 ms cyclic, current
up to ~6 ms variable at 16x), and prediction cost is nearly flat around 6-8 us (ceiling
1.4 us). Python object size grows much more visibly than OS RSS (current variable 2.13 MB
vs RSS +~1 MB), reported separately; RSS includes interpreter/world overhead ~39-41 MiB
and is not a resident-only measure.

### Which structures grow without a bound

- Default `minimal`: `log`, `cache`, `plan_entries`, `skills`, `trajectories`, `replays`
  and `voi_bytes`/VOI memory are bounded (0 or constant); temporary `planning_bytes` is
  constant 175 B at task boundaries and separate from persistent model bytes. Its learned
  `model_entries` (exact pairs), `contexts` and consequently `persistent_bytes`/
  `state_bytes` **still grow at 16x** (linear/sublinear; final model 472-1216 entries,
  633-793 stable, contexts up to cap 4 in cyclic/variable). This is not saturation yet:
  `LatentModel` has capacity 4 causes and each `ModelAgent` caps at 256x8 = 2048 exact
  pairs (8192 total), far above the observed 405-1237 entries, so the code has a bound
  not reached by 16x. The only strictly linear structure in every minimal row is harness
  `stage_log` (96 entries at 16x) and scalar counter values (O(1) bytes); they are reported
  apart from learned memory. No memory mechanism was added.
- Strong control `current`: `log` grows linearly (~244-247 entries/1000 experiences,
  final ~2500-2600), `contexts` grow to 5/15/20 (stable/cyclic/variable; no cap), exact
  model entries and state/persistent bytes grow linearly/sublinearly, and `replays` grow
  with context switching/rebuild (up to 13924). Its cache/plan/skills/trajectories stay 0
  and planning bytes stay 175 B. This confirms the measurement detects unbounded growth.
- Decisions changed by the results: (1) minimal learned model entries/contexts state and
  state bytes grow in the observed range but have unreached structural caps, so keep
  `minimal` default and list a boundedness/capacity follow-up instead of adding a
  mechanism; (2) the current control's log/contexts/replays growth validates the
  measurement; (3) `stage_log` is flagged as harness bookkeeping with a proposed future
  hook to bound/reset `resident.stages` (shared runtime not changed here); (4) minimal
  resident CPU/tick stayed below the 2x 4x->16x flag and timings are non-citable, so no
  CPU growth concern is claimed; (5) ceiling task rates are 1.0 and updates 0 after the
  evaluator env rebind; (6) save/restore cost grows with state (bounded minimal ~1.3-2.3 ms,
  current up to ~6 ms at 16x variable); no hard limit was exceeded on this host reference.
- Next smallest test: if minimal learned model/state is to be shown plateauing, run one
  capacity/64x stress (one world/variant) to observe the cap 8192 pairs / 4 causes; else
  stop memory-growth screening and spend compute on capability questions. No 64x full
  matrix without a new written question.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | New knowledge: default `minimal` learned model/context/state grow sublinearly/linearly at 16x (not yet at its 4-cause/2048-pair cap), `log`/cache/plans/VOI are bounded, `stage_log` is linear harness bookkeeping, save/restore grows with state, CPU/tick sublinear or flat; only this toy I1 family, 2 `val` worlds x seed 0, 16 cycles (~11-14k ticks), no infinite-boundedness or `test` claim. |
| 2-3 | Resident boundary held: no oracle/privileged field in minimal/current; prediction probe on a copy; ceiling marked privileged and excluded from agent variants; `current` strong control with explicit unbounded log/contexts, marked true-rules ceiling (env rebound evaluator-only), same worlds/cycles/probe, no algorithm copy; `current` growth validates detection and ceiling task rates are 1.0 with 0 updates. |
| 4-5 | Growth is the target, task scores diagnostic only; `current` unbounded log/contexts vs minimal bounded log/0 cache gives a discriminating contrast, while minimal model/state is not yet saturated (inconclusive for plateau); same worlds/seed/cycles/stage runner/probes; experiences, updates/replays, predictions, persistent/planning/state bytes, RSS, Python object size and CPU reported separately; timings non-citable on shared host. |
| 6-7 | Held out only world indices 0-1 and three regimes; one deterministic model seed 0, so seed variance not measured; per-world/per-seed rows and min..max intervals recorded; all restore_ok true; differences <0.2 rule not applied to byte slopes and no capability comparison is claimed. |
| 8 | One uninterrupted `Resident` across 16 cycles without reset; persistent model vs temporary planning bytes split; save/restore bytes/time, prediction cost, per-tick CPU and RSS vs Python object size separated; 64x deferred by cost decision; RSS is process-level but separated from Python size. |
| 9 | Next smallest test: one 64x/capacity stress on the minimal cap (8192 pairs/4 causes) only if plateau must be shown; otherwise stop and move to capability composition questions. |
