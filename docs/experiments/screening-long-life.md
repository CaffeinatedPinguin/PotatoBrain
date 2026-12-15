# LL1 screening: long cognitive life of one I0 resident

`val` screening, not citable. Raw JSON stays in git-ignored `lab/runs/`; command, seeds and
versions are in [long-life-val-manifest.txt](../results/skill/long-life-val-manifest.txt).

## Design

Question: what happens to one integrated I0 resident during 10 000 uninterrupted ticks — does
further learning improve, does old knowledge stay accessible, how much interference, memory and
CPU grow, and does time alone (without new experiences) reproduce any change? Existing files
answer different questions: [screening-i0.md](screening-i0.md) runs one short (~300-tick) stream
with fixed phases and no long curves/cost/save; [screening-i0r.md](screening-i0r.md) explains
the B loss with isolated copies and privileged diagnostics, not a long life;
[screening-save1.md](screening-save1.md) checks deterministic 10 000-tick save/resume mostly
without learning; [screening-lab008.md](screening-lab008.md) runs isolated W3 retention factors
where the idle arm is only inert runner sanity. No integrated successor-feature resident exists
on `main` (`lab/skill_sf_i0.py` absent), so this pilot runs without SF.

Literature read: Parisi et al., *Continual Lifelong Learning with Neural Networks: A Review*,
arXiv:1802.07569 (https://arxiv.org/abs/1802.07569): continual acquisition from non-stationary
streams generally leads to catastrophic forgetting or interference, and the review compares
mechanisms that alleviate it. De Lange et al., *A continual learning survey: Defying forgetting
in classification tasks*, arXiv:1909.08383 (https://arxiv.org/abs/1909.08383): continual learning
accumulates knowledge over sequential tasks without retraining from scratch, framed by the
stability-plasticity trade-off and compared by memory, computation time and storage. These are
motivation; this toy screen tests no neural method.

Single simplest mechanism: existing `ContextAgent` (context opened/restored on contradiction)
inside existing `I0Agent` and `Thinker`, unchanged; strong control is existing overwrite
`ModelAgent` with the same model/planner, plus `idle` and marked true-rules ceiling.

Life schedule: ticks 0..31 are one shared `practice("val", index, 32)` learning stream on world
A (the I0 learn phase, counted in the 10 000 ticks). Remaining ticks play held-out tasks from
the current phase world, switching at every phase boundary; the schedule cycles `A` (original),
`B` (`target_world(..., CHANGED=2)`), `detour` (`detour_world(..., DEPTH=4)`) with
`PHASE_TICKS=1000` after the 32-tick warm-up. Tasks are deterministic depth-4 tasks; held-out
checkpoint tasks are disjoint from life task pools (detour world has fewer candidates, so its
pool is split 12 life / 4 held). Variants: `context` (our current solution), `overwrite`
(strong control, same planner/model), `idle` (same first 32 observations, then the same number
of ticks and the same phase/task schedule with `observe` disabled: time without new
experiences; because actions differ, task-attempt and prediction counts differ and are
reported per seed). No phase or world label reaches the agent; agents see items, goals,
operations and results only.

Checkpoints every `CHECKPOINT=1000` ticks (0, 1000, ..., 10 000) on isolated copies without
learning: (1) further learning = continuing agent vs fresh same-class/same-seed twin given the
same 96 new pairs from a never-lived `target_world(..., 4)` and 2 new depth-4 tasks; (2)
current-context task access = solved rate on 4 held tasks for every family lived in
earlier/current phases using only the active context and no observations (no context-switch
cue); a marked privileged diagnostic evaluates every stored context on copies and reports the
best stored context's early-pair accuracy and A-task access, separating storage from retrieval;
(3) interference = active-context exact/generalization prediction accuracy on the 32 early A
pairs without observations (plus the privileged stored-context accuracy); (4) memory =
contexts/observations/rules/log and serialized Resident state bytes, plus per-tick CPU
mean/p99/max per interval and overall (checkpoint work excluded); (5) idle vs active controls
time vs experience; (6) continuity = save at tick `ticks/2`, load with `skill_save`, then
identical action each tick and full `state_hash` at checkpoints/final; (7) seeds 0,1,2 are
independent runs, no tuning. Marked ceiling: true-rules `TrueRules` evaluated only in
`ceiling`, never in a resident. Differences below 0.2 are inconclusive.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: first long-lived I0 curves for further learning, current-context access, interference, memory/CPU growth and time-vs-experience on `val`; worth one 10k-tick pilot, not a sweep. |
| 1 | Supports only statements about these agents, worlds, task families, 10k ticks and `val`; not general intelligence, architecture choice or `test`. |
| 2 | No phase/world label or oracle reaches a resident; task starts are outside practice items; evaluator-only environments/pairs; ceiling and per-context retrieval diagnostic are marked privileged; idle proves no hidden time process. |
| 3 | Strong controls: overwrite shares model/planner; idle shares ticks/schedule without new observations; fresh twin shares new experiences for further learning; marked true-rules ceiling; 32 early pairs give interference check; privileged stored-context diagnostic separates storage from current-context access. |
| 4 | Ceiling solves all task sets (expected 1.0); floor risk for early agent, so curves report all checkpoints and per-seed rows; detour/composition limits and ceiling saturation stated, no ranking on ceiling cells. |
| 5 | Same ticks, phase/task schedule, action/tick limits, budget and seeds; variants differ only in memory policy or observation delivery; experiences, replays(0)/updates, CPU and memory reported apart. |
| 6 | Held out: `val`, task starts outside practice, separate held task pools, never-lived further world, new seeds; not new task families beyond detour/transfer. |
| 7 | Per-world/per-seed rows and per-checkpoint curves in JSON; fixed limits make failures explicit; no timeouts/resets. |
| 8 | Cost measured per tick mean/p99/max, interval growth, total process time, memory bytes/contexts/log; separate from checkpoints; timings cited only if measured off shared load. |
| 9 | Next smallest test only if a below-ceiling gap appears: harder depth-8/new family where fresh stays below 1 at 96 pairs, or 100k run if measured 10k cost fits. |

## Results on `val`

Run 2026-12-15, commit `local`, `dirty: yes`, image `python:3.13.18-slim` (Python 3.13.18),
world 0, seeds 0,1,2, three variants, 10 000 ticks, checkpoint 1000, phase 1000, new learning
96 pairs / 2 tasks, 4 held tasks per family. Wall time 97.9 s for `evaluate` (9 life runs with
11 checkpoints each; continuity separate), measured sequentially in the container with no
parallel job. Tables, prose medians and the manifest were generated directly from the recorded
JSON by a script that asserts summary medians against per-seed rows and rejects null retention
for seen families. Marked ceiling (`privileged: true`): A/B/detour/further all 1.0. Fresh twin
on further learning is also 1.0 at every checkpoint: a ceiling, so no positive after-life
advantage can be shown and only deficits below it are informative.

Curves at every checkpoint (medians of 3 seeds; `f_mean/p99/max` is interval CPU in us,
checkpoints excluded; `state` in bytes; `acc` = active current-context prediction on early A
pairs without observations; `diag acc/retA` = privileged best stored-context old-pair accuracy /
A-task access; `ret` = current-context held-task access A/B/detour without observations;
`after` = further tasks after 96 new pairs, fresh is 1.0 throughout).

Context:

| tick | exp | upd | ctx/obs/log | state | acc | diag acc/retA | ret A/B/D | after | f_mean/p99/max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 22199 | 0.0 | 0.0/0.0 | -/-/- | 1.0 | 0.0/0.0/0.0 |
| 1000 | 791 | 85 | 1/85/791 | 141171 | 1.0 | 1.0/1.0 | 1.0/-/- | 1.0 | 553.6/2729.9/3297.4 |
| 2000 | 1566 | 196 | 2/196/1566 | 263247 | 0.844 | 1.0/1.0 | 0.5/1.0/- | 0.0 | 618.6/3139.3/3909.3 |
| 3000 | 2503 | 316 | 3/316/2503 | 408280 | 0.375 | 1.0/1.0 | 0.0/0.0/1.0 | 1.0 | 501.4/2920.1/8442.3 |
| 4000 | 3274 | 418 | 4/418/3274 | 518526 | 1.0 | 1.0/1.0 | 1.0/0.75/0.0 | 0.5 | 579.4/2801.7/3955.5 |
| 5000 | 4102 | 428 | 4/413/4102 | 589002 | 0.688 | 1.0/0.75 | 0.5/0.75/0.0 | 1.0 | 1034.3/5991/11731.2 |
| 6000 | 5077 | 554 | 5/506/5077 | 717012 | 0.406 | 1.0/0.75 | 0.0/0.0/1.0 | 1.0 | 626.9/3813.1/8842.1 |
| 7000 | 5801 | 647 | 6/632/5801 | 833659 | 1.0 | 1.0/0.75 | 0.75/0.75/0.0 | 0.0 | 608/2890.9/4184.9 |
| 8000 | 6605 | 673 | 6/635/6605 | 906043 | 0.719 | 1.0/0.75 | 0.5/0.5/0.0 | 1.0 | 1269.2/7599.3/10398 |
| 9000 | 7599 | 674 | 6/635/7599 | 985629 | 0.375 | 1.0/0.75 | 0.0/0.0/1.0 | 1.0 | 522.9/3372.2/13258.8 |
| 10000 | 8358 | 675 | 6/639/8358 | 1084482 | 1.0 | 1.0/0.75 | 0.75/0.75/0.0 | 1.0 | 579.5/2829.5/4574 |

Overwrite:

| tick | exp | upd | ctx/obs/log | state | acc | diag acc/retA | ret A/B/D | after | f_mean/p99/max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 15192 | 0.0 | -/- | -/-/- | 1.0 | 0.0/0.0/0.0 |
| 1000 | 791 | 85 | 1/85/0 | 51645 | 1.0 | -/- | 1.0/-/- | 1.0 | 552.8/2704.9/3570.8 |
| 2000 | 1441 | 171 | 1/167/0 | 76566 | 0.969 | -/- | 1.0/0.75/- | 0.0 | 772.2/6035.6/6477.1 |
| 3000 | 1720 | 227 | 1/218/0 | 103514 | 0.969 | -/- | 0.75/0.5/0.0 | 0.0 | 992.2/8984.2/11160.1 |
| 4000 | 2449 | 246 | 1/232/0 | 99441 | 0.969 | -/- | 0.75/0.75/0.0 | 0.0 | 1668.3/11971.4/14634.9 |
| 5000 | 3137 | 261 | 1/246/0 | 101444 | 0.969 | -/- | 0.75/0.75/0.0 | 0.0 | 1661/15438.3/18749 |
| 6000 | 3415 | 283 | 1/259/0 | 115805 | 0.938 | -/- | 0.5/0.5/0.0 | 0.0 | 1078.9/10743.3/18140.3 |
| 7000 | 4145 | 288 | 1/264/0 | 108983 | 0.938 | -/- | 0.75/0.5/0.0 | 0.0 | 1595.1/15980.5/16329.2 |
| 8000 | 4836 | 307 | 1/281/0 | 107876 | 0.938 | -/- | 0.75/0.5/0.0 | 0.0 | 1955.6/16466.7/17883.5 |
| 9000 | 5381 | 385 | 1/341/0 | 137898 | 0.938 | -/- | 0.5/0.5/0.0 | 0.0 | 1467.3/18437.7/26488.1 |
| 10000 | 6079 | 413 | 1/361/0 | 137297 | 0.938 | -/- | 0.75/0.5/0.0 | 0.0 | 2345.1/22029.4/22264.6 |

Idle:

| tick | exp | upd | ctx/obs/log | state | acc | diag acc/retA | ret A/B/D | after | f_mean/p99/max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 22199 | 0.0 | 0.0/0.0 | -/-/- | 1.0 | 0.0/0.0/0.0 |
| 1000 | 32 | 32 | 1/32/32 | 48880 | 1.0 | 1.0/0.25 | 0.25/-/- | 0.5 | 218.1/720.3/2400.1 |
| 2000 | 32 | 32 | 1/32/32 | 49274 | 1.0 | 1.0/0.25 | 0.25/0.25/- | 0.5 | 254/719.2/797.7 |
| 3000 | 32 | 32 | 1/32/32 | 47751 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 229.2/711.4/958.1 |
| 4000 | 32 | 32 | 1/32/32 | 49487 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 226.3/726/792.9 |
| 5000 | 32 | 32 | 1/32/32 | 48547 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 254.6/711.9/842.4 |
| 6000 | 32 | 32 | 1/32/32 | 47747 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 220.8/704.8/760.1 |
| 7000 | 32 | 32 | 1/32/32 | 46793 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 226/734.2/1222.5 |
| 8000 | 32 | 32 | 1/32/32 | 48571 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 246.6/709.7/801.8 |
| 9000 | 32 | 32 | 1/32/32 | 47723 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 216.6/703.3/843.9 |
| 10000 | 32 | 32 | 1/32/32 | 47854 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 226.3/719.2/863.3 |

Per-seed final rows (10 000 ticks; `new` = new experiences after shared 32; replays are 0 in
every row; `sol/start` = solved/started tasks, now including goals reached on phase-boundary
and final ticks; CPU in us per tick except `ms` total):

| variant | seed | exp/new | upd | lived | predictions | sol/start | inv | CPU mean/p99/max | ms |
|---|---|---|---|---|---|---|---|---|---|
| context | 0 | 8222/8190 | 675 | 8222 | 346620 | 1906/1964 | 6 | 671.6/6142.7/13258.8 | 6716.2 |
| overwrite | 0 | 5827/5795 | 212 | 5827 | 635959 | 1088/1289 | 4 | 1003.9/9031.8/17883.5 | 10039.2 |
| idle | 0 | 32/0 | 32 | 8019 | 415686 | 382/858 | 0 | 234.0/723.7/2407.8 | 2340.1 |
| context | 1 | 8358/8326 | 786 | 8358 | 353460 | 1862/1923 | 42 | 882.2/7637.6/15161.7 | 8822.0 |
| overwrite | 1 | 6079/6047 | 413 | 6079 | 597739 | 1012/1252 | 37 | 1437.9/16018.4/36401.1 | 14379.4 |
| idle | 1 | 32/0 | 32 | 8086 | 406780 | 379/856 | 0 | 230.6/731.5/2379.9 | 2305.5 |
| context | 2 | 8460/8428 | 673 | 8460 | 329537 | 1805/1894 | 6 | 664.0/5599.6/25754.7 | 6639.9 |
| overwrite | 2 | 6800/6768 | 420 | 6800 | 502972 | 1189/1374 | 26 | 1647.0/19804.7/28943.1 | 16469.9 |
| idle | 2 | 32/0 | 32 | 8012 | 417245 | 377/853 | 0 | 232.4/710.4/2400.1 | 2323.6 |

Per-seed final state:

| variant | seed | ctx | obs | log | state bytes | acc | diag acc/retA | ret A/B/D | further fresh/after |
|---|---|---|---|---|---|---|---|---|---|
| context | 0 | 6 | 635 | 8222 | 1064240 | 1.0 | 1.0/1.0 | 1.0/0.75/0.0 | 1.0/1.0 |
| overwrite | 0 | 1 | 207 | 0 | 85774 | 0.969 | - | 0.75/0.75/0.0 | 1.0/0.0 |
| idle | 0 | 1 | 32 | 32 | 47854 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 1.0/0.5 |
| context | 1 | 6 | 658 | 8358 | 1084482 | 1.0 | 1.0/0.75 | 0.75/0.75/0.0 | 1.0/0.5 |
| overwrite | 1 | 1 | 361 | 0 | 138003 | 0.938 | - | 0.75/0.5/0.0 | 1.0/0.5 |
| idle | 1 | 1 | 32 | 32 | 49765 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 1.0/0.5 |
| context | 2 | 5 | 639 | 8460 | 1100864 | 0.938 | 1.0/0.75 | 0.5/0.75/0.0 | 1.0/1.0 |
| overwrite | 2 | 1 | 367 | 0 | 137297 | 0.938 | - | 0.5/0.5/0.0 | 1.0/0.0 |
| idle | 2 | 1 | 32 | 32 | 47834 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 1.0/0.5 |

Continuity (`context`, seed 0, 10 000 ticks, save at 5000, `load_exact`): save state hash equals
loaded hash; 5000/5000 compared ticks have identical actions; full `state_hash` matches at the
save and at 5 checkpoint/final points (0 action mismatches, 0 hash mismatches; mid hash
`ff9c69af0a3e29b5af5432185e5aebdacf9a31d152ea763c14f5d7cbceea7f74`).

## What it shows and what it does not

- **Time alone does not change the stored state.** `idle` keeps the same 32-pair state for all
  10 000 ticks: log/observations 32, experiences 32, updates 32, active early-pair accuracy 1.0,
  current-context retention .25/.25/0 constant, further after .5 constant, state ~48 kB, CPU
  median 232 us/tick. It shares ticks, phases and task schedule but not task-attempt counts
  (853-858 started / 377-382 solved vs context 1894-1964 / 1805-1906 and overwrite 1252-1374 /
  1012-1189) or prediction counts; it is a time/variance control, not a performance baseline.
- **Current-context access is phase-dependent, not monotone decay.** With no observations or
  context-switch cue, context active A-task access at ticks 1000..10000 is
  1.0/0.5/0/1.0/0.5/0/0.75/0.5/0/0.75 and B access is -/1.0/0/0.75/0.75/0/0.75/0.5/0/0.75:
  both are 0 at the detour-phase checkpoints 3000/6000/9000, where detour access is 1.0; at
  other checkpoints A/B are .5-1.0 while detour is 0. Active early-pair accuracy varies
  .375-1.0. These are current-context retrieval probes, so zeros do not show erased storage:
  the privileged stored-context diagnostic finds early-pair accuracy 1.0 at every post-warm-up
  checkpoint and best-stored-context A access 1.0/1.0/1.0/1.0/0.75/0.75/0.75/0.75/0.75/0.75
  (ticks 1000..10000). Overwrite has no contexts to inspect: active early-pair accuracy is 1.0
  at tick 1000, .969 at 2000-5000 and .938 at 6000-10000; A access
  1.0/1.0/.75/.75/.75/.5/.75/.75/.5/.75, B access -/.75/.5/.75/.75/.5/.5/.5/.5/.5, detour
  access 0 at every post-warm-up checkpoint.
- **Further learning is blocked for overwrite and mixed for context.** Fresh is 1.0 everywhere
  (ceiling). Overwrite further `after` curve median is 1.0 at 0/1000 then 0.0 at every
  checkpoint 2000-10000, with final per-seed 0/0.5/0 (median 0.0 vs fresh 1.0, gap 1.0, clear
  negative beyond 0.2). Context final after is 1.0/0.5/1.0 (median 1.0) but curve medians drop
  to 0.0 at ticks 2000 and 7000 (seed spread, not monotone loss); idle is .5 after tick 0.
  Because fresh is at ceiling, no positive after-life gain is measurable.
- **Memory grows with experiences, not with ticks.** Context state 22 199 -> 1 084 482 bytes,
  log 0 -> 8358, contexts 1 -> 6, observations plateau ~639 (finite exact pairs); overwrite
  state 15 192 -> 137 297 bytes, observations 0 -> 361, log 0, contexts 1; idle state ~48 kB
  flat. Updates (32/675/413), experiences (32/8358/6079), lived actions and replays (0) are
  reported separately.
- **CPU cost.** Median per-tick mean/p99/max (us): context 671.6/6142.7/15161.7, overwrite
  1437.9/16018.4/28943.1, idle 232.4/723.7/2400.1. Context interval means fluctuate
  501-1269 us (p99 2730-7599 us) with checkpoints excluded; overwrite interval mean rises from
  552.8 us (first interval) to 2345.1 us (last) and p99 from 2704.9 to 22029.4 us, so per-tick
  cost is not constant. Checkpoint work on copies (task checks, diagnostic, further learning,
  state serialization) is excluded from tick CPU and included in the 97.9 s wall time.
- **Save/resume is exact on this long run** (0/5000 action and 0/5 hash mismatches), including
  the scheduler tick/phase/task sequence stored on the Resident and restored by `skill_save`.
- **Not shown:** one `val` world, 3 seeds, depth-4 tasks, three families, one fixed schedule,
  `val` only, no `test`, no SF resident on main, no trained/neural model, no general
  intelligence or architecture ranking. Differences below 0.2 are inconclusive; 4 held tasks
  give a .25 step, so one-task differences are not strong. The further fresh twin is at ceiling.
  Idle does not share the active life's A practice (only shared 32 pairs). Current-context
  access probes do not show storage loss; stored-context diagnostic is privileged. Timings come
  from one sequential container run, not an isolated timing benchmark; not citable.

### Cost forecast (from the 10k measurements; extrapolation is not measurement)

Measured at 10k: wall 97.9 s for the 9-run matrix including 11 checkpoints each; median
per-run tick CPU totals from the per-seed table are context 6.72 s, overwrite 14.38 s, idle
2.32 s (state 1.08 MB / 137 kB / 48 kB). Simple linear scaling, labelled projection only:

| horizon | context CPU/run | overwrite CPU/run | idle CPU/run | 9-run wall projection |
|---|---|---|---|---|
| 100 000 (x10) | ~67 s | ~144 s | ~23 s | ~979 s (>900 s gate limit) |
| 1 000 000 (x100) | ~672 s | ~1438 s | ~232 s | ~9791 s |

The projection omits superlinear effects already visible (overwrite p99 grew ~8x over 10k;
context log/context switch rebuild scales with log; checkpoint serialization scales with state
~10x/100x bytes, ~11 MB/108 MB simple log scaling). **100k was not run** in this round: the
projected full matrix exceeds the 900 s test/container window and adds little knowledge over
10k under the same periodic schedule. If wanted, schedule one 100k process per variant/seed
separately (timeout 600 s each, e.g. context seeds first, then overwrite, then idle) with
checkpoint 10 000; stop a variant if its measured per-run CPU exceeds 600 s. 1M is not
scheduled until 100k cost/memory is measured.

## Research validity (after)

0-1: these numbers support only this toy `val` world/schedule/seeds; no mechanism or
architecture choice. 2-3: no oracle or phase label reaches a resident; ceiling and per-context
retrieval diagnostic are marked privileged and only evaluated on copies; strong controls
overwrite, idle, fresh twin and ceiling were run; idle/overwrite/fresh gaps are >0.2 where
claimed. 4-5: fresh further and ceiling are saturated at 1.0, so positive further-learning
gains are inconclusive (negative overwrite gap 1.0 remains); 4-task access step .25 and
one-task caveats are kept; same ticks/tasks/limits, idle task-attempt counts differ and are
reported. 6-7: `val`, seeds 0-2, held task pools and never-lived further world, per-seed rows
and curves recorded; tables and medians generated and asserted from the JSON. 8: experiences,
updates/replays, CPU and memory are separate; timings are sequential container measurements,
not isolated benchmark. 9: next smallest test is a below-ceiling further-learning task (depth 8
or a family where fresh stays <1 after 96 pairs), or a scheduled 100k single-variant
cost/memory check.

## After merge rerun (post-#114) on `val`

The pre-merge tables above are kept unchanged. After merging main (#114, #133, #135-#138) into
PR #132, the same 10 000-tick `val` screening was rerun from the recorded JSON. #114 shares the
per-tick node budget, adds prediction verification/invalidation, and serializes live planner
search prediction state (`Searcher.predictions`, `verify_cursor`, `verify_phase`,
`Thinker.plan_predictions`, `pending_verify`, plus new counters), so both numbers and the
meaning of total `state_bytes` need this after-merge record. Manifest command/output are
appended to [long-life-val-manifest.txt](../results/skill/long-life-val-manifest.txt).

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: check whether the accepted LL1 curves and conclusions still hold after the merged #114 changes; worth one 10k `val` run (~98 s + 13 s continuity), not a sweep. |
| 1 | Supports only statements about these I0 agents, worlds, task families, 10 000 ticks, post-merge code and `val`; not general intelligence, architecture choice or `test`. |
| 2 | No phase/world label, oracle or privileged field reaches a resident; task starts are outside practice; environments/pairs are evaluator-only; ceiling and per-context retrieval diagnostic are marked privileged; idle is the time-only control. |
| 3 | Strong controls: overwrite shares model/planner; idle shares ticks/schedule without new observations; fresh twin shares new further experiences; marked true-rules ceiling; 32 early pairs give interference; privileged stored-context diagnostic separates storage from retrieval. |
| 4 | Ceiling solves all task sets (1.0); fresh further twin is at the known ceiling, so only below-ceiling gaps/deficits are informative; report all per-seed curves/rows, no ranking on saturated cells. |
| 5 | Same ticks, phase/task schedule, action/tick limits, node budget, seeds and tuning; variants differ only in memory policy or observation delivery; experiences, replays(0)/updates, CPU and memory reported apart. |
| 6 | Held out: `val`, disjoint held checkpoint pools, never-lived further world, seeds 0,1,2; no new task families or `test`. |
| 7 | Per-world/per-seed rows and per-checkpoint curves in JSON; medians asserted from per-seed rows; retention null rejected for seen families; failures/timeouts explicit. |
| 8 | One continuous resident without episode resets; per-tick CPU mean/p99/max per interval and total process time reported separately from checkpoint work; memory contexts/observations/log/state bytes; timings measured in the gate container are not citable. |
| 9 | Next smallest test unchanged: only if a below-ceiling gap appears, harder depth-8/new family where fresh stays <1 at 96 pairs, or a separately scheduled 100k cost/memory check; no extra sweep if conclusions reproduce. |

### Results on `val` after merge

Run 2026-12-15, commit `51a79ae` (merged main into PR branch), `dirty: yes`, image
`python:3.13.18-slim` (Python 3.13.18), world 0, seeds 0,1,2, three variants, 10 000 ticks,
checkpoint 1000, phase 1000, new learning 96 pairs / 2 tasks, 4 held tasks per family. Wall
time 97.5 s for `evaluate` and 13.0 s for continuity, sequential in the gate container (533 lab
tests 477.9 s; no parallel job inside the container, but timings are not an isolated benchmark
and not citable). Tables, prose medians and the manifest block were generated from the JSON by
a script that asserts summary medians against per-seed rows and rejects null retention for
seen families. Marked ceiling (`privileged: true`): A/B/detour/further all 1.0. Fresh twin on
further learning is 1.0 at every checkpoint (ceiling), so only deficits below it are
informative.

Curves at every checkpoint (medians of 3 seeds; `f_mean/p99/max` is interval CPU in us,
checkpoints excluded; `state` in bytes; `acc` = active current-context prediction on early A
pairs without observations; `diag acc/retA` = privileged best stored-context old-pair accuracy /
A-task access; `ret` = current-context held-task access A/B/detour without observations;
`after` = further tasks after 96 new pairs, fresh is 1.0 throughout).

Context:

| tick | exp | upd | ctx/obs/log | state | acc | diag acc/retA | ret A/B/D | after | f_mean/p99/max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 22330 | 0.0 | 0.0/0.0 | -/-/- | 1.0 | 0.0/0.0/0.0 |
| 1000 | 791 | 85 | 1/85/791 | 161716 | 1.0 | 1.0/1.0 | 1.0/-/- | 1.0 | 603.2/2829.3/2986.0 |
| 2000 | 1560 | 195 | 2/195/1560 | 287303 | 0.844 | 1.0/1.0 | 0.5/1.0/- | 0.0 | 656.7/3185.0/3524.8 |
| 3000 | 2484 | 341 | 3/341/2484 | 413776 | 0.375 | 1.0/1.0 | 0.0/0.0/1.0 | 1.0 | 482.3/4373.0/8699.1 |
| 4000 | 3232 | 466 | 4/466/3232 | 558171 | 1.0 | 1.0/1.0 | 1.0/0.75/0.0 | 1.0 | 649.9/3101.6/4895.6 |
| 5000 | 3969 | 590 | 5/590/3969 | 670709 | 0.75 | 1.0/0.75 | 0.25/1.0/0.0 | 1.0 | 694.2/3298.2/4665.8 |
| 6000 | 4895 | 738 | 5/660/4895 | 751122 | 0.375 | 1.0/0.75 | 0.0/0.25/1.0 | 1.0 | 462.8/4078.7/7683.4 |
| 7000 | 5572 | 866 | 6/787/5572 | 878979 | 0.938 | 1.0/0.75 | 1.0/0.75/0.0 | 0.5 | 678.0/3314.4/4646.7 |
| 8000 | 6371 | 893 | 6/791/6371 | 982558 | 0.656 | 1.0/0.75 | 0.25/0.5/0.0 | 1.0 | 999.6/5598.0/5985.7 |
| 9000 | 7355 | 894 | 6/791/7355 | 1045603 | 0.656 | 1.0/0.75 | 0.0/0.0/0.0 | 1.0 | 1315.9/6170.9/12102.0 |
| 10000 | 8093 | 1012 | 7/909/8093 | 1179554 | 1.0 | 1.0/0.75 | 1.0/0.75/0.0 | 0.0 | 721.4/3692.5/9370.7 |

Overwrite:

| tick | exp | upd | ctx/obs/log | state | acc | diag acc/retA | ret A/B/D | after | f_mean/p99/max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 15323 | 0.0 | -/- | -/-/- | 1.0 | 0.0/0.0/0.0 |
| 1000 | 791 | 85 | 1/85/0 | 72190 | 1.0 | -/- | 1.0/-/- | 1.0 | 594.3/2817.5/2835.2 |
| 2000 | 1437 | 171 | 1/167/0 | 124079 | 0.969 | -/- | 1.0/0.75/- | 0.0 | 801.2/5804.6/6469.0 |
| 3000 | 1703 | 234 | 1/224/0 | 199957 | 0.938 | -/- | 0.75/0.5/0.0 | 0.0 | 1069.3/9680.3/12565.7 |
| 4000 | 2416 | 250 | 1/238/0 | 133023 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1660.3/11744.6/11824.0 |
| 5000 | 3084 | 250 | 1/238/0 | 116743 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1668.9/15545.7/15742.5 |
| 6000 | 3372 | 250 | 1/238/0 | 205960 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1110.2/10928.3/13930.6 |
| 7000 | 4067 | 250 | 1/238/0 | 121566 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1688.2/12086.5/12481.9 |
| 8000 | 4733 | 250 | 1/238/0 | 116757 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1648.2/13943.0/15707.9 |
| 9000 | 5028 | 250 | 1/238/0 | 205943 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1079.9/10250.5/14997.4 |
| 10000 | 5706 | 250 | 1/238/0 | 101199 | 0.938 | -/- | 0.75/0.75/0.0 | 0.0 | 1687.3/12130.7/12182.6 |

Idle:

| tick | exp | upd | ctx/obs/log | state | acc | diag acc/retA | ret A/B/D | after | f_mean/p99/max |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 22330 | 0.0 | 0.0/0.0 | -/-/- | 1.0 | 0.0/0.0/0.0 |
| 1000 | 32 | 32 | 1/32/32 | 62223 | 1.0 | 1.0/0.25 | 0.25/-/- | 0.5 | 258.1/838.4/2506.9 |
| 2000 | 32 | 32 | 1/32/32 | 67127 | 1.0 | 1.0/0.25 | 0.25/0.25/- | 0.5 | 300.4/835.3/893.6 |
| 3000 | 32 | 32 | 1/32/32 | 50248 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 267.9/827.3/905.2 |
| 4000 | 32 | 32 | 1/32/32 | 62870 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 266.0/831.8/843.4 |
| 5000 | 32 | 32 | 1/32/32 | 136396 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 304.9/838.2/904.6 |
| 6000 | 32 | 32 | 1/32/32 | 50255 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 263.3/829.1/897.1 |
| 7000 | 32 | 32 | 1/32/32 | 62061 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 263.3/833.8/840.7 |
| 8000 | 32 | 32 | 1/32/32 | 53229 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 297.2/836.8/902.2 |
| 9000 | 32 | 32 | 1/32/32 | 50343 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 251.1/831.8/909.3 |
| 10000 | 32 | 32 | 1/32/32 | 62050 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 0.5 | 265.9/833.6/887.4 |

Per-seed final rows (10 000 ticks; `new` = new experiences after shared 32; replays are 0 in
every row; `sol/start` = solved/started tasks including phase-boundary/final goals; CPU in us
per tick except `ms` total):

| variant | seed | exp/new | upd | lived | predictions | sol/start | inv | CPU mean/p99/max | ms |
|---|---|---|---|---|---|---|---|---|---|
| context | 0 | 8255/8223 | 733 | 8255 | 347303 | 1929/1986 | 13 | 745.5/5297.6/12836.5 | 7454.8 |
| overwrite | 0 | 5761/5729 | 212 | 5761 | 625444 | 1086/1287 | 6 | 1033.7/9011.4/12560.4 | 10336.7 |
| idle | 0 | 32/0 | 32 | 7998 | 413427 | 385/860 | 0 | 274.2/838.3/2506.9 | 2741.7 |
| context | 1 | 8093/8061 | 1012 | 8093 | 373403 | 1728/1831 | 21 | 828.2/8185.2/12628.8 | 8282.2 |
| overwrite | 1 | 5706/5674 | 250 | 5706 | 618431 | 1033/1221 | 14 | 1344.7/13492.2/16590.1 | 13446.6 |
| idle | 1 | 32/0 | 32 | 8031 | 408035 | 372/849 | 0 | 270.0/834.1/2517.2 | 2700.3 |
| context | 2 | 7908/7876 | 1035 | 7908 | 392392 | 1726/1839 | 11 | 702.2/6132.1/11988.4 | 7021.9 |
| overwrite | 2 | 5669/5637 | 265 | 5669 | 627296 | 1040/1244 | 15 | 1302.7/12278.7/15742.5 | 13026.9 |
| idle | 2 | 32/0 | 32 | 7974 | 416167 | 375/852 | 0 | 274.9/834.2/2501.9 | 2748.6 |

Per-seed final state:

| variant | seed | ctx | obs | log | state bytes | acc | diag acc/retA | ret A/B/D | further fresh/after |
|---|---|---|---|---|---|---|---|---|---|
| context | 0 | 6 | 688 | 8255 | 1111331 | 1.0 | 1.0/0.75 | 1.0/0.75/0.0 | 1.0/0.5 |
| overwrite | 0 | 1 | 207 | 0 | 101199 | 0.969 | - | 0.75/0.75/0.0 | 1.0/0.0 |
| idle | 0 | 1 | 32 | 32 | 76587 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 1.0/0.5 |
| context | 1 | 7 | 909 | 8093 | 1179554 | 1.0 | 1.0/0.75 | 1.0/0.75/0.0 | 1.0/0.0 |
| overwrite | 1 | 1 | 238 | 0 | 94890 | 0.938 | - | 0.5/0.75/0.0 | 1.0/0.0 |
| idle | 1 | 1 | 32 | 32 | 46273 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 1.0/0.5 |
| context | 2 | 8 | 981 | 7908 | 1209083 | 0.938 | 1.0/1.0 | 1.0/0.75/0.0 | 1.0/0.0 |
| overwrite | 2 | 1 | 255 | 0 | 116405 | 0.938 | - | 0.75/0.5/0.0 | 1.0/0.0 |
| idle | 2 | 1 | 32 | 32 | 62050 | 1.0 | 1.0/0.25 | 0.25/0.25/0.0 | 1.0/0.5 |

Continuity (`context`, seed 0, 10 000 ticks, save at 5000, `load_exact`): save state hash equals
loaded hash; 5000/5000 compared ticks have identical actions; full `state_hash` matches at the
save and at 5 checkpoint/final points (0 action mismatches, 0 hash mismatches; mid hash
`1d4e47b68b90704c7af100e0fedf87ec6555d4e3bf322e83aa0a0f3e4fe08054`).

### Why the post-merge test failed and the minimal fix

The failing assertion compared total serialized `state_bytes` at ticks 60 and 120 of the small
test (context: 91 760 -> 71 793, so not increasing). Cause: total `Resident` serialization now
includes live planner state after #114 — `Searcher.predictions`, `verify_cursor`, `verify_phase`,
`Thinker.plan_predictions`, `pending_verify` and new counters — whose tree/dict size depends on
the current task search and can shrink between checkpoints even while persistent knowledge grows.
The after-merge `idle` curve proves this independently: log/observations/experiences/updates stay
fixed at 32, yet `state_bytes` ranges 50 248-136 396 across checkpoints; overwrite swings
72 190-205 960. The state serialization is not buggy (live planner state is required for exact
save/resume; continuity is still exact), so the test assumption of monotone total state was
wrong. Minimal fix: the test compares context final `state_bytes` with the tick-0 baseline (no
live planner, only the empty model/rng) and keeps the persistent `log` growth assertion; a new
regression test checks that live planner state contributes to `state_bytes` while quiesced
persistent knowledge grows with experiences. The old phrase "idle state ~48 kB flat" applies
only to the pre-merge run; post-merge total state bytes fluctuate with transient planner state
while the stored knowledge fields remain flat.

### Research validity (after)

0-1: these post-merge numbers support only this toy `val` world/schedule/seeds and code; no
mechanism or architecture choice. 2-3: no oracle or phase label reaches a resident; ceiling and
per-context diagnostic are marked privileged on copies; strong controls overwrite, idle, fresh
twin and ceiling were run. 4-5: fresh further twin and ceiling are saturated at 1.0, so positive
after-life gains are inconclusive; clear negative gaps remain (overwrite final median after 0.0
vs fresh 1.0; context final median after 0.0 from seeds 0.5/0.0/0.0 vs fresh 1.0, while its curve
stays 1.0 at ticks 0/1000/3000-6000/8000-9000); 4-task access step 0.25 and one-task caveats are
kept; same ticks/limits, idle task-attempt counts differ and are reported. 6-7: `val`, seeds
0-2, disjoint held pools and never-lived further world; per-seed rows and curves recorded, tables
and medians generated and asserted from JSON. 8: experiences, updates/replays, CPU and memory are
separate; `state_bytes` includes live planner transient and is not monotone (see idle above);
timings are sequential gate-container measurements, not isolated benchmark and not citable.
9: next smallest test is unchanged: a below-ceiling further-learning task (depth 8 or a family
where fresh stays <1 after 96 pairs), or a separately scheduled 100k single-variant cost/memory
check. Differences below 0.2 are inconclusive.
