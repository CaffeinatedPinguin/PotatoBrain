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

# LL2: why overwrite stops learning further, self-directed context, and bounded history

`val` screening, not citable. The LL1 sections above are kept unchanged; LL2 is a new experiment
with its own command in [long-life2-val-manifest.txt](../results/skill/long-life2-val-manifest.txt)
and its JSON in git-ignored `lab/runs/`.

## Design

Question: in the long-life `overwrite` failure (LL1 further `after` 0.0 vs fresh 1.0), which of
three causes is supported — (a) knowledge loss from state, (b) lack of access/retrieval of
knowledge that is in state, or (c) interference during new learning? In the same lives: does an
existing self-directed cause/context mechanism recover the right old context without an oracle
change, does it bound history/state growth and per-tick cost, does it still work over >= 8
independent worlds, can fresh residents be measured on a below-ceiling harder further-learning
task, and does save/resume remain exact on a long trajectory?

What is qualitatively different from existing files: [screening-long-life.md](screening-long-life.md)
LL1 ran 1 world x 3 seeds x 10k ticks and showed curves/cost/further drop, but did not separate
loss/access/interference (only a privileged stored-context read), had a saturated fresh further
twin (1.0), did not test bounded history or 8 worlds; [screening-i0r.md](screening-i0r.md) used
isolated A -> B -> A copies and a privileged stale-entry cleanup and found narrow overwrite real
loss plus context access loss and an unresolved further-learning deficit under a fresh ceiling;
[screening-latent-cause.md](screening-latent-cause.md) tested the existing `LatentCauseAgent`
only on fixed 32-pair x 3 x 128 noisy streams, not inside the long-life resident/task loop,
without history cost, 8 worlds or harder tasks; [screening-consolidation.md](screening-consolidation.md)
bounded an observed archive and replayed it on W3 retention, not a no-log self-directed cause
mechanism. LL2 combines the existing LL1 resident/checkpoint harness with the existing latent
cause model and adds separate state/access/learning probes, a below-ceiling hard further world
and >= 8 independent `val` worlds.

Literature read in this round (abstract pages fetched; claims limited to what was read):
- G. I. Parisi, R. Kemker, J. L. Part, C. Kanan, S. Wermter, *Continual Lifelong Learning with
  Neural Networks: A Review*, arXiv:1802.07569v4 (https://arxiv.org/abs/1802.07569). The abstract
  states that continual acquisition from non-stationary data distributions generally leads to
  catastrophic forgetting or interference, and that the review compares approaches that alleviate
  it (e.g. structural plasticity, memory replay, curriculum/transfer, intrinsic motivation).
- M. De Lange et al., *A continual learning survey: Defying forgetting in classification tasks*,
  arXiv:1909.08383v3 (https://arxiv.org/abs/1909.08383). The abstract defines continual learning as
  accumulating knowledge over sequential tasks without retraining from scratch, introduces a
  stability-plasticity trade-off framework, and qualitatively compares methods by required memory,
  computation time and storage. This motivates reporting memory/CPU/storage separately; no neural
  method is tested here.
- S. J. Gershman, D. M. Blei, *A Tutorial on Bayesian Nonparametric Models*, arXiv:1106.2697v2
  (https://arxiv.org/abs/1106.2697). The abstract describes Bayesian nonparametric methods that
  let the data determine model complexity (e.g. number of mixture clusters). LL2 reuses the
  existing finite-capacity latent-cause implementation from `lab/skill_latent.py` unchanged.
- R. P. Adams, D. J. C. MacKay, *Bayesian Online Changepoint Detection*, arXiv:0710.3742v1
  (https://arxiv.org/abs/0710.3742). The abstract derives online inference of the most recent
  changepoint when parameters before and after it are independent and tracks the current run
  length; this is why it was not chosen to preserve old rules (the latent-cause store does).
The PubMed page for Gershman/Blei/Niv 2010 could not be read in this round (cookies required), so
it is not cited as freshly read here; `lab/skill_latent.py` and its constants are reused as-is.

Single simplest mechanism: reuse the existing `LatentCauseAgent` (`CAUSE_CAP=4`, no observation
log, no replay, active cause chosen only from its own mismatch evidence and CRP/likelihood odds)
from `lab/skill_latent.py` as the new `latent` variant, through a thin adapter `_LatentModel` in
`lab/long_life.py` exposing its existing cause models to the existing `I0Agent`/probe code. It is
both the self-directed context-recovery mechanism (old cause selected from observed evidence, no
oracle) and the history bound (fixed cause cap, no log, no replay). Controls: `overwrite` (strong
failure control sharing planner/model), `context` (current solution with unbounded log, strong
control), `fresh` same-code twin and `practice_only` (32 A pairs) for the learning probe, and
marked evaluator-only true-rule `ceiling` (`TrueRules`). No new dependency and no duplicated
algorithm for consolidation/replay.

Diagnoses (all probes run on isolated copies, evaluator-only, marked privileged, never resident
input):
- State probe: for each family, over the pairs actually observed in that family during life,
  `facts_in_state` = fraction whose correct result exists as an exact entry in any stored
  context/cause/model (or overwrite's single model), and `probe_best` = best stored
  context/cause accuracy on 32 disjoint unseen probe pairs. Missing/mismatched facts measure (a).
  The same `facts_in_state` is measured on the new further pairs after learning them.
- Access probe: active-context/cause prediction accuracy on the same probes vs `best_stored`
  (`access_gap = best_stored - active`), plus a self-directed recovery curve on family B: on a
  working copy, feed 4 rounds x 8 observations from B (no oracle switch/label) and measure active
  probe accuracy after each round; also record switches/creates/evictions. A gap >= 0.2 with facts
  in state supports (b); a recovery lift >= 0.2 shows the existing mechanism recovers without
  oracle.
- Learning/interference probe: hard further world `target_world(split, index, changed=8)`
  (no rule shared with A), depth-4 tasks (4 tasks), curve after 0/16/32/64/96 new observations
  from that world, for histories `fresh`, `practice_only` (32 A pairs) and `after_life`; metrics
  are task solved rate and unseen-pair accuracy on 32 disjoint probes; marked ceiling TrueRules
  reports 1.0. `time_to_half` is the first step with task rate >= 0.5 (else null). Fresh is
  explicitly measured: a hard task is below immediate ceiling when fresh at step 0 is < 0.8.
  Existing LL1 easy further evaluation (changed=4, 96 pairs, 2 tasks) is kept. A privileged
  stale-entry cleanup diagnostic reuses `lab.skill_i0r._clean_stale`: after observing the new
  further pairs (`clean_after`), and before learning them (`clean_before`), removes exact entries
  contradicting the target world and compares task rate with `fresh`, `practice_only`, and
  `after_life`. (c) is supported if after-life is below fresh by >= 0.2 at a matched experience
  step or takes more experiences, new facts are stored, best-active access gap is < 0.2, and
  privileged cleanup lifts task rate by >= 0.2; a negative or < 0.2 result stays unresolved/negative.
- History/cost: existing checkpoints every 1000 ticks record contexts/causes, observations/pairs,
  log, canonical `state_bytes` (pickle fallback only for the non-JSON latent adapter) plus uniform
  `model_bytes` (pickle of the model) and per-tick CPU mean/p99/max. State/CPU before (tick 0) and
  after (final) and curves are compared; cost growth causes are diagnosed from these curves before
  any 100k run is started.

Registered settings before running: `val` only; worlds 0..7 (8 independent worlds), seed 0;
variants context, overwrite, latent (idle is covered by LL1 and omitted for budget); ticks 4000,
checkpoint 1000, phase_ticks 1000 (A, B, detour, A after the 32-pair warm-up), depth 4,
new_learn 96, new_tasks 2, check_tasks 4, hard changed 8, hard tasks 4, hard learn 96, hard
steps 0/16/32/64/96, recovery 8 pairs x 4 rounds, probes 32 disjoint pairs. Per-world rows and
medians from JSON; differences < 0.2 are inconclusive; CPU timings measured in the shared gate
container are not citable. Continuity: existing `context` world 0 seed 0 save/load at tick 5000
over 10 000 ticks (0 action/hash mismatches criterion). After diagnosis is written here, run one
100 000-tick single-world seed-0 run of the bounded variant with checkpoints every 10 000 and a
timeout; if too expensive, record the last completed partial checkpoint. 1 000 000 ticks are not
run unless the 100k state/CPU curves justify it and the decision with justification is written
first.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: separates loss, access and interference in the long-life overwrite further-learning failure, tests one existing self-directed/bounded mechanism on 8 worlds with cost curves, adds a below-ceiling hard task and checks a 100k bounded run; worth one bounded pilot, no tuning sweep. |
| 1 | Supports only statements about these I0/Context/Model/LatentCause agents, these toy rule worlds/tasks, 4000 ticks x 8 `val` worlds and the recorded 100k single run; not general intelligence, architecture ranking, `test` or publication claim. |
| 2 | Resident boundary: agents see items, goals, operations, results only; no phase/world/changed label, no oracle; all state/access/recovery/learning/cleanup probes read worlds only in evaluator copies; ceiling and cleanup are marked privileged and never ranked as residents. |
| 3 | Strong controls: overwrite shares planner/model; context is the current solution and has unbounded log; fresh and practice-only share the probe stream; marked true-rule ceiling; privileged cleanup isolates stale-entry interference; latent reuses an existing mechanism with fixed constants. |
| 4 | Fresh further on the old easy world is at ceiling; the new hard world (changed=8) is checked to have fresh < 0.8 at 0 new observations and measured at every step, so it is not mistaken for immediate ceiling; floor/ceiling cells reported as inconclusive, not argued from saturation. |
| 5 | Same worlds, task schedule, ticks, actions/ticks, node budget, seeds and probe streams; variants differ only in memory/context policy; experiences, updates/replays(0), CPU and memory reported apart; hard-task learning uses the same new observations for every history. |
| 6 | Held out: `val` only, disjoint 32-pair probes, never-lived hard/further worlds, 8 independent world indices; no `test`. Generalization beyond this family is not claimed. |
| 7 | Per-world/per-variant rows in JSON and document, curves at every checkpoint and hard-learning step; failures/timeouts explicit (partial 100k checkpoint); medians asserted from per-world rows; differences < 0.2 inconclusive. |
| 8 | Lifelong relevance: one uninterrupted resident without resets, save/resume at 5000 over 10k; `latent` has bounded causes/no log and is compared on state bytes and CPU/tick over time; timings from the gate container are not citable. |
| 9 | Next smallest test: only if a >= 0.2 gap appears, test the specific failing cause (e.g. bounded cause capacity stress or a new task family where fresh stays below ceiling at 96 pairs); otherwise record negative/unresolved and stop; 1M only after a justified 100k cost plateau. |

## Results on `val`

Run 2026-12-15, commit `548269b` (base `main`; LL2 worktree uncommitted, `dirty: yes`), image
`python:3.13.18-slim` (Python 3.13.18), `val` only. Actual measured command settings: worlds 0..7,
seed 0, variants context/overwrite/latent, 4000 ticks, checkpoint 1000, phase 1000, new_learn 96,
new_tasks 2, check_tasks 4, `--diagnostics`; continuity context world 0 seed 0 10 000 ticks save at
5000; 100k single-world seed-0 latent run checkpoint 10 000. In the gate container `/w` is
read-only, so the JSON stayed in memory; every number below and in the manifest was emitted by a
script directly from that JSON (medians/per-world rows), not from memory. CPU wall 163.5 s for the
8-world evaluate, 13.4 s for continuity, 143.3 s for the 100k single run, sequential in one gate
container (560 lab tests 849.7 s); timings are from a shared container and are not citable.
Marked ceilings: true-rules A/B/detour/further 1.0 per world (LL1 field), new hard-task TrueRules
ceiling 1.0 in all 24 rows, and all diagnostics carry `privileged: true`; no privileged field is
resident input.

### Curves (medians over 8 worlds; CPU us/tick mean/p99/max, checkpoints excluded)

`state` = canonical JSON bytes (pickle fallback only for latent); `mb` = uniform pickle model
bytes; `ret` = current-context held-task access without observations; `dacc/dretA` = privileged
best stored-context/cause read; `further` = fresh/after on the old easy world (fresh 1.0 throughout).

Context:

| tick | exp | upd | ctx/obs/log | state/mb | cpu mean/p99/max | ret A/B/D | dacc/dretA | further fresh/after |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 1/0/0 | 22294/7839 | 0/0/0 | -/-/- | 0/0 | 1.0/1.0 |
| 1000 | 799.5 | 99.5 | 1/99.5/799.5 | 162010/39532 | 947.8/4823.5/5235.7 | 1.0/-/- | 1.0/1.0 | 1.0/1.0 |
| 2000 | 1558.5 | 211.5 | 2/211.5/1558.5 | 285502/75283 | 1080.2/5518.8/6656.9 | 0.75/1.0/- | 1.0/1.0 | 1.0/0.25 |
| 3000 | 2505.5 | 301.5 | 3/301.5/2505.5 | 399609/109691 | 543.8/3455.1/5932.9 | 0/0/1.0 | 1.0/1.0 | 1.0/0.5 |
| 4000 | 3222.0 | 368.5 | 3/366.5/3222 | 502499/135503 | 994.1/6183.9/7407.9 | 1.0/0.625/0 | 1.0/1.0 | 1.0/1.0 |

Overwrite:

| tick | exp | upd | ctx/obs/log | state/mb | cpu mean/p99/max | ret A/B/D | further fresh/after |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 1/0/0 | 15299/3979 | 0/0/0 | -/-/- | 1.0/1.0 |
| 1000 | 799.5 | 99.5 | 1/99.5/0 | 70443/13765 | 664.0/4083.9/5234.7 | 1.0/-/- | 1.0/0.75 |
| 2000 | 1537.5 | 162.5 | 1/158.5/0 | 84876/18101 | 911.4/5758.5/6860.3 | 1.0/0.875/- | 1.0/0.5 |
| 3000 | 2409.5 | 228.0 | 1/222/0 | 96665/22092 | 2115.3/12887.7/20158.4 | 0.5/0.5/0 | 1.0/0.5 |
| 4000 | 3093.5 | 261.5 | 1/249.5/0 | 124564/23574 | 2156.9/18393.5/24947.7 | 0.5/0.625/0 | 1.0/0.25 |

Latent:

| tick | exp | upd | ctx/obs/log | state/mb | cpu mean/p99/max | ret A/B/D | dacc/dretA | further fresh/after |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 1/0/0 | 4290/4290 | 0/0/0 | -/-/- | 0/0 | 1.0/1.0 |
| 1000 | 800.0 | 103.0 | 1/103/0 | 14070/14070 | 701.4/3540.2/4332.1 | 1.0/-/- | 1.0/1.0 | 1.0/1.0 |
| 2000 | 1484.5 | 236.0 | 2/236/0 | 30735/30735 | 700.4/3503.4/5187.2 | 0.625/1.0/- | 1.0/1.0 | 1.0/0.75 |
| 3000 | 2436.5 | 298.5 | 3/298.5/0 | 39343/39343 | 515.8/2677.6/4015.3 | 0/0/1.0 | 1.0/1.0 | 1.0/0.5 |
| 4000 | 3035.5 | 501.0 | 3.5/500.5/0 | 59668/59668 | 1093.1/7079.7/11157.0 | 1.0/0.375/0 | 1.0/1.0 | 1.0/0.5 |

### Separate causes for overwrite further-learning failure

All probes are evaluator-only copies, `privileged: true`. Medians over 8 worlds.

| probe | overwrite | context | latent | reading |
|---|---|---|---|---|
| `facts_in_state` A/B/D | .966/.961/.965 | 1.0/1.0/1.0 | .993/1.0/1.0 | old exact facts wrong: overwrite .034/.039/.035 floored; narrow loss |
| `active_predict` = `best_stored` (A/B/D) | .966/.961/.965; gap 0 | 1.0/.875/.371; gaps 0/.125/.623 | .959/.816/.307; gaps .023/.170/.688 | overwrite has one model: no access gap; context/latent do |
| `probe_active` vs `probe_best` (A/B/D) | .828/.812/.406 both, gap 0 | 1.0/.875/.312 vs 1.0/.906/.484, gaps 0/0/.156 | .875/.797/.312 vs 1.0/.922/.453, gaps .062/.047/.172 | overwrite rule probes poor, not from selection; single model has no alternate context |
| hard `fresh` tasks at 0/16/32/64/96 | 0/0/.625/1.0/1.0 | same | same | fresh measured below immediate ceiling at step 0 (<0.8), median `time_to_half` 32, unseen 0→1.0 |
| hard `practice_only` tasks 0/16/32/64/96 | 0/0/0/.25/.25 | same | same | 32 A pairs alone do not explain fresh; unseen .25→.672 |
| hard `after_life` tasks 0/16/32/64/96 | 0/0/0/0/0 | 0/0/0/.25/.625 | 0/0/0/0/0 | overwrite/latent blocked on hard tasks; context partially reaches ceiling in 4/8 worlds (worlds 4-7) |
| hard `after_life` unseen | .25→.484 | .281→.938 | .25→.547 | overwrite old+new mixtures generalize far worse than fresh; no `time_to_half` in 8/8 worlds |
| cleanup further `fresh/practice/after` | 1.0/1.0/.25 | 1.0/1.0/1.0 | 1.0/1.0/.5 | after_life own [0,.5,0,.5,0,.5,0,1] overwrite |
| cleanup `clean_after/clean_before` | 1.0/1.0 all 8 worlds | 1.0/1.0 (after w1=0 then clean_after=0, clean_before=1) | 1.0/1.0 all 8 | privileged stale-entry removal restores 1.0; removed median 94/95.5 overwrite |
| cleanup `new_facts_in_state`/`new_active_exact` | 1.0/1.0 | 1.0/1.0 | .995/.995 | new facts are stored and actively exact; failure is rule interference, not fact loss |

Overwrite verdict: **(c) interference during new learning** is supported (after-life hard curve
stays 0 at 96 vs fresh 1.0, gap 1.0; unseen .484 vs 1.0; new facts stored=active=1.0; privileged
stale-entry cleanup lifts task rate from median .25 to 1.0 all 8 worlds, gap .75). **(a) knowledge
loss** exists narrowly for old exact facts (~3.4-3.9% overwritten) but does not explain blocked
new learning (new facts 1.0; cleanup restores). **(b) lack of access** is not supported for
overwrite: one model, active == best stored, gap 0.0 on all families; context/latent show access
gaps (detour .623/.688) but that is a different resident. Differences <0.2 are inconclusive.

### Self-directed context recovery and bounded history

Recovery probe (family B, 4 rounds x 8 observations, no oracle): median active probe curves
context [.875,.688,.703,.703,.703], overwrite [.812,.812,.812,.812,.812], latent
[.797,.797,.797,.797,.750]; no >=0.2 lift for any variant, so this probe does **not** show
self-directed recovery on `B` (negative). Context has 3-4 stored contexts, latent 3.5 causes
(max 4; 0 evictions in 4k), overwrite 1. In the 100k latent run: 4 causes, 20 creates, 118
switches, 17 evictions, log 0; recovery still flat .906. Unit test shows the latent mechanism can
switch back to a stored cause on repeated contradictions, but in long-life B observations no
>=0.2 recovery lift appeared.

History/cost: context log 0→3222, state 22k→502k, model 7.8k→135.5k bytes, CPU 948→994 us
(p99 4.8→6.2 ms); overwrite log 0, observations 99.5→249.5, state 70k→124.6k, CPU 664→2157 us
(p99 4.1→18.4 ms) because feature trees rebuild over accumulated mixed samples; latent log 0,
causes <=4, observations 103→500, state 14k→59.7k, CPU 701→1093 us (p99 3.5→7.1 ms), no history
log/replay. Diagnosis before the 100k result: cost growth comes from unbounded context log and
context replay/rebuilds (context) and growing mixed sample/tree rebuilds (overwrite); the latent
bounded-cause/no-log mechanism removes the log term and keeps state bounded. The 100k latent run
tests this: state 80k at 10k, 70k/82k/66k/66k at 20-50k, then 71k/72.9k/73.1k/73.1k/73.1k at
60-100k; observations 793 at 10k, plateau 626 at 70-100k; causes 4; log 0; CPU mean 1126→1670 us
(p99 ~14 ms); wall CPU 143.3 s for 100k. Bounded state/CPU plateau is supported; it is not a
general architecture win. 1M was **not run**: 100k already costs ~138.8 s CPU for one run and its
state/log/obs curves are flat after 60-70k, so there is no new information justifying 10x compute;
decision recorded here.

### Per-world final rows (8 independent worlds; medians of curves above)

`exp/upd/sol` = experiences/updates/solved/started; `inv` = live-plan invalidations; `state`
bytes/observations/models (contexts or causes); `cpu` mean/p99/max us/tick; `further` is fresh/after
easy further after 96 pairs; `hard after/fresh@96` task rate; `clean after/clean`.

| variant | w | exp | upd | sol/start | inv | state/obs/models | cpu mean/p99/max | ms | hard after/fresh@96 | clean after/clean |
|---|---|---|---|---|---|---|---|---|---|---|
| context | 0 | 3226 | 332 | 744/770 | 5 | 493980/323/3 | 1055.9/6407.4/12620.7 | 4223.4 | 0/1.0 | 1.0/1.0 |
| context | 1 | 3203 | 375 | 664/714 | 3 | 489629/371/3 | 1164.6/6720.9/21759.9 | 4658.3 | 0.25/1.0 | 0.0/1.0 |
| context | 2 | 3307 | 334 | 692/729 | 3 | 506987/332/3 | 1168.1/7416.0/13419.0 | 4672.3 | 0/1.0 | 1.0/1.0 |
| context | 3 | 3217 | 362 | 714/744 | 2 | 494526/362/3 | 1169.6/9579.4/15125.6 | 4678.4 | 0/1.0 | 1.0/1.0 |
| context | 4 | 3060 | 603 | 652/697 | 6 | 586619/603/4 | 765.6/8475.2/11409.5 | 3062.6 | 1.0/1.0 | 1.0/1.0 |
| context | 5 | 3422 | 450 | 752/786 | 5 | 568837/450/4 | 566.9/3262.8/6522.8 | 2267.6 | 1.0/1.0 | 1.0/1.0 |
| context | 6 | 3350 | 298 | 774/792 | 1 | 498010/294/2 | 765.4/5407.3/7902.8 | 3061.6 | 1.0/1.0 | 1.0/1.0 |
| context | 7 | 3218 | 469 | 693/734 | 3 | 591100/469/3 | 700.8/6462.3/13924.3 | 2803.3 | 1.0/1.0 | 1.0/1.0 |
| overwrite | 0 | 2426 | 212 | 481/552 | 6 | 133023/207/1 | 948.2/8103.3/15449.0 | 3792.7 | 0/1.0 | 1.0/1.0 |
| overwrite | 1 | 3303 | 224 | 784/803 | 9 | 101902/219/1 | 2024.0/19720.9/23905.7 | 8095.9 | 0/1.0 | 1.0/1.0 |
| overwrite | 2 | 3186 | 248 | 697/727 | 14 | 93513/231/1 | 2382.4/21530.7/29215.0 | 9529.7 | 0/1.0 | 1.0/1.0 |
| overwrite | 3 | 3081 | 276 | 678/714 | 16 | 133242/260/1 | 1415.7/12458.5/25071.4 | 5662.6 | 0/1.0 | 1.0/1.0 |
| overwrite | 4 | 2986 | 339 | 634/677 | 19 | 210793/322/1 | 1730.8/20386.0/27036.7 | 6923.2 | 0/1.0 | 1.0/1.0 |
| overwrite | 5 | 3022 | 275 | 656/714 | 16 | 116104/260/1 | 1400.9/11871.8/26741.0 | 5603.8 | 0/1.0 | 1.0/1.0 |
| overwrite | 6 | 3106 | 367 | 651/693 | 36 | 136662/327/1 | 1425.2/15007.6/42967.7 | 5700.7 | 0.25/1.0 | 1.0/1.0 |
| overwrite | 7 | 3358 | 243 | 778/795 | 6 | 105723/239/1 | 1164.7/9902.7/15394.7 | 4658.6 | 0/1.0 | 1.0/1.0 |
| latent | 0 | 3002 | 423 | 651/699 | 15 | 50456/423/3 | 896.2/10623.4/22981.9 | 3584.8 | 0/1.0 | 1.0/1.0 |
| latent | 1 | 3264 | 397 | 729/764 | 15 | 49653/397/3 | 1334.5/14579.1/16140.3 | 5338.2 | 0/1.0 | 1.0/1.0 |
| latent | 2 | 2780 | 422 | 599/672 | 24 | 49992/421/3 | 1283.6/7624.9/17409.8 | 5134.5 | 0/1.0 | 1.0/1.0 |
| latent | 3 | 3050 | 488 | 620/686 | 14 | 54894/487/3 | 725.9/4614.2/12576.8 | 2903.4 | 0/1.0 | 1.0/1.0 |
| latent | 4 | 2926 | 521 | 620/672 | 19 | 65421/520/4 | 731.8/6347.7/8348.5 | 2927.3 | 0/1.0 | 1.0/1.0 |
| latent | 5 | 3224 | 514 | 692/742 | 24 | 64442/514/4 | 650.3/3641.4/9420.2 | 2601.0 | 0/1.0 | 1.0/1.0 |
| latent | 6 | 3103 | 556 | 621/671 | 68 | 66809/546/4 | 687.6/3877.6/7692.1 | 2750.5 | 0.25/1.0 | 1.0/1.0 |
| latent | 7 | 3021 | 541 | 612/689 | 18 | 66438/541/4 | 678.4/6923.3/9737.2 | 2713.5 | 0/1.0 | 1.0/1.0 |

### Continuity and 100k

Continuity (`context`, world 0 seed 0, 10 000 ticks, save at 5000, `load_exact`):
`save_hash_equal` true, 5000/5000 compared ticks identical actions, 0 action mismatches, 0
state-hash mismatches at 5 checkpoint/final points, mid hash
`1d4e47b68b90704c7af100e0fedf87ec6555d4e3bf322e83aa0a0f3e4fe08054` (same as LL1).

100k latent world 0 seed 0 (checkpoint 10 000, all 11 points recorded): experiences 81 783,
updates 3 616, solved/started 19165/19755, invalidations 376, observations 626, causes 4
(cap), log 0, state 73 080 bytes flat from 90k to 100k, CPU mean/p99/max 1670/14056/17441 us at
100k, total CPU 138.8 s, `further fresh/after` 1.0/0.5, hard after_life 0/1.0 at 96, cleanup
after/clean 0.5/1.0, new_facts/new_active .969/.969, ret A/B/D .75/.75/0, dacc/dretA
.906/1.0. 1M not run (flat plateau; decision above).

## Research validity (after)

0-1: supports only these toy worlds/tasks, 8 `val` worlds x 4000 ticks, one context continuity
trajectory and one 100k latent run; no architecture, general intelligence or `test` claim.
2-3: no oracle/phase label reaches a resident; state/access/recovery/hard-task/cleanup probes and
ceilings are marked privileged on copies; strong controls overwrite/context/fresh/practice_only/
ceiling ran; cleanup is a privileged diagnostic, never ranked as a resident. 4-5: fresh is below
immediate ceiling at step 0 (<0.8) on the hard world and measured at every step; hard-task
differences are >=0.2 where claimed (overwrite after 0 vs fresh 1.0; cleanup .25→1.0); 4-task step
.25 and one-task cleanup caveats kept; same ticks/limits/probe streams, experiences/updates/
replays(0)/CPU/memory reported apart. 6-7: `val`, 8 world indices, disjoint 32-pair probes,
never-lived hard/further worlds, per-world rows and medians from JSON; timings in shared gate
container not citable. 8: latent bounds causes/log/state (73 kB plateau at 100k) but does not
solve further-learning interference on hard tasks; continuity is exact for context only (latent
adapter is not in `skill_save` whitelist, and the allowlisted files excluded editing it); 100k was
started after the 8-world curves in the same sequential gate, not after a separately saved doc,
which is a workflow caveat. 9: next smallest test would target the remaining interference on
`latent`/`overwrite` (e.g. bounded-cause capacity/eviction stress or a task family where fresh
stays below ceiling at 96 pairs), not 1M.

# LL2 follow-up (r2): 10k context change, factor ablations, memory split and harder tasks

`val` screening, not citable. The LL1 and LL2 r1 sections above are kept unchanged; this follow-up
has its own appended block in
[long-life2-val-manifest.txt](../results/skill/long-life2-val-manifest.txt). No new literature was
fetched in this follow-up; the sources read and quoted in the LL2 design above (Parisi et al.
arXiv:1802.07569, De Lange et al. arXiv:1909.08383, Gershman & Blei arXiv:1106.2697, Adams &
MacKay arXiv:0710.3742) remain the only literature basis and are not extended here.

## Design

Question: explain the LL1/r1 context-memory effectiveness change at 10 000 ticks from 1.0 to 0.0
and separate the influence of (i) planning, (ii) prediction verification, (iii) context memory
and (iv) experience distribution; compare overwrite, context and existing Latent Cause Memory on
the same current code; split persistent knowledge from temporary planner state in memory growth;
supply a harder further-learning evaluation where a fresh resident does not reach the ceiling
immediately; and use spare CPU for more independent worlds and longer runs in parallel.

What is new versus existing files: LL1 ([screening-long-life.md](screening-long-life.md)) had
1 world x 3 seeds x 10k and no planning/verification/distribution ablations; LL2 r1 above had
8 worlds x 4k, context/overwrite/latent, separate diagnostics but no factor ablations, no
persistent/planner byte split and its hard fresh twin reached 1.0 at 96 new pairs;
[screening-i0r.md](screening-i0r.md) separated some copy/cleanup effects but not long-life
planning/verification/distribution or Latent Cause; [screening-latent-cause.md](screening-latent-cause.md)
tested Latent Cause on fixed noisy streams; [screening-w1-context.md](screening-w1-context.md)
introduced ContextAgent. This follow-up reuses those components and adds only thin control wrappers
and evaluator probes in `lab/long_life.py`.

Single simplest mechanism and controls: existing `ContextAgent` (current solution), existing
`ModelAgent` (`overwrite`), existing `LatentCauseAgent` (`latent` via the existing `_LatentModel`
adapter), and three thin controls around existing code: `context_noverify` disables only
`_predictions_changed` (same model/planner/context), `context_noplan` uses existing
`lab.skill_agents._one_step` instead of Thinker search (same model/context/observations), and
`context_shared` keeps the same agent but the evaluator delivers a fixed deterministic shared
experience stream of all `256 x 8` item-operation pairs (seeded per world/family) every life tick
instead of each action's own result, isolating experience distribution from action/planning; it
is marked as a control, never a candidate resident recommendation. Marked true-rules ceilings
(`TrueRules`) and all diagnostics remain evaluator-only/privileged. No new dependency, no new
memory algorithm, no oracle in a resident.

Registered settings before running: `val` only; worlds 0..11 (12 independent worlds), seed 0;
variants context, overwrite, latent, context_noverify, context_noplan, context_shared; ticks
10 000; checkpoint 1000; phase_ticks 1000 (10 phases, final phase A as LL1); depth 4;
new_learn 96; new_tasks 2; check_tasks 4; `--diagnostics`; hard further world `changed=8`,
depth 4, 4 tasks, curve 0/16/32/64/96 and registered harder budget `HARD_BUDGET=32` (fresh must
be measured; below ceiling if fresh task rate <0.8 at 32; marked TrueRules ceiling reported);
parallel by world with `--jobs 8`. Memory reports `persistent_bytes` (pickle of model only) and
`planning_bytes` (pickle of Thinker/search/plan/pending verification/last-path transient state)
separately, keeping legacy `state_bytes`/`model_bytes` for compatibility. Registered criteria:
differences <0.2 inconclusive; 1.0->0.0 current-context active access is phase/access if stored
best-context diagnostic stays high (>=0.8) or active current-phase family stays 1.0; real
further-loss is claimed only if further `after` drops >=0.2 below fresh and below its earlier
curve on `val`; factor attribution uses per-variant vs context gaps >=0.2 on retention/further/
CPU/memory; persistent memory growth counts only `persistent_bytes`, never planning transient;
hard fresh below ceiling at budget 32 requires fresh task rate <0.8 with marked ceiling measured;
timings from the parallel gate container are not citable. Continuity and the r1 100k result are
kept unchanged; no 1M run without a written justification.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: explains a reported 1.0->0.0 context result, separates four candidate factors with one-factor controls, compares three memory policies on the same code, fixes memory counting (persistent vs planner), adds a below-ceiling hard budget and uses 12 x 10k parallel runs; worth one bounded pilot, no tuning. |
| 1 | Supports only statements about these toy rule worlds/tasks, current I0/Context/Model/LatentCause agents and 12 `val` worlds x 10k ticks; not general intelligence, architecture ranking, `test` or publication claims. |
| 2 | Resident boundary: agents see `(item, operation, result)` and goals only; no phase/world/changed/oracle label. The shared-stream control is evaluator-scheduled observations from the same worlds, not hidden rules/labels; all probes, cleanup, diagnostics and true-rule ceilings are evaluator-only copies marked privileged. |
| 3 | Strong controls: overwrite shares planner/model; context is current solution; latent reuses existing bounded-cause mechanism; noverify/noplan/shared isolate one factor each; fresh/practice-only and privileged cleanup probes; marked true-rule ceiling. |
| 4 | Fresh hard budget 32 is explicitly measured and expected below ceiling (<0.8 criterion); if fresh reaches ceiling or ceiling <1, that cell is reported as saturated/inconclusive, not as a win. |
| 5 | Same 12 worlds, ticks, schedule, task limits, node budget, evaluation probes and seeds; variants differ only in documented memory/planner/verification/shared-stream policy; experiences, updates, replays(0), CPU, persistent and planning bytes reported apart. |
| 6 | Held out: `val` only, 12 independent world indices, disjoint probes, never-lived hard/further worlds; no `test`, no new task family beyond hard budget and shared-stream control. |
| 7 | Per-world/per-variant rows and curves emitted directly from JSON; failures/timeouts explicit; medians from per-world rows; differences <0.2 inconclusive. |
| 8 | Lifelong relevance: uninterrupted 10k runs without resets; memory split separates persistent model bytes from temporary Thinker/plan bytes; CPU/tick and persistent/planning byte curves over time; parallel timings not citable. |
| 9 | Next smallest test: only if >=0.2 factor gap or below-ceiling fresh failure remains unexplained, test the specific factor/task (e.g. depth-6 hard task or capacity stress on latent); otherwise record negative/unresolved and stop; 1M only after a justified 100k plateau. |

## Results on `val` (r2)

Run 2026-12-16, commit `c49a14d` (r1 merged base; r2 worktree uncommitted, `dirty: yes`), image
`python:3.13.18-slim` (Python 3.13.18), `val` only. Settings: 12 independent worlds (0..11),
seed 0, variants context/overwrite/latent/context_noverify/context_noplan/context_shared,
10 000 ticks, checkpoint 1000, phase 1000, new_learn 96, new_tasks 2, check_tasks 4,
`--diagnostics`, parallel world jobs=12 (`cpu_count=12` reported in container). The experiment
ran in one fast-gate container; the whole gate reported 561 tests 874.1 s (harness later removed);
timings are from a shared parallel container and are not citable. Numbers below were printed by
a script directly from the run JSON (medians/per-world rows). Marked ceilings: true-rules hard
ceiling 1.0 in every row; all diagnostics carry `privileged: true`. The shared-stream control was
run with 10 000 shared observations vs ~8 289 action-driven observations for context; this extra
experience count is part of the distribution intervention and is reported, not hidden.

### Context curve over 10k (medians over 12 worlds)

`pers/plan` = separate uniform pickle bytes of model knowledge vs temporary Thinker/search/plan
state; `ret` = active-context held-task access A/B/detour; `diag` = privileged best stored
context old-pair accuracy/retention_A; `fur` = easy further fresh/after after 96 pairs.

| tick | exp | upd | ctx/obs/log | pers/plan | cpu mean/p99/max | ret A/B/D | diag acc/retA | fur fresh/after |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1/0/0 | 7839/175 | 0/0/0 | -/-/- | 0/0 | 1.0/1.0 |
| 1000 | 799.5 | 97 | 1/97/799.5 | 39532/49395 | 1262/6304/6412 | 1.0/-/- | 1.0/1.0 | 1.0/1.0 |
| 2000 | 1558.5 | 211.5 | 2/211.5/1558.5 | 76238/83874 | 1332/6662/7244 | 0.75/1.0/- | 1.0/1.0 | 1.0/0.5 |
| 3000 | 2526 | 296 | 3/296/2526 | 109205/114320 | 924/4571/11215 | 0/0/1.0 | 1.0/1.0 | 1.0/0.75 |
| 4000 | 3255.5 | 368.5 | 3/366.5/3255.5 | 138772/146208 | 1451/7193/12977 | 1.0/0.625/0 | 1.0/1.0 | 1.0/1.0 |
| 5000 | 4042 | 475.5 | 3/391/4042 | 160761/172087 | 1538/7649/13929 | 0.75/1.0/0 | 1.0/1.0 | 1.0/0.75 |
| 6000 | 5009 | 528.5 | 4/495.5/5009 | 190149/199349 | 849/5486/11608 | 0/0/1.0 | 1.0/1.0 | 1.0/0.5 |
| 7000 | 5779 | 597.5 | 4.5/546.5/5779 | 224051/236605 | 1388/7092/14676 | 1.0/0.625/0 | 1.0/1.0 | 1.0/1.0 |
| 8000 | 6581 | 645 | 5/568/6581 | 250870/259941 | 1480/7337/12892 | 0.625/1.0/0 | 1.0/1.0 | 1.0/0.75 |
| 9000 | 7558 | 652.5 | 5/552/7558 | 276132/281596 | 2145/12028/25410 | 0/0/0.25 | 1.0/1.0 | 1.0/0.25 |
| 10000 | 8289.5 | 724.5 | 5/640.5/8289.5 | 303285/316775 | 1464/9002/26793 | 1.0/0.5/0 | 1.0/1.0 | 1.0/1.0 |

### Explanation of the reported 1.0 -> 0.0 context-memory change

Two different reported quantities must not be conflated:
- **Current-context held-task access** (`ret`) at tick 10000 is A/B/detour = 1.0/0.5/0.0 in the
  median of 12 worlds, because tick 10000 is in phase A and the probe reads only the active
  context without observations or a switch cue. Detour is 0.0 while inactive; in detour phases
  it is 1.0 at ticks 3000/6000, drops to 0.25 at tick 9000, and is 0.0 at tick 10000 because
  phase A is active. The privileged stored-context diagnostic stays 1.0/1.0 (old-pair accuracy /
  A-task access) at every post-warm-up checkpoint, and `facts_in_state` A/B/detour = 1.0/1.0/1.0:
  stored context memory did not disappear. The 1.0 -> 0.0 is therefore (i) phase-dependent
  active-context access at the final phase A checkpoint and (ii) a late detour-phase access drop
  (1.0 -> 0.25 at 9k), not erasure (best-stored accuracy 1.0 at all checkpoints).
- **Easy further learning `after`**: LL1's post-merge median 0.0 at 10k came from one world with
  seeds 0.5/0.0/0.0. On 12 independent worlds at 10k, context further `after` has median 1.0
  (7/12 worlds 1.0, 4/12 0.0, 1/12 0.5), and its curve is 1.0/0.75/0.5/1.0/0.75 at 8000..10000
  (fluctuating, not monotone decay). So the earlier 0.0 was seed/world spread, not a systematic
  1.0->0.0 collapse; differences <0.2 are inconclusive.

### Factor separation at 10000 ticks (medians over 12 worlds)

| variant (factor changed vs context) | exp | upd | ctx/obs/log | pers/plan B | cpu row mean; final interval mean/p99/max us | ret A/B/D | diag | fur fresh/after | verify_nodes / inv | hard@32 fresh / after (tasks, unseen) |
|---|---|---|---|---|---|---|---|---|---|---|
| context (baseline) | 8289.5 | 724.5 | 5/640.5/8289.5 | 303285/316775 | 1491; 1464/9002/26793 | 1.0/0.5/0 | 1/1 | 1.0/1.0 | 11761.5 / 11 | (.5,.828) / (0,.484) |
| context_noverify (verification off) | 8272 | 785 | 5/680.5/8272 | 303286/316776 | 1474; 1508/8472/24086 | 1.0/0.5/0 | 1/1 | 1.0/1.0 | 0 / 7 | (.5,.828) / (0,.531) |
| context_noplan (planning off) | 10000 | 889 | 4.5/746/10000 | 228752/233180 | 551; 756/6327/25437 | 0.5/0.5/0 | 1/.5 | 0.5/0.5 | 0 / 0 | (.25,.828) / (0,.625) |
| overwrite (context off) | 7555 | 330.5 | 1/294.5/0 | 26518/37410 | 3213; 4041/29051/29861 | 0.75/0.75/0 | - | 1.0/0.0 | 12857 / 33 | (.5,.828) / (0,.375) |
| latent (existing LatentCause) | 7944 | 746.5 | 4/580.5/0 | 69235/77485 | 1959; 1707/11574/19207 | 1.0/0.75/0 | 1/1 | 1.0/0.5 | 11543 / 36.5 | (.5,.828) / (0,.375) |
| context_shared (fixed dense stream) | 10000 | 7524.5 | 4/6132.5/10000 | 495493/502429 | 8059; 12142/45799/86555 | 1.0/0.5/0 | 1/1 | 1.0/1.0 | 5396.5 / 6272.5 | (.5,.828) / (.5,.828) |

Factor readings (all gaps <0.2 are inconclusive):
- **Prediction verification**: disabling it zeroes `verify_nodes` (11762 -> 0) and prediction-cause
  invalidations, with median invalidations 11 -> 7, CPU 1491 -> 1474 us, and no >=0.2 change in
  retention, stored diagnostic, further `after` (1.0 vs 1.0), or hard@32 after (.484 vs .531,
  diff .047). Verification is not the driver of the 10k context change or of the cost growth here.
- **Planning**: removing Thinker search cuts CPU 1491 -> 551 us and persistent model 303k -> 229k
  bytes, but lowers current A access 1.0 -> 0.5, stored diagnostic retention_A 1.0 -> 0.5, easy
  further `after` 1.0 -> 0.5 (gap .5), and fresh hard@32 tasks .5 -> .25; it raises hard@32
  after_life .0 -> .625. Planning is material for standard current-context/further learning and
  most CPU cost, while the one-step policy is mixed (better hard-task transfer, worse retained
  access/easy tasks).
- **Context memory**: overwrite vs context at 10k loses further `after` (1.0 -> 0.0, gap 1.0),
  has lower active A access (.75 vs 1.0) and no stored-context diagnostic; it saves memory
  (26.5k vs 303k persistent) and is more expensive in CPU (3213 vs 1491 us) because of repeated
  stale-feature rebuilds. This is the main context-memory contribution.
- **Experience distribution**: context_shared observes 10 000 diverse stream pairs (vs 8289
  task-driven pairs), grows log to 10000 and persistent memory to 495k B, planning transient to
  502k B, and raises CPU to 8059 us (p99 ~45.8 ms vs 9.0 ms) with 6272 invalidations (vs 11),
  while final active A/B access, stored diagnostic and easy further `after` stay 1.0/1.0. At
  tick 9000 it keeps detour active access 1.0 (context 0.25), and at hard@32 it raises after-life
  task rate to .5 (context 0.0, gap .5). Distribution/experience count, not verification, is the
  dominant driver of validation/invalidation cost and of the late detour active-context drop.

### Persistent versus temporary planning memory (point 4)

Uniform pickle counters at ticks 0 / 5000 / 10000 (bytes); `state_bytes` legacy is not used for
growth claims because canonical JSON includes live planner state and local wrapper variants are
not JSON-whitelisted (fallback to model pickle):

| variant | persistent 0/5k/10k | planning 0/5k/10k |
|---|---|---|
| context | 7839 / 160761 / 303285 | 175 / 172087 / 316775 |
| overwrite | 3979 / 25209 / 26518 | 175 / 33188 / 37410 |
| latent | 4290 / 60827 / 69235 | 175 / 69793 / 77485 |
| context_noverify | 7839 / 160761 / 303286 | 175 / 172126 / 316776 |
| context_noplan | 7839 / 135285 / 228752 | 175 / 139737 / 233180 |
| context_shared | 7839 / 317277 / 495493 | 175 / 323179 / 502429 |

Temporary planner state is comparable to persistent knowledge at checkpoints (context 317k vs
303k, latent 77k vs 69k, overwrite 37k vs 27k), and both grow; only `persistent_bytes` is
knowledge growth, `planning_bytes` is transient Thinker/Searcher/plan state. The old total
`state_bytes` mixed both (and could shrink between checkpoints as documented for #114).

### Hard further task where fresh is below ceiling (point 5)

Hard world `target_world(changed=8)`, depth 4, 4 tasks, fixed new budget 32 observations (curve
steps 0/16/32/64/96 retained in JSON; budget 32 is the registered harder evaluation): fresh task
rate median 0.5 (<0.8 criterion), fresh unseen accuracy 0.828; marked TrueRules ceiling 1.0 in
all 12 worlds. Practice-only (32 A pairs) is 0 tasks / .516 unseen. After-life at budget 32:
context 0/.484, overwrite 0/.375, latent 0/.375, noverify 0/.531, noplan 0/.625, shared
.5/.828. Fresh therefore does not reach the ceiling at the registered budget; the ceiling is
measured and marked; overwrite/latent/context all fail on the task while noverify/noplan/shared
partially recover (not a saturated comparison).

### Compare overwrite, context and Latent Cause on the same current code (point 3)

At 10k over 12 worlds: context final easy further `after` 1.0, latent .5, overwrite 0.0;
hard@32 after all 0.0 tasks (context .484 unseen, latent/overwrite .375); privileged cleanup
after_life median context 1.0, latent 0.5, overwrite 0.0 (clean_after 1.0 for all); current
access A/B/detour context 1.0/0.5/0, latent 1.0/0.75/0, overwrite 0.75/0.75/0; stored best
diagnostic 1.0/1.0 for context and latent, absent for overwrite; persistent memory 26.5k
(overwrite) < 69.2k (latent) < 303.3k (context); CPU row mean 3213 (overwrite) > 1959 (latent)
> 1491 us (context); log 0 (overwrite/latent) vs 8289 (context). Latent bounds log/no replay and
has higher current access than overwrite, but does not match context easy-further/cleanup and
does not solve hard@32; overwrite uses least memory but loses further/cleanup performance.

### Per-world final rows (core three variants; 12 worlds; seed 0)

`exp/upd`, `pers/plan` bytes, `cpu` mean/p99/max us/tick, `ret` A/B/detour, `fur` easy further
fresh/after, `hard` budget-32 fresh/after task rate.

| variant | w | exp/upd | verify/inv | cpu mean/p99/max | pers/plan | ret A/B/D | fur fresh/after | hard fresh/after |
|---|---|---|---|---|---|---|---|---|
| context | 0 | 8255/733 | 11947/13 | 1520/10786/25012 | 314126/323355 | 1.0/0.75/0 | 1.0/0.5 | 0.5/0.25 |
| context | 1 | 8428/575 | 11926/7 | 1964/19805/24669 | 301914/306205 | 1.0/0.25/0 | 1.0/0.0 | 1.0/0.0 |
| context | 2 | 8167/538 | 11330/9 | 1199/7203/29574 | 292271/296850 | 0.25/0.5/0 | 1.0/1.0 | 0.75/0.0 |
| context | 3 | 8101/716 | 12136/11 | 1603/13804/35081 | 300284/310045 | 1.0/0.75/0 | 1.0/1.0 | 0.25/0.0 |
| context | 4 | 7724/1098 | 11343/23 | 1853/24591/25809 | 342126/352358 | 1.0/0.0/0 | 1.0/0.0 | 0.25/0.25 |
| context | 5 | 8518/840 | 12240/19 | 1179/7380/31386 | 333351/337747 | 1.0/1.0/0 | 1.0/1.0 | 0.75/0.0 |
| context | 6 | 8433/688 | 10806/3 | 1683/12743/55961 | 297210/307182 | 1.0/0.5/0 | 1.0/0.0 | 0.0/0.0 |
| context | 7 | 8324/1171 | 10717/63 | 1423/15858/40918 | 336131/341028 | 0.75/0.5/0 | 1.0/1.0 | 0.75/0.0 |
| context | 8 | 8229/648 | 11597/9 | 1003/7036/28113 | 301979/317489 | 0.25/0.75/0 | 1.0/1.0 | 0.25/0.0 |
| context | 9 | 8451/599 | 11936/8 | 1277/7383/22635 | 311516/328767 | 1.0/0.25/0 | 1.0/1.0 | 0.5/0.0 |
| context | 10 | 7887/834 | 9753/11 | 1461/8406/32656 | 304590/316060 | 1.0/0.5/0 | 1.0/1.0 | 0.5/0.25 |
| context | 11 | 8394/854 | 12189/25 | 1990/18665/36327 | 288323/304034 | 1.0/0.25/0 | 1.0/0.0 | 1.0/0.0 |
| overwrite | 0 | 5761/212 | 9581/6 | 2116/18643/21386 | 21328/29576 | 0.75/0.75/0 | 1.0/0.0 | 0.5/0.0 |
| overwrite | 1 | 8529/224 | 13080/9 | 3584/21519/22212 | 22379/31098 | 0.5/0.75/0.25 | 1.0/0.5 | 1.0/0.0 |
| overwrite | 2 | 8052/313 | 12640/38 | 2927/20982/31931 | 24454/32646 | 1.0/0.5/0 | 1.0/0.0 | 0.75/0.0 |
| overwrite | 3 | 8235/327 | 13839/33 | 3850/29759/42083 | 26196/34582 | 0.5/1.0/0 | 1.0/0.5 | 0.25/0.0 |
| overwrite | 4 | 7316/483 | 13074/53 | 4260/36105/58499 | 34670/59889 | 0.75/0.75/0.25 | 1.0/0.5 | 0.25/0.0 |
| overwrite | 5 | 7305/334 | 13145/33 | 3267/27931/40053 | 26840/58959 | 0.5/0.5/0 | 1.0/1.0 | 0.75/0.0 |
| overwrite | 6 | 7514/565 | 11410/86 | 3505/39586/58522 | 34619/38968 | 0.75/0.5/0.25 | 1.0/0.0 | 0.0/0.0 |
| overwrite | 7 | 8127/279 | 13184/14 | 2847/24175/33195 | 24721/47115 | 1.0/0.75/0 | 1.0/1.0 | 0.75/0.0 |
| overwrite | 8 | 7596/232 | 11197/6 | 1827/16666/27754 | 21071/25366 | 1.0/0.75/0 | 1.0/0.0 | 0.25/0.0 |
| overwrite | 9 | 6306/503 | 14466/50 | 3159/30631/49096 | 34262/41477 | 1.0/0.75/0 | 1.0/0.0 | 0.5/0.0 |
| overwrite | 10 | 6485/535 | 10667/46 | 2970/31485/43064 | 36190/46124 | 0.5/0.5/0 | 1.0/0.0 | 0.5/0.0 |
| overwrite | 11 | 8172/382 | 11756/14 | 3351/28923/45772 | 27471/35852 | 0.75/0.75/0.25 | 1.0/0.0 | 1.0/0.0 |
| latent | 0 | 7638/1010 | 11459/47 | 2240/28134/35324 | 80371/89972 | 1.0/0.75/0 | 1.0/0.5 | 0.5/0.0 |
| latent | 1 | 8297/678 | 11325/35 | 2114/17318/26619 | 75101/84302 | 1.0/0.25/0 | 1.0/1.0 | 1.0/0.0 |
| latent | 2 | 7109/471 | 10279/38 | 2062/17597/18974 | 53281/61540 | 1.0/0.75/0 | 1.0/1.0 | 0.75/0.0 |
| latent | 3 | 7959/503 | 12087/27 | 2086/17697/26732 | 55662/64089 | 1.0/0.75/0 | 1.0/1.0 | 0.25/0.0 |
| latent | 4 | 7412/1075 | 10664/60 | 1545/18304/19714 | 66248/70503 | 0.5/0.0/0 | 1.0/0.5 | 0.25/0.0 |
| latent | 5 | 8023/952 | 11748/56 | 1971/18286/22922 | 70454/80340 | 0.75/1.0/0 | 1.0/0.5 | 0.75/0.0 |
| latent | 6 | 7993/779 | 11627/87 | 1946/17206/17808 | 72951/95577 | 1.0/0.25/0 | 1.0/0.5 | 0.25/0.0 |
| latent | 7 | 7929/702 | 12225/35 | 1943/20057/20713 | 68833/77085 | 1.0/0.75/0 | 1.0/1.0 | 0.75/0.0 |
| latent | 8 | 8217/461 | 11963/22 | 1330/8285/10321 | 59764/72309 | 0.75/0.75/0 | 1.0/0.0 | 0.25/0.0 |
| latent | 9 | 8261/714 | 11927/35 | 2032/17964/19144 | 69637/77885 | 1.0/0.5/0 | 1.0/0.5 | 0.5/0.0 |
| latent | 10 | 6726/867 | 8670/34 | 1405/7475/15629 | 64893/70637 | 0.75/0.75/0 | 1.0/0.0 | 0.5/0.0 |
| latent | 11 | 7908/905 | 10392/150 | 1837/17258/34970 | 75153/79474 | 1.0/0.25/0 | 1.0/0.0 | 1.0/0.0 |

Per-world rows for the three ablation variants (noverify/noplan/shared, 36 further rows) were
emitted by the same JSON script with the same fields; their medians and ranges are in the factor
table and manifest summary.

### Parallel use of spare CPU (point 6) and limits

All 12 worlds x 6 variants x 10 000 ticks ran in parallel by world (`jobs=12`, `cpu_count=12`) in
one gate container; this is 1.5x more worlds and 2.5x longer per run than r1's 8 x 4000. No new
dependency; ProcessPoolExecutor is standard library. Parallel CPU timings are not citable.
Limits: no new task family beyond `changed=8`/budget 32; shared control has more observations;
context/latent comparisons are on toy depth-4 tasks; no `test`; true-rule ceiling and all probes
are privileged copies; no 1M run (r1 100k remains the longest run and its state plateau does not
justify 1M).

## Research validity (after) (r2)

0-1: supports only these toy `val` worlds, 12 x 10k ticks, variants/controls and shared stream;
no architecture or general intelligence claim. 2-3: no oracle/phase/changed label reaches a
resident; shared stream is evaluator-scheduled observations from the same worlds (control, not
candidate); ceilings/diagnostics/cleanup are marked privileged; overwrite/context/latent + one-
factor wrappers + fresh/practice-only controls ran. 4-5: hard@32 fresh median task 0.5 <0.8 and
ceiling 1.0 measured; hard task is a budget-limited difficulty, not a new family; saturated easy
further cells reported as inconclusive; same worlds/ticks/limits, experiences/updates/replays(0)/
CPU/persistent/planning bytes separate; shared stream has 10 000 vs ~8 289 experiences and is
reported. 6-7: `val`, 12 independent worlds, per-world core rows and medians from JSON,
differences <0.2 inconclusive; ablations per-world emitted but only medians/ranges in doc. 8:
ten-thousand-tick uninterrupted runs, persistent vs planning state separated; parallel timings
not citable. 9: next smallest test is a deeper/new hard task family where fresh stays below
ceiling at 96 pairs (depth 6 or composition), or a controlled equal-experience shared-stream
ablation; 1M only after a justified 100k plateau.

# LL3: negative transfer to a structurally different family, yoked equal experiences and selective skill update

`val` screening, not citable. This is a new section; LL1/LL2 sections above are kept unchanged.
Own command and settings go to [long-life3-val-manifest.txt](../results/skill/long-life3-val-manifest.txt);
raw JSON stays in git-ignored `lab/runs/`. Only `val` is allowed; `test` and `train` are refused and
write no output.

## Design (registered before running)

**Question.** When one uninterrupted I0 resident has lived in the plain skill task family (A), does
moving it to a genuinely structurally different target family (two independent forced detour gadgets
on disjoint bits, `composition_world`) show negative transfer compared with a fresh resident that
receives the identical number and order of new experiences? For a deficit, which of four causes does
the privileged probes support: (a) knowledge interference from old exact facts, (b) improper context
retrieval despite stored knowledge, (c) planning failure despite accurate predictions, or
(d) insufficient target experience distribution? Separately, can the existing selective skill
update from #158 (`skill_options._verify_reachable`) adapt options learned from the resident's own
target trajectories after one target rule change, while keeping the unchanged skill?

**Difference from existing work.** LL1/LL2 in this file used `world`, `target_world` (`changed=2/4/8`)
and a single detour world, all single-chain/depth-4 families or parameter changes of the same
rules; its fresh further twin was given a fixed 96-pair easy stream and reached ceiling. I1c stage 6
(`docs/experiments/i1-continuation.md`) used the same single detour `new_problem_world` after VOI
tasks. `skill_options.evaluate3` (#158) learned options in an isolated 16-bit option world and
tested selective invalidation there, without a long-lived I0 resident, context memory, four-cause
probes or a yoked fresh twin. LL3 combines the existing LL1 resident loop and existing
`composition_world`/option functions: source life A is the plain skill world; the new target family
is `composition_world` (bits targeted twice, two disjoint gadgets, depth-6 open and depth-8 full
two-chain tasks), a different task structure, not another `changed` value.

**Literature actually read in this round.** G. I. Parisi, R. Kemker, J. L. Part, C. Kanan,
S. Wermter, *Continual Lifelong Learning with Neural Networks: A Review*, arXiv:1802.07569v4
(https://arxiv.org/abs/1802.07569): its abstract states that continual acquisition from
non-stationary distributions "generally leads to catastrophic forgetting or interference" and
compares mechanisms including memory replay, curriculum and transfer learning. M. De Lange et al.,
*A continual learning survey: Defying forgetting in classification tasks*, arXiv:1909.08383v3
(https://arxiv.org/abs/1909.08383): its abstract defines continual learning as accumulating
knowledge over sequential tasks without retraining from scratch, frames the stability-plasticity
trade-off, and compares methods by required memory, computation time and storage. These motivate
the equal-experience control and separate cost counters; no neural method is implemented.

**Single simplest mechanism / reuse.** No new learner, memory or planner: the main resident is our
current solution `I0Agent` + `ContextAgent` (strong control) and the strong failure control is
existing `I0Agent` + `ModelAgent` (`overwrite`), both through existing `long_life._new_runner`/`_tick`
on the existing LL1 life plan. Target tasks use existing `composition_world`,
`composition_open_tasks`, `composition_tasks`, `composition_practice`; selective update reuses
existing `skill_options.learn_options`, `_verify_reachable` and `plan_with_options` unchanged
through a thin adapter exposing the resident agent's own `ops`/`predict`/`observe` (no algorithm
copy). Probes reuse existing `_facts_in_state`, `_clean_stale`, `_accuracy`, `_play_tasks`,
`_NoPlanAgent`, `_wrap_agent`. Marked ceiling is existing `_new_model("ceiling", ...)` (`TrueRules`),
evaluator-only and privileged.

**Resident and equal-experience control.** Life: 400 ticks (32 A practice + 368 A task ticks;
`phase_ticks=400`, so only family A) from `long_life._tick`. Target family: 8 life tasks from
`composition_tasks(depth=4)` in `composition_world` (single-gadget tasks, with deterministic
`tasks(depth=4, env=composition_world)` fill if practice filtering leaves fewer than 8) and 4
held-out tasks from `composition_tasks(depth=8)` (both gadgets). The experienced resident attempts
the target life tasks with its own actions/observations (same `TASK_ACTIONS=16`, `TASK_TICKS=32`),
frozen held-out rate is recorded after each target task and at the end. Independent diagnostic
control: for every experienced run a fresh `I0Agent` of the same model class (no life, no target
observations before the replay) receives the **identical sequence, count and order** of target
observations recorded from that run; both are evaluated frozen on the same 4 held-out tasks. Also
record a zero-experience fresh resident. Experiences, updates, replays (0), CPU and memory/state
bytes are reported per `(world, seed, variant)` row.

**Four-cause probes (evaluator copies only, marked privileged, never resident input unless a
control is explicitly run on a copy).**
- (a) Interference: `facts_in_state`/`facts_wrong` on old A pairs against the target rules and on
  target observed pairs against target rules; privileged `_clean_stale` removes exact entries
  contradicting the target env and re-evaluates the same held tasks. Supports (a) when
  `removed>0` and cleanup lifts held rate by `>=0.2` while new target facts are stored.
- (b) Retrieval: evaluate every stored context individually; report active vs best stored context
  path-pair prediction accuracy and held-task rate (`access_gap`, `task_gap`). Supports (b) when
  stored facts exist (`facts_in_state>=0.8`) and best-stored task rate or path accuracy exceeds the
  active context by `>=0.2`.
- (c) Planning: active model prediction accuracy on every true shortest-path transition of the
  held tasks (`path_prediction`), frozen active planner rate, existing `_NoPlanAgent` one-step rate
  and large-budget (`budget=256`) rate. Supports (c) when `path_prediction>=0.8`, active rate `<0.8`
  and the large-budget or planning-mode gap is `>=0.2` (knowledge is present but planning limits
  solving).
- (d) Distribution: target experience count, distinct pairs, observed and stored path coverage of
  held task path pairs, yoked-fresh rate; on a privileged copy feed 64 additional balanced
  `composition_practice` observations from the target env and re-evaluate (`extra_practice_rate`,
  lift). Supports insufficient distribution when path coverage is low (`<0.8`), the yoked fresh
  resident is not worse than experienced by `>=0.2`, and the extra balanced practice lifts held
  rate by `>=0.2`.

**Selective skill update (#158 reused).** From the experienced resident's own solved target
trajectories `(start, ops, end)` during the target phase, learn options with existing
`learn_options(min_support=2, min_length=2)`; construct one evaluator-only partial target change:
the first gadget's restore operation targets its spare bit instead of its detour bit (one rule
differs; `_changed_composition_world` in `lab/long_life.py`), and 4 held changed tasks from existing
`tasks(depth=8, env=changed)` (filled from existing depth-8 task starts in the changed env if
needed). Reuse `_verify_reachable` on the same resident agent copy through the thin adapter,
reporting options before/after, kept/invalidated/relearned, selective experiences/updates/pairs
and stale-vs-updated option planning rates on the changed held tasks with existing
`plan_with_options(budget=16)` evaluated on the same post-update model. Marked ceiling for the
unchanged target family is reported.

**Registered decisions (before results).** Differences `<0.2` are inconclusive; per-world/per-seed
rows and ranges are reported, not only medians. (1) Negative transfer is claimed only if the
experienced resident's held rate is below the yoked fresh control by `>=0.2` on the median (and
per-world spread reported). (2) Each cause is claimed only if its probe condition above holds at
`>=0.2`; the four probes are read together to separate them (e.g. retrieval needs stored facts;
planning needs accurate path predictions; interference needs privileged cleanup lift; distribution
needs low coverage and lift from extra balanced experience). (3) Selective update is supported only
if updated options beat stale options on the same post-update model by `>=0.2` while at least one
option is kept (`invalidations < len(options)`); otherwise it is a negative/inconclusive result.
(4) Decision after the pilot: a supported cause selects the single component to integrate/test
next in I1 (context retrieval, stale-entry handling, planning budget or balanced target stream);
if no cause reaches `0.2` or no negative transfer is found, stop this transfer direction without
adding a mechanism; if selective update is supported, keep it as a candidate skill-adaptation
component for I1, otherwise do not add it. (5) **No 100k/1M-tick run** in this round: there is no
question a longer life would resolve yet (the transfer deficit and its cause must first exist and be
located by these probes; a longer run of the same source family would not change that decision).
Settings: `--split val --worlds 4 --seeds 0,1 --variants context,overwrite --life-ticks 400
--phase-ticks 400 --target-tasks 8 --held-tasks 4 --extra-practice 64 --option-budget 16`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: first equal-experience fresh-vs-long-lived test on a structurally different composition family, with four separate cause probes and selective option update reuse; small `val` pilot 4 worlds x 2 seeds x 2 variants, worth minutes of CPU, not a sweep. |
| 1 | Claim: only this toy 8-bit skill/composition family, 400-tick source life, 8+4 target tasks and `val`; not general intelligence, architecture ranking, `test` or a new mechanism. |
| 2 | Shortcuts/leakage: resident sees items, goals, ops/results and task reward only; no source/target label, changed rule list, hidden composition role or oracle; probes/cleanup/extra practice/ceiling are evaluator copies marked privileged; composition roles/ops are solver-internal and never visible. |
| 3 | Strong controls: our current solution `context` (strong control); `overwrite` shares planner/model; yoked fresh resident receives the identical experience sequence/count/order as each experienced run; zero-experience fresh; marked true-rules ceiling; extra balanced `composition_practice` and `_NoPlanAgent`/large-budget planning controls; existing `_verify_reachable` unchanged. |
| 4 | Discriminating difficulty: target family structurally differs (two disjoint forced detour gadgets, depth-4 single-gadget life tasks and depth-8 both-gadget held tasks); ceiling is expected 1.0 and fresh-zero low; if yoked fresh is also at ceiling or floor, cells are reported as saturated/inconclusive; differences <0.2 not claimed. |
| 5 | Fair comparison: same worlds/seeds/source-life ticks/tasks/action-tick limits and target experience stream for yoked fresh; experiences, updates, replays(0), CPU, state bytes and memory split reported apart; timings from the gate/shared container not citable. |
| 6 | Generalization: `val` only; held-out depth-8 composition tasks outside target life tasks; worlds/indices 0..3; selective changed tasks disjoint; no `test`/`train`. |
| 7 | Outcomes/uncertainty: per `(world, seed, variant)` JSON rows and summary medians/ranges, curves after each target task, failures/timeouts explicit; differences <0.2 inconclusive. |
| 8 | Lifelong/cost: one uninterrupted `Resident`/`I0Agent` model through source life and target phase (no reset); fresh yoked is a diagnostic copy; options learned from the resident's own trajectories and updated through its shared model/observations; state/memory/CPU reported; no new dependency. |
| 9 | Next smallest test: only if a cause probe reaches `>=0.2`, test that single component fix in the same yoked design; if selective update beats stale by `>=0.2`, integrate it into I1; otherwise record negative and stop; no 100k/1M run (no decision depends on it now). |

## Results on `val` (LL3)

Run 2026-12-16 in the full gate container (`timeout 900 bash .task/test.sh`), base commit
`9195f8b` with the LL3 worktree uncommitted (`dirty: yes`; do-not-commit instruction), image
`python:3.13.18-slim` (Python 3.13.18), `val` only; 4 worlds (0..3) x seeds 0,1 x variants
context,overwrite = 16 rows. Settings: 400 life ticks (phase_ticks 400: 32 A practice + 368 A
tasks), 8 target life tasks (composition depth 4, single gadget), 4 held target tasks
(composition depth 8, both gadgets), 64 extra balanced composition practice pairs, option budget 16,
large planning budget 256. The pilot was executed by `evaluate_ll3` in
`LL3TransferTest.test_zz_ll3_pilot_export` inside the read-only gate mount (raw JSON stayed in
process memory and per-row JSON lines were emitted from the same report; the CLI equivalent is
`python -m lab.long_life --ll3 --split val --worlds 4 --seeds 0,1 --variants context,overwrite
--life-ticks 400 --phase-ticks 400 --out lab/runs/long-life3-val.json`). Manifest:
[long-life3-val-manifest.txt](../results/skill/long-life3-val-manifest.txt). Full gate: 647 lab
tests 643.6 s OK (skipped 1), 21 runtime, 206 training, 55 bench tests OK. Timings are from the
shared host, sequential in this container, and **not citable**.

### Per-world/seed rows (from JSON; life/tgt/distinct/exp/upd/pred/life_sol; rates = experienced /
yoked / fresh-zero / delta; CPU us total/mean; persistent/planning/state bytes)

| variant | w | s | life | tgt | dist | exp | upd | pred | life_sol | exp/yoke/zero/delta | cpu total/mean | pers/plan/state |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| context | 0 | 0 | 322 | 42 | 42 | 364 | 127 | 24457 | 0 | 0/0/0/0 | 1137560.9/2266.06 | 33769/175/115281 |
| context | 0 | 1 | 315 | 53 | 53 | 368 | 136 | 22375 | 0 | 0/0/0/0 | 891979.7/1854.43 | 34304/175/116907 |
| context | 1 | 0 | 317 | 62 | 62 | 379 | 168 | 22074 | 0 | 0/0/0/0 | 1035943.6/2097.05 | 36935/175/129097 |
| context | 1 | 1 | 296 | 60 | 60 | 356 | 161 | 21852 | 0 | 0/0/0/0 | 927142.2/1956.0 | 34994/175/123529 |
| context | 2 | 0 | 313 | 55 | 55 | 368 | 151 | 19825 | 3 | 1/1/0/0 | 869360.4/1834.09 | 34121/175/119397 |
| context | 2 | 1 | 316 | 53 | 51 | 369 | 155 | 20488 | 3 | 1/1/0/0 | 892563.6/1871.2 | 34613/175/120847 |
| context | 3 | 0 | 281 | 56 | 56 | 337 | 198 | 23559 | 2 | 0/0/0/0 | 1101426.5/2363.58 | 35645/175/129949 |
| context | 3 | 1 | 309 | 60 | 59 | 369 | 165 | 20483 | 3 | .5/.5/0/0 | 1004507.4/2160.23 | 35389/175/123853 |
| overwrite | 0 | 0 | 322 | 35 | 34 | 357 | 119 | 26791 | 0 | 0/0/0/0 | 1247578.0/2422.48 | 16224/175/54149 |
| overwrite | 0 | 1 | 315 | 35 | 34 | 350 | 116 | 28103 | 1 | 0/0/0/0 | 1168233.1/2268.41 | 16162/175/52953 |
| overwrite | 1 | 0 | 317 | 48 | 44 | 365 | 150 | 26678 | 0 | 0/0/0/0 | 1251793.0/2430.67 | 17635/175/59991 |
| overwrite | 1 | 1 | 296 | 37 | 37 | 333 | 138 | 29079 | 0 | 0/0/0/0 | 1096603.3/2145.99 | 17060/175/57334 |
| overwrite | 2 | 0 | 313 | 28 | 27 | 341 | 123 | 29163 | 0 | 0/0/0/0 | 1186940.7/2252.26 | 16418/175/55251 |
| overwrite | 2 | 1 | 316 | 36 | 34 | 352 | 136 | 28385 | 0 | 0/0/0/0 | 1214202.6/2317.18 | 16941/175/57487 |
| overwrite | 3 | 0 | 281 | 24 | 24 | 305 | 166 | 33764 | 0 | 0/0/0/0 | 1312928.0/2486.61 | 17973/175/62972 |
| overwrite | 3 | 1 | 309 | 29 | 29 | 338 | 135 | 31363 | 0 | 0/0/0/0 | 1389114.7/2630.9 | 16994/175/58148 |

Replays are 0 in every row; context memory log equals total experiences (contexts 2, observations
116-198), overwrite log 0 (contexts 1, observations 113-155). Context/overwrite target curve
experienced vs yoked fresh: both equal in every row; context reaches 1.0 in w2-s0/s1 (last
experience 55/53) and .5 in w3-s1 (60), otherwise 0; overwrite stays 0 throughout. Ceiling
(`privileged: true`, TrueRules) is 1.0 on all 4 worlds. Sequence hashes are recorded in the JSON
rows (16-row compact dump in the manifest/output).

### Probes per cause and selective update (medians over 8 rows/variant; per-row values in JSON)

| variant | old stored/wrong | new stored/wrong | removed / clean rate | active/ctx | path pred / active task | best path/task gap | no-plan / large budget | observed path cov / extra rate / lift |
|---|---|---|---|---|---|---|---|---|
| context | .3125/.6875 | 1.0/.027 | 85.5 / 0.0 | 0 / 2 | .90625 / 0 | 0 / 0 | 0 / 0 | .015625 / 1.0 / 1.0 |
| overwrite | .3125/.6875 | 1.0 / 0 | 76.5 / 0.0 | 0 / 1 | .265625 / 0 | 0 / 0 | 0 / 0 | 0 / 0 / 0 |

| variant | options before/after | invalid / relearn / kept | sel exp/upd/pairs | changed tasks | stale / stale-after / updated rate |
|---|---|---|---|---|---|
| context | 1 / 1 | 0 / 0 / 1 | 2 / 2 / 2 | 4 | 0 / 0 / 0 |
| overwrite | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 4 | 0 / 0 / 0 |

Per-row probe ranges: context path prediction .5-1.0, observed coverage 0-.09375, extra practice
rate 1.0 in all 8 rows, distribution lift 1.0 (5 rows) or 0 / .5 where already at ceiling/partial;
clean rate 0 in 5 rows, 1.0 in w2-s0/s1, .5 in w3-s1, matching active task rates (no lift);
access/task gaps 0 in every row. Overwrite path prediction .0625-.4375, extra practice 0 and lift
0 in every row; stale removal 60-107 entries, no clean-rate lift. Context selective rows: options
0 in 3 rows, 2 in 1 row, 3 in 3 rows, 1 in 1 row; invalidations 1 only in w3-s1; stale/updated
option planning rate 0 in every row. Overwrite selective options 0 except one row with 1 option
(invalidations 0, stale/updated 0).

**What the pilot shows and does not show.** There is **no demonstrated negative transfer**: in all
16 rows `experienced_rate == yoked_fresh_rate == fresh_zero_rate == 0`, so `transfer_delta = 0`
(<0.2); this is a **floor effect** on the 4 depth-8 held tasks (ceiling 1.0, yoked fresh also 0),
so it is inconclusive rather than evidence that prior life does not hurt. The negative-transfer
criterion is not met. **Because every arm is at 0, this pilot cannot establish the absence of
knowledge interference, bad context retrieval or planning problems either:** old A facts were
mostly wrong against target rules (.56-.81) and 60-118 stale entries were removed, but cleanup
never raised the 0 floor; contexts stayed 2 with 0 active/best gaps, and context active path
prediction was .5-1.0 (median .906) while no-plan and large-budget (256) rates also stayed at 0;
those zero gaps on a floored task are uninformative, not evidence against the causes. Only the
**distribution** intervention changed the floor (`extra_practice` 64 balanced target pairs lifted
0 -> 1.0 in 5/8 context rows; .5 in w3-s1; 0 where already 1.0), showing that at this difficulty
additional balanced experiences helped, not which cause explains negative transfer. Overwrite
(.06-.44 path prediction, no lifts) also remains unexplained/inconclusive on the floor.
**Selective update** from #158 is executed on the resident's model/experience and produces
invalidations/relearned only in one context row; stale vs updated option planning rate is 0 in
every row, so the `>=0.2` support criterion is **not met** on this floor (negative/inconclusive);
overwrite has no learned options (no solved target trajectories). Costs are reported separately
per row (experiences, updates, replays 0, CPU, persistent/planning/state bytes); full gate timings
are not citable. A caveat: existing `skill_options._verify_reachable` uses module `BITS=16`; to
reuse it unchanged for this 8-bit family the selective probe pads item tuples to 16 bits (both
constant tails), a coupling limitation, not a general 8-bit API.

## Research validity (after) (LL3 r1)

| # | Check against recorded Rows |
|---|---|
| 0-1 | New knowledge: one equal-experience yoked test on a structurally different composition target plus four cause probes shows a floor (0 vs 0 vs 0, ceiling 1.0); the floor leaves interference/retrieval/planning **inconclusive** (zero gaps cannot rule them out), only the extra-practice distribution intervention lifted 0 -> 1.0, and selective update is negative/inconclusive; limited to 4 `val` worlds x 2 seeds x 2 variants, 400-tick life, depth-4/8 composition tasks, no `test`/`train`. |
| 2-3 | Leakage/controls: residents saw items/goals/ops/results only; probes/cleanup/extra practice/ceiling/provenance were evaluator copies marked privileged; yoked fresh received identical observation sequence/count/order (`yoked_fresh_experiences==target_experiences`, delta 0 all rows); overwrite/context controls and true-rules ceiling 1.0 ran; no oracle in resident. |
| 4-5 | Difficulty/fairness: depth-8 held tasks are at floor for both fresh and experienced (yoked fresh and zero fresh 0), so negative-transfer comparison and cause attributions are inconclusive; ceiling saturated; same source life, task slices, action/tick limits and yoked stream; experiences/updates/replays/CPU/memory reported; gate timings not citable. |
| 6-7 | Held out: `val` only, 4 worlds, 2 seeds, held depth-8 composition tasks outside target life tasks, changed rule/tasks evaluator-only; per-world/seed rows and curves in JSON/output; differences <0.2 inconclusive; floor effect explicit. |
| 8 | Lifelong/cost: one uninterrupted resident/model through source life and target phase; options learned from own trajectories and updated through shared model/experience (with 16-bit padding caveat); experiences/updates/replays0/CPU/persistent/planning/state bytes reported separately. |
| 9 | Next smallest test (feedback r2): calibrate task difficulty on `train` so a fresh resident is neither at floor nor ceiling, then repeat diagnostics on `val` at calibrated difficulty with self-acquired main experiences and equal-budget delivered controls separating number, diversity and relevant coverage; no 100k/1M run. |

# LL3 r2: train calibration and equal-budget number/diversity/coverage controls

`val` screening, not citable; new section; the LL3 r1 results above are kept as recorded and their
interpretation is corrected above. Manifest:
[long-life3-val-manifest.txt](../results/skill/long-life3-val-manifest.txt) (appended r2 block).

## Design before run

Question: after calibrating held-task difficulty on `train` so a fresh resident is neither at floor
nor ceiling, does a long-lived resident show negative transfer on the composite task family when
its target experiences are self-acquired, and is any improvement explained by experience number,
experience diversity or coverage of relevant transitions under an identical experience budget?

**Calibration (registered before running).** Split `train`, worlds 0..3, seed 0, fresh `context`
resident (no source life) given the fixed `composition_practice(train, index, B=64)` target stream
of exactly 64 observations; evaluate frozen on 4 held tasks disjoint from the target life tasks at
each candidate depth D in registered order `(4, 5, 6, 7, 8)` generated by existing `tasks(...,
depth=D, env=composition_world)`. Criterion: select the first D in that order whose median fresh
held solved rate over the 4 train worlds lies in `[0.2, 0.8]` (at least 0.2 from both 0 and 1);
if none lies in the band, select the D whose median is closest to 0.5 and mark calibration false.
The selected depth and its train medians are recorded; no tuning on `val` or `test`.

**Main and controls (identical budget).** At the calibrated depth on `val`, worlds 0..3, seed 0,
variants context/overwrite, target experience budget B=64 for every arm:
- `main` (source `own`): one uninterrupted resident lives 400 ticks in the plain skill family A,
  then acts on the 4 composition-world target life tasks until it has self-acquired exactly 64
  target observations; probes and selective update run on its own state.
- `yoked` (diagnostic delivered control): fresh resident of the same model class receives the
  exact same 64 target observations, same count and order; isolates prior-life transfer.
- `diverse` (delivered diagnostic): fresh receives 64 distinct/wide `composition_practice` pairs
  (diversity high, relevant path coverage measured).
- `repeat` (delivered diagnostic): fresh receives 64 observations cycling 4 practice pairs (same
  budget, low diversity, low relevant coverage).
- `coverage` (delivered diagnostic, marked privileged): fresh receives 64 observations cycling the
  true shortest-path transitions of the held tasks (same budget, high relevant coverage).
- `fresh_zero` (source `none`): fresh with 0 target experiences.
All delivered arms are diagnostic controls only; the main resident never receives them. For every
arm record frozen held rate at half budget (32) and full budget (64), distinct target pairs,
observed coverage of held-path pairs, experiences, updates, replays (0), CPU and memory/state.

**Decision criteria (registered before running).** Differences `<0.2` inconclusive. Negative
transfer is claimed only if `main` final rate is below `yoked` by `>=0.2` on the median with
per-world spread reported. Number effect is tested by full-vs-half-budget gain within each arm's
identical stream; diversity by `diverse` vs `repeat` final rate at 64; relevant coverage by
`coverage` vs `diverse` final rate at 64. Four-cause probes are read only as far as calibration
gives non-floor/non-ceiling rates: cleanup lift `>=0.2` for interference, active-vs-best stored
gap `>=0.2` with facts in state for retrieval, path prediction `>=0.8` with large-budget/planning
gap `>=0.2` for planning, and coverage/extra-practice lift `>=0.2` for distribution. Selective
update remains supported only if updated options beat stale by `>=0.2` after one changed rule.
Decision: if negative transfer is supported, follow the probe-supported cause; if number,
diversity or coverage separates at `>=0.2`, choose that single target-experience factor for the
next I1 integration test; if no contrast reaches `0.2`, record negative/inconclusive and stop this
direction. No 100k/1M run: no question/decision depends on longer life before this calibrated
transfer comparison.

## Research validity (before) (LL3 r2)

| # | Answer |
|---|---|
| 0 | Value: removes the r1 floor by calibrating on `train` and separates number, diversity and relevant coverage at an identical 64-experience budget with self-acquired main and delivered diagnostic controls; worth one small pilot. |
| 1 | Claim: only this toy composition family, train calibration + 4 `val` worlds, 64 target experiences, 400-tick source life and the registered contrasts; not general intelligence, architecture ranking or `test`. |
| 2 | Leakage/controls: resident sees only items, goals, ops/results and reward; main actions are its own; delivered arms/coverage/probes/cleanup/ceiling are evaluator copies marked diagnostic/privileged; `test` and `train` refused by the `val` evaluator. |
| 3 | Controls: our current solution context as main, overwrite strong control, yoked exact-sequence fresh, diverse/repeat/coverage equal-budget delivered controls, fresh-zero floor, marked TrueRules ceiling; existing cleanup/context/planning probes. |
| 4 | Difficulty: calibration criterion fixed before run on train (`0.2 <= fresh median <= 0.8`); saturation or calibration failure reported; differences <0.2 inconclusive. |
| 5 | Fair comparison: identical `val` worlds/seed/task limits and identical 64 target experiences for all delivered controls and main; experiences/updates/replays/CPU/memory reported separately; timings non-citable. |
| 6 | Generalization: `val` held tasks disjoint from target life tasks, 4 worlds, world-parallel execution; changed rule evaluator-only; no `test`/`train` selection on val. |
| 7 | Outcomes: per-world/variant/arm rows, half/full rates, medians and ranges from JSON; failures/floor/ceiling explicit. |
| 8 | Lifelong/cost: one resident/model through source life and self-acquired target budget; controls share budget but not memory; options reuse existing selective update; costs separate. |
| 9 | Next smallest test only if a registered contrast reaches `>=0.2`: test the winning single factor/fix; otherwise record negative and stop; no 100k/1M. |

### Calibration revision r2b (registered before rerun, train only)

The first registered depth calibration (depths 4/5/6/7/8 at budget 64 over four `train` worlds)
returned train medians 1.0 at every depth (`calibrated=false`; world 0 was 0/.25 while worlds 1-3
were 1.0), so it did not satisfy the fresh-not-floor/not-ceiling criterion and is recorded as a
failed calibration attempt, not used for claims. Before rerunning we register a revised calibration
on `train` only: 8 train worlds 0..7, seed 0, fixed structurally different target held set =
`composition_tasks(train, index, depth=8, count=4)` (both gadgets), fresh `context` resident
with no source life observed from `composition_practice(train, index, B)` for candidate target
experience budgets B in registered order `(8, 16, 24, 32, 48, 64)`; criterion: select the first B
whose median fresh held solved rate over the 8 train worlds lies in `[0.2, 0.8]`; if none, select
closest to 0.5 and record `calibrated=false`. Target life tasks are `composition_open_tasks(depth=6,
count=4)` (two-gadget open starts disjoint from both target held depth-8 starts and the depth-8
composition tasks). The selected B becomes the identical target experience budget for main and all
controls on `val` (4 worlds, seed 0, context/overwrite); all other main/control/probe/decision
rules and `>=0.2` thresholds above stay unchanged. No `val` or `test` data is used for calibration.

**Median implementation correction before rerun.** The first r2b calibration execution used the
repository `_median` helper, which returns the upper middle element for even sample counts; with 8
train worlds this reported 1.0 for B=64 although 5/8 worlds solved the held set (overall 0.625,
standard median 0.5). Since the registered criterion says median without the upper-median
convention, the calibration only is corrected to the standard median (average of the two middle
values for even N); thresholds, budget order, split, held set and fresh stream are unchanged. The
failed/upper-median run is recorded in the manifest, and the corrected calibration is rerun before
the `val` diagnostics.

**Calibration statistic revision r2c (registered before rerun).** The standard-median r2b run also
failed on train: per-world held outcomes are binary (3 train worlds 0.0, 5 worlds 1.0), so the
median is 1.0 even though 5/8 worlds solve (overall 0.625), and the fallback selected B=8 where all
worlds are 0.0. Before the next rerun we fix the calibration statistic to the unweighted **mean**
fresh held rate over the 8 train worlds (equivalent to the overall solved fraction over world-task
cells), same budgets `(8,16,24,32,48,64)`, same train split/worlds/seed/stream/held set and same
`[0.2, 0.8]` band; select first B whose mean lies in the band, else closest to 0.5 and
`calibrated=false`. No `val` or `test` data enters this selection; thresholds, controls and `val`
diagnostics are unchanged. Previous failed calibration attempts and the B=8 floor run are recorded
as failed calibration attempts, not used for claims.

## Results on `val` (LL3 r2, calibrated budget B=48, depth 8)

Run 2026-12-16 in the full gate container (`timeout 900 bash .task/test.sh`): base commit `728321e`
(r1 wip commit) with r2 worktree uncommitted (`dirty: yes`; do-not-commit instruction), image
`python:3.13.18-slim`, `val` only; worlds 0..3, seed 0; variants context/overwrite; calibration
train worlds 0..7 seed 0; 48 target experiences for every arm; world-parallel `jobs=4` inside test.
Train calibration means fresh held-depth-8 solved rate: B 8/16/24/32/48/64 = 0/0/0/.125/.375/.625;
selected B=48 (`calibrated=true`); per-world train B=48 rates: 0,0,1,0,1,0,1,0 (3/8 worlds; binary).
Full gate: 648 lab tests 627.96 s OK (skipped 1), 21 runtime, 206 training 81.6 s, 55 bench OK;
timings are shared-container, not citable. Manifest with per-row JSONs (r1 + r2 attempts):
[long-life3-val-manifest.txt](../results/skill/long-life3-val-manifest.txt).

### Per-world rows (val, seed 0, B=48; all 48 rows compact from JSON)

`exp/upd` = total/updates; `half/final` = frozen held rate at 32/48 target experiences; `distinct`
= distinct target pairs; `cov` = observed held-path coverage; CPU total us; persistent/state bytes;
replays 0 all rows; main has life 281-322 experiences plus target 48 (overwrite all 48 target too);
controls have exactly 48 target experiences; coverage arm privileged (true held path pairs).

| variant | w | arm | exp/upd | half/final | distinct | cov | cpu_us | pers/state |
|---|---|---|---|---|---|---|---|---|
| context | 0 | main | 370/131 | 0/0 | 44 | .125 | 653874 | 34829/118284 |
| context | 0 | yoked | 48/44 | 0/0 | 44 | .125 | 52372 | 10584/10584 |
| context | 0 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 7839/7839 |
| context | 0 | diverse | 48/48 | 0/1 | 48 | .03125 | 47171 | 11174/11174 |
| context | 0 | repeat | 48/4 | 0/0 | 4 | 0 | 7441 | 8751/8751 |
| context | 0 | coverage | 48/32 | 0/0 | 32 | 1 | 77411 | 10990/10990 |
| context | 1 | main | 365/148 | 0/0 | 39 | .09375 | 1230732 | 33918/118647 |
| context | 1 | yoked | 48/39 | 0/0 | 39 | .09375 | 84821 | 10331/10331 |
| context | 1 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 7839/7839 |
| context | 1 | diverse | 48/48 | 0/1 | 48 | 0 | 57710 | 11157/11157 |
| context | 1 | repeat | 48/4 | 0/0 | 4 | 0 | 14953 | 8751/8751 |
| context | 1 | coverage | 48/32 | 0/0 | 32 | 1 | 135114 | 10990/10990 |
| context | 2 | main | 361/144 | 0/0 | 48 | .09375 | 1092909 | 32977/115702 |
| context | 2 | yoked | 48/48 | 0/0 | 48 | .09375 | 61453 | 10647/10647 |
| context | 2 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 7839/7839 |
| context | 2 | diverse | 48/48 | 0/0 | 48 | .03125 | 47537 | 11157/11157 |
| context | 2 | repeat | 48/4 | 0/0 | 4 | 0 | 15856 | 8955/8955 |
| context | 2 | coverage | 48/32 | 0/0 | 32 | 1 | 141028 | 10990/10990 |
| context | 3 | main | 329/185 | 0/0 | 43 | .09375 | 1421632 | 35095/126991 |
| context | 3 | yoked | 48/43 | 0/0 | 43 | .09375 | 133587 | 10479/10479 |
| context | 3 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 7839/7839 |
| context | 3 | diverse | 48/48 | 0/1 | 48 | .03125 | 66374 | 11191/11191 |
| context | 3 | repeat | 48/4 | 0/0 | 4 | 0 | 14993 | 8751/8751 |
| context | 3 | coverage | 48/32 | 0/0 | 32 | 1 | 157350 | 10990/10990 |
| overwrite | 0 | main | 370/126 | 0/0 | 41 | .125 | 651046 | 16325/54496 |
| overwrite | 0 | yoked | 48/41 | 0/0 | 41 | .125 | 42684 | 6000/6000 |
| overwrite | 0 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 3979/3979 |
| overwrite | 0 | diverse | 48/48 | 0/1 | 48 | .03125 | 44893 | 6540/6540 |
| overwrite | 0 | repeat | 48/4 | 0/0 | 4 | 0 | 5493 | 4194/4194 |
| overwrite | 0 | coverage | 48/32 | 0/0 | 32 | 1 | 75002 | 6180/6180 |
| overwrite | 1 | main | 365/147 | 0/0 | 41 | .09375 | 748624 | 17098/58488 |
| overwrite | 1 | yoked | 48/41 | 0/0 | 41 | .09375 | 26833 | 5847/5847 |
| overwrite | 1 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 3979/3979 |
| overwrite | 1 | diverse | 48/48 | 0/1 | 48 | .03125 | 26290 | 6523/6523 |
| overwrite | 1 | repeat | 48/4 | 0/0 | 4 | 0 | 5787 | 4194/4194 |
| overwrite | 1 | coverage | 48/32 | 0/0 | 32 | 1 | 66362 | 6180/6180 |
| overwrite | 2 | main | 361/122 | 0/0 | 27 | .0625 | 1008414 | 16213/53752 |
| overwrite | 2 | yoked | 48/27 | 0/0 | 27 | .0625 | 19208 | 5434/5434 |
| overwrite | 2 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 3979/3979 |
| overwrite | 2 | diverse | 48/48 | 0/0 | 48 | .03125 | 22170 | 6523/6523 |
| overwrite | 2 | repeat | 48/4 | 0/0 | 4 | 0 | 6416 | 4211/4211 |
| overwrite | 2 | coverage | 48/32 | 0/0 | 32 | 1 | 71588 | 6180/6180 |
| overwrite | 3 | main | 329/176 | 0/0 | 34 | .0625 | 1116099 | 18816/66674 |
| overwrite | 3 | yoked | 48/34 | 0/0 | 34 | .0625 | 45761 | 5662/5662 |
| overwrite | 3 | fresh_zero | 0/0 | -/0 | 0 | 0 | 0 | 3979/3979 |
| overwrite | 3 | diverse | 48/48 | 0/1 | 48 | .0625 | 31457 | 6557/6557 |
| overwrite | 3 | repeat | 48/4 | 0/0 | 4 | 0 | 5791 | 4194/4194 |
| overwrite | 3 | coverage | 48/32 | 0/0 | 32 | 1 | 76867 | 6180/6180 |

### Main probes and summary (medians over 4 worlds; per-row values in JSON/manifest)

Main probes: context facts_old stored/wrong .3125/.6875, facts_new 1.0/.0355, removed 86.5,
clean_rate 0, active_rate 0, contexts 2, path_prediction .6875, access/task gaps 0, no_plan 0,
large_budget 0, observed/stored path coverage .09375, extra_practice_rate 1.0, distribution_lift
1.0; selective options_before/after 0 (no solved target trajectories), invalidations/kept 0,
stale/updated rates null/0. Overwrite: facts_old .3125/.6875, facts_new 1.0/0, removed 84,
clean 0, active 0, contexts 1, path_prediction .21875, access/task gaps 0, no_plan/large_budget 0,
observed/stored coverage .078125, extra 0/lift 0; selective options 0. Marked TrueRules ceilings
1.0 on all 4 worlds. Median summaries: context main exp 363, upd 146, final 0, coverage .09375,
CPU 1.162 s, persistent 34.4 kB/planning 175 B/state 118.5 kB; yoked CPU 73.1 ms/10.5 kB; diverse
final 1.0, gain 1.0, distinct 48, cov .03125; repeat distinct 4/upd 4/final 0; coverage distinct
32/cov 1/final 0. Overwrite main exp 363, upd 136.5, final 0, cov .078125, CPU .879 s, persistent
16.7 kB/state 56.5 kB; yoked 34.8 ms; diverse final 1.0, gain 1.0; repeat/coverage final 0.

### What r2 shows and does not show (calibration limits)

- **Calibration was on train and binary per world:** train mean fresh rate .375 at B=48 lies in
  `[0.2,0.8]`, but 3/8 train worlds solve all held tasks and 5/8 solve none; on `val` fresh
  diverse is 1.0 in 3/4 worlds (0 in w2 context / w2 overwrite), i.e. per-world ceiling or floor
  persists. This is reported as a calibration limitation; no `val`/`test` tuning was done.
- **Main and yoked remain at floor (0) in all rows**, so negative transfer is still inconclusive:
  `main - yoked = 0` (<0.2) at a floor, not evidence that prior life has no effect. Likewise the
  zero cleanup/retrieval/planning gaps of main at 0 cannot establish absence of knowledge
  interference, bad context retrieval or planning problems; probes are only lower-bound
  observations on a floored self-acquired main arm (its path prediction .69/.22 context/overwrite,
  old facts wrong .69, stale removal ~86 without clean-rate lift, extra balanced practice lifts
  context 0 -> 1.0). Main acquired exactly 48 own target observations (self-acquired main; all
  delivered controls had identical 48), but solved 0 target life tasks so selective update had no
  options to update (negative/unexercised).
- **Number vs diversity vs relevant coverage (identical 48 budget):** `diverse` reaches 1.0 in
  3/4 worlds for both variants (median 1.0, gain 0->1 from half budget 24 to 48, half all 0);
  `repeat` (4 repeated pairs) is 0 in all worlds (distinct 4, updates 4); `coverage` (32 true
  held-path pairs repeated to 48, coverage 1.0) is 0 in all worlds. Thus at identical 48 budget,
  **diversity** is supported (`diverse - repeat = 1.0 >= 0.2`) and **number** is supported within
  the diverse stream (24 -> 48 gain 1.0; 0 experiences fresh-zero 0); **relevant path coverage
  alone is not sufficient** (coverage 0 vs diverse 1.0, difference -1.0, while diverse observed
  held-path coverage is only .03125 and still solves). These contrasts are on the fresh model
  class, not a prior-life negative-transfer proof; per-world spread 0/1 is explicit.
- **Costs:** all rows report experiences/updates/replays(0)/CPU/persistent/planning/state bytes;
  main CPU ~0.65-1.42 s per 400-tick life+48 target experiences, controls 6-157 ms; timings in
  shared gate container not citable.

## Research validity (after) (LL3 r2)

| # | Check against recorded Rows |
|---|---|
| 0-1 | Train-calibrated B=48 gave fresh train mean .375 (in band) but binary worlds; on `val` fresh diverse 1.0 (3/4) / 0 (1/4), main/yoked 0 floor. Supports diversity and number of experiences for fresh controls at identical B=48, not negative transfer or absence of interference/retrieval/planning; limited to 4 `val` worlds, seed 0, context/overwrite, depth-8 held tasks, no `test`. |
| 2-3 | Leakage/controls: main self-acquired its 48 target observations; delivered controls all received exactly 48, yoked exact sequence/count/order; coverage control marked privileged (true held paths); probes/cleanup/ceiling privileged copies; no oracle in resident; `test`/train refused by val evaluator, calibration train-only. |
| 4-5 | Difficulty/fairness: train calibration revision documented (upper median and standard median failures; mean accepted B=48); fresh per-world binary remains a limitation; identical experience budget 48 across main/controls; experiences/updates/replays/CPU/memory separate; gate timings not citable. |
| 6-8 | Held-out depth-8 composition tasks disjoint from open-depth-6 life tasks; val worlds0..3 seed0 rows, train calibration rows; floor/ceiling explicit; one resident/model for main through life+self-acquired budget, options reuse attempted but no solved trajectories; costs reported apart. |
| 9 | Next smallest test: replace all-or-nothing depth-8 held set with a graded task mix where fresh diverse is strictly between 0 and 1 in every train world (register before run), then repeat the same B comparison; keep main/yoked/coverage/repeat probes; no 100k/1M run. |
