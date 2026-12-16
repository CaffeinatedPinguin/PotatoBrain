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
| hard `after_life` tasks 0/16/32/64/96 | 0/0/0/0/0 | 0/0/0/.25/.625 | 0/0/0/0/0 | overwrite/latent blocked on hard tasks; context partially reaches ceiling in 3/8 worlds |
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
