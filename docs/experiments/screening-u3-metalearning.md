# U3 screening: a pre-life prior over rule structure (mechanics screen)

`val` mechanics screen, not citable; it draws no decision about an innate-training budget.
Run 2026-12-14, commit `local` (uncommitted), dirty, image `python:3.13.18-slim` (Python 3.13.18);
screening about 58 s process CPU and 36,012 KiB peak RSS inside the full gate (about 133 s wall).
Raw JSON stays in git-ignored `lab/runs/u3-val.json`; command in
[the manifest](../results/skill/u3-val-manifest.txt).

## Design

`lab.skill_prior` keeps the S0 8-bit items and one-target-per-bit rules and adds hidden regularity:
in `regular` worlds `keep` of 8 rules read `condition == target + 1 (mod 8)`, the rest a random
other bit; `shifted` uses `target - 1`; `uniform` is the unchanged S0 world. Train worlds use
`KEEP_TRAIN=6`, val worlds the held-out `KEEP_LIFE=4`. The prior learner has no hand-coded offset
feature: it counts all ordered `(condition, target)` bit pairs (64 counts) and values from `train`
worlds only (528 bytes; no rule, item or world). `learn_prior("train", 64, family)` reads 64
disjoint train worlds (512 rules) per source; pre-life CPU is separate from life. Agents: `prior`
(own-family prior), `no_prior` (same `PriorAgent`, flat prior), `wrong_prior` (strong wrong-offset:
regular takes the shifted prior, shifted/uniform the regular prior), `history` (`HistoryAgent`,
best same-history control), `random` (`RandomAgent`) and `oracle` (`IdealAgent`, marked ceiling).

Life uses one shared 256-observation practice stream per world, then the per-world task protocol at
verified depths 2, 4 and 8 (`skill_tasks.tasks` with `env`, 2 tasks per depth, `_run_tasks(learn=True)`:
the same agent keeps observing and learning during the test, at most `2*depth` applications per
task; test observations are counted separately). Prediction uses 128 seeded held-out pairs
(16 items outside `practice_items` x 8 operations). Pre-fixed before the run: prediction threshold
0.9, checked after every experience until reached and at checkpoints
`0, 8, 16, 32, 64, 128, 256` (unreached charged `max+1`); experience effect criterion `median
paired per-world relative reduction >= 0.25` and `prior strictly shorter in >= 0.75 worlds`; 0.2
applies only to normalized task score `(agent - random) / (history - random)`, reported where
`history - random >= 0.2`. Worlds are the sampling unit (16 worlds, seed 0); seeds are averaged per
world before pairing, so paired `n` equals the number of worlds, with spread min/median/max.
Counters: experiences, updates (changed candidate sets), removed candidates,
updates-to-threshold, candidates (896->8), life and pre-life CPU/bytes, test observations; there is
no replay pass, so replays are not claimed as a metric.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Mechanics question: does a generic structural prior change held-out prediction and depth 2/4/8 tasks with learning during the test on new val worlds, vanish without regularity, and what do wrong priors cost? 16 worlds x 3 families cost about 58 s CPU. Supports only this mechanics screen on one family (held-out KEEP=4); not an innate-training budget decision, a general prior, task skill, `test`, or architecture ranking. |
| 2 | Prior stores only aggregate ordered-pair/value counts from `train`; no val/test rule, item or world is read. Agents see observations only; oracle is explicit and marked; flat prior and uniform family expose prior-only gain. |
| 3 | Controls: no_prior (same learner), uniform family (no regularity), strong wrong-offset prior (wrong_prior), matching shifted prior, HistoryAgent, RandomAgent and marked oracle. |
| 4-5 | End accuracy and task rates are expected ceilings; discriminating measures are early curves, experiences-to-threshold and the pre-fixed experience criterion, not the 0.2 score rule. Same worlds, stream, probes, tasks, checkpoints and seed; pre-life CPU/bytes, life experiences/updates/CPU, task CPU are reported separately. |
| 6-7 | Held out: new val worlds, probe items outside practice, unseen KEEP_LIFE=4, second `shifted` family; one relation type, `val` only, never `test`. Worlds are the sampling unit (16 worlds, seed 0); per-world rows and paired spreads min/median/max are in the JSON; no timeouts. |
| 8-9 | No residents or resets; prior is 528 bytes of counts, memory 896->8 candidates; pre-life break-even and 30 CPU-min budget share are reported honestly. Next: vary KEEP/relation, mix families and use a non-saturated task family; no budget decision is justified here. |

## Results on `val` (16 worlds; medians unless noted; world seed 0)

All predictive agents reach 0.9 and end at accuracy 1.000; checkpoints 64/128/256 are 1.000.
`exp` is experiences to 0.9 (world range), `upd/thr` is updates / updates-to-threshold, `rem/cand`
is removed candidates / candidates at end, `CPU` is median life observe CPU per 256-experience
row (µs under gate load), `task/norm` is depth 2/4/8 combined task rate / normalized task score.

| family | agent | exp (range) | @0 | @8 | @16 | @32 | upd/thr | rem/cand | CPU | task/norm |
|---|---|---|---|---|---|---|---|---|---|---|
| regular | prior | 34 (21-60) | .297 | .543 | .668 | .883 | 33.5/28.5 | 888/8 | 724.0 | 1.0/1.0 |
| regular | no_prior | 37 (26-49) | .293 | .477 | .602 | .832 | 33.5/30.0 | 888/8 | 684.5 | 1.0/1.0 |
| regular | wrong_prior | 38 (23-61) | .285 | .418 | .504 | .828 | 33.5/31.0 | 888/8 | 682.8 | 1.0/1.0 |
| regular | history | 44.5 (36-61) | .000 | .008 | .121 | .648 | 33.0/31.5 | 888/8 | 4284.8 | 1.0/1.0 |
| uniform | prior | 37.5 (31-61) | .289 | .383 | .570 | .840 | 33.0/31.0 | 888/8 | 698.1 | 1.0/1.0 |
| uniform | no_prior | 35 (31-60) | .289 | .414 | .594 | .855 | 33.0/30.0 | 888/8 | 711.1 | 1.0/1.0 |
| uniform | wrong_prior | 40.5 (30-57) | .246 | .430 | .523 | .848 | 33.0/30.0 | 888/8 | 694.9 | 1.0/1.0 |
| uniform | history | 40.5 (32-61) | .000 | .000 | .137 | .723 | 33.0/32.0 | 888/8 | 4132.6 | 1.0/1.0 |
| shifted | prior | 35.5 (18-52) | .289 | .520 | .715 | .867 | 33.5/28.5 | 888/8 | 680.4 | 1.0/1.0 |
| shifted | no_prior | 42 (27-54) | .270 | .395 | .539 | .824 | 33.5/30.5 | 888/8 | 681.0 | 1.0/1.0 |
| shifted | wrong_prior | 42.5 (27-60) | .309 | .445 | .555 | .848 | 33.5/30.5 | 888/8 | 676.4 | 1.0/1.0 |
| shifted | history | 46 (30-58) | .000 | .008 | .152 | .684 | 33.5/32.0 | 888/8 | 4274.1 | 1.0/1.0 |

`oracle`: exp 0, accuracy 1.0 at all checkpoints, removed/candidates 0/0, life CPU 243.8/239.2/
237.5 µs, task 1.0/norm 1.0, test observations 28; `random`: no prediction row, removed/candidates
0/0, life CPU 182.3/178.7/179.4 µs, task 0.0/norm 0.0, test observations 56. Depth 2, 4 and 8
rates are all 1.0 for prior, no_prior, wrong_prior, history and oracle (with learning during the
test; test observations median 28), and 0.0 for random: the task protocol is saturated and does
not separate them (history-random gap 1.000 gives norm 1.0 for every predictive agent).

Pre-life (separate): 64 train worlds, 512 rules, 528 bytes each; regular 1,695.8 µs CPU, top pairs
(5->4:52, 7->6:52, 3->2:51, 1->0:50, 4->3:48), values [265,247]; uniform 1,737.0 µs, top count 15,
values [255,257]; shifted 1,663.3 µs, top pairs (3->4:51, 2->3:50, 5->6:49, 0->1:48, 4->5:47),
values [252,260]. Pre-life is about 2.5x one full 256-experience life observe (680-724 µs rows
above), not cheaper. Against 30 CPU-min (~1.8e9 µs): fraction ~9.4e-7, about 1.06 million pre-life
runs fit.

Paired per-world spread (16 worlds; seeds averaged per world; n=16; median [min, max], shorter
share, acc@16 diff, CPU saved):
- regular prior vs no_prior: .074 [-.765, .447], share .563; .059 [-.156, .211]; -23.3 µs
  (prior not cheaper; break-even none). regular wrong_prior: .000 [-.769, .395], share .313;
  -.105 [-.344, .078]. uniform prior: -.015 [-.556, .316], share .313; .008 [-.305, .219];
  -23.4 µs, break-even none. uniform wrong_prior (vs no_prior): .000 [-.556, .139], share .250;
  -.047 [-.273, .141]. shifted prior: .126 [-.529, .600], share .750; .172 [.016, .320];
  +2.3 µs, break-even 724 lives. shifted wrong_prior: .000 [-.529, .225], share .438;
  .023 [-.195, .156]. Task-rate difference is 0.0 in every paired cell (task saturation). No
  family is material by the pre-fixed experience criterion (all reductions < .25; shares < .75,
  except shifted exactly .750 with median .126 < .25).

## What it shows and what it does not

- **Mechanics screen, no budget decision.** The generic pair prior has no hand-coded offset feature
  and is tested on unseen KEEP=4. On regular worlds the direction is weak and not material: median
  reduction .074, 34 vs 37 experiences, acc@16 .668 vs .602 (raw .066), paired spread crosses zero.
  Uniform gain vanishes (prior slightly worse, -.015, share .313). Matching shifted prior is
  directionally better (35.5 vs 42, acc@16 .715 vs .539) but below the pre-fixed criterion.
- **Bad priors.** Paired median experience effect is exactly .000 for the strong wrong-offset
  prior on regular (range [-.769, .395], share .313) and .000 for shifted wrong_prior (range
  [-.529, .225], share .438); marginal medians 38 vs 37 and 42.5 vs 42 are context only, not the
  paired effect. Paired acc@16 differences are -.105 [-.344, .078] (regular) and .023 [-.195, .156]
  (shifted); uniform is .000 [-.556, .139] with acc@16 -.047 [-.273, .141] (marginal 40.5 vs 35):
  cost is not established.
- **Task level.** Depth 2, 4 and 8 tasks with learning during the test are solved 1.0 by prior,
  no_prior, wrong_prior, history and oracle, 0.0 by random: saturated, norm 1.0/0.0, no
  separation; end accuracy is 1.000 by 64. Only early curves/experiences differ, failing the
  pre-fixed criterion. Not shown: a mechanism, general intelligence, `test`, task-skill
  differences, other KEEP/offsets or mixed families.
- **Decision.** No decision about an innate-training budget; pre-life CPU is tiny against the 30
  CPU-min budget but not cheaper than a life stream, break-even only for shifted (724 lives).
  Next: vary KEEP/relation and add a non-saturated task family before any budget conclusion.

## Research validity (after)

0-2 hold: prior holds only train pair/value counts; agents see observations; oracle is marked.
3-5: controls share worlds, stream, probes and tasks; pre-life CPU/bytes are separate from life
experiences, updates (changed candidate sets), updates-to-threshold, removed candidates and CPU;
no replay pass exists. 6-9: new val worlds, held-out items, unseen KEEP=4, second shifted family;
paired world spreads average seeds so n=worlds; depth 2/4/8 tasks and end accuracy are saturated;
no family meets the pre-fixed criterion; break-even is reported honestly.
