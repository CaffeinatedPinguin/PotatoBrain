# Long-life memory limits, eviction, degradation and restore (MEM2)

Status: `val` pilot on a dirty worktree (the worker does not commit); not final proof and
timings are non-citable. New module `lab/mem_growth2.py` reuses `lab/mem_growth.py` (its
validation extended backward-compatibly to lengths up to 128), tests
`lab/tests/test_mem_growth2.py`, manifest
[mem-growth2-manifest.txt](../results/mem-growth2-manifest.txt). No resident algorithm,
shared runtime or existing result was changed.

## Design

Question: in one uninterrupted long life (64 stage cycles rather than MEM1's 16x) of the
same I1e residents, are the existing capacity limits actually reached and what happens
after exhaustion? Specifically: the 4 latent-cause context limit, the finite exact-pair
table limit (256 items x 8 operations = 2048 pairs per cause, 8192 total), the eviction
policy (what is discarded, in which order), task effectiveness and retention degradation
(measured on tasks, not only sizes), stabilization of memory and CPU in late life, and
restore correctness of the long life (save/restore snapshot with state hash and action
hash). Organism structures are reported separately from harness/benchmark bookkeeping
(`resident.stages`), and the benchmark is excluded from organism size.

Difference from existing files: `docs/experiments/mem-growth.md` (MEM1) measured
1x/4x/16x growth of `minimal`, `current` and `ceiling`, reporting per-structure entries
and slopes but not eviction events/order, task degradation per cycle, late-life
stabilization or state/action-hash restore checks; it noted the 4-cause capacity was
reached in cyclic/variable regimes by 16x but left capacity exhaustion and 64x as a
follow-up. This module reuses MEM1's `perf_life._I1DRunner` cycles,
`mem_growth._checkpoint/_slopes/_structures` and `i1_life._i1e_resident` builders rather
than duplicating them.

Literature actually read (abstract pages only, 2026-12-17; no full text fetched):
- G. I. Parisi, R. Kemker, J. L. Part, C. Kanan, S. Wermter, "Continual Lifelong
  Learning with Neural Networks: A Review", arXiv:1802.07569v4,
  https://arxiv.org/abs/1802.07569. Abstract: continual acquisition from non-stationary
  distributions "generally leads to catastrophic forgetting or interference"; it reviews
  "structural plasticity, memory replay" and related mechanisms. Motivation: when a
  capacity-limited memory discards knowledge, measure both forgetting/interference and
  whether what remains is still useful on tasks.
- M. De Lange et al., "A continual learning survey: Defying forgetting in classification
  tasks", arXiv:1909.08383v3, https://arxiv.org/abs/1909.08383. Abstract: the survey
  examines the "stability-plasticity trade-off", "the influence of model capacity" and
  compares methods in terms of "required memory, computation time, and storage". It
  motivates reporting capacity, eviction/retention, task effectiveness and separate
  memory/compute costs; our resident is not a classification network, so this is
  motivation only.
- A. Chaudhry et al., "On Tiny Episodic Memories in Continual Learning",
  arXiv:1902.10486v4, https://arxiv.org/abs/1902.10486. Abstract: a "very small episodic
  memory" storing few past examples and replaying them can outperform designed continual
  learning approaches; repetitive training on tiny memories "does not harm
  generalization". Motivation: a bounded memory can be useful, so boundedness alone is not
  a defect; capacity exhaustion must be judged by task retention/degradation.

Single simplest mechanism: none added. The existing I1e `minimal` resident (shared
`LatentModel` with capacity 4, `GapVoiAcquirer`, `LearnedVoiAgent`) is the organism under
test; its existing `LatentCauseAgent._append_cause` evicts the minimum `(last, index)`
non-active cause, an LRU policy, and no resident code is modified. The existing `current`
(`TrackedContext` + `LearnedVoiAgent`, no context cap) is the strong control; the existing
marked privileged true-rules `ceiling` (`I0Agent(TrueRules)` + `PrivilegedVoiAgent`) is a
task ceiling/fixed-knowledge floor and never an agent candidate. Its true-rules env is
rebound to each cycle's base world evaluator-only, as in MEM1.

Life schedule: one cycle is one existing I1e/I1d stage life through
`perf_life._I1DRunner.run` on one persistent `Resident` without reset; only the base world
index changes. The registered successful run uses the `variable` regime (a new world
index every cycle, the strongest context-exhaustion schedule) with minimal worlds 0-1 and
current/ceiling world 0; `stable` and `cyclic` were omitted by cost decision. Long-life
checkpoints are cycles 1, 4, 16, 64, with inner trace measurements every cycle (and full
probe checkpoints at 32 and 48 for tail slopes). One restore check per length checkpoint
saves the full resident by pickle, restores it, compares a deterministic canonical state
hash and a deterministic action hash (probe predictions, one deterministic VOI action and
one task rollout on copies, never changing the resident), plus the existing `perf_life`
save/restore `restore_ok`.

Measurements separated per checkpoint/trace:
- Organism vs benchmark: `organism_state_bytes` is the resident pickle with
  `resident.stages` temporarily excluded; `benchmark_state_bytes` is the difference
  (harness `stage_log` bookkeeping), reported separately and never counted in organism
  size. Existing MEM1 fields (`state_bytes`, `persistent_bytes`, `planning_bytes`,
  `contexts`, `log`, `model_entries`, `model_pending`, `cache`, `plan_entries`,
  `stage_log`, experiences/delivered/own/updates/replays/predictions, RSS, Python object
  size, CPU and prediction probe) are kept.
- Capacity/eviction: per-cause detail (cid, weight, last, version, pair count),
  `cause_capacity`, `context_limit_reached`, `max_cause_pairs`, `rule_limit_reached`,
  cumulative evictions, and an evaluate-only temporary observer on
  `LatentCauseAgent._append_cause` recording each evicted cause's cid, index, weight,
  last touch, version, pair count, age at eviction, active cause, created cids and whether
  it was the expected minimum `(last, index)` among non-active causes. The observer is
  detached before every checkpoint/save and is not part of the organism.
- Task degradation/retention: per-cycle task diagnostics from existing stages:
  `knowledge_accuracy` (stage1 held-out pairs), `stage2_solved_rate`,
  `stage3_success`, stage4 C `success`, `stage5_unchanged`/`stage5_changed`
  (retention under partial rule change), `stage6_after`/`stage6_fresh` (new detour vs
  fresh). Early median cycles <=4 vs late median last 4; delta <= -0.2 degraded, >= 0.2
  improved, otherwise inconclusive (0.2 rule).
- Stabilization: per metric, first half (cycles <= cycles//2) vs tail half (cycles >
  cycles//2) OLS slope per 1000 experiences over all cycle trace points; tail slope <= 0
  -> `stabilized`, positive tail with tail/early ratio < 0.5 -> `slowing`, else
  `not_stabilized`. Timings on the shared host are non-citable.

Registered before the successful run (val only, never `test`; seed 0; regime variable;
variants minimal, current, ceiling; lengths 1,4,16,64; jobs 2; minimal worlds 0-1,
current/ceiling world 0 only due compute budget): cost decision after an earlier 8-row
cyclic+variable attempt exceeded the 900 s fast gate: the pilot was reduced to variable
only and controls on world 0 before this run; thresholds/rules did not change. 64x chosen;
128x skipped by cost decision because doubling would repeat 1024 stage cycles over the
gate budget; no full matrix extension without a new written question.
- Decisions changed by results (registered): (1) if minimal reaches the 4-cause cap and
  evicts, the observer checks whether every eviction is the minimum `(last, index)`
  non-active cause; a deviation opens a policy bug follow-up, matching policy confirms
  existing LRU eviction; (2) if the per-cause pair table reaches 2048 or total reaches
  8192, record saturation; if not, state the finite table limit was not reached at 64x
  and add no mechanism; (3) claim task degradation only at delta <= -0.2 with per-world
  spread; within 0.2 call inconclusive; (4) claim stabilization of organism memory/state
  only if tail slope <= 0 (or slowing ratio < 0.5 with positive tail); positive tail
  without slowing flags continued growth for a follow-up; CPU/tick uses the same rule
  but timings are non-citable; (5) if benchmark bytes grow while organism bytes stabilize,
  report the linear benchmark separately and do not count it as organism; (6) ceiling
  task rates must be ~1.0 with 0 updates and 0 learned structures, otherwise fix the
  control; current log/contexts must grow, otherwise measurement is invalid until
  diagnosed; (7) any restore state/action hash mismatch is a bug to diagnose before
  interpreting results.
- Differences < 0.2 are inconclusive for task rates; memory slopes/bytes are not compared
  with the 0.2 capability threshold. No oracle or privileged field reaches `minimal` or
  `current`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: determines whether the existing default resident's capacity limits (4 contexts, 2048-pair finite table) are actually reached at 64x, what existing eviction drops and in what order, whether task effectiveness/retention degrade on tasks after exhaustion, whether memory/CPU stabilize and whether long-life save/restore hashes match. Cheap bounded pilot (4 rows, 256 stage cycles), no new mechanism and no tuning. |
| 1 | Claim and limits: supports statements only for the I1e `minimal`/`current` residents in the toy I1 world family, `val` worlds 0-1 (controls world 0), seed 0, variable regime, 64 cycles (about 54k cumulative ticks per minimal resident), the registered operational thresholds; not infinite boundedness, general intelligence, `test`, or architecture ranking; single seed means seed variance is not measured and no cyclic/stable 64x claim. |
| 2 | Shortcuts/leakage: resident agents see observations/task rewards only; no regime/phase/cycle label, oracle or privileged field in `minimal`/`current`; marked `ceiling` is excluded from agent variants; eviction observer and restore probes are evaluator-only and never feed the resident; state/action hashes are diagnostics only. |
| 3 | Controls: existing `current` strong control (uncapped contexts/log, tracked switches/replays), marked privileged true-rules `ceiling` for task ceiling/fixed-memory floor, same worlds/cycle runner/seed/probes; variable regime gives fresh worlds each cycle, and stage6 fresh/scratch comparisons remain inside the existing runner. |
| 4 | Discriminating difficulty: target is capacity/eviction behavior and task degradation, not a saturated capability score; task diagnostics are secondary to structure/eviction; if task rates floor/ceiling, that is reported as inconclusive rather than a capability comparison; fresh stage6 at 1.0 is a ceiling effect. |
| 5 | Fair comparison: same stage runner, worlds, seed, lengths and probes; variants differ only by the existing resident builder; experiences, delivered/own, updates, replays, predictions, persistent/planning/state/organism/benchmark bytes, RSS, Python object size and CPU are reported separately per checkpoint/trace; timings are non-citable on a shared host; no oracle in agents. |
| 6 | Generalization: held out only new world indices in `variable`, over `val` worlds 0-1 (controls world 0) and deterministic seed 0; no `test`, no new task family, no tuning. |
| 7 | Outcomes/uncertainty: raw per-world/per-seed rows, per-cycle trace, early/late task medians with delta and per-world early->late values, tail slopes with per-world ranges; restore mismatches recorded per checkpoint; no "pending"; <0.2 rule applied to task rates only; single seed limitation stated. |
| 8 | Lifelong residents and cost: one persistent `Resident` across 64 uninterrupted stage cycles without reset; organism vs benchmark state separated; persistent model vs temporary planning bytes split; save/restore state/action hash and CPU/wall reported; CPU and RSS/Python size separated; 128x deferred by cost decision. |
| 9 | Next experiment: only if an eviction-policy deviation, restore mismatch, positive non-slowing late organism/state growth or a >0.2 task degradation at 64x appears, run one targeted capacity/eviction or degradation follow-up on the named structure/regime; otherwise record the slowing 64x result for the default and move to capability/composition questions rather than another memory screen. |

## Results on `val`

Run 2026-12-17 on `val`, commit `4cf639c48cfe45c9e953d607392e22c126428fee`, `dirty: yes`
(worktree screening, not final proof), image `python:3.13.18-slim`, minimal worlds 0-1,
controls world 0, seed 0, variable regime, variants minimal/current/ceiling, lengths
1/4/16/64, jobs 2. The evaluator ran inside the gate container (read-only mount) by the
worker trigger; equivalent command:
`python -m lab.mem_growth2 --split val --worlds 2 --control-worlds 1 --seeds 0 --regimes variable --variants minimal,current,ceiling --lengths 1,4,16,64 --jobs 2 --commit 4cf639c48cfe45c9e953d607392e22c126428fee --dirty yes --image python:3.13.18-slim --out lab/runs/mem-growth2-val.json`.
Report JSON 544425 bytes, sha256
`b42b226cd2c7a9deaf0684076801e08e81a0a72325df84161aa5cda7f3f8611a`, wall 291.21 s.
Raw JSON is git-ignored and not archived. Timings are from a shared host and are
non-citable.

### Per-world rows at 1x/4x/16x/64x

`org`/`bench`/`state`/`persist`/`plan` are bytes; `maxpair` is max pairs in one cause;
`cpu` is resident us/tick, `pred` probe us, `py` Python object bytes; restore is the
state+action hash check at that length.

| regime/variant | world | x | ticks | org | bench | state | persist | plan | ctx | log | model | maxpair | evict | exp | upd | repl | cpu | pred | RSS KiB | py | restore |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| variable/minimal | 0 | 1 | 841 | 28742 | 59 | 28801 | 15713 | 175 | 1 | 0 | 138 | 138 | 0 | 629 | 171 | 0 | 173.0 | 6.97 | 39648 | 121702 | yes |
| variable/minimal | 0 | 4 | 3368 | 74829 | 149 | 74978 | 61629 | 175 | 4 | 0 | 539 | 253 | 0 | 2546 | 690 | 0 | 208.6 | 6.20 | 39652 | 404106 | yes |
| variable/minimal | 0 | 16 | 13654 | 75296 | 509 | 75805 | 62229 | 175 | 4 | 0 | 539 | 202 | 7 | 10166 | 2837 | 0 | 213.6 | 6.28 | 40836 | 410110 | yes |
| variable/minimal | 0 | 64 | 54574 | 79774 | 1949 | 81723 | 66831 | 175 | 4 | 0 | 576 | 188 | 45 | 40695 | 11189 | 0 | 222.8 | 7.17 | 41504 | 442570 | yes |
| variable/minimal | 1 | 1 | 820 | 27833 | 59 | 27892 | 14804 | 175 | 1 | 0 | 135 | 135 | 0 | 651 | 178 | 0 | 117.2 | 7.06 | 39768 | 118202 | yes |
| variable/minimal | 1 | 4 | 3450 | 66223 | 149 | 66372 | 53131 | 175 | 3 | 0 | 517 | 324 | 0 | 2524 | 688 | 0 | 456.8 | 6.46 | 39768 | 388158 | yes |
| variable/minimal | 1 | 16 | 13511 | 66227 | 509 | 66736 | 53433 | 175 | 4 | 0 | 405 | 253 | 10 | 10214 | 2872 | 0 | 293.3 | 5.44 | 41256 | 327434 | yes |
| variable/minimal | 1 | 64 | 54485 | 93627 | 1949 | 95576 | 80130 | 175 | 4 | 0 | 785 | 309 | 44 | 40800 | 11284 | 0 | 272.3 | 7.85 | 41356 | 578806 | yes |
| variable/current | 0 | 1 | 832 | 42039 | 59 | 42098 | 28743 | 175 | 2 | 165 | 155 | 0 | 0 | 645 | 188 | 0 | 310.0 | 6.44 | 39548 | 194011 | yes |
| variable/current | 0 | 4 | 3383 | 118546 | 149 | 118695 | 104389 | 175 | 7 | 641 | 609 | 0 | 0 | 2561 | 760 | 0 | 287.4 | 6.32 | 39616 | 671731 | yes |
| variable/current | 0 | 16 | 13676 | 364418 | 509 | 364927 | 349673 | 175 | 20 | 2558 | 2378 | 0 | 0 | 10238 | 3023 | 299 | 156.3 | 6.58 | 40528 | 2305663 | yes |
| variable/current | 0 | 64 | 54184 | 1253238 | 1949 | 1255187 | 1238631 | 175 | 72 | 10238 | 8975 | 0 | 0 | 40958 | 11830 | 7649 | 209.6 | 6.37 | 47680 | 7790359 | yes |
| variable/ceiling | 0 | 1 | 715 | 9021 | 59 | 9080 | 313 | 175 | 0 | 0 | 0 | 0 | 0 | 624 | 0 | 0 | 11.4 | 1.35 | 39700 | 16520 | yes |
| variable/ceiling | 0 | 4 | 2857 | 9023 | 95 | 9118 | 313 | 175 | 0 | 0 | 0 | 0 | 0 | 2496 | 0 | 0 | 10.7 | 1.32 | 39700 | 16168 | yes |
| variable/ceiling | 0 | 16 | 11408 | 9001 | 239 | 9240 | 313 | 175 | 0 | 0 | 0 | 0 | 0 | 9984 | 0 | 0 | 11.7 | 1.40 | 39764 | 16592 | yes |
| variable/ceiling | 0 | 64 | 45592 | 8981 | 815 | 9796 | 313 | 175 | 0 | 0 | 0 | 0 | 0 | 39936 | 0 | 0 | 14.4 | 1.35 | 39764 | 18880 | yes |

`model_pending` is 0 everywhere except minimal world 1 at 64x (1); `cache`, `plan_entries`
are 0; `stage_log` is 6 per cycle (96/384 at 16x/64x); `cause_capacity` is 4 for minimal
and absent for current/ceiling. Full per-length values and slopes are in the JSON.

### 64x summary medians [min..max across worlds]

| variant | organism B | benchmark B | state B | persist B | plan B | ctx | log | model | maxpair | evict | exp | upd | repl | cpu us/tick | pred us | RSS KiB | py B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minimal (2 worlds) | 86700.5 [79774..93627] | 1949 [1949..1949] | 88649.5 [81723..95576] | 73480.5 [66831..80130] | 175 | 4 [4..4] | 0 | 680.5 [576..785] | 248.5 [188..309] | 89 total | 40747.5 | 11236.5 | 0 | 247.5 [222.8..272.3] | 7.5 [7.2..7.8] | 41430 [41356..41504] | 510688 [442570..578806] |
| current (world 0) | 1253238 | 1949 | 1255187 | 1238631 | 175 | 72 | 10238 | 8975 | 0 | 0 | 40958 | 11830 | 7649 | 209.6 | 6.37 | 47680 | 7790359 |
| ceiling (world 0) | 8981 | 815 | 9796 | 313 | 175 | 0 | 0 | 0 | 0 | 0 | 39936 | 0 | 0 | 14.4 | 1.35 | 39764 | 18880 |

### Which limits are reached and eviction policy

- Context limit reached: `minimal` reaches cause capacity 4 in both worlds (world 0 by 4x,
  world 1 by 16x); `context_limit_reached` is true from then on, and final `contexts` is
  4 in both worlds (`evictions` 45 and 44 at 64x). `current` has no cause cap (`contexts`
  grows 2/7/20/72 at 1/4/16/64x) and no evictions; `ceiling` has 0 learned contexts.
- Rule/pair table limit NOT reached at 64x: `max_cause_pairs` peaks at 309 (world 1) and
  188 (world 0), final medians 248.5, far below the finite 2048 pairs per cause (256
  items x 8 operations); total `model_entries` peaks at 785 (world 1) and 576 (world 0),
  far below 8192; `rule_limit_reached` is false in every checkpoint. No
  pair-cap code path was reached and no mechanism was added.
- Eviction order/policy: all 89 evictions in minimal matched the expected minimum
  `(last, index)` among non-active causes (89/89 `lru_expected` true); the active cause was
  never evicted. The existing LRU policy therefore discards the least recently touched
  non-active latent cause: most examples are old, less-recently-used causes with ages
  449-859 ticks at eviction and 70-324 exact pairs (see manifest for the first events:
  world0 cycles 5/7/9/13 evicted cids 0/1/2/4 with `last` 319/499/574/1028 and weights
  319/180/75/261; world1 cycles 6/7/8/10 evicted cids 0/1/2/3 with `last`
  207/579/724/898). Older causes with less recent support are dropped in order of their
  last touch (lower cause index breaks ties); knowledge in remaining causes is retained.
- After exhaustion, model entries fluctuate (539/405 at 16x to 576/785 at 64x), never
  saturating the exact-pair table, and the learned-state growth verdict is
  `unbounded_sublinear` (second slope 100.28 vs first 22028.94 persistent bytes/1000
  experiences, ratio 0.01; one world bounded, one sublinear; world0 maxpair 188 lower
  than 16x 202, world1 309 higher than 16x 253). The cause capacity is asynchronously
  enforced only on new-cause creation, so cause count stabilizes at 4 while contents
  continue slow sublinear churn.

### Task degradation and retention (on tasks)

Early (cycles <=4) -> late (last 4) medians; threshold |delta| < 0.2 inconclusive,
<= -0.2 degraded, >= 0.2 improved.

| variant | field | early | late | delta | verdict | per-world early->late |
|---|---|---|---|---|---|---|
| minimal | knowledge_accuracy | 0.344 | 0.484 | +0.140 | inconclusive | w0 0.25->0.53, w1 0.44->0.44 |
| minimal | stage2_solved_rate | 0.062 | 0.188 | +0.126 | inconclusive | w0 0.12->0.25, w1 0.00->0.12 |
| minimal | stage3_success | 0.875 | 0.950 | +0.075 | inconclusive | w0 0.90->0.97, w1 0.85->0.93 |
| minimal | stage4_success | 0.000 | 0.094 | +0.094 | inconclusive | w0 0.00->0.12, w1 0.00->0.06 |
| minimal | stage5_unchanged | 0.825 | 0.687 | -0.138 | inconclusive | w0 0.92->0.80, w1 0.73->0.58 |
| minimal | stage5_changed | 0.424 | 0.254 | -0.170 | inconclusive | w0 0.43->0.26, w1 0.41->0.25 |
| minimal | stage6_after | 0.188 | 0.188 | 0.000 | inconclusive | w0 0.25->0.12, w1 0.12->0.25 |
| minimal | stage6_fresh | 1.000 | 1.000 | 0.000 | inconclusive | w0 1.00->1.00, w1 1.00->1.00 |
| current | knowledge_accuracy | 0.344 | 0.375 | +0.031 | inconclusive | w0 0.34->0.38 |
| current | stage2_solved_rate | 0.125 | 0.250 | +0.125 | inconclusive | w0 0.12->0.25 |
| current | stage3_success | 0.900 | 0.967 | +0.067 | inconclusive | w0 0.90->0.97 |
| current | stage4_success | 0.125 | 0.000 | -0.125 | inconclusive | w0 0.12->0.00 |
| current | stage5_unchanged | 0.604 | 0.826 | +0.222 | improved | w0 0.60->0.83 |
| current | stage5_changed | 0.512 | 0.452 | -0.060 | inconclusive | w0 0.51->0.45 |
| current | stage6_after | 0.750 | 0.625 | -0.125 | inconclusive | w0 0.75->0.62 |
| current | stage6_fresh | 1.000 | 1.000 | 0.000 | inconclusive | w0 1.00->1.00 |
| ceiling | all stage fields | 1.000 | 1.000 | 0.000 | inconclusive | all 1.00->1.00 |

No task degradation >= 0.2 is observed for `minimal` (the largest drops are stage5
changed -0.170 and unchanged -0.138, both inconclusive by the registered 0.2 rule);
positive deltas are also below 0.2 medians and per-world mixed. `current` stage5
unchanged improves +0.222, others inconclusive. `stage6_fresh` is 1.0 everywhere for
minimal/current/ceiling (fresh saturates the task), so comparing the experienced
stage6_after (minimal 0.188, current 0.625) with fresh is confounded by a ceiling effect
and is a diagnostic only; the ceiling control's all-stage 1.0 and 0 updates validate the
task harness. Last-cycle task medians are in the manifest.

### Stabilization of memory and CPU

Tail half (cycles >32) slope per 1000 experiences and tail/early ratio; `stabilized` =
tail slope <=0, `slowing` = positive with ratio <0.5, else `not_stabilized`.

| variant | metric | tail slope | ratio | verdict |
|---|---|---|---|---|
| minimal | organism_state_bytes | 116.995 | 0.03 | slowing |
| minimal | persistent_bytes | 103.825 | 0.01 | slowing |
| minimal | model_entries | 1.111 | -0.13 | slowing |
| minimal | contexts | 0.000 | 0.00 | stabilized (cap 4) |
| minimal | max_cause_pairs | 0.388 | 0.36 | slowing |
| minimal | planning_bytes | ~0 | n/a | constant 175 B (numeric tiny-positive -> not_stabilized) |
| minimal | cpu_resident_us_per_tick | -1.076 | 0.97 | stabilized (timings non-citable) |
| minimal | predict_cpu_us_mean | 0.075 | n/a | ~flat 7.5 us (numeric not_stabilized) |
| minimal | rss_current_kib | 0.125 | 0.00 | slowing |
| minimal | python_current_bytes | 2924.305 | 0.18 | slowing |
| current | organism/persistent/state/model/contexts/RSS/Python/CPU | positive | 0.92-1.78 | not_stabilized |
| current | planning/predict | 0.000 / -0.033 | n/a / -0.36 | stabilized |
| ceiling | organism_state_bytes | -0.564 | n/a | stabilized |
| ceiling | persistent/contexts/model/max_pair/planning/predict | 0/0 | n/a | stabilized |
| ceiling | cpu_resident_us_per_tick | 0.206 | n/a | not_stabilized (tiny 10-14 us noise; non-citable) |
| ceiling | python_current_bytes | 72.917 | 1.50 | not_stabilized (includes benchmark stages) |

Minimal learned memory/state is sublinear overall (persistent 22028.94 -> 100.28 per
1000 experiences, ratio 0.01) and slows strongly in the tail (ratios 0.01-0.18) but is
not strictly flat (positive tail slopes for bytes): object size 510688 B median,
persistent 73480 B, organism 86700 B at 64x. `planning_bytes` stays constant 175 B at
boundaries (temporary Thinker/search state separate). `benchmark_state_bytes` grows
linearly (47.50/47.09 slope per 1000 experiences, ratio 0.99) from 59 B at 1x to 1949 B
at 64x (`stage_log` 384 entries, slope ~9.5/1000 exp): it is harness bookkeeping,
excluded from `organism_state_bytes`; including it in `state_bytes` adds 1949 B (minimal
`state_bytes` remains sublinear, world classes sublinear 2). The ceiling makes the split
explicit: its `organism_state_bytes` stays bounded ~9k and declines slightly, while
`benchmark_state_bytes` grows to 815 B (stage_log), so its full `state_bytes` grows to
9796 B and Python size grows with the stage list; current's benchmark is also 1949 B but
its organism grows linearly to 1.25 MB. CPU/tick final median 247.5 us (range 222.8-272.3
across minimal worlds; values noisy under shared host) and tail stabilized; prediction
probe is flat ~7.2-7.8 us (ceiling 1.35 us); RSS ~41.4 MB is process-level and nearly
flat/slowing; Python object size grows sublinearly then slows. Current's strong control
does not stabilize (contexts 72, log 10238, model 8975, state/persistent/Python ratios
0.73/0.74/0.74) validating that the measurement detects unbounded growth at 64x.

### Restore correctness of the long life

At every length checkpoint 1/4/16/64 for all 4 rows (16 checks), full-resident pickle
save/restore preserved deterministic canonical state hash and action hash on copies:
minimal world0 8/8 checks all `restore_ok`, state_hash_match and action_hash_match true;
minimal world1 8/8; current 4/4; ceiling 4/4; no mismatch; all per-cycle
`perf_life` save/restore `restore_ok` true. Example 64x hash prefixes
(sha256 `state_hash`/`action_hash`): minimal w0 `441c6646f592`/`3c2df95fb211`, w1
`fb3a82c93533`/`f9432770984c`; current `55f24c0b9a96`/`d4fc10be5edc`; ceiling
`9cc385036387`/`124d8e66fe0b`. The observer was detached before serialization, so its
state is not part of the resident.

- Decisions changed by results: (1) eviction policy confirmed LRU minimum `(last,index)`
  non-active on 89/89 events, no policy bug; (2) pair table limit not reached (max 309
  per cause vs 2048; total 785 vs 8192), so record unreached finite bound and add no
  mechanism; (3) no degradation >=0.2, task changes inconclusive, so no degradation
  claim; (4) late organism/persistent/model/state growth slowed strongly (sublinear,
  tail ratios 0.01-0.18) but not strictly zero, contexts capped and CPU/tick tail
  stabilized; benchmark `stage_log` linear separated; (5) ceiling rates 1.0/updates 0,
  current linear growth validates controls; (6) all restore hashes/actions matched.
- Next smallest test: only if a strict plateau of the default's persistent/state bytes
  or a task degradation >0.2 is needed, run one variable/cyclic 64x follow-up on the
  named structure or a bounded eviction/retention comparison; otherwise stop memory-growth
  screening and spend compute on capability/composition questions. 128x and a full
  cyclic+variable 64x matrix are not run without a new written question.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | New knowledge: at 64x variable life the default minimal reaches the 4-cause cap and uses its existing non-active LRU eviction (89/89 matches) with ages 449-859 ticks; the finite 2048-pair/cause table is NOT reached (max 309, total 785); task deltas stay within +/-0.2 (no degradation claim); learned state/persistent/organism memory is sublinear and slowing (persistent slope ratio 0.01, tail ratios 0.01-0.18) but not strictly flat; contexts stabilize at cap, CPU/tick tail stabilizes (247.5 us, non-citable), predict ~7.5 us; benchmark stage_log grows linearly and is excluded from organism size; all 16 restore state/action hash checks match. Limits: toy I1 family, `val` worlds 0-1 (controls world 0), seed 0, variable regime, 64 cycles (~54k ticks/resident), no seed variance, no cyclic/stable 64x or `test` claim. |
| 2-3 | Resident boundary held: no oracle/privileged field in minimal/current; eviction observer and restore probes evaluator-only; ceiling marked privileged and excluded from agent variants, env rebound evaluator-only; current strong control with uncapped contexts/log grows linearly (72 contexts, 10238 log, 1.25 MB state) validating detection; ceiling task rates 1.0 with 0 updates and 0 learned structures; same worlds/cycles/runner/probes for variants. |
| 4-5 | Target is capacity/eviction/restore, not capability score; task scores are diagnostics; stage6 fresh is 1.0 (ceiling/saturated) so after-vs-fresh is confounded and not interpreted as capability loss; minimal task trends inconclusive within 0.2; experiences/updates/replays/predictions/persistent/planning/state/organism/benchmark/RSS/Python/CPU reported separately per checkpoint; timings non-citable on shared host. |
| 6-7 | Held out only world indices 0-1 in variable regime (controls world 0); one deterministic seed 0 so seed variance not measured; per-world/per-seed rows with early/late per-world values and tail ratios recorded; all restore hashes matched; no pending; 0.2 rule applied to task rates only; `test` refused by API and CLI. |
| 8 | One uninterrupted `Resident` across 64 cycles without reset; persistent model vs temporary planning (175 B) split; organism vs benchmark (stage_log 384 entries, 1949 B minimal, 815 B ceiling) split; save/restore state/action hash and time/bytes reported; RSS/Python separately; 128x deferred by cost decision. |
| 9 | Next experiment: only if strict plateau or >0.2 task degradation becomes the question, run one bounded 64x capacity/eviction or retention follow-up on the named structure; otherwise stop memory screening and move to capability/composition questions. |
