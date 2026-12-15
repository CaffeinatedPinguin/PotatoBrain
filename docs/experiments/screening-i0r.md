# I0-R screening: what exactly is lost in I0

`val` screening, not citable. Run 2026-12-15 on the merged #81 planner (shared Thinker budget, live-plan invalidation, per-path CPU/nodes instrumentation), commit `local`, `dirty: yes`, image `python:3.13.18-slim` (Python 3.13.18), 100 s wall time on an idle machine. The 2026-12-14 run reported 71.9 s process CPU under full-suite load (I0 accounting run 10.1 s); the measure and load differ, so the times are not directly comparable. Command and seeds: [manifest](../results/skill/i0r-val-manifest.txt); raw JSON of the 2026-12-15 rerun stays in git-ignored `lab/runs/i0r-val.json`.

## Design
`lab.skill_i0r` composes the frozen I0 schedule for `i0_context` and `i0_overwrite`, 10 `val` worlds x 3 seeds. One vocabulary: the "B-change" is life B = `target_world(split, index, CHANGED=2)` (2 replaced rules); "detour" is the cross world `detour_world(split, index, 4)` (new family); "same" is A. Confounds: B replays the same 32 pairs in another order (32/32, order differs); `practice(32)` is a prefix of `practice(96)` (32 pairs / 32 inputs); `practice(128)[32:]` gives 96 later pairs with 0/0 overlap. Cross: same/detour x later pairs overlap/disjoint; curves after 0, 8, 32, 48, 64, 80, 96 pairs for fresh vs after-life on 4 tasks (.25 step; same A uses unseen tasks after the I0 pool). Copies are taken after A1 tasks (before B) and after B; A->A->A repeats the identical schedule with B world = A. Measured apart: predictions on all (item, op) still true after the B-change; access without a hint (held A tasks, no observe); recovery after one evaluator-selected discriminating A-stream event (uses hidden A/B rules to pick and inject the event: privileged interventional diagnostic, report never rank); isolated old-context read (privileged: report, never rank). Stale cleanup is also a privileged oracle (uses the hidden true world): in an isolated copy it removes exact results in all contexts contradicting the current world and rebuilds predictors (`prepare`); reported for both detour cells, never ranked. Per world/seed paired values are in JSON rows and the appendix; tables show paired means/medians and counts, not differences of medians. `I0` counters separate lived/delivered/updated/predictions, one work counter (predict calls) and CPU per phase.

## Research validity (before)
| # | Answer |
|---|---|
| 0-1 | Value: which explanation (interference, context access, real loss, no further learning) holds for I0 drops; 60 life+control runs plus curves/cleanup, supports only this family and `val`. |
| 2-3 | No signal, rule or overlap flag reaches an agent; evaluator-selected recovery, old-context read and stale cleanup are privileged diagnostics, never ranked. Controls: A->A->A same schedule, fresh vs after-life paired, overwrite vs context share the model. |
| 4-7 | Curves span 0-96 pairs with midpoints 48/64/80 and 4 tasks (.25 step); same worlds, seeds, tasks, budget, limits; held-out starts and new family; paired rows in JSON. |
| 8-9 | No resets; accounting separates lived/delivered/updated/predictions and per-phase work/CPU. Next below. |

## Results on `val` (2026-12-15 rerun, #81 planner)
All cells below were recomputed from the 2026-12-15 rerun JSON: every B metric, curve, cleanup
value and per-world-seed appendix value is identical to the 2026-12-14 run. Conclusions changed:
none. Conclusions unchanged: all verdicts below (the < 0.2 inconclusive rule still applies).

Before/after B (medians; paired delta mean/median, below/equal/above; control in parentheses):

| variant | still-true before->after (control) | paired delta | access | recovery (privileged) | recovery-access | old ctx held/pred (privileged) | old-access | contexts B (control) |
|---|---|---|---|---|---|---|---|---|
| i0_context | .885->.857 (.875) | -.047/-.036, 16/6/8 (.017/0, 0/24/6) | .25 (.75) | .75 (.75) | +.283/+.25, 4/6/20 (.0/0, 0/30/0) | .75/.885 | +.283/+.25, 4/6/20 | 2 (1) |
| i0_overwrite | .885->.915 (.875) | +.024/+.027, 9/4/17 (.017/0, 0/24/6) | .50 (.75) | .50 (.75) | +.025/0, 3/21/6 (.0/0, 0/30/0) | - | - | 1 (1) |

Curves: medians fresh/after at 0/8/32/48/64/80/96; paired Δmean at 48/64/80/96; 96 counts below/equal/above:

| variant | cell | 0 | 8 | 32 | 48 | 64 | 80 | 96 | Δmean 48/64/80/96 | 96 b/e/a |
|---|---|---|---|---|---|---|---|---|---|---|
| i0_context | same overlap | 0/.75 | 0/.75 | .25/.75 | .75/1 | 1/1 | 1/1 | 1/1 | +.19/+.07/+.04/+.04 | 0/27/3 |
| i0_context | same disjoint | 0/.75 | 0/1 | .5/1 | .875/1 | 1/1 | 1/1 | 1/1 | +.27/+.14/+.05/0 | 0/30/0 |
| i0_context | detour overlap | 0/0 | 0/0 | 0/0 | 1/1 | 1/1 | 1/1 | 1/1 | -.01/0/0/0 | 0/30/0 |
| i0_context | detour disjoint | 0/0 | 0/0 | 0/0 | 1/0 | 1/0 | 1/0 | 1/0 | -.57/-.69/-.84/-.61 | 19/11/0 |
| i0_overwrite | same overlap | 0/.75 | 0/.75 | .25/.75 | .75/.875 | 1/.75 | 1/1 | 1/1 | +.06/-.05/-.06/-.04 | 9/18/3 |
| i0_overwrite | same disjoint | 0/.75 | 0/.75 | .5/.75 | .875/1 | 1/1 | 1/1 | 1/1 | +.17/+.06/-.02/-.06 | 7/23/0 |
| i0_overwrite | detour overlap | 0/0 | 0/0 | 0/0 | 1/0 | 1/0 | 1/0 | 1/0 | -.65/-.81/-.76/-.69 | 24/6/0 |
| i0_overwrite | detour disjoint | 0/0 | 0/0 | 0/0 | 1/0 | 1/0 | 1/0 | 1/0 | -.61/-.79/-.95/-.93 | 30/0/0 |

Privileged oracle cleanup at 96 (diagnostic only, never ranked): detour overlap/disjoint context medians fresh/after/cleaned 1/1/1 (mean .9/.9/.9) and 1/0/1 (mean 1/.39/.61, cleaned>=fresh 18/30), removed stale median 50.5 both; overwrite 1/0/1 (mean .9/.21/.93) and 1/0/1 (mean 1/.075/1), removed 22.0 and 44.5, cleaned>=fresh 30/30 both.

## What it shows and what it does not
- **Confounds:** B replays the same 32 pairs shuffled; later 96 contain the earlier 32 (32/32 pairs, 32/32 inputs); disjoint has 0/0 overlap.
- **B retention:** A->A->A keeps one context and access .75. Context access drops to .25; its old context reads .75/.885 and evaluator-selected recovery .75 (paired recovery-access +.25 median, above20/equal6/below4), both privileged diagnostics supporting context selection, not an unprivileged exclusion; caveat: median +.25 is one of 4 held tasks (control-access gap .5). Overwrite access .50 vs control .75 (one task, .25) and recovery .50 (paired median 0, mean +.025; 3/21/6; recovery privileged), while still-true predictions rise .885->.915 (9/4/17): real loss is narrow, limited to overwritten pairs affected by the B-change; context real loss is not supported by privileged old context .75/.885 plus privileged recovery .75 (not an unprivileged exclusion).
- **Further drop:** fresh and after-life reach median 1 on same dynamics and context detour-overlap by 64-96 (context detour-overlap mean .9/.9, 0/30/0; overwrite same overlap at 96 1/1, 9/18/3, Δmean -.04; same disjoint 1/1, 7/23/0, -.06; all paired deficits <=.06, below .2): no loss observed, but ceiling makes the comparison inconclusive/unresolved under ceiling. Overwrite stays near floor on both detour cells through 48/64/80/96 (after means .008/.092/.142/.208 overlap, 0/.008/.05/.075 disjoint), and context detour-disjoint stays below fresh (.392 vs 1 mean at 96, below19/equal11). Lost further learning is unresolved for overwrite on detour and context detour-disjoint; the discriminating test must be below ceiling (depth 8 or a harder family where fresh stays below 1 at 96; not run). Cleanup suggests stale-entry interference but is a privileged oracle and not ranked; detour-disjoint also fails unprivileged, so overlapping pairs alone do not explain it.

| explanation | verdict |
|---|---|
| interference of earlier data | unresolved unprivileged (both detour cells fail); privileged cleanup diagnostic only, never ranked |
| no access / context selection | holds for context B retention (access .25; old .75/.885 and recovery .75 are privileged diagnostics; paired recovery-access +.25 median, above20/6/4, one-task caveat) |
| real loss | holds narrowly for overwrite B retention only on overwritten pairs affected by the B-change; context real loss not supported by privileged old context .75/.885 + privileged recovery .75 (not an unprivileged exclusion) |
| lost ability to learn further | no loss observed under ceiling on same dynamics and context detour-overlap (paired deficits <=.06, below .2); unresolved under ceiling; unresolved for overwrite detour and context detour-disjoint; below-ceiling depth-8/new-family test next |
| same-pair replay / schedule | excluded as cause of B drop (A->A->A .75, one context; overwrite A->B gap .25 one-task caveat) |

## Research validity (after)
0-2 hold: no signal/oracle reaches agents; recovery, old-context and cleanup diagnostics are labelled privileged and never ranked. 3-5: paired counts/magnitudes with 4-task step .25, one-task caveats and ceiling/floor inconclusive bounds kept; 0/1 cells not over-interpreted. 6-8: `val`, starts outside practice, per-world/seed rows, memory/work/CPU apart. The 2026-12-15 rerun on the #81 planner reproduces every result cell, so no conclusion changes; the #81 invalidation reads only observed knowledge/context and adds no oracle or signal. 9: next is a below-ceiling discriminating test (depth 8 or harder family, fresh < 1 at 96) plus an online consistency filter for old exact entries; not run here.

## Appendix: paired values per world-seed (w.s)
`RAWB` is `w.s:access,recovery(old selected/privileged),old_context_held_a`; curve paired fresh-after values per w.s. at 48/64/80/96 are in JSON rows and summarized by paired Δmean above. Values below are from the 2026-12-15 rerun JSON (identical to 2026-12-14).
- B context: `0.0:1.0,1.0,1.0;0.1:1.0,0.75,0.75;0.2:1.0,1.0,1.0;1.0:0.25,1.0,1.0;1.1:0.5,1.0,1.0;1.2:0.25,1.0,1.0;2.0:0.25,0.75,0.75;2.1:0.0,0.25,0.25;2.2:0.0,0.75,0.75;3.0:0.25,0.0,0.0;3.1:0.5,0.5,0.5;3.2:0.75,0.25,0.25;4.0:0.25,0.75,0.75;4.1:0.25,0.75,0.75;4.2:0.25,0.75,0.75;5.0:0.0,0.25,0.25;5.1:0.25,0.75,0.75;5.2:0.0,0.25,0.25;6.0:0.25,0.25,0.25;6.1:0.5,0.5,0.5;6.2:1.0,0.25,0.25;7.0:0.25,0.75,0.75;7.1:0.5,0.75,0.75;7.2:0.75,0.75,0.75;8.0:0.0,0.25,0.25;8.1:0.0,0.75,0.75;8.2:0.0,0.25,0.25;9.0:0.0,0.75,0.75;9.1:0.0,0.75,0.75;9.2:0.0,0.75,0.75`
- B overwrite: `0.0:0.75,0.75,None;0.1:1.0,1.0,None;0.2:0.75,0.75,None;1.0:0.5,0.5,None;1.1:0.5,0.5,None;1.2:0.5,0.5,None;2.0:0.75,0.75,None;2.1:0.75,0.5,None;2.2:1.0,0.75,None;3.0:0.25,0.25,None;3.1:0.5,0.5,None;3.2:0.0,0.0,None;4.0:0.25,0.5,None;4.1:0.25,0.5,None;4.2:0.25,0.5,None;5.0:0.0,0.0,None;5.1:0.5,0.75,None;5.2:0.25,0.25,None;6.0:0.0,0.25,None;6.1:0.75,0.75,None;6.2:0.25,0.5,None;7.0:0.75,0.75,None;7.1:1.0,0.75,None;7.2:1.0,1.0,None;8.0:0.25,0.25,None;8.1:0.75,0.75,None;8.2:0.0,0.0,None;9.0:0.75,0.75,None;9.1:0.75,0.75,None;9.2:0.75,0.75,None`
