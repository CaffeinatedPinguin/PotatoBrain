# LAB-008 protocols screening on `val` (not citable)
`val` screening, not citable. Run 2026-12-14, commit `local` (`dirty: yes`), image `python:3.13.18-slim`
(Python 3.13.18). Raw JSON stays in git-ignored `lab/runs/lab-008/`; commands, seeds and values are in the
[manifest](../results/lab-008/protocols-val-manifest.txt). Thresholds were fixed before the runs: E4
`TARGET=0.8`, `WINDOW=25`; new-skill `TARGET=0.8`; W3 `LOSS=0.2`, `REPLAY_CAP=32`. Differences below 0.2
are inconclusive; negative results are kept. Point estimates from a checkpoint are not treated as exact
thresholds; failures and unreached runs stay in every denominator.
## Design
- E4 (`lab/e4_protocol.py`): 2500-tick hidden A -> B -> A blocks (500/1000/1000; change at 500, reversal at
  1500), constant observation `(0,)`. `learning` updates action values on reward; `frozen` is the existing
  latch control; `reference` is scripted win-stay/lose-shift; `from_scratch` resets weights at each change.
  `feedback=False` never calls `observe`; `continue_state` keeps one agent across episodes. Recovery is N/A
  when the action before the event already equals the new rule (no adaptation required), so it is excluded
  from recovery/never counts. 200 `val` episodes, seed 0.
- New skill (`lab/protocols.py`): 128 A practice pairs, then unrelated B (`target_world(val, index, 8)`).
  `experienced` vs `fresh` (0 A pairs, same B budget 64, checkpoints 8/16/32/64). 6 worlds, seeds 0-2,
  2 tasks depth 4; frozen checks before/after B. The crossing is reported as the bracket `(lower,checkpoint]`
  or `>64` (unreached = above budget), plus fraction at target at each checkpoint; checkpoint labels are
  not averaged. Per-seed/per-world ranges and counts are committed below.
- W3 (`lab/skill_retention.py`): `ModelAgent` after 128 A pairs; one factor at a time: time (0/64/256 idle
  steps; runner sanity only), new experiences (0/8/16/32/64 on unrelated B with fresh pairs), interference
  (32 experiences on the same A pairs, changed rules 0/2/4/8). No replay vs 32 replayed A observations.
  Lived experiences, replays and updates are counted apart. B tasks are checked before and after replay;
  retention before/after is frozen. Loss uses median/majority (`median(loss) >= 0.2`), not `any`; a fresh
  scratch baseline on B counts failure to learn only when scratch reaches 0.8, else marks it inconclusive.
  5 worlds, seeds 0-2, 2 tasks depth 4.
## Research validity (before)
0. Value: protocol mechanics, threshold brackets/curves and retention accounting on `val`; not a mechanism.
1. Claim: only these toy agents/tasks; no general intelligence, `test` or architecture selection.
2. Leakage: rules/phase labels never reach agents; constant E4 observation; frozen checks copy agents and
   never observe; `feedback=False` is tested.
3. Controls: frozen/reference/from-scratch E4, fresh matched-experience, W3 scratch, consistent-pair and
   zero-level arms; time arm is labelled runner sanity only.
4. Difficulty: fixed thresholds; W3 levels 0..64; A retention is at ceiling, so replay benefits are
   inconclusive rather than demonstrated; unreached = above budget, not dropped.
5. Fairness: same seeds, pairs, tasks, budgets; only experienced has A prior; scratch gets the same B pairs
   but lacks A, so both-fail is counted inconclusive, not failure to learn. CPU and memory are separate.
6. Generalization: held out are `val` worlds/starts outside practice; B rules unrelated; no new family.
7. Outcomes: per-world/per-seed rows, ranges and counts committed below; checkpoint brackets and fractions,
   never `any(row)` for loss; no tuning.
8. Cost: per-decision act CPU, learn/eval CPU, peak RSS and serialized state bytes are recorded.
9. Next: longer B budget/larger worlds, a real decay/noise process for time, trained-recurrent/GRU arms on E4.
## Results on `val`
E4 (200 episodes, median; recovery = ticks after applicable change/reversal to the 0.8 trailing-25 rate):
| agent | accuracy | change ticks | reversal ticks | applicable c/r | never c/r | n/a c/r | cpu us/act |
|---|---|---|---|---|---|---|---|
| learning | 0.9932 | 26 | 25 | 200/200 | 0/0 | 0/0 | 1.88 |
| frozen | 0.5986 | none | n/a | 200/0 | 200/0 | 0/200 | 0.89 |
| reference | 0.9954 | 25 | 25 | 200/200 | 0/0 | 0/0 | 0.89 |
| from_scratch | 0.9956 | 25 | 25 | 200/200 | 0/0 | 0/0 | 1.89 |
Rate at offset 0 (change/reversal): learning .76/.80, frozen .00/1.00, reference .84/.84,
from_scratch .88/.80; at offset 25 every adapting arm is 1.00 (frozen change 0). Frozen reversal is N/A
(200/200): its latched A action is already the new rule; the curve reflects retention, not adaptation.
Learning vs reference/from-scratch differences (<0.01) are inconclusive; resets 2 for `from_scratch`, 0
otherwise; 2500 lived/decisions/updates per episode; learn 2.12-2.65 ms/episode; peak 36,960 KiB.
New skill (6 worlds x 3 seeds = 18 runs per agent, 2 tasks; median [min,max]):
| agent | A before | A after | B end | B chunks 8/16/32/64 | brackets | fraction>=0.8 8/16/32/64 | never |
|---|---|---|---|---|---|---|---|
| experienced | 1.00 [1,1] | 0.25 [0,0.5] | 0 [0,0] | 0/0/0/0 | >64: 18/18 | 0/0/0/0 | 18/18 |
| fresh | 0.00 [0,0] | 0.00 [0,0] | 1.00 [1,1] | 0/0/.75/1.00 | (16,32]: 9, (32,64]: 9 | 0/0/.50/1.00 | 0/18 |
The fresh crossing is only bracketed: 9/18 runs in `(16,32]`, 9/18 in `(32,64]`; it is not "48". No
average of checkpoint labels is reported; unreached experienced runs stay as `>64`. Experienced lives
192 experiences (128 A + 64 B), fresh 64, same B stream. Experienced fails B and loses .75 of A; fresh
learns B but never knew A. Per-seed: every seed gives fresh brackets `(16,32]:3, (32,64]:3`, experienced
`>64:6`; per-world fresh 3 worlds all `(16,32]` and 3 worlds all `(32,64]`; experienced old A after is
0.5 in 3 worlds and 0.0 in 3 worlds. No speed benefit from earlier training.
W3 (5 worlds x 3 seeds = 15 runs per cell, 2 tasks; medians [min,max]; replay 0 vs 32):
| factor/level | A after r0 [min,max] | loss r0 rows/15 (worlds) | A after r32 [min,max] | loss r32 rows/15 (worlds) | B med pre->post r0; r32 | scratch | failure/inconcl | lived/updates r0; r32 |
|---|---|---|---|---|---|---|---|---|
| time 0/64/256 | 1.00 [1,1] | 0 (0/5) | 1.00 [1,1] | 0 (0/5) | - | - | 0/0 | 128/128; 128/160 |
| experiences 8 | 0.50 [0,1] | 9 (3/5) | 0.50 [0,1] | 9 (3/5) | 0->0; 0->0 | 0.0 [0,.5] | 0/15 | 136/136; 136/168 |
| experiences 16 | 0.50 [.5,1] | 9 (3/5) | 0.50 [.5,1] | 9 (3/5) | 0->0; 0->0 | 0.0 [0,.5] | 0/15 | 144/144; 144/176 |
| experiences 32 | 0.50 [0,.5] | 15 (5/5) | 0.50 [0,.5] | 15 (5/5) | 0->0; 0->0 | 0.5 [0,1] | 6/9 | 160/160; 160/192 |
| experiences 64 | 0.50 [0,.5] | 15 (5/5) | 0.50 [0,.5] | 15 (5/5) | 0->0; 0->0 | 1.0 [1,1] | 15/0 | 192/192; 192/224 |
| interference 0 | 1.00 [1,1] | 0 (0/5) | 1.00 [1,1] | 0 (0/5) | - | - | 0/0 | 160/160; 160/192 |
| interference 2 | 0.50 [.5,1] | 9 (3/5) | 0.50 [.5,1] | 8 (3/5) | 1->1; 1->0.5 | 0.0 [0,.5] | 0/6 | 160/160; 160/192 |
| interference 4 | 0.50 [0,1] | 8 (3/5) | 0.50 [0,1] | 8 (3/5) | 0.5->0.5; 0.5->0.5 | 0.0 [0,.5] | 0/9 | 160/160; 160/192 |
| interference 8 | 0.00 [0,1] | 12 (4/5) | 0.50 [0,.5] | 15 (5/5) | 0->0; 0->0 | 0.5 [0,1] | 4/11 | 160/160; 160/192 |
Per-seed loss rows (seeds 0,1,2; 5 worlds each): exp8/16 [3,3,3], exp32/64 [5,5,5]; interference2 r0
[3,3,3] vs r32 [3,3,2], interference4 r0/r32 [3,3,2], interference8 r0 [4,4,4] vs r32 [5,5,5].
A before is 1.00 in every arm; time arm is runner sanity only (inert idle no-op, no decay process), so
its 1.00 is not evidence about forgetting/time. Rows are 5 worlds x 3 seeds; all ratios and ranges are
from the 15 runs, not one row. With 32 replays `replays` is 32 and `updates` rises by 32 (lived unchanged).
Replay 32 never improves B medians; it lowers interference2 B pre 1.0 -> post 0.5 (seed0 .5->0,
world1 1->.5) and changes interference4 some runs (per-seed seed0 .5->0), while no other B median improves.
Replay 32 partially lifts A only in interference8 (median .00 -> .50) but loss fraction worsens .8 -> 1.0;
elsewhere loss fraction is unchanged or slightly lower (interference2 .60 -> .53) without median gain.
So consolidation is justified only because median loss is shown in those cells, and 32 replays still
give no consistent restoration: consolidation is not demonstrated. Unrelated new experiences lose A
(.50 median) without a time process; conflicting same-pair rules lose up to 1.00. Failure to learn B is
counted only where scratch reaches 0.8 (exp64: 15; exp32 scratch .5: 6; int8 scratch .5: 4); where scratch
is below 0.8 the rest is inconclusive, not proof of failure to learn. Cost: state 11.4-15.4 kB, learn
0.31-0.65 ms, act 4-104 ms and eval 25-187 ms per cell (act/eval summed over frozen checks), peak 37,600 KiB.
## Research validity (after)
0-1. Mechanics and `val` curves only; no mechanism, architecture ranking or `test` claim.
2-3. No rule/phase label reaches agents; frozen snapshots unchanged (tested); strong controls are frozen,
reference, scratch, time runner-sanity and consistent-pair arms.
4-5. Same seeds, streams, tasks and B budget; A prior recorded; ceiling limits replay conclusions; brackets,
fractions and never-reached are kept; scratch-guarded failure counts mark both-fail inconclusive.
6-7. Only `val`, starts outside practice, unrelated B; per-seed/world ranges and counts are committed above
and in the manifest; per-seed rows are in the ignored JSON.
8-9. Per-decision act CPU, learn/eval CPU, peak RSS (~37 MiB) and state bytes recorded; no resident; next
tests above.
## Acceptance boxes of #11
Met on `val`: A2/A4 E4 controls and leakage/determinism (`test_e4.py` + manifest), isolated evaluation test,
recovery curves with preregistered threshold and N/A events, old-task retention and scratch comparison,
threshold brackets/fractions with unreached runs counted, model state/seed splits/CPU/failures, W3 factors/
replay cap/accounting, median-based loss gating, B checked after replay, cost fields.
Not met: trained GRU agents on E4 (frozen weights, reset state, plastic weights), registered `test`/10-seed
comparisons, genuine neural novel-task transfer, long-lived resident, consolidation benefit, and a real
time/decay process (W3 time arm is runner sanity only; forgetting over time is not shown). LAB-008 is not
closed; owner deferred choices remain.
