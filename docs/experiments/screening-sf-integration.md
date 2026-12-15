# SF integration ablations on N1 needs (`val`, not citable)

Run 2026-12-15 on `val`, commit `local` (not published), dirty `yes`, image
`python:3.13.18-slim`, Python 3.13.18, 10 worlds, seeds 0-2, practice 96, 120 ticks,
`MAX_LEVEL=3`, held-out weight `mix=(0.5,1,2)` (`alive` reported as sanity). Raw JSON
stays outside git (`lab/runs/sf-integration-val.json`; merged per-arm JSON SHA-256
`5eb50a294ad110f2c63929335943f3e947274e9a8f8827b50fc920d7322e9310`); exact command loop
and extraction script are in
[manifest](../results/skill/sf-integration-val-manifest.txt). Method reference:
Barreto et al., *Successor Features for Transfer in Reinforcement Learning*,
arXiv:1606.05312 (https://arxiv.org/abs/1606.05312, NIPS 2017); the pilot
[screening-successor-features.md](screening-successor-features.md) supplies the SF solve,
base policies and held-out weight. Timings were recorded inside a shared test container and
are indicative, not citable.

## Research validity (before)

0. **Information value.** Learn whether four small SF integrations help beyond the frozen
   N1 pilot: (a) which source to trust when model and SF consequences/actions disagree;
   (b) whether contextual memory restores SF after A -> B -> A rule change compared with
   overwrite; (c) whether belief confidence/age can gate trust/refresh of stale SF
   consequences; (d) whether SF need choice lowers planning nodes at the same I0 per-tick
   budget. Each ablation changes one component and answers a separate integration question.
1. **Claim and limits.** Results only say whether a small mechanism changes N1 `mix` score,
   retention, nodes or cost on 10 `val` worlds; they do not rank architectures or show
   general intelligence or feature learning (features are provided).
2. **Shortcuts and leakage.** Agents see items, levels, own actions and results only; no
   oracle inside residents. `oracle` is marked `privileged=true` and uses true rules for
   evaluation only. Changed dynamics reverses operation rules; the same 96 practice pairs
   are re-observed. `test` is refused in `evaluate` and CLI.
3. **Controls.** Strong baselines from existing work: `plan` behaviour via `a_model_truth`,
   `a_exact_model` state-dependent arbitration, `greedy`, `fixed`, `random`, `value_scratch`
   (Q-learning from scratch on real transitions), and marked true-rule `oracle`; each
   ablation has its direct control (`a_model_truth`/`a_sf_truth`, `b_overwrite`/`b_no_adapt`,
   `c_stale`/`c_refresh_all`, `d_plan_budget`/`d_greedy_budget`).
4. **Discriminating difficulty.** Pilot `mix` was unsaturated: marked ceiling 0.576, pilot
   floor-like `even` 0.509 (excluded) and pilot stale reversed-rule `sf_stale` 0.017; the
   current numeric low control will be reported with the ceiling, not hidden. (c) re-observes
   the full 96-pair practice stream under changed rules so full refresh has enough evidence
   to separate from stale (expected >=0.2 gap); the 32-observation floor regime is fixed.
   Node budget is fixed I0 `BUDGET=16`, identical for all three `d_` arms.
5. **Fair comparison.** Same worlds, task, practice stream, ticks, action set and strict
   per-arm bytearray state format for paired arms. Experiences, replays, updates/shared
   updates, memory cells, CPU, nodes/tick and peak RSS are separate; SF one-time solves are
   in `solve_cpu_us`/`shared_updates`, not hidden in act cost.
6. **Generalization.** Held out: 10 `val` worlds and seeds 0-2 (rollout/episode seeds; Q
   learning seed varies with seed), plus A -> B -> A return for memory. No `test` and no
   new task family.
7. **Outcomes and uncertainty.** Per-world and per-seed rows are in JSON; summary medians
   over seeds of per-seed means. Differences < 0.2 are inconclusive for scores/retention;
   node counts are reported raw. Timings under parallel jobs are not citable.
8. **Lifelong residents and cost.** Ablations reuse one experience/model stream without
   episode resets on the N1 needs task and report interactions, updates, CPU, memory and
   nodes/tick together.
9. **Next experiment.** If a `c_` belief gate or (d) budget result separates on score or
   cost, the smallest follow-up is the same ablation on a non-isomorphic rule change;
   otherwise stop at this screening.

## Design

- (a) `a_model_truth` vs `a_sf_truth` are the agreement diagnostic (model-plan action vs
  SF-GPI action; on states where they disagree the chosen source wins, disagreement count
  reported); they reproduce the frozen pilot comparison and make no new transfer claim.
  `a_exact_model` is a state-dependent arbitration rule: model wins only where the first
  operation of its chosen refill path is an exact observed pair in the feature model, else
  SF wins; exact-backed states and disagreements are reported.
- (b) `b_context` (W1 `ContextAgent`), `b_overwrite` (single `FeatureModelAgent`), and
  `b_no_adapt` (A SF without adaptation as control). A practice stream is followed by the
  changed reversed-rule stream; score is on B (`score`) and A after two return observations
  (`retention`); contexts count is reported.
- (c) `c_stale` (old SF), `c_refresh_all` (re-solve SF from adapted model) and `c_belief`
  (mix old and refreshed SF tables per state: use the refreshed SF need choice where the
  belief on the old path's first operation is confident and recent, else keep old SF).
  Belief confidence is `support/(support+1)` for consecutive supporting observations since
  the last contradiction, age is steps since the operation was last observed (`>=0.5`,
  `<=12`); the full 96-pair changed-rule stream is used.
- (d) `d_plan_budget` searches refill paths for both needs from one shared per-tick
  `BUDGET=16`; `d_greedy_budget` chooses one need by lower level (no SF) and spends the full
  budget on that need's path; `d_sf_budget` uses the SF GPI need choice and spends the same
  full budget on that need's path. All report weighted score, alive, plan nodes/tick and
  max/tick.
- Controls: `fixed`, `greedy`, `random`, `value_scratch` (tabular Q-learning), `oracle`
  (marked true-rule finite-horizon DP ceiling, `privileged=true`).

## Results on `val`

Summary is median over seeds 0-2 of per-seed means over 10 worlds (30 runs per arm).
`replays=0` for every arm (no replay buffer). Deterministic arms repeat across rollout
seeds; `random` and Q vary by seed. Scores are normalized weighted return for `mix`; `alive`
is the sanity objective. Observed floor-like stale/no-adapt arms are 0.0167; current
score controls are 0.436-0.443; marked ceiling `oracle` is 0.5764 (unsaturated).

| arm | score | alive | retention | disagreements | exact_states | contexts | refreshed |
|---|---|---|---|---|---|---|---|
| a_model_truth | 0.4374 | 0.0633 | — | 1912.0 | 0.0 | — | 0.0 |
| a_sf_truth | 0.5760 | 0.0183 | — | 1912.0 | 0.0 | — | 0.0 |
| a_exact_model | 0.5760 | 0.0183 | — | 1912.0 | 177.0 | — | 0.0 |
| b_context | 0.5760 | 0.0183 | 0.5202 | — | — | 2.0 | 0.0 |
| b_overwrite | 0.5760 | 0.0183 | 0.0169 | — | — | 1.0 | 0.0 |
| b_no_adapt | 0.0167 | 0.0167 | — | — | — | 1.0 | 0.0 |
| c_stale | 0.0167 | 0.0167 | — | — | — | — | 0.0 |
| c_refresh_all | 0.5760 | 0.0183 | — | — | — | — | 0.0 |
| c_belief | 0.5760 | 0.0183 | — | 91.2 | — | — | 62.4 |
| d_plan_budget | 0.3675 | 0.0383 | — | — | — | — | 0.0 |
| d_greedy_budget | 0.4311 | 0.0592 | — | — | — | — | 0.0 |
| d_sf_budget | 0.5693 | 0.0183 | — | — | — | — | 0.0 |
| fixed | 0.4430 | 0.0675 | — | — | — | — | 0.0 |
| greedy | 0.4361 | 0.0592 | — | — | — | — | 0.0 |
| random | 0.4411 | 0.1333 | — | — | — | — | 0.0 |
| value_scratch | 0.3848 | 0.1017 | — | — | — | — | 0.0 |
| oracle (ceiling) | 0.5764 | 0.0200 | — | — | — | — | 0.0 |

Costs (medians; `solve_cpu_us` is one-time model/SF/Q solve, `act_cpu_us` is rollout;
`peak_rss_kib` is the fresh per-arm process high-water from `/proc/self/status` `VmHWM`,
ranges 26.8-35.0 MiB and follows `memory_cells` groups):

| arm | experiences | replays | updates | shared_updates | memory_cells | solve_cpu_us | act_cpu_us | plan_nodes | nodes/tick | max nodes/tick | peak_rss_kib |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_model_truth | 96 | 0 | 4096 | 49152 | 53248 | 73224.0 | 516.9 | 0 | 0.00 | 0.0 | 30732 |
| a_sf_truth | 96 | 0 | 4096 | 49152 | 53248 | 73676.6 | 509.7 | 0 | 0.00 | 0.0 | 30588 |
| a_exact_model | 96 | 0 | 4096 | 49152 | 53248 | 74365.4 | 487.4 | 0 | 0.00 | 0.0 | 30876 |
| b_context | 194 | 0 | 8192 | 98304 | 106496 | 146780.8 | 979.8 | 0 | 0.00 | 0.0 | 35004 |
| b_overwrite | 194 | 0 | 8192 | 98304 | 106496 | 154473.9 | 944.2 | 0 | 0.00 | 0.0 | 34736 |
| b_no_adapt | 96 | 0 | 4096 | 49152 | 53248 | 76232.5 | 446.0 | 0 | 0.00 | 0.0 | 30552 |
| c_stale | 96 | 0 | 4096 | 49152 | 53248 | 73420.1 | 448.2 | 0 | 0.00 | 0.0 | 30984 |
| c_refresh_all | 192 | 0 | 4096 | 49152 | 53248 | 71745.5 | 475.8 | 0 | 0.00 | 0.0 | 30944 |
| c_belief | 192 | 0 | 8192 | 98304 | 106496 | 151751.7 | 492.3 | 0 | 0.00 | 0.0 | 34840 |
| d_plan_budget | 96 | 0 | 0 | 0 | 0 | 0.0 | 35552.5 | 954 | 7.95 | 10.7 | 26828 |
| d_greedy_budget | 96 | 0 | 0 | 0 | 0 | 0.0 | 14091.8 | 392 | 3.26 | 9.9 | 26796 |
| d_sf_budget | 96 | 0 | 4096 | 49152 | 53248 | 74091.4 | 15458.0 | 418 | 3.48 | 9.0 | 30692 |
| fixed | 96 | 0 | 0 | 0 | 0 | 0.0 | 676.9 | 0 | 0.00 | 0.0 | 30788 |
| greedy | 96 | 0 | 0 | 0 | 0 | 0.0 | 694.3 | 0 | 0.00 | 0.0 | 30584 |
| random | 96 | 0 | 0 | 0 | 0 | 0.0 | 821.1 | 0 | 0.00 | 0.0 | 30588 |
| value_scratch | 3696 | 0 | 3600 | 0 | 8192 | 18173.2 | 486.6 | 0 | 0.00 | 0.0 | 30808 |
| oracle (ceiling) | 0 | 0 | 491520 | 0 | 491520 | 112466.6 | 479.1 | 0 | 0.00 | 0.0 | 31976 |

Calibration (0.2 rule applies to score/retention only; node gaps are raw counts):

| comparison | left | right | gap | inconclusive |
|---|---|---|---|---|
| a_sf_truth - a_model_truth score | 0.5760 | 0.4374 | +0.1386 | yes |
| a_exact_model - a_model_truth score | 0.5760 | 0.4374 | +0.1386 | yes |
| b_context - b_overwrite retention | 0.5202 | 0.0169 | +0.5033 | no |
| c_belief - c_refresh_all score | 0.5760 | 0.5760 | 0.0000 | yes |
| c_belief - c_stale score | 0.5760 | 0.0167 | +0.5593 | no |
| c_refresh_all - c_stale score | 0.5760 | 0.0167 | +0.5593 | no |
| d_sf_budget - d_plan_budget score | 0.5693 | 0.3675 | +0.2018 | no |
| d_sf_budget - d_greedy_budget score | 0.5693 | 0.4311 | +0.1382 | yes |
| d_sf_budget - d_plan_budget nodes/tick | 3.48 | 7.95 | -4.4617 | raw count |
| d_sf_budget - d_greedy_budget nodes/tick | 3.48 | 3.26 | +0.2208 | raw count |

Per-seed rows (mean over the 10 worlds for that seed; all 30 world rows are in JSON):

| arm | seed | score | alive | retention | experiences | updates | shared_updates | memory_cells | nodes/tick | act_cpu_us | peak_rss_kib |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_model_truth | 0 | 0.4374 | 0.0633 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 552.7 | 30732 |
| a_model_truth | 1 | 0.4374 | 0.0633 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 516.9 | 30732 |
| a_model_truth | 2 | 0.4374 | 0.0633 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 500.8 | 30732 |
| a_sf_truth | 0 | 0.5760 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 520.1 | 30588 |
| a_sf_truth | 1 | 0.5760 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 509.7 | 30588 |
| a_sf_truth | 2 | 0.5760 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 507.8 | 30588 |
| a_exact_model | 0 | 0.5760 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 492.1 | 30876 |
| a_exact_model | 1 | 0.5760 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 487.4 | 30876 |
| a_exact_model | 2 | 0.5760 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 484.6 | 30876 |
| b_context | 0 | 0.5760 | 0.0183 | 0.5202 | 194 | 8192 | 98304 | 106496 | 0.00 | 973.8 | 35004 |
| b_context | 1 | 0.5760 | 0.0183 | 0.5202 | 194 | 8192 | 98304 | 106496 | 0.00 | 983.0 | 35004 |
| b_context | 2 | 0.5760 | 0.0183 | 0.5202 | 194 | 8192 | 98304 | 106496 | 0.00 | 979.8 | 35004 |
| b_overwrite | 0 | 0.5760 | 0.0183 | 0.0169 | 194 | 8192 | 98304 | 106496 | 0.00 | 941.1 | 34736 |
| b_overwrite | 1 | 0.5760 | 0.0183 | 0.0169 | 194 | 8192 | 98304 | 106496 | 0.00 | 945.9 | 34736 |
| b_overwrite | 2 | 0.5760 | 0.0183 | 0.0169 | 194 | 8192 | 98304 | 106496 | 0.00 | 944.2 | 34736 |
| b_no_adapt | 0 | 0.0167 | 0.0167 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 473.9 | 30552 |
| b_no_adapt | 1 | 0.0167 | 0.0167 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 446.0 | 30552 |
| b_no_adapt | 2 | 0.0167 | 0.0167 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 445.0 | 30552 |
| c_stale | 0 | 0.0167 | 0.0167 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 452.2 | 30984 |
| c_stale | 1 | 0.0167 | 0.0167 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 448.2 | 30984 |
| c_stale | 2 | 0.0167 | 0.0167 | — | 96 | 4096 | 49152 | 53248 | 0.00 | 446.1 | 30984 |
| c_refresh_all | 0 | 0.5760 | 0.0183 | — | 192 | 4096 | 49152 | 53248 | 0.00 | 486.4 | 30944 |
| c_refresh_all | 1 | 0.5760 | 0.0183 | — | 192 | 4096 | 49152 | 53248 | 0.00 | 475.0 | 30944 |
| c_refresh_all | 2 | 0.5760 | 0.0183 | — | 192 | 4096 | 49152 | 53248 | 0.00 | 475.8 | 30944 |
| c_belief | 0 | 0.5760 | 0.0183 | — | 192 | 8192 | 98304 | 106496 | 0.00 | 508.1 | 34840 |
| c_belief | 1 | 0.5760 | 0.0183 | — | 192 | 8192 | 98304 | 106496 | 0.00 | 484.1 | 34840 |
| c_belief | 2 | 0.5760 | 0.0183 | — | 192 | 8192 | 98304 | 106496 | 0.00 | 492.3 | 34840 |
| d_plan_budget | 0 | 0.3675 | 0.0358 | — | 96 | 0 | 0 | 0 | 7.95 | 35552.5 | 26828 |
| d_plan_budget | 1 | 0.3874 | 0.0400 | — | 96 | 0 | 0 | 0 | 7.54 | 33495.4 | 26828 |
| d_plan_budget | 2 | 0.3614 | 0.0383 | — | 96 | 0 | 0 | 0 | 8.02 | 35805.8 | 26828 |
| d_greedy_budget | 0 | 0.4311 | 0.0575 | — | 96 | 0 | 0 | 0 | 3.30 | 14331.7 | 26796 |
| d_greedy_budget | 1 | 0.4346 | 0.0592 | — | 96 | 0 | 0 | 0 | 3.07 | 13201.1 | 26796 |
| d_greedy_budget | 2 | 0.4285 | 0.0592 | — | 96 | 0 | 0 | 0 | 3.26 | 14091.8 | 26796 |
| d_sf_budget | 0 | 0.5693 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 3.56 | 15777.5 | 30692 |
| d_sf_budget | 1 | 0.5740 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 3.30 | 14525.5 | 30692 |
| d_sf_budget | 2 | 0.5679 | 0.0183 | — | 96 | 4096 | 49152 | 53248 | 3.48 | 15458.0 | 30692 |
| fixed | 0 | 0.4430 | 0.0675 | — | 96 | 0 | 0 | 0 | 0.00 | 684.7 | 30788 |
| fixed | 1 | 0.4430 | 0.0675 | — | 96 | 0 | 0 | 0 | 0.00 | 670.9 | 30788 |
| fixed | 2 | 0.4430 | 0.0675 | — | 96 | 0 | 0 | 0 | 0.00 | 676.9 | 30788 |
| greedy | 0 | 0.4361 | 0.0592 | — | 96 | 0 | 0 | 0 | 0.00 | 711.5 | 30584 |
| greedy | 1 | 0.4361 | 0.0592 | — | 96 | 0 | 0 | 0 | 0.00 | 694.3 | 30584 |
| greedy | 2 | 0.4361 | 0.0592 | — | 96 | 0 | 0 | 0 | 0.00 | 692.9 | 30584 |
| random | 0 | 0.4305 | 0.1333 | — | 96 | 0 | 0 | 0 | 0.00 | 823.0 | 30588 |
| random | 1 | 0.4504 | 0.1442 | — | 96 | 0 | 0 | 0 | 0.00 | 808.1 | 30588 |
| random | 2 | 0.4411 | 0.1042 | — | 96 | 0 | 0 | 0 | 0.00 | 821.1 | 30588 |
| value_scratch | 0 | 0.3635 | 0.0725 | — | 3696 | 3600 | 0 | 8192 | 0.00 | 486.6 | 30808 |
| value_scratch | 1 | 0.4015 | 0.1642 | — | 3696 | 3600 | 0 | 8192 | 0.00 | 486.2 | 30808 |
| value_scratch | 2 | 0.3848 | 0.1017 | — | 3696 | 3600 | 0 | 8192 | 0.00 | 488.8 | 30808 |
| oracle | 0 | 0.5764 | 0.0200 | — | 0 | 491520 | 0 | 491520 | 0.00 | 507.9 | 31976 |
| oracle | 1 | 0.5764 | 0.0200 | — | 0 | 491520 | 0 | 491520 | 0.00 | 479.1 | 31976 |
| oracle | 2 | 0.5764 | 0.0200 | — | 0 | 491520 | 0 | 491520 | 0.00 | 479.1 | 31976 |

## What it shows and what it does not

- **(a) Source of truth.** The global-source pair is an agreement diagnostic reproducing
  the frozen pilot (`a_sf_truth` 0.5760 at the marked ceiling 0.5764 vs `a_model_truth`
  0.4374; gap +0.1386, below 0.2, inconclusive) with 1912/4096 disagreeing states; it is
  not a new score result. The state-dependent `a_exact_model` trusts the model only on 177
  states whose path starts with an exact observed pair and otherwise uses SF; its score is
  0.5760, the same as SF truth, so exact-backed model arbitration does not change the score
  on `mix` (gap vs model truth +0.1386 inconclusive).
- **(b) Memory after rule change.** On B both adapted arms reach 0.5760 vs `b_no_adapt`
  0.0167; after two return observations to A, `b_context` retains 0.5202 and `b_overwrite`
  only 0.0169 (gap +0.5033, clears 0.2). Context memory protects the A SF consequence model;
  it does not improve B score over overwrite and costs one extra context/solve.
- **(c) Belief confidence/age.** With the full 96-pair changed-rule stream the regime is
  discriminating: `c_refresh_all` 0.5760 separates from `c_stale` 0.0167 by +0.5593 (clears
  0.2) and reaches the ceiling. `c_belief` actually mixes old and refreshed SF tables:
  old and refreshed SF actions disagree on 91.2 states, the confidence/age gate changes
  62.4 state actions to refreshed SF, and its score is 0.5760 — equal to full refresh
  (gap 0.0, inconclusive) and +0.5593 above stale. The gate did not save solve cost in this
  implementation because both SF tables are solved (shared_updates 98304, memory_cells
  106496, solve CPU 151.8 ms vs 71.7 ms for full refresh).
- **(d) Planning budget.** Under shared `BUDGET=16`, `d_sf_budget` scores 0.5693 vs
  `d_plan_budget` 0.3675 (+0.2018 median, just clears 0.2; per-seed gaps 0.1866-0.2065
  straddle the threshold) with 3.48 vs 7.95 plan nodes/tick. But the split-budget plan
  baseline spends 8/8 nodes on both needs while SF spends all 16 on one need: the non-SF
  single-need full-budget control `d_greedy_budget` scores 0.4311 with 3.26 nodes/tick.
  Against that control SF's score gap is +0.1382 (inconclusive) and nodes/tick is +0.22
  raw (slightly higher, not lower). Thus SF's advantage here is not confirmed beyond a
  cheaper non-SF greedy need choice; the large gain vs `d_plan_budget` includes the budget
  allocation change.
- **Controls/floor/ceiling.** Low floor-like stale/no-adapt arms are 0.0167, current
  fixed/greedy/random controls 0.436-0.443, Q `value_scratch` 0.3848 with 3696 experiences
  and 3600 updates, and marked oracle ceiling 0.5764 (<1, unsaturated); pilot `even` floor
  0.509 was excluded. Every SF arm uses 96 practice observations (plus full changed-rule
  stream in b/c).
- **Peak RSS.** Fresh per-arm process high-water from `/proc/self/status` `VmHWM` is
  26.8-35.0 MiB (d_plan/d_greedy 26.8, SF/d/controls ~30.5-31.0, b/c two-table arms
  34.7-35.0), consistent with memory_cells; timings are not citable.
- **Not shown:** general feature learning (features provided), new task families, `test`,
  model-seed uncertainty, a score difference between belief-gated and full SF refresh, a
  >=0.2 SF score advantage over greedy single-need full-budget planning, or architecture
  choice.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Four ablation answers: (a) global source diagnostic reproduces pilot (+0.1386 inconclusive, no new transfer claim); exact-backed state arbitration chooses model on 177 states but score stays 0.5760; (b) contextual memory retains A SF 0.5202 vs overwrite 0.0169 (+0.5033 clears 0.2); (c) full refresh separates stale by +0.5593 and the confidence/age gate refreshes 62.4 changed SF states to match 0.5760 (gap 0 vs full refresh, inconclusive) at double solve cost; (d) SF clears split-budget plan score by +0.2018 (per-seed straddles 0.2) and cuts nodes/tick 7.95 -> 3.48, but vs greedy single-need full-budget control +0.1382 is inconclusive and nodes/tick 3.48 vs 3.26 is slightly higher. No claim beyond N1 `mix` on `val`. |
| 2-3 | No oracle inside residents; `oracle` marked privileged; `test` refused in evaluate/CLI; features explicitly provided; controls `a_model_truth`/plan, `a_exact_model`, `greedy`, `fixed`, `random`, `value_scratch`, `b_overwrite`/`b_no_adapt`, `c_stale`/`c_refresh_all`, `d_plan_budget`/`d_greedy_budget`; paired arms share worlds/task/practice/ticks/budget. |
| 4-5 | Floor-like stale/no-adapt 0.0167, current controls 0.436-0.443, ceiling 0.5764 unsaturated; c now discriminating (refresh vs stale +0.5593). Experiences, replays, updates/shared updates, memory cells, solve/act CPU, nodes/tick and fresh per-arm RSS separated; Q pays 3696 experiences/3600 updates, SF 96 practice + solves; b/c add 96 changed-rule observations (192 experiences total). Timings not citable. |
| 6-7 | `val` worlds 0-9, seeds 0-2; per-seed rows show deterministic repeats and Q/random variation; all arms finished to horizon; no timeouts. Held-out `mix`; no `test` or new family. |
| 8-9 | Lifelong cost: SF reuses one 96-observation solve (memory_cells 53248, solve ~74 ms) vs Q 8192 cells and 3696 experiences; contextual memory doubles contexts/costs; belief gate uses both old/new SF tables (106496 cells, 151.8 ms) so it does not save compute. Unresolved: d vs greedy is inconclusive; c gate needs partial/selective SF solve to test saving; next smallest test is non-isomorphic rule change and selective refresh cost, otherwise stop. |
