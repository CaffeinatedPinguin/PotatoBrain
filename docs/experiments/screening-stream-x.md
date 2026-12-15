# Stream-X screening: per-transition online RL without replay (`val`, not citable)

Run 2026-12-15 on `task/p18` (local, not published; `dirty: yes`), image `ala-bench:train`
(`--network none`), 7 min 43 s wall with other jobs in parallel: **wall/CPU timings are NOT citable**
(arms ran in separate worker processes). Raw JSON `lab/runs/stream-x-val.json` is git-ignored and not
committed; command, split, seeds and arms are in the [manifest](../results/stream-x-val-manifest.txt).

## Design

`training/stream_x.py` compares a small Stream-X-style online learner with our current RL on E2
(`training/rl_env.py`, default held-out delay 15), using only the `val` split; the CLI rejects `test` and
`train`. Training episodes use `val` indices `1_000_000 + seed * 10_000_000 + episode`, while evaluation
uses disjoint `val` indices `0 .. val_episodes - 1` (default 512) through `rl_env.batch` and its score
closure. Each arm/seed runs in a fresh worker subprocess, so its training CPU (environment, action and
update phases only; evaluation and `val` batch generation excluded as `eval_cpu_s`) and its process peak
RSS belong to that worker only; peak RSS still includes the PyTorch runtime baseline.

Why this setting: our recorded pilot reached `val` 0.95 on E2 delay 5 in 50 updates (3200 episodes) and on
E2 delay 20 in 100 updates (6400 episodes) for all three seeds
([lab-005-rl-pilot.md](../results/lab-005-rl-pilot.md)). Delay 15 is a held-out delay not in that table
and the budget 3200 episodes is 50 baseline batch updates, below the known delay-20 saturation budget;
milestones every 64 episodes match one baseline update. The registered claim is learning speed, per-seed
stability and cost (CPU, RSS, update cost) at matched interactions, not a final-reward ceiling comparison;
the spec p18 (2026-12-15) asks for this small E1/E2 pilot and warns against repeating saturated screens.

Arms on the same episodes per seed:
- `stream_x`: feedforward actor-critic (two hidden layers of 32, LeakyReLU, layer norm, sparse 0.9
  initialisation with zero biases and at least one nonzero input weight per row), **Stream-AC** update
  per transition: one action sample, immediate update at every tick with ObGD eligibility traces
  (`lr=1.0`, `gamma=0.99`, `lambda=0.8`, `kappa_policy=3.0`, `kappa_value=2.0`, entropy coefficient
  0.01), trace reset at episode end, no replay buffer, batch 1. Non-terminal ticks receive the
  environment's known reward 0 and the final tick its score reward; each transition is used once when it
  arrives. Answers to reward only, no oracle.
- `ours_rl`: our existing GRU-64 actor-critic (`training/rl.py`, `rl_env.batch`, `rl.rollout`,
  `rl.update`), Adam `lr=0.01`, batch 64, same `gamma`/entropy and value coefficient 0.5; fresh episodes
  each update, no replay buffer.
- `simple_tabular`: strong simple non-neural control: epsilon-greedy (`epsilon=0.1`) tabular Q-learning
  (`alpha=0.2`) indexed by the visible one-hot symbol, updated once per episode on the credited E2
  first-tick pair `(observation at tick 0, action at tick 0)` from the terminal reward; no replay. It
  uses only observations and rewards, not the hidden symbol/target, and knows only E2's public crediting
  rule.
- `scripted_ceiling`: marked scripted ceiling (`scripted=True`, `privileged=False`,
  `control=marked_ceiling_scripted`) that copies the visible symbol to the action. In E2 the symbol is
  visible on every tick, so this is a strong non-privileged reactive solution, not an oracle; it is the
  evaluation-only ceiling reference.

Matched budgets: identical `val` episode indices and equal total episodes/environment ticks per arm and
seed (default 3200 episodes per seed per arm) and no hyperparameter tuning on either learner. Report per
seed: final `val` reward, reward/entropy curve at evaluation milestones every 64 episodes, episodes,
environment ticks, replays (0), updates (per-transition updates for `stream_x`, episode updates for
`simple_tabular`, batch updates for `ours_rl`), train CPU and wall time, evaluation CPU/wall, environment/
action/update phase wall times, update microseconds, action microseconds per step, parameter count,
eligibility-trace entries, worker PID/isolation flag and peak RSS.

Adaptation and limits from the sources (accessed 2026-12-15):
https://arxiv.org/abs/2410.14606 and https://github.com/mohmdelsayed/streaming-drl
(`README.md`, `stream_ac_discrete.py`, `optim.py`, `sparse_init.py`, `normalization_wrappers.py`):
obeyed sparse init, layer norm, ObGD eligibility traces and TD actor-critic update. Omitted running
observation/reward signal normalisation because inputs (one-hot) and rewards (0/1) are already bounded;
left the policy feedforward because GRU online recurrent gradients/eligibility traces need separate
validation; no GPU, no new dependency.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: registered learning-speed/stability/cost screen of a per-transition Stream-X recipe versus our batch actor-critic on a held-out E2 delay (15) with a 3200-episode budget below the known delay-20 saturation budget and 64-episode milestones; not a final-reward ceiling claim; one small `val` screen, not an architecture decision. |
| 1 | Claim: supports only this E2 feedforward delayed-reward pilot on `val` with one default configuration; does not validate GRU/POMDP online recurrent gradients, Atari/MuJoCo results, or residents. |
| 2 | Shortcuts/leakage: agents see observations and rewards only; no hidden target access; `val` train/eval indices are disjoint and `test`/`train` splits are refused by CLI; `scripted_ceiling` is marked scripted and non-privileged; E2 has a trivial observable reactive solution, so the ceiling is a scripted control, not a hidden-information oracle. |
| 3 | Controls: our existing GRU actor-critic (`ours_rl`), corrected `simple_tabular` updating E2's credited tick-0 pair and learning at delay > 0, and the marked scripted reactive ceiling `scripted_ceiling`; no random-only comparison. |
| 4 | Difficulty: E2 has a trivial reactive ceiling (scripted 1.0, random ~0.25); delay 15 is harder than the saturated delay 5 pilot and its budget is below the recorded delay-20 100-update threshold, but final reward may still saturate or floor. Learning curve, per-seed spread, CPU, RSS and update cost are the registered discriminating measures; final differences below 0.2 are inconclusive. |
| 5 | Fair comparison: same episode indices, split, episode/tick budgets and seeds; no tuning on either learner; episodes, updates, replays, train CPU (eval excluded), eval CPU, isolated per-worker RSS, phase times, update cost, parameters and memory reported separately per seed. |
| 6 | Generalization: held-out delay 15 (not in the recorded delay 0/5/20/60 pilot table) with new `val` episode indices and model seeds (0-2); no new task family or delay-transfer claim. |
| 7 | Outcomes and uncertainty: per-seed rows, learning curves every 64 episodes, failures/timeouts, spread across seeds and costs; differences below 0.2 will be reported as inconclusive; 3 model seeds are not episode seeds. |
| 8 | Lifelong/cost: no lifelong residents; stream uses batch 1 and an eligibility trace and can keep learning without episode replay, while `ours_rl` uses batched BPTT; cost is single-thread CPU/RSS isolated per worker process and update microseconds, memory is worker peak RSS (includes PyTorch baseline) plus trace entries. |
| 9 | Next: if delay 15 is saturated or at the floor, the smallest discriminating test is a held-out E2b hidden-tick delayed-credit task or a matched larger-delay screen without changing budget, then separate validation of online recurrent gradients for GRU; otherwise record the streaming recipe as supported for this small family. |

## Results on `val`

All numbers below come from `lab/runs/stream-x-val.json` (3 seeds, 3200 episodes / 51200 env steps per
seed per arm, 50 batch updates for `ours_rl`). Wall/CPU timings are from one shared run and are not
citable; relative magnitudes are reported only as observed.

Per-seed rows (train CPU/wall exclude `val` evaluation; update us is wall time per update call):

| agent | seed | final val | episodes | env steps | replays | updates | update us | train CPU s | train wall s | peak RSS KiB | params | trace entries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stream_x | 0 | 0.000 | 3200 | 51200 | 0 | 51200 | 2471.645 | 138.786 | 138.790 | 327828 | 2725 | 2725 |
| stream_x | 1 | 0.264 | 3200 | 51200 | 0 | 51200 | 2505.320 | 140.753 | 140.811 | 327060 | 2725 | 2725 |
| stream_x | 2 | 0.264 | 3200 | 51200 | 0 | 51200 | 2431.677 | 136.586 | 136.606 | 328712 | 2725 | 2725 |
| ours_rl | 0 | 1.000 | 3200 | 51200 | 0 | 50 | 13400.311 | 1.172 | 1.172 | 337824 | 14149 | 0 |
| ours_rl | 1 | 1.000 | 3200 | 51200 | 0 | 50 | 13293.174 | 1.166 | 1.166 | 337096 | 14149 | 0 |
| ours_rl | 2 | 1.000 | 3200 | 51200 | 0 | 50 | 13233.018 | 1.157 | 1.157 | 337408 | 14149 | 0 |
| simple_tabular | 0 | 1.000 | 3200 | 51200 | 0 | 3200 | 6.767 | 0.794 | 0.794 | 231920 | 16 | 0 |
| simple_tabular | 1 | 1.000 | 3200 | 51200 | 0 | 3200 | 6.730 | 0.805 | 0.805 | 232240 | 16 | 0 |
| simple_tabular | 2 | 1.000 | 3200 | 51200 | 0 | 3200 | 6.733 | 0.797 | 0.797 | 231964 | 16 | 0 |
| scripted_ceiling | 0 | 1.000 | 3200 | 51200 | 0 | 0 | 0.000 | 0.485 | 0.485 | 229504 | 0 | 0 |
| scripted_ceiling | 1 | 1.000 | 3200 | 51200 | 0 | 0 | 0.000 | 0.489 | 0.489 | 229264 | 0 | 0 |
| scripted_ceiling | 2 | 1.000 | 3200 | 51200 | 0 | 0 | 0.000 | 0.481 | 0.481 | 229608 | 0 | 0 |

Stability and medians (spread = max - min over seeds; timings not citable):

| agent | final val median (min-max) | spread | env steps | updates | replays | train CPU s median | update us median | action us/step median | RSS KiB median | params | trace entries |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stream_x | 0.264 (0.000-0.264) | 0.264 | 51200 | 51200 | 0 | 138.786 | 2471.645 | 224.475 | 327828 | 2725 | 2725 |
| ours_rl | 1.000 (1.000-1.000) | 0.000 | 51200 | 50 | 0 | 1.166 | 13293.174 | 6.392 | 337408 | 14149 | 0 |
| simple_tabular | 1.000 (1.000-1.000) | 0.000 | 51200 | 3200 | 0 | 0.797 | 6.733 | 9.411 | 231964 | 16 | 0 |
| scripted_ceiling | 1.000 (1.000-1.000) | 0.000 | 51200 | 0 | 0 | 0.485 | 0.000 | 3.951 | 229504 | 0 | 0 |

Learner curves at selected 64-episode milestones (val reward; `simple_tabular` and `scripted_ceiling`
have no curve recorded, final val 1.000 on every seed):

| agent | seed | 0 | 64 | 128 | 256 | 512 | 768 | 1024 | 1280 | 1600 | 1920 | 2240 | 2560 | 2880 | 3200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stream_x | 0 | 0.250 | 0.736 | 0.252 | 0.234 | 0.234 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.000 |
| stream_x | 1 | 0.264 | 0.514 | 0.514 | 0.514 | 0.000 | 0.498 | 0.516 | 0.516 | 0.516 | 0.516 | 0.516 | 0.264 | 0.264 | 0.264 |
| stream_x | 2 | 0.000 | 0.252 | 0.252 | 0.252 | 0.252 | 0.516 | 0.516 | 0.516 | 0.516 | 0.516 | 0.516 | 0.264 | 0.264 | 0.264 |
| ours_rl | 0 | 0.252 | 0.000 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.750 | 0.516 | 0.766 | 0.736 | 1.000 | 1.000 | 1.000 |
| ours_rl | 1 | 0.000 | 0.000 | 0.250 | 0.250 | 0.484 | 0.000 | 0.252 | 0.252 | 0.252 | 0.252 | 1.000 | 1.000 | 1.000 | 1.000 |
| ours_rl | 2 | 0.250 | 0.250 | 0.250 | 0.252 | 0.252 | 0.252 | 0.252 | 0.502 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

What the run shows:
- `stream_x` did not sustain learning at delay 15: final val median 0.264 (0.000 / 0.264 / 0.264), only
  transient early/mid peaks up to 0.736 (seed 0 at episode 64), then collapse; seed spread 0.264 and final
  seed 0 at 0.000, below the ~0.25 random floor. It never reached 1.0.
- `ours_rl` reached final val 1.0 on all three seeds: in the shown curve 1.0 holds from milestone 2560 / 2240
  / 1600 for seeds 0 / 1 / 2 (seed 0 first hits 1.0 at the unshown 2496 milestone in the raw JSON); spread
  0.000. The final median gap `ours_rl` - `stream_x` is 0.736 (>= 0.2), so on this pilot the feedforward
  Stream-X adaptation (ObGD, per-transition, hidden 32) is slower, less stable and worse in final reward
  than our current GRU batch actor-critic at matched interactions; this is not a claim about the general
  Stream-X method.
- Controls confirm the ceiling: `simple_tabular` (16 params) and marked `scripted_ceiling` (non-privileged,
  0 params) both reached 1.0 on every seed; the task is saturated for reactive/tabular/GRU arms, so final
  reward cannot separate those three, and `stream_x` vs the ~0.25 floor (median gap 0.014) is below 0.2
  (inconclusive/floor).
- Cost observed (not citable): `stream_x` ran 51200 per-transition updates per seed (train CPU median
  138.786 s, 2471.645 us/update, 224.475 us/action step), while `ours_rl` ran 50 batch updates at the same
  51200 env steps (train CPU median 1.166 s, 13293.174 us/batch update, 6.392 us/action step); median peak
  RSS per worker was 327828 KiB (`stream_x`) vs 337408 KiB (`ours_rl`), 231964 (`simple_tabular`) and
  229504 (`scripted_ceiling`), including the PyTorch baseline. Replays are 0 in every row.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Supports only this small feedforward E2 delay-15 `val` pilot: the feedforward Stream-X adaptation (ObGD traces, sparse init, layer norm, no replay, hidden 32) did not learn stably, with final val median 0.264 and seed spread 0.264, while our GRU batch actor-critic reached 1.0 on all seeds at matched episodes/ticks. It does not establish anything about GRU/POMDP online recurrent gradients, other tasks, Atari/MuJoCo or the whole Stream-X method; not a selection against the published method beyond this adaptation. |
| 2-3 | Controls work: `simple_tabular` and non-privileged marked `scripted_ceiling` both 1.0, `ours_rl` 1.0; no oracle/leakage; CLI refuses `test`/`train`; E2 delay 15 is saturated by the reactive/tabular/GRU arms, so the ceiling separates only `stream_x` (below/near floor) from the 1.0 arms. |
| 4-5 | Ceiling/floor: `ours_rl`, `simple_tabular`, `scripted_ceiling` at 1.0, `stream_x` at 0.0-0.264 (spanning below and near the ~0.25 floor). Matched episodes/ticks/seeds and no tuning; replays 0; updates, train CPU/wall (eval excluded), update cost, params, traces and per-worker RSS reported per seed. Wall/CPU timings are not citable (single run under parallel jobs). Final `ours_rl` - `stream_x` gap 0.736 >= 0.2; `stream_x` vs floor and any comparison among 1.0 arms are inconclusive by the < 0.2 rule. |
| 6-7 | Generalization: held-out delay 15 only, one E2 family, 3 model seeds; per-seed rows, curves and spread reported; all rows completed 3200 episodes with no recorded timeout/failure. Uncertainty: 3 seeds, one run, timings not citable; no new task family or delay-transfer claim. |
| 8-9 | No lifelong residents; per-worker peak RSS includes the PyTorch baseline (229264-337824 KiB (per-row min and max over all 12 rows)) and `stream_x` holds 2725 eligibility-trace entries. Observed training cost was much higher for per-transition updates than 50 batch updates (timings not citable). Next smallest discriminating test: first a delay-0/5 sanity check of the Stream-X adaptation (trace/hyperparameters) to separate adaptation failure from delay-15 difficulty, then a separate validation of online recurrent GRU gradients on a memory task; do not transfer this feedforward result to GRU/POMDP. |

## p18b follow-up (`val`, not citable): reference conformance, credit assignment and 2x2 architecture/update separation

New experiment in the same file and module; old pilot rows, thresholds and commands above are unchanged.
Reference sources were read only for comparison (repo `mohmdelsayed/streaming-drl`, pinned at commit
`407dca7a8b584c1c20bc649053557f66e270b1e6` — branch `2024`, the revision behind the raw `main` files
`stream_ac_discrete.py`, `optim.py`, `sparse_init.py`, `normalization_wrappers.py`; and
<https://arxiv.org/abs/2410.14606>; accessed 2026-12-15) and are not vendored or added as a dependency.
`training/tests/test_stream_x.py::StreamReferenceTest` checks the same fixed weights and transition sequence
against the reference update/ObGD code after every nonterminal transition and records the initialisation difference. Documented differences:
(a) `_sparse_init` caps zeros at `fan_in - 1`, while the reference `sparse_init` does not; with the pilot's
6 inputs `ceil(0.9*6)=6` would zero every first-layer row, so one input weight per row stays nonzero (identical
for all other fan-ins); (b) running observation/reward normalisation wrappers are omitted (inputs one-hot,
rewards 0/1); (c) private `torch.Generator` per agent instead of the global torch RNG (same per-seed stream);
(d) optional `overshooting_info` diagnostic omitted; `update_params` has default `entropy_coeff=0.01`;
(e) parameter names `actor`/`critic` vs `policy_net`/`value_net`. ObGD update, eligibility trace decay/reset,
TD delta, entropy sign and actor/critic gradients match the reference on the fixed example.

New command (separate manifest `docs/results/stream-x2-val-manifest.txt`, raw row JSON in git-ignored
`lab/runs/stream-x2-val.json`, full stdout log in `lab/runs/gate_out.txt`):
`python -m training.stream_x --suite x2 --split val --task e2 --budget-steps 51200 --eval-every 64 --val-episodes 512 --seeds 0 1 2 --threads 1 --jobs 4`

Arms (same 51200-tick interaction budget per seed per arm, same val train/eval index split, fresh worker
process per row; the smallest set answering Q2/Q3, baseline cells reused from the pilot above):
- credit assignment: `stream_x` (FF hidden 32 + layer norm, sparse 0.9, ObGD) with `lamda` in {0.0, 0.95}
  at delay 15, plus `lamda=0.8` at delay 5; delay 15 baseline `lamda=0.8` is the pilot `stream_x` row above
  (same seed/episode/val indices, 3200 episodes/51200 ticks). Delay 15 uses 3200 episodes (51200 ticks),
  delay 5 uses 8533 episodes (51198 ticks, floor of the same tick budget). Lambda 0 removes trace carry-over;
  lambda 0.95 keeps it longer.
- 2x2 architecture x update at delay 15: architecture = FF hidden 32 + layer norm (sparse init) or GRU-64
  (`rl.make_net`); update = our batch Adam actor-critic (batch 64, `rl.returns`/policy+value+entropy objective,
  lr 0.01, value coefficient 0.5) or ObGD per-transition. Cells: `ff_adam` (FF+Adam batch; new),
  `stream_x_l0.8_d15` (FF+ObGD; pilot row above), `ours_rl` (GRU+Adam batch; rerun here and pilot above),
  `gru_obgd` (GRU+ObGD per transition; new). `gru_obgd` is an **adaptation**, not a pure update factor: the
  shared GRU trunk uses one ObGD optimizer kappa 2.0 (not separate policy/value optimizers kappa 3.0/2.0), the
  combined loss is `log_prob + entropy - v_s` (its value term gradient equals the batch squared-value term with
  coefficient 0.5 because `d[0.5(V-G)^2]/dV = V-G = -delta`), hidden state is carried per tick and detached
  and reset on done. Therefore `ours_rl` vs `gru_obgd` is not interpreted as isolating architecture vs update.
- controls: `simple_tabular` and marked non-privileged `scripted_ceiling` at delay 15, 3200 episodes, same
  seeds; `test`/`train` splits are refused by the CLI.

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: tells whether the pilot's slow Stream-X learning is tied to trace decay / delayed credit (lambda and delay), and whether it comes from the FF architecture or the ObGD/per-transition update (2x2 with FF/GRU and batch Adam/ObGD per transition; `gru_obgd` is an adaptation with shared trunk/one kappa-2 optimizer/combined loss so architecture-vs-update is bounded); plus a fixed-transition parity check against the authors' code. Worth one small screen at the registered budget; no broad tuning. |
| 1 | Claim: supports only this E2 `val` setup with the listed configs and one run per seed; not a general verdict on Stream-AC, online recurrent training or other tasks; a difference < 0.2 is inconclusive. |
| 2 | Shortcuts/leakage: agents see observations and rewards only, no hidden target/oracle; `val` train/eval indices disjoint; CLI rejects `test`/`train`; `scripted_ceiling` is marked scripted and non-privileged; E2 has a trivial reactive solution, so 1.0 is a ceiling not evidence of credit assignment. |
| 3 | Controls: strong simple `simple_tabular` (credited tick-0 pair, no neural net) and marked `scripted_ceiling`, plus the 2x2 cells sharing architecture or update, and lambda=0 ablation; not only random. |
| 4 | Difficulty: E2 delay 5/15 is saturated by GRU+Adam, tabular and scripted controls, so final 1.0 cannot separate them; discriminating measures are learning curves, crossing time, final reward below 1.0, per-seed spread and whether lambda/delay or architecture/update moves `stream_x` off the floor. Ceiling/floor results are reported as inconclusive. |
| 5 | Fair comparison: same seeds 0-2, same interaction budget (~51200 env ticks per seed per arm), same `val` evaluation 512 episodes, no tuning; experiences, updates, replays, params, trace entries, train CPU/wall (eval excluded), eval CPU/wall and update/action cost reported per seed; peak RSS is recorded but inherits the gate-parent floor (not arm-comparable); timings under parallel jobs are not citable. `gru_obgd` differs from the reference in shared trunk/one optimizer kappa 2.0/combined loss, so its comparison with `ours_rl` is not a pure update-factor test. |
| 6 | Generalization: held-out E2 delay 15 and delay 5 with new val indices, same 3 model seeds; no new task family. |
| 7 | Outcomes and uncertainty: per-seed rows, curves every 64 episodes, spread and per-row cost; differences < 0.2 inconclusive; 3 seeds and one run; no timeouts expected but any failure reported. |
| 8 | Lifelong/cost: no lifelong residents; per-transition arms use eligibility traces (2725 FF / 14149 GRU entries) and batch arms use Adam; measured peak RSS includes the PyTorch baseline and inherits the gate-parent floor (arm differences below it are not visible). |
| 9 | Next: if delay 5 learns where delay 15 fails, the smallest discriminating follow-up is a matched longer-lambda/trace test at delay 15; if FF+Adam vs GRU+Adam separates, test the matching architecture/update on a hidden-credit task (E2b) without raising budget; otherwise stop and do not tune on `test`. |

### Results on `val` (x2 run, 2026-12-15)

All numbers below are extracted from the 24 row JSON objects emitted by the completed x2 run (3 seeds;
raw row JSON saved in git-ignored `lab/runs/stream-x2-val.json`, full stdout in `lab/runs/gate_out.txt`).
Wall/CPU timings were measured with 4 workers sharing the host inside one full-gate run and are **not
citable**; `peak RSS KiB` is 461572 on every row because workers inherit the gate test process's
`ru_maxrss` floor, so arm-specific memory is masked and not comparable (reported as a limitation).
Experiences, updates, replays, parameters and trace entries are exact; `difference < 0.2` is inconclusive.

Per-seed rows (`update us` = wall per update call; train CPU/wall exclude `val` evaluation):

| agent | seed | final val | episodes | env steps | replays | updates | update us | train CPU s | train wall s | eval CPU s | params | trace entries | peak RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stream_x_l0_d15 | 0 | 0.250 | 3200 | 51200 | 0 | 51200 | 1986.515 | 116.910 | 116.914 | 0.326 | 2725 | 2725 | 461572 |
| stream_x_l0_d15 | 1 | 0.514 | 3200 | 51200 | 0 | 51200 | 1956.302 | 115.115 | 115.118 | 0.325 | 2725 | 2725 | 461572 |
| stream_x_l0_d15 | 2 | 0.264 | 3200 | 51200 | 0 | 51200 | 1954.590 | 115.073 | 115.079 | 0.327 | 2725 | 2725 | 461572 |
| stream_x_l0.95_d15 | 0 | 0.736 | 3200 | 51200 | 0 | 51200 | 1975.675 | 116.294 | 116.297 | 0.325 | 2725 | 2725 | 461572 |
| stream_x_l0.95_d15 | 1 | 0.498 | 3200 | 51200 | 0 | 51200 | 1959.581 | 115.529 | 115.532 | 0.325 | 2725 | 2725 | 461572 |
| stream_x_l0.95_d15 | 2 | 1.000 | 3200 | 51200 | 0 | 51200 | 1949.301 | 114.782 | 114.785 | 0.325 | 2725 | 2725 | 461572 |
| stream_x_l0.8_d5 | 0 | 1.000 | 8533 | 51198 | 0 | 51198 | 1955.565 | 115.617 | 115.621 | 0.358 | 2725 | 2725 | 461572 |
| stream_x_l0.8_d5 | 1 | 1.000 | 8533 | 51198 | 0 | 51198 | 1988.339 | 117.568 | 117.571 | 0.358 | 2725 | 2725 | 461572 |
| stream_x_l0.8_d5 | 2 | 1.000 | 8533 | 51198 | 0 | 51198 | 1961.915 | 115.968 | 115.971 | 0.357 | 2725 | 2725 | 461572 |
| ff_adam | 0 | 1.000 | 3200 | 51200 | 0 | 50 | 5077.570 | 0.479 | 0.479 | 0.352 | 2725 | 0 | 461572 |
| ff_adam | 1 | 1.000 | 3200 | 51200 | 0 | 50 | 5063.297 | 0.477 | 0.477 | 0.325 | 2725 | 0 | 461572 |
| ff_adam | 2 | 1.000 | 3200 | 51200 | 0 | 50 | 5092.325 | 0.478 | 0.478 | 0.322 | 2725 | 0 | 461572 |
| gru_obgd | 0 | 0.234 | 3200 | 51200 | 0 | 51200 | 1283.388 | 93.569 | 93.572 | 1.322 | 14149 | 14149 | 461572 |
| gru_obgd | 1 | 0.000 | 3200 | 51200 | 0 | 51200 | 1258.053 | 92.076 | 92.078 | 1.328 | 14149 | 14149 | 461572 |
| gru_obgd | 2 | 0.252 | 3200 | 51200 | 0 | 51200 | 1266.352 | 92.785 | 92.788 | 1.329 | 14149 | 14149 | 461572 |
| ours_rl | 0 | 1.000 | 3200 | 51200 | 0 | 50 | 13408.504 | 1.174 | 1.175 | 1.330 | 14149 | 0 | 461572 |
| ours_rl | 1 | 1.000 | 3200 | 51200 | 0 | 50 | 13202.243 | 1.156 | 1.156 | 1.312 | 14149 | 0 | 461572 |
| ours_rl | 2 | 1.000 | 3200 | 51200 | 0 | 50 | 13196.484 | 1.156 | 1.156 | 1.317 | 14149 | 0 | 461572 |
| simple_tabular | 0 | 1.000 | 3200 | 51200 | 0 | 3200 | 6.475 | 0.783 | 0.783 | 0.087 | 16 | 0 | 461572 |
| simple_tabular | 1 | 1.000 | 3200 | 51200 | 0 | 3200 | 6.571 | 0.785 | 0.785 | 0.087 | 16 | 0 | 461572 |
| simple_tabular | 2 | 1.000 | 3200 | 51200 | 0 | 3200 | 6.600 | 0.789 | 0.789 | 0.092 | 16 | 0 | 461572 |
| scripted_ceiling | 0 | 1.000 | 3200 | 51200 | 0 | 0 | 0.000 | 0.472 | 0.472 | 0.062 | 0 | 0 | 461572 |
| scripted_ceiling | 1 | 1.000 | 3200 | 51200 | 0 | 0 | 0.000 | 0.475 | 0.475 | 0.062 | 0 | 0 | 461572 |
| scripted_ceiling | 2 | 1.000 | 3200 | 51200 | 0 | 0 | 0.000 | 0.476 | 0.476 | 0.062 | 0 | 0 | 461572 |

Medians and spread over seeds (timings not citable; `action us/step` median):

| agent | final val median (min-max) | spread | episodes | env steps | updates | train CPU s | update us | action us/step | params | trace entries |
|---|---|---|---|---|---|---|---|---|---|---|
| stream_x_l0_d15 | 0.264 (0.250-0.514) | 0.264 | 3200 | 51200 | 51200 | 115.115 | 1956.302 | 263.922 | 2725 | 2725 |
| stream_x_l0.95_d15 | 0.736 (0.498-1.000) | 0.502 | 3200 | 51200 | 51200 | 115.529 | 1959.581 | 266.734 | 2725 | 2725 |
| stream_x_l0.8_d5 | 1.000 (1.000-1.000) | 0.000 | 8533 | 51198 | 51198 | 115.968 | 1961.915 | 266.609 | 2725 | 2725 |
| ff_adam | 1.000 (1.000-1.000) | 0.000 | 3200 | 51200 | 50 | 0.478 | 5077.570 | 1.043 | 2725 | 0 |
| gru_obgd | 0.234 (0.000-0.252) | 0.252 | 3200 | 51200 | 51200 | 92.785 | 1266.352 | 515.585 | 14149 | 14149 |
| ours_rl | 1.000 (1.000-1.000) | 0.000 | 3200 | 51200 | 50 | 1.156 | 13202.243 | 6.335 | 14149 | 0 |
| simple_tabular | 1.000 (1.000-1.000) | 0.000 | 3200 | 51200 | 3200 | 0.785 | 6.571 | 9.341 | 16 | 0 |
| scripted_ceiling | 1.000 (1.000-1.000) | 0.000 | 3200 | 51200 | 0 | 0.475 | 0.000 | 3.913 | 0 | 0 |

`gru_obgd` now reports action and update phases separately (action includes per-tick forward/sampling,
update includes backward and the ObGD step); `stream_x` also splits action/update phases.

Learning curves (`val` reward at selected 64-episode milestones; delay-5 rows continue to episode 8533,
final 1.000 on all seeds; `simple_tabular`/`scripted_ceiling` have no curve, final 1.000 on all seeds):

| agent | seed | 0 | 64 | 128 | 256 | 512 | 1024 | 2048 | 3200 |
|---|---|---|---|---|---|---|---|---|---|
| stream_x_l0_d15 | 0 | 0.250 | 0.484 | 0.250 | 0.514 | 0.250 | 0.250 | 0.250 | 0.250 |
| stream_x_l0_d15 | 1 | 0.264 | 0.514 | 0.250 | 0.250 | 0.484 | 0.250 | 0.250 | 0.514 |
| stream_x_l0_d15 | 2 | 0.000 | 0.498 | 0.234 | 0.234 | 0.234 | 0.252 | 0.252 | 0.264 |
| stream_x_l0.95_d15 | 0 | 0.250 | 0.502 | 0.502 | 0.252 | 0.252 | 0.502 | 0.736 | 0.736 |
| stream_x_l0.95_d15 | 1 | 0.264 | 0.514 | 0.250 | 0.514 | 0.252 | 0.252 | 0.264 | 0.498 |
| stream_x_l0.95_d15 | 2 | 0.000 | 0.516 | 0.264 | 0.766 | 0.750 | 0.750 | 1.000 | 1.000 |
| stream_x_l0.8_d5 | 0 | 0.250 | 0.502 | 0.252 | 0.486 | 0.252 | 0.486 | 1.000 | 1.000 |
| stream_x_l0.8_d5 | 1 | 0.264 | 0.264 | 0.264 | 0.252 | 0.502 | 0.502 | 0.766 | 1.000 |
| stream_x_l0.8_d5 | 2 | 0.000 | 0.514 | 0.514 | 0.766 | 0.766 | 0.766 | 1.000 | 1.000 |
| ff_adam | 0 | 0.250 | 0.486 | 0.252 | 0.486 | 0.252 | 1.000 | 1.000 | 1.000 |
| ff_adam | 1 | 0.264 | 0.502 | 0.484 | 0.484 | 0.484 | 0.736 | 0.736 | 1.000 |
| ff_adam | 2 | 0.000 | 0.252 | 0.252 | 0.252 | 0.252 | 0.766 | 1.000 | 1.000 |
| gru_obgd | 0 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.252 | 0.234 |
| gru_obgd | 1 | 0.000 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 0.234 | 0.000 |
| gru_obgd | 2 | 0.250 | 0.250 | 0.250 | 0.250 | 0.250 | 0.000 | 0.234 | 0.252 |
| ours_rl | 0 | 0.252 | 0.000 | 0.252 | 0.252 | 0.252 | 0.252 | 0.502 | 1.000 |
| ours_rl | 1 | 0.000 | 0.000 | 0.250 | 0.250 | 0.484 | 0.252 | 0.252 | 1.000 |
| ours_rl | 2 | 0.250 | 0.250 | 0.250 | 0.252 | 0.252 | 0.252 | 1.000 | 1.000 |

What the run shows:
- Q1 (conformance): fixed-transition parity with the pinned reference updates/traces holds for
  lambda 0/0.8/0.95; the only behavioural code difference is the documented `sparse_init` fan-in-1 cap,
  plus omitted normalisation wrappers, private RNG generator, omitted overshooting diagnostic and names.
- Q2 (credit assignment): at delay 15 the pilot `stream_x` (lambda 0.8) median is 0.264, lambda 0 median
  0.264 (gap 0.000 < 0.2, inconclusive vs lambda 0.8) and lambda 0.95 median 0.736 (gap 0.472 >= 0.2;
  one seed reaches 1.0). At delay 5 with lambda 0.8, `stream_x` reaches 1.0 on all three seeds (first 1.0
  at episodes 1408/2112/1344; median gap vs delay-15 pilot 0.736 >= 0.2). This supports that slow Stream-X
  learning on E2 delay 15 is largely a credit-assignment / trace-decay limit rather than lack of
  interaction budget: longer traces and shorter delay both move it off the floor, while lambda 0 does not.
- Q3 (2x2): FF+Adam batch `ff_adam` 1.000 on all seeds vs FF+ObGD pilot `stream_x` 0.264 median
  (gap 0.736 >= 0.2); GRU+Adam `ours_rl` 1.000 vs `gru_obgd` 0.234 median (gap 0.766 >= 0.2), but the
  latter cell is a confounded adaptation (shared trunk, one ObGD optimizer kappa 2.0, combined loss,
  detached hidden state), so it does not isolate architecture vs update. Under Adam, FF vs GRU both sit
  at 1.000 (gap 0 < 0.2, inconclusive; ceiling); under ObGD, FF lambda 0.8 vs GRU `gru_obgd` gap 0.030
  < 0.2 (inconclusive; both near the ~0.25 floor). Architecture is therefore not separated on this
  saturated/floor task; the strong, consistent signal is that the per-transition ObGD update fails far
  below batched Adam on this task while longer eligibility traces/less delay rescue FF Stream-X.
- Cost (observed, not citable): per-transition updates are ~40-100x more train CPU than 50 batch Adam
  updates at matched ~51200 ticks (`stream_x` ~115 s, `gru_obgd` ~93 s vs `ours_rl` ~1.16 s and `ff_adam`
  ~0.48 s); `gru_obgd` update/action split is ~1266/516 us per tick; replays 0 in every row.
- Limits: one run, 3 model seeds, timings under parallel load not citable; peak RSS is the gate-parent
  floor 461572 KiB on all rows (not arm-comparable); `gru_obgd` confound above; E2 is saturated for
  tabular/scripted/Adam arms and near floor for ObGD arms, so comparisons among 1.0 arms or below-floor
  arms are inconclusive. No oracle, no `test` split, no tuning on `test`.

### Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Shows for this E2 `val` setup at ~51200 ticks and 3 seeds that FF Stream-X's delay-15 failure is credit-assignment/trace related (lambda 0.95 and delay 5 help; median gaps >= 0.2) and that per-transition ObGD is far worse than batch Adam at matched budget; does not establish a general Stream-AC/GRU or other-task verdict, and `gru_obgd` is an adaptation with shared trunk/one kappa-2 optimizer/combined loss. |
| 2-3 | No oracle/leakage; scripted `scripted_ceiling` is marked scripted and non-privileged; `simple_tabular` and `scripted_ceiling` both 1.0 confirm the ceiling; CLI refuses `test`/`train`; strong controls included. |
| 4-5 | Ceiling/floor: E2 delay 5 and 15 is saturated by tabular/scripted/Adam arms (1.0) and near floor for ObGD arms (0.234-0.514 at delay 15); final reward separates the update-method gap (>=0.2) but cannot rank architectures at the ceiling/floor. Matched ~51200 env ticks, seeds, val split and no tuning; per-seed rows report episodes/ticks/updates/replays/CPU/RSS/params/traces; timings and RSS floor not citable. Differences < 0.2 (lambda 0 vs 0.8; architecture pairs at same update) are reported inconclusive. |
| 6-7 | Generalization: held-out E2 delays 5/15 with new val indices and 3 model seeds, one run; per-seed rows, curves, spread and failures (none/timeouts none) reported. 3 seeds and one run limit uncertainty. |
| 8-9 | No lifelong residents; per-transition arms hold 2725 (FF) / 14149 (GRU) trace entries and cost ~80-100x train CPU of 50 batch updates (observed, not citable). Next smallest test suggested by the results: evaluate the `gru_obgd` adaptation with matched policy/value kappa and separate traces on a non-saturated hidden-credit task (E2b) and re-check FF lambda 0.78-0.95 across more seeds; do not tune on `test`. |
