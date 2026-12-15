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
