# E5a4 screening: value-of-information choice, utility, cost and new properties (`val`, not citable)

Run 2026-12-15 on `task/p25b`, commit `local (not published)`; dirty: yes; image `python:3.13.18-slim`
(Python 3.13.18); shared host/Docker, CPU/train timings are not citable; raw JSON stays outside git
(`lab/runs/e5a4-*.json`, not committed); worlds, seeds and commands in the
[manifest](../results/e5a4-val-manifest.txt).

## Design

`lab.e5a_voi` makes the E5a question the general choice of information actions instead of another
variant of one simple probe policy. Each episode has two candidate objects and a hidden good object
with public prior `P(object 0 good)=0.70`; the agent must `CHOOSE` the good object for payoff
`PAYOFF=20`. Four visible property channels `p=0..3` have public integer costs and hidden
reliabilities `q_p`: probing `(obj, p)` returns a bit that agrees with "this object is good" with
probability `q_p` (`q_p=0.5` is pure noise), so channels differ in information utility; each probe
costs its channel cost in payoff units (resource/time cost), and repeat probing is allowed but
wasteful (at most 8 probes + choice). Value of information depends on what the agent already knows:
a probe whose outcome cannot change the Bayesian decision has zero decision value, weak probes after
strong evidence have negative net value, and after the first probe of an informative channel the
agent continues only when the outcome opposes the prior (disagreement leaves lower confidence);
an agreeing outcome stops. The prior also makes the `never` control a non-trivial majority baseline.

Built-in schema for every agent: binary hidden state, public prior, observation
`(last_action, last_result, costs...)`, Bayes update and expected-VOI formula; `CHOOSE+obj` ends the
episode. Learned in life for `learned`: per-property reliability counts from its own probe results,
inferred only from its own choice and terminal net reward (`success = int(reward == PAYOFF - spent)`);
no oracle, no given `q_p`, no episode/seed access, no `set_episode`/`set_reliabilities`. Generic
exploration is an optimistic `q=0.85` until 2 trials, then the clamped Beta(1,1) mean in `[0.5,0.99]`
plus `0.50/sqrt(n)` UCB bonus; the model seed only breaks exact gains ties among equally valued probe
actions. Counts persist across episodes; only the episodic belief resets. The marked `scripted`
reference is given the true `q_p` and runs the same greedy expected-VOI planner (`scripted=True`);
the marked `ceiling` oracle knows the hidden object and chooses it with no probes (`privileged=True`).

Controls on identical worlds/actions/costs/prior: `never` (choose object 0, no probes), `always`
(probe all 4 properties of object 0, unweighted majority), `threshold` (simple uncertainty policy:
probe in fixed property order with assumed `q=0.75`, stop at confidence `0.85`, ignoring cost and true
utility, starting from the prior), `cheapest_once` (simple fixed control: probe the lowest-index
minimum-cost property once and choose by its bit; marked `simple=True`), `learned` (expected VOI
learned from own experience), marked `scripted`, marked `ceiling`. Variants: `standard`
(`costs=(1,1,4,1)`, `q=(0.50,0.90,0.95,0.50)`; lowest-index cheapest `p0` is noise, informative
`p1` and expensive `p2` are not the fixed cheapest choice), `transfer` (new properties, different
informative index/costs/values: `costs=(1,4,1,1)`, `q=(0.50,0.50,0.90,0.80)`; informative `p2`), and
`noise` causal/no-information control (`q=(0.50,0.50,0.50,0.50)`, `costs=(2,1,1,2)`). CLI refuses
`test` in `run`/`evaluate`/`evaluate_agent`/`main`.

Measures: success, net payoff (`PAYOFF*success - info_cost`), information cost, probes, unnecessary
probes (a probe whose true expected net value of information at the time taken is `<= 0`, i.e. it
cannot improve net decision utility), probe histogram (episodes by probes taken) and continuation
counts after the first probe supporting/opposing the prior (`[support_total, support_continued,
oppose_total, oppose_continued]`), ticks/experiences, replays (0, no replay buffer), updates
(observed probe outcomes incorporated into reliability counts), update-branch CPU, action CPU per
tick and peak memory entries. `net/Payoff` is the normalized utility rate. Differences below 0.2 are
inconclusive.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether an agent can generally choose among information actions with different utility/noise, cost and knowledge-dependent value, learning utility from its own experience, without another simple-policy variant; one small `val` screen, not an architecture decision. |
| 1 | Claim: supports only this two-object/four-channel binary decision task's adaptive information choice, cost-unnecessary tradeoff and online utility learning; not E5a grid navigation parity, residents, human-like value or general intelligence. |
| 2 | Shortcuts/leakage: observations carry only last action/result and public costs; hidden object, true reliabilities, episode/seed/split are never passed to agents; signals are fixed per episode independent of probe order; `learned` has no `set_episode`/`set_reliabilities` and infers utility from task outcome only; scripted/ceiling are marked; `test` refused; no probe reward beyond net task payoff. Cheap fixed shortcuts are controlled: lowest-index cheapest channel is noise in both standard and transfer, and `cheapest_once` is reported. |
| 3 | Controls: never, always, uncertainty threshold (fixed order, assumed reliability, ignores cost/utility), simple marked `cheapest_once`, learned VOI, plus strong marked scripted true-VOI reference and marked oracle ceiling; noise control exposes utility-free probing. |
| 4 | Discriminating difficulty: majority-guess floor is 0.70 (`never`), marked ceiling 1.0; standard/transfer have informative channels priced/placed away from the fixed cheapest index and multiple probe counts (including a second probe only after disagreement), so no fixed one-probe shortcut should saturate them; noise all-`0.5` is deliberately at the 0.70 floor as a causal control. |
| 5 | Fair comparison: identical worlds, action set, costs, hidden prior and seeds; same outcome-only feedback; learned gets no true `q_p`, scripted is marked as given true utility; experiences, replays, updates, memory and CPU reported separately; no tuning budget to rescue a sub-0.2 difference. |
| 6 | Generalization: held-out `transfer` variant changes which property index is informative/noisy and its cost/reliability values, plus new seeds; `noise` all-`0.5` control; `val` only, never `test`. |
| 7 | Outcomes/uncertainty: 3 model seeds for the learned agent (its seed breaks exact gain ties and produces distinct per-seed rows/traces; deterministic controls repeat identical rows by design), 100 `val` worlds per seed, 20-episode block curves (descriptive), per-world spread, paired per-world bootstrap 95% CIs, probe histograms/continuation counts, timeouts/failures and all costs; differences < 0.2 inconclusive. |
| 8 | Lifelong/cost: no lifelong residents; measures cross-episode carry of the small reliability table, with real experiences (ticks), 0 replays, count updates, update-branch CPU and peak memory counted apart; no offline training. |
| 9 | Next smallest discriminator: if learned matches scripted across new property mappings and stops under noise, next test non-stationary property roles or multi-object/multi-property conjunctions with changed costs; if it fails a mapping, report negative and test richer credit assignment; otherwise stop this toy line. |

## Results on `val`

Raw JSON stays outside git; commands and seeds are in the [manifest](../results/e5a4-val-manifest.txt).
Medians over seeds 0-2 and 100 `val` worlds per seed (300 episode evaluations per agent). Learned rows
vary by model seed (tie-break randomness); `never`, `always`, `threshold`, `cheapest_once`, `scripted`
and `ceiling` are deterministic and repeat identical rows across seeds. Columns: `net` = mean payoff
(max 20), `cost` = information cost, `probes`, `unnec` = unnecessary probes, `exp` =
experiences/ticks per episode, `repl` = replays, `upd` = reliability updates/episode, `mem` = peak
memory entries, `cpu` = action microseconds/tick, `train` = update-branch microseconds/episode
(CPU/train under shared host load, not citable). `scripted` is marked scripted and `ceiling` is the
marked evaluation-only oracle.

### Standard (`costs=(1,1,4,1)`, `q=(0.50,0.90,0.95,0.50)`)

| agent | success | net | cost | probes | unnec | exp | repl | upd | mem | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.69 | 13.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.91 | 0.00 |
| always | 0.88 | 10.60 | 7.00 | 4.00 | 3.00 | 5.00 | 0 | 0.00 | 0.0 | 1.74 | 0.00 |
| threshold | 0.80 | 12.73 | 3.27 | 1.95 | 1.51 | 2.95 | 0 | 0.00 | 0.0 | 2.46 | 0.00 |
| cheapest_once (simple) | 0.53 | 9.60 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.14 | 0.00 |
| learned | 0.90 | 16.62 | 1.38 | 1.38 | 0.20 | 2.38 | 0 | 1.38 | 12.76 | 19.95 | 2.29 |
| scripted (marked) | 0.98 | 17.74 | 1.86 | 1.50 | 0.00 | 2.50 | 0 | 0.00 | 5.50 | 16.01 | 0.00 |
| ceiling (oracle) | 1.00 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.00 | 1.97 | 0.00 |

### Transfer: new properties (`costs=(1,4,1,1)`, `q=(0.50,0.50,0.90,0.80)`)

| agent | success | net | cost | probes | unnec | exp | repl | upd | mem | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.69 | 13.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.86 | 0.00 |
| always | 0.87 | 10.40 | 7.00 | 4.00 | 3.00 | 5.00 | 0 | 0.00 | 0.0 | 1.76 | 0.00 |
| threshold | 0.80 | 12.82 | 3.18 | 1.98 | 1.58 | 2.98 | 0 | 0.00 | 0.0 | 2.49 | 0.00 |
| cheapest_once (simple) | 0.63 | 11.60 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.12 | 0.00 |
| learned | 0.90 | 16.88 | 1.12 | 1.12 | 0.03 | 2.12 | 0 | 1.12 | 12.24 | 19.98 | 2.18 |
| scripted (marked) | 0.97 | 18.04 | 1.36 | 1.36 | 0.00 | 2.36 | 0 | 0.00 | 5.36 | 16.26 | 0.00 |
| ceiling (oracle) | 1.00 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.00 | 1.92 | 0.00 |

### Noise control (`costs=(2,1,1,2)`, all `q=0.50`)

| agent | success | net | cost | probes | unnec | exp | repl | upd | mem | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.74 | 14.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.78 | 0.00 |
| always | 0.61 | 6.20 | 6.00 | 4.00 | 4.00 | 5.00 | 0 | 0.00 | 0.0 | 1.75 | 0.00 |
| threshold | 0.61 | 8.16 | 4.04 | 2.66 | 2.66 | 3.66 | 0 | 0.00 | 0.0 | 2.41 | 0.00 |
| cheapest_once (simple) | 0.54 | 9.80 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.85 | 0.00 |
| learned | 0.73 | 14.03 | 0.57 | 0.43 | 0.43 | 1.43 | 0 | 0.43 | 10.86 | 21.06 | 1.71 |
| scripted (marked) | 0.74 | 14.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 4.00 | 16.91 | 0.00 |
| ceiling (oracle) | 1.00 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.00 | 1.93 | 0.00 |

### Per-seed rows for `learned` (model seeds 0/1/2; deterministic controls repeat across seeds)

| variant | seed | success | net | cost | probes | unnec | upd | estimates | continuation (sup t/c, opp t/c) | probes histogram 0..8 |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | 0 | 0.90 | 16.62 | 1.38 | 1.38 | 0.20 | 1.38 | [0.50, 0.875, 0.50, 0.647] | [58/0, 42/25] | [0, 75, 15, 7, 3, 0, 0, 0, 0] |
| standard | 1 | 0.92 | 17.14 | 1.26 | 1.26 | 0.08 | 1.26 | [0.50, 0.892, 0.50, 0.80] | [66/0, 34/19] | [0, 81, 13, 5, 1, 0, 0, 0, 0] |
| standard | 2 | 0.89 | 16.41 | 1.39 | 1.39 | 0.27 | 1.39 | [0.60, 0.860, 0.50, 0.714] | [59/0, 41/26] | [0, 74, 16, 8, 1, 1, 0, 0, 0] |
| transfer | 0 | 0.89 | 16.53 | 1.27 | 1.27 | 0.04 | 1.27 | [0.50, 0.50, 0.893, 0.50] | [64/0, 36/25] | [0, 75, 23, 2, 0, 0, 0, 0, 0] |
| transfer | 1 | 0.90 | 16.88 | 1.12 | 1.12 | 0.03 | 1.12 | [0.50, 0.50, 0.891, 0.667] | [67/0, 33/8] | [0, 92, 6, 1, 0, 1, 0, 0, 0] |
| transfer | 2 | 0.90 | 16.94 | 1.06 | 1.06 | 0.03 | 1.06 | [0.50, 0.50, 0.896, 0.50] | [64/0, 36/5] | [0, 95, 4, 1, 0, 0, 0, 0, 0] |
| noise | 0 | 0.73 | 14.03 | 0.57 | 0.43 | 0.43 | 0.43 | [0.539, 0.619, 0.583, 0.50] | [15/0, 11/9] | [74, 17, 5, 1, 2, 1, 0, 0, 0] |
| noise | 1 | 0.73 | 14.26 | 0.34 | 0.27 | 0.27 | 0.27 | [0.50, 0.611, 0.50, 0.50] | [6/0, 8/8] | [86, 6, 5, 2, 0, 1, 0, 0, 0] |
| noise | 2 | 0.73 | 13.91 | 0.69 | 0.43 | 0.43 | 0.43 | [0.68, 0.60, 0.50, 0.50] | [12/0, 13/10] | [75, 15, 7, 0, 1, 2, 0, 0, 0] |

Deterministic per-seed rows for standard (seeds 0/1/2 identical): never 0.69/13.80/cost 0/probes 0,
always 0.88/10.60/7.00/4.00, threshold 0.80/12.73/3.27/1.95, cheapest_once 0.53/9.60/1.00/1.00,
scripted 0.98/17.74/1.86/1.50, ceiling 1.00/20.00/0/0; full rows for all variants are in the JSON.

### Knowledge-dependent multi-probe and probe-count curves

Standard `scripted` (100 episodes per seed) probes: histogram `[0, 62, 26, 12, 0, 0, 0, 0, 0]`
(38 episodes use >=2 probes), continuation `[62 support / 0 continued, 38 oppose / 38 continued]`:
after an outcome supporting the prior it never continues, after an opposing outcome it always does.
Transfer `scripted`: histogram `[0, 70, 26, 2, 2, 0, 0, 0, 0]`, continuation `[70/0, 30/30]`.
`learned` standard seeds use >=2 probes in 25, 19 and 26 of 100 episodes (continuation oppose
25/42, 19/34, 26/41; support continued 0 in all three); transfer learned seeds use >=2 probes in
25, 8 and 5 episodes. Learned 20-episode block means (success, cost, probes, unnec): standard
`(0.95,1.10,1.10,0.25), (0.90,1.00,1.00,0), (0.85,1.25,1.25,0.20), (0.95,1.70,1.70,0.20),
(0.95,1.60,1.60,0.20)`; transfer `(0.85,1.10,1.10,0.15), (0.90,1.15,1.15,0), (0.95,1.05,1.05,0),
(0.95,1.05,1.05,0), (0.80,1.30,1.30,0)`; noise `(0.65,1.70,1.35,1.35), (0.75,0.70,0.35,0.35),
(0.80,0,0,0), (0.80,0,0,0), (0.65,0,0,0)`.

### Paired per-world differences (mean, deterministic bootstrap 95% CI; in JSON under `paired`)

| variant | pair | success | net | info_cost | unnecessary_probes |
|---|---|---|---|---|---|
| standard | learned - never | +0.213 [+0.113, +0.310] | +2.92 [+0.98, +4.84] | +1.34 [+1.23, +1.46] | +0.18 [+0.12, +0.25] |
| standard | learned - always | +0.023 [-0.050, +0.100] | +6.12 [+4.66, +7.65] | -5.66 [-5.77, -5.54] | -2.82 [-2.88, -2.75] |
| standard | learned - threshold | +0.103 [+0.020, +0.193] | +3.99 [+2.47, +5.64] | -1.93 [-2.44, -1.39] | -1.33 [-1.45, -1.20] |
| standard | learned - scripted | -0.077 [-0.123, -0.037] | -1.02 [-1.76, -0.34] | -0.52 [-0.80, -0.27] | +0.18 [+0.12, +0.25] |
| transfer | learned - never | +0.207 [+0.117, +0.307] | +2.98 [+1.16, +4.97] | +1.15 [+1.10, +1.21] | +0.03 [+0.003, +0.073] |
| transfer | learned - always | +0.027 [-0.040, +0.100] | +6.38 [+5.02, +7.86] | -5.85 [-5.90, -5.79] | -2.97 [-3.00, -2.93] |
| transfer | learned - threshold | +0.097 [+0.020, +0.183] | +3.96 [+2.27, +5.69] | -2.03 [-2.56, -1.49] | -1.55 [-1.70, -1.39] |
| transfer | learned - scripted | -0.073 [-0.117, -0.033] | -1.26 [-2.12, -0.47] | -0.21 [-0.33, -0.11] | +0.03 [+0.003, +0.073] |
| noise | learned - never | -0.010 [-0.047, +0.027] | -0.73 [-1.52, +0.05] | +0.53 [+0.34, +0.75] | +0.38 [+0.25, +0.52] |
| noise | learned - always | +0.120 [+0.013, +0.223] | +7.87 [+5.67, +9.97] | -5.47 [-5.66, -5.25] | -3.62 [-3.75, -3.48] |
| noise | learned - threshold | +0.120 [+0.020, +0.217] | +5.91 [+3.82, +7.90] | -3.51 [-3.86, -3.15] | -2.28 [-2.54, -2.01] |
| noise | learned - scripted | -0.010 [-0.047, +0.027] | -0.73 [-1.52, +0.05] | +0.53 [+0.34, +0.75] | +0.38 [+0.25, +0.52] |

Per-world spread (fraction of 100 worlds solved on any/all seeds): standard never 0.69/0.69, always
0.88/0.88, threshold 0.80/0.80, cheapest_once 0.53/0.53, learned 0.97/0.81, scripted 0.98/0.98,
ceiling 1.00/1.00; transfer learned 0.96/0.83, scripted 0.97/0.97; noise learned 0.79/0.68, scripted
0.74/0.74. Failures are none/timeouts 0 (every arm chose inside the limit).

### What the results show and what they do not

- **Learned VOI learns useful channels and handles cost, but does not beat the scripted true-VOI
  reference within the 0.2 threshold.** Standard learned success 0.90, net 16.62, cost 1.38,
  unnecessary 0.20 and updates 1.38/episode; marked scripted is 0.98/17.74/1.86/0.00. The paired
  learned-scripted differences (success -0.077, net -1.02 = rate -0.051) are below 0.2 and therefore
  inconclusive, not a tie at 0; scripted is slightly better and costs more. Learned vs never has
  success +0.213 [0.113,0.310] (>=0.2) in standard and +0.207 [+0.117,+0.307] in transfer, at extra
  cost 1.34/1.15 and unnecessary 0.18/0.03; net difference (+2.92/+2.98 = rate +0.15) is below 0.2.
  Learned vs always net rate difference is +0.31/+0.32 (>=0.2) and cost/unnecessary drops are large,
  while success difference (+0.023/+0.027) is <0.2 and inconclusive. Learned vs threshold success
  differences (+0.103/+0.097) are <0.2 and inconclusive, net rate differences are +0.20/+0.198 (at or
  just below the 0.2 boundary, not counted as a >=0.2 win), but learned uses less information cost
  (-1.93/-2.03) and fewer unnecessary probes (-1.33/-1.55).
- **Strong simple cheapest control and cost ordering.** `cheapest_once` (lowest-index minimum-cost
  property once, choose from its bit) reaches only 0.53/9.60 in standard and 0.63/11.60 in transfer
  (cost 1, probes 1), below `never` (0.69/13.80) and far below learned (0.90/16.62 and 0.90/16.88):
  the lowest-index cheapest channel is noise in both variants, so the former cheapest-fixed shortcut
  no longer explains the result. Learned also adapts to transfer's new informative index (index 2;
  final estimates `[0.50,0.50,0.89,0.50-0.67]`, noisy index 1 stays at 0.50), and its standard
  estimates put p1 near 0.89 while p0 stays 0.50; p2's cost 4 keeps it from being sampled, which is a
  real limitation of optimistic exploration when an informative channel is too expensive to try.
- **Knowledge-dependent multi-probe VOI is exercised in the runs.** In standard scripted probes
  >=2 times in 38/100 episodes; all 38 continuations follow a first probe opposing the prior, and
  0/62 continuations follow a supporting outcome (transfer: 30/30 opposing, 0/70 supporting).
  Learned shows the same asymmetric stop/continue pattern (standard support continued 0/58, 0/66,
  0/59; oppose continued 25/42, 19/34, 26/41), with per-seed variation from the tie-break seed.
  Probe histograms extend to 2-5 probes in standard/transfer/noise as reported above.
- **Noise control stops paying for information.** With all channels `q=0.50`, learned probes only in
  early blocks (block cost 1.70 -> 0.70 -> 0 -> 0 -> 0) and ends at median cost 0.57, net 14.03 vs
  scripted/never 14.80; learned vs never success -0.010 and net -0.73 (rate 0.037) are below 0.2 and
  inconclusive at the 0.70 majority floor (no information exists). Learned final reliability
  estimates stay clamped in `[0.5,0.99]` (e.g. noise `[0.539,0.619,0.583,0.50]`), while threshold and
  always still spend 4.04/6.00 cost and 2.66/4.00 unnecessary probes. This supports utility learning
  and the clamp, not superiority on a no-information task.
- **Costs and memory, separately.** Standard learned: experiences 2.38 ticks/episode, replays 0,
  updates 1.38/episode (2.29 us update-branch CPU), peak memory 12.76 entries, action CPU 19.95
  us/tick vs scripted 2.50/0/0/5.50/16.01, threshold 2.95/0/0/0/2.46 (action CPU), always
  5.00/0/0/0/1.74. Learned pays slightly more memory/CPU than scripted and less information
  cost/unnecessary than always/threshold; timings were measured on a shared host container and are
  not citable.
- **Ceiling/floor.** Marked ceiling is 1.00 success / net 20 / 0 cost; no non-privileged arm saturates
  it (max scripted 0.98 standard, 0.97 transfer; learned 0.90/0.90). Majority-guess floor is 0.70
  (`never` 0.69/0.69); standard/transfer learned are above it by >=0.2 success, so those comparisons
  are not floor-limited; the noise control is deliberately at the 0.70 floor on success.
- **Model seeds and not shown.** Learned model seeds 0-2 produce different traces/rows (success
  0.90/0.92/0.89 standard, 0.89/0.90/0.90 transfer, 0.73/0.73/0.73 noise); deterministic controls
  repeat identical rows by design. Not shown: one two-object binary task, four channels, fixed
  variant-level utilities, public prior 0.70, `val` only, no residents, no `test`; scripted receives
  true `q_p` and is marked, so matching/not exceeding it is not a claim of general intelligence or
  architecture selection.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Screen supports that learned expected VOI learns useful/noisy channels from its own task outcomes (standard estimates p1~0.89, p0 0.50; transfer p2~0.89, p1 0.50), chooses costly probes and continues probing only after confidence-reducing outcomes, and stops probing under the all-noise control after early blocks; it does not show a >=0.2 advantage over the marked scripted true-utility reference (learned-scripted success -0.077/-0.073, net -1.02/-1.26), nor general intelligence, navigation parity or residents. |
| 2-3 | Observation-only boundary and `test` refusal hold for `run`/`evaluate`/`evaluate_agent`/CLI; learned has no `set_episode`/`set_reliabilities` and infers utility from own outcome; scripted and ceiling are marked; simple `cheapest_once` control reported (0.53/0.63 success, cost 1) and lowest-index cheapest channels are noise in both variants; never/always/threshold/noise all reported; always and threshold spend unnecessary probes (3.00/1.51 standard; 4.00/2.66 noise). |
| 4-5 | No non-privileged ceiling (max scripted 0.98/0.97; ceiling 1.00 marked); majority floor 0.70 and standard/transfer learned exceed never by >=0.2 success (+0.213/+0.207), so those comparisons are not floor-limited; noise is deliberately floor-limited on success. Matched worlds/actions/costs/prior/seeds, same feedback; experiences 2.38 vs threshold 2.95, replays 0, updates 1.38 vs 0, memory 12.76 vs 5.50 (scripted), action CPU 19.95 vs 16.01 us/tick and update CPU 2.29 us/episode (shared host, not citable). Learned vs scripted differences are below 0.2 (inconclusive, learned slightly below); learned vs threshold success +0.103/+0.097 and net rate +0.20/+0.198 are at/below the 0.2 boundary (inconclusive), while learned uses 1.93/2.03 less information cost and 1.33/1.55 fewer unnecessary probes; learned vs never success >=0.2 but net rate +0.15 <0.2 and extra cost 1.34/1.15, so no net-utility win over never is claimed; learned vs always net +0.31/+0.32 >=0.2 and lower cost by 5.66/5.85, success <0.2 inconclusive. |
| 6-7 | Held-out transfer changes informative index/costs/values and works (learned p2 estimate ~0.89, success 0.90); noise causal control lowers learned probing to 0 cost in later blocks; learned model seeds 0-2 produce distinct rows/traces while deterministic controls repeat; per-seed rows, probe histograms/continuation counts, block curves and paired bootstrap 95% CIs reported; no timeouts; differences <0.2 marked inconclusive. |
| 8-9 | No lifelong residents; cost of cross-episode reliability counts is ~12 memory entries, 1.12-1.38 updates/episode (standard/transfer), 0 replays, ~2.2-2.3 us update CPU and 2.1-2.4 experiences/episode; carry of a small learned utility table is supported in this toy task. Next smallest discriminator: non-stationary property roles or a multi-object/multi-property conjunction with changed costs, or a cheaper-exploration variant that samples the expensive informative channel; otherwise stop this line rather than tuning `val`. |

---

# E5a5 follow-up: retention, non-stationary sources, strong simple control and VOI cooperation (`val`, not citable)

This is a new section on the same `lab.e5a_voi` world; the E5a4 registered design, results and
manifest above are left unchanged. Run commands, seeds and outputs are in
[e5a5-val-manifest.txt](../results/e5a5-val-manifest.txt); raw JSON stays git-ignored under
`lab/runs/`. No curiosity or exploration reward is given: every episode reward is only
`PAYOFF * success - information_cost`.

## Design (planned)

Questions: (1) does the learned VOI benefit from retaining reliability/utility estimates across
episodes vs the same agent reset between episodes (`learned_reset`)? (2) what happens in one
uninterrupted run when which channel is reliable and its cost change mid-life with no change flag
(`change` variant: phase A = `standard` worlds 0..49, phase B = `transfer` worlds 50..99; costs are
public in the observation, reliabilities are not signalled; adaptation is the 1-based post-change
episode containing any probe of a channel informative in phase B, p2/p3, with pre/post success, cost,
unnecessary probes and probes)? (3) a strong simple control (`simple_rule`) using only recency-window
averages (last 8 outcomes per channel) with a fixed cost/benefit rule
`q_hat - 0.5 >= cost / PAYOFF`, best `(q_hat - 0.5) / cost`, uncertainty stop at 0.85, no UCB and no
full Bayesian VOI formula, compared on identical worlds/budgets; (4) small separate ablation after
(1)-(3): `model_voi` uses an explicit learned consequence model predicting each probe's bit under
both hidden hypotheses (per-action counts, no shared-factorisation shortcut), and `sf_voi` values
two need consequences (task success and resource cost) with one-step successor features and linear
weights/GPI over the two choice base policies, reusing the learned reliability counts. The
ablation is deliberately small and not a new framework; on a one-step task SF valuation is expected
to coincide algebraically with scalar expected utility, which is tested and reported honestly.
Marked `scripted` (true `q_p`) and `ceiling` (oracle, knows hidden object) remain marked
references. `test` is refused by `run`/`evaluate`/`evaluate_agent`/CLI for all variants including
`change`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: closes three open checks on the E5a4 VOI result (causal role of retained reliability, adaptation after hidden source/cost change, whether a strong simple recency/cost control matches it) and adds a tiny feasibility ablation with a consequence model and SF need consequences; one small `val` screen, not an architecture decision. |
| 1 | Claim: supports only this two-object/four-channel binary decision task: whether retaining reliability counts helps vs reset, how fast each arm recovers after a mid-run reliability/cost change, and how a simple rule compares; not navigation parity, residents, general intelligence or an SF/architecture verdict. |
| 2 | Shortcuts/leakage: agents receive only last action/result, public costs and task reward; hidden object, true reliabilities, phase/change flag, episode/seed/split are never passed to non-privileged agents; `learned_reset` shares the same observation/action interface; `model_voi` predicts from its own observed outcomes; `scripted`/`ceiling` marked; no reward for information or novelty; `test` refused. Fixed cheapest/index shortcuts remain controlled by `never`/`always`/`threshold`/`cheapest_once` and the informative channel moves at change and in transfer. |
| 3 | Controls: `learned` persistent, `learned_reset` (same agent with reliability counts cleared between episodes), `simple_rule` (strong simple recency window + fixed cost/benefit + uncertainty stop), existing `never`/`always`/`threshold`/`cheapest_once`, marked `scripted` true-VOI and marked oracle `ceiling`; noise variant exposes utility-free probing; `sf_voi`/`model_voi` are ablation arms, not privileged. |
| 4 | Discriminating difficulty: majority floor 0.70 (`never`), marked ceiling 1.0; standard/transfer/noise span informative/noisy channels and differing costs; `change` switches between two informative mappings at episode 50 so stale counts can be separated from fresh learning; `simple_rule` uses a fixed rule and window so it is not a strawman; ceiling/floor reported rather than hidden, and differences < 0.2 are inconclusive. |
| 5 | Fair comparison: identical worlds, action set, costs, prior, max 9 actions and per-world episodes; same outcome-only feedback; experiences/ticks, replays (0), updates, CPU and peak memory reported separately per arm/seed; no tuning run beyond the single declared rule/window; marked references labelled. |
| 6 | Generalization: held-out `transfer` properties and new `change` schedule; `noise` causal control; new val seeds derived from variant names; `val` only, never `test`; old variants/seeds and their E5a4 results untouched. |
| 7 | Outcomes/uncertainty: 3 model seeds per arm (tie-break randomness), 100 worlds per seed, per-seed rows, 20-episode block curves, paired per-world bootstrap 95% CIs, per-world spread, timeouts/failures, pre/post change blocks and adaptation episode; deterministic arms repeat across seeds; differences < 0.2 marked inconclusive. |
| 8 | Lifelong/cost: no lifelong resident; measures cross-episode retention vs reset and uninterrupted mid-life adaptation, with experiences, 0 replays, updates, update/action CPU, memory entries and model table size counted apart; timings under shared host load are not citable. |
| 9 | Next smallest discriminator: if retention beats reset on standard/transfer by >= 0.2 on success/net, and/or a simple rule matches learned within 0.2, report which mechanism suffices; if change adaptation is slow or simple loses under change, test a bounded-forgetting/re-estimation rule on the same worlds; if all arms tie, stop this toy line rather than tune `val`. For the Q4 ablation, next step only if `model_voi`/`sf_voi` shows a mechanism or cost result worth a real multi-step need world. |

## Results on `val`

Run 2026-12-15 in the read-only Docker gate container (`python:3.13.18-slim`, Python 3.13.18,
shared host so CPU/train are not citable); commands, seeds and extraction note are in
[e5a5-val-manifest.txt](../results/e5a5-val-manifest.txt). Raw JSON stays outside git; the same
`evaluate()` reports (CLI-equivalent settings) were JSON-serialized in the container and the
numbers below were extracted from them by the exact inline script in the manifest. Medians over
seeds 0-2 and 100 `val` worlds per seed (300 episode evaluations per arm, lives 1). `learned_reset`
clears reliability counts before every episode; `simple_rule` is 100% deterministic; `sf_voi` uses
the same counts as `learned`. Columns: `net` max 20, `cost` = information cost, `probes`, `unnec` =
unnecessary probes, `exp` = experiences/ticks per episode, `repl` = replays (0), `upd` = observed
probe outcomes incorporated per episode, `mem` = peak memory entries counting live stored count
cells (2 per observed property/action with total > 0, not constant table capacity) plus in-episode
records/probes and 2, `cpu` = action us/tick, `train` = update-branch us/episode (shared host, not
citable). `scripted` is marked scripted and `ceiling` is the marked evaluation-only oracle. The
`change` report also records both phase schedules under `change_phases`.

### Standard/transfer/noise medians (same old `val` worlds)

| variant | agent | success | net | cost | probes | unnec | exp | repl | upd | mem | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| standard | never | 0.690 | 13.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.80 | 0.00 |
| standard | always | 0.880 | 10.60 | 7.00 | 4.00 | 3.00 | 5.00 | 0 | 0.00 | 0.0 | 1.76 | 0.00 |
| standard | threshold | 0.800 | 12.73 | 3.27 | 1.95 | 1.51 | 2.95 | 0 | 0.00 | 0.0 | 2.49 | 0.00 |
| standard | cheapest_once | 0.530 | 9.60 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.07 | 0.00 |
| standard | learned | 0.900 | 16.62 | 1.38 | 1.38 | 0.20 | 2.38 | 0 | 1.38 | 9.7 | 21.70 | 2.30 |
| standard | learned_reset | 0.730 | 12.80 | 1.79 | 1.79 | 1.22 | 2.79 | 0 | 1.79 | 8.5 | 18.71 | 2.50 |
| standard | simple_rule | 0.980 | 17.13 | 2.47 | 1.75 | 0.28 | 2.75 | 0 | 1.75 | 26.0 | 10.50 | 2.85 |
| standard | model_voi | 0.880 | 16.57 | 1.04 | 1.04 | 0.05 | 2.04 | 0 | 1.04 | 13.9 | 20.26 | 2.38 |
| standard | sf_voi | 0.900 | 16.62 | 1.38 | 1.38 | 0.20 | 2.38 | 0 | 1.38 | 9.7 | 51.55 | 2.36 |
| standard | scripted (marked) | 0.980 | 17.74 | 1.86 | 1.50 | 0.00 | 2.50 | 0 | 0.00 | 5.5 | 17.92 | 0.00 |
| standard | ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 1.91 | 0.00 |
| transfer | never | 0.690 | 13.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.77 | 0.00 |
| transfer | always | 0.870 | 10.40 | 7.00 | 4.00 | 3.00 | 5.00 | 0 | 0.00 | 0.0 | 1.81 | 0.00 |
| transfer | threshold | 0.800 | 12.82 | 3.18 | 1.98 | 1.58 | 2.98 | 0 | 0.00 | 0.0 | 2.52 | 0.00 |
| transfer | cheapest_once | 0.630 | 11.60 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.14 | 0.00 |
| transfer | learned | 0.900 | 16.88 | 1.12 | 1.12 | 0.03 | 2.12 | 0 | 1.12 | 8.1 | 22.02 | 2.25 |
| transfer | learned_reset | 0.900 | 16.26 | 1.58 | 1.58 | 0.61 | 2.58 | 0 | 1.58 | 7.9 | 18.97 | 2.45 |
| transfer | simple_rule | 0.960 | 17.61 | 1.59 | 1.50 | 0.11 | 2.50 | 0 | 1.50 | 23.1 | 10.02 | 2.73 |
| transfer | model_voi | 0.890 | 16.69 | 1.08 | 1.08 | 0.05 | 2.08 | 0 | 1.08 | 14.0 | 20.39 | 2.42 |
| transfer | sf_voi | 0.900 | 16.88 | 1.12 | 1.12 | 0.03 | 2.12 | 0 | 1.12 | 8.1 | 52.60 | 2.26 |
| transfer | scripted (marked) | 0.970 | 18.04 | 1.36 | 1.36 | 0.00 | 2.36 | 0 | 0.00 | 5.4 | 18.63 | 0.00 |
| transfer | ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 1.98 | 0.00 |
| noise | never | 0.740 | 14.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.77 | 0.00 |
| noise | always | 0.610 | 6.20 | 6.00 | 4.00 | 4.00 | 5.00 | 0 | 0.00 | 0.0 | 1.78 | 0.00 |
| noise | threshold | 0.610 | 8.16 | 4.04 | 2.66 | 2.66 | 3.66 | 0 | 0.00 | 0.0 | 2.47 | 0.00 |
| noise | cheapest_once | 0.540 | 9.80 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.13 | 0.00 |
| noise | learned | 0.730 | 14.03 | 0.57 | 0.43 | 0.43 | 1.43 | 0 | 0.43 | 10.3 | 23.18 | 1.70 |
| noise | learned_reset | 0.610 | 10.18 | 2.02 | 1.92 | 1.92 | 2.92 | 0 | 1.92 | 8.7 | 18.66 | 2.53 |
| noise | simple_rule | 0.740 | 14.41 | 0.39 | 0.33 | 0.33 | 1.33 | 0 | 0.33 | 18.3 | 11.49 | 1.63 |
| noise | model_voi | 0.680 | 12.93 | 0.93 | 0.74 | 0.74 | 1.74 | 0 | 0.74 | 17.7 | 21.41 | 2.06 |
| noise | sf_voi | 0.730 | 14.03 | 0.57 | 0.43 | 0.43 | 1.43 | 0 | 0.43 | 10.3 | 54.92 | 1.72 |
| noise | scripted (marked) | 0.740 | 14.80 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 4.0 | 18.93 | 0.00 |
| noise | ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 1.92 | 0.00 |

### Paired per-world differences (mean, deterministic bootstrap 95% CI; new pairs)

| variant | pair | success | net | info_cost | unnecessary_probes |
|---|---|---|---|---|---|
| standard | learned - learned_reset | +0.183 [+0.117,+0.250] | +4.047 [+2.690,+5.400] | -0.380 [-0.553,-0.213] | -0.993 [-1.130,-0.860] |
| standard | learned - simple_rule | -0.077 [-0.123,-0.037] | -0.407 [-1.157,+0.297] | -1.127 [-1.567,-0.740] | -0.097 [-0.227,+0.023] |
| standard | simple_rule - learned_reset | +0.260 [+0.190,+0.327] | +4.453 [+3.030,+5.883] | +0.747 [+0.297,+1.273] | -0.897 [-1.080,-0.733] |
| standard | model_voi - learned | -0.037 [-0.080,+0.007] | -0.433 [-1.293,+0.407] | -0.300 [-0.420,-0.177] | -0.100 [-0.177,-0.030] |
| standard | sf_voi - learned | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] |
| transfer | learned - learned_reset | +0.013 [-0.047,+0.077] | +0.733 [-0.477,+1.953] | -0.467 [-0.597,-0.343] | -0.583 [-0.690,-0.490] |
| transfer | learned - simple_rule | -0.063 [-0.103,-0.027] | -0.827 [-1.620,-0.117] | -0.440 [-0.743,-0.207] | -0.077 [-0.150,-0.017] |
| transfer | simple_rule - learned_reset | +0.077 [+0.020,+0.130] | +1.560 [+0.400,+2.697] | -0.027 [-0.277,+0.287] | -0.507 [-0.633,-0.387] |
| transfer | model_voi - learned | -0.003 [-0.050,+0.047] | +0.007 [-0.943,+0.997] | -0.073 [-0.137,-0.010] | +0.013 [-0.020,+0.047] |
| transfer | sf_voi - learned | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] |
| noise | learned - learned_reset | +0.127 [+0.037,+0.213] | +4.103 [+2.333,+5.907] | -1.570 [-1.910,-1.240] | -1.607 [-1.857,-1.367] |
| noise | learned - simple_rule | -0.010 [-0.040,+0.020] | -0.343 [-1.087,+0.343] | +0.143 [-0.117,+0.373] | +0.047 [-0.113,+0.197] |
| noise | simple_rule - learned_reset | +0.137 [+0.040,+0.230] | +4.447 [+2.487,+6.377] | -1.713 [-2.080,-1.307] | -1.653 [-1.930,-1.360] |
| noise | model_voi - learned | -0.047 [-0.100,+0.007] | -1.323 [-2.497,-0.137] | +0.390 [+0.157,+0.643] | +0.323 [+0.180,+0.477] |
| noise | sf_voi - learned | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] |
| change | learned - learned_reset | +0.103 [+0.027,+0.173] | +2.547 [+1.053,+3.940] | -0.480 [-0.670,-0.277] | -0.893 [-1.020,-0.773] |
| change | learned - simple_rule | -0.047 [-0.093,+0.003] | +0.180 [-0.733,+1.200] | -1.113 [-1.613,-0.653] | -0.200 [-0.343,-0.070] |
| change | simple_rule - learned_reset | +0.150 [+0.073,+0.220] | +2.367 [+0.767,+3.797] | +0.633 [+0.153,+1.177] | -0.693 [-0.850,-0.527] |
| change | model_voi - learned | -0.057 [-0.103,-0.017] | -0.953 [-1.840,-0.130] | -0.180 [-0.337,-0.050] | +0.040 [-0.010,+0.100] |
| change | sf_voi - learned | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] | +0.000 [+0.000,+0.000] |

### Per-seed rows for new arms (old variants; `sf_voi` equals `learned` exactly)

| variant | agent | seed | success | net | cost | probes | unnec | upd | mem | estimates |
|---|---|---|---|---|---|---|---|---|---|---|
| standard | learned | 0 | 0.900 | 16.62 | 1.38 | 1.38 | 0.20 | 1.38 | 9.7 | [0.5, 0.875, 0.5, 0.6471] |
| standard | learned | 1 | 0.920 | 17.14 | 1.26 | 1.26 | 0.08 | 1.26 | 8.2 | [0.5, 0.8917, 0.5, 0.8] |
| standard | learned | 2 | 0.890 | 16.41 | 1.39 | 1.39 | 0.27 | 1.39 | 10.6 | [0.6, 0.8596, 0.5, 0.7143] |
| standard | learned_reset | 0 | 0.730 | 12.80 | 1.80 | 1.80 | 1.25 | 1.80 | 8.6 | [0.6667, 0.6667, 0.5, 0.5] |
| standard | learned_reset | 1 | 0.690 | 12.01 | 1.79 | 1.79 | 1.22 | 1.79 | 8.5 | [0.75, 0.5, 0.5, 0.5] |
| standard | learned_reset | 2 | 0.740 | 13.22 | 1.58 | 1.58 | 1.06 | 1.58 | 7.8 | [0.75, 0.5, 0.5, 0.5] |
| standard | simple_rule | 0/1/2 | 0.980 | 17.13 | 2.47 | 1.75 | 0.28 | 1.75 | 26.0 | [0.5556, 0.8, 0.9, 0.5] |
| standard | model_voi | 0 | 0.890 | 16.76 | 1.04 | 1.04 | 0.05 | 1.04 | 12.0 | [0.5, 0.8812, 0.5, 0.6667] |
| standard | model_voi | 1 | 0.880 | 16.57 | 1.03 | 1.03 | 0.04 | 1.03 | 13.9 | [0.5, 0.8812, 0.5, 0.6667] |
| standard | model_voi | 2 | 0.830 | 15.54 | 1.06 | 1.06 | 0.16 | 1.06 | 15.3 | [0.5, 0.8478, 0.5, 0.6364] |
| transfer | learned | 0 | 0.890 | 16.53 | 1.27 | 1.27 | 0.04 | 1.27 | 10.5 | [0.5, 0.5, 0.8926, 0.5] |
| transfer | learned | 1 | 0.900 | 16.88 | 1.12 | 1.12 | 0.03 | 1.12 | 6.6 | [0.5, 0.5, 0.8909, 0.6667] |
| transfer | learned | 2 | 0.900 | 16.94 | 1.06 | 1.06 | 0.03 | 1.06 | 8.1 | [0.5, 0.5, 0.8962, 0.5] |
| transfer | learned_reset | 0 | 0.910 | 16.62 | 1.58 | 1.58 | 0.56 | 1.58 | 7.9 | [0.75, 0.5, 0.5, 0.5] |
| transfer | learned_reset | 1 | 0.840 | 15.27 | 1.53 | 1.53 | 0.61 | 1.53 | 7.8 | [0.5, 0.5, 0.75, 0.5] |
| transfer | learned_reset | 2 | 0.900 | 16.26 | 1.74 | 1.74 | 0.68 | 1.74 | 8.3 | [0.5, 0.5, 0.75, 0.5] |
| transfer | simple_rule | 0/1/2 | 0.960 | 17.61 | 1.59 | 1.50 | 0.11 | 1.50 | 23.1 | [0.5, 0.5, 0.7, 0.8] |
| transfer | model_voi | 0 | 0.890 | 16.69 | 1.11 | 1.11 | 0.03 | 1.11 | 14.8 | [0.5, 0.5, 0.9014, 0.8095] |
| transfer | model_voi | 1 | 0.860 | 16.12 | 1.08 | 1.08 | 0.05 | 1.08 | 14.0 | [0.5714, 0.5, 0.75, 0.8586] |
| transfer | model_voi | 2 | 0.930 | 17.56 | 1.04 | 1.04 | 0.06 | 1.04 | 13.8 | [0.5714, 0.5, 0.9286, 0.6] |
| noise | learned | 0 | 0.730 | 14.03 | 0.57 | 0.43 | 0.43 | 0.43 | 10.2 | [0.5385, 0.619, 0.5833, 0.5] |
| noise | learned | 1 | 0.730 | 14.26 | 0.34 | 0.27 | 0.27 | 0.27 | 10.3 | [0.5, 0.6111, 0.5, 0.5] |
| noise | learned | 2 | 0.730 | 13.91 | 0.69 | 0.43 | 0.43 | 0.43 | 10.8 | [0.68, 0.6, 0.5, 0.5] |
| noise | learned_reset | 0 | 0.590 | 9.42 | 2.38 | 2.18 | 2.18 | 2.18 | 9.5 | [0.5, 0.5, 0.5, 0.5] |
| noise | learned_reset | 1 | 0.610 | 10.18 | 2.02 | 1.92 | 1.92 | 1.92 | 8.7 | [0.5, 0.5, 0.6667, 0.5] |
| noise | learned_reset | 2 | 0.610 | 10.29 | 1.91 | 1.85 | 1.85 | 1.85 | 8.6 | [0.5, 0.5, 0.5, 0.5] |
| noise | simple_rule | 0/1/2 | 0.740 | 14.41 | 0.39 | 0.33 | 0.33 | 0.33 | 18.3 | [0.5, 0.5, 0.5, 0.5] |
| noise | model_voi | 0 | 0.680 | 12.93 | 0.67 | 0.51 | 0.51 | 0.51 | 17.0 | [0.5, 0.5, 0.56, 0.5] |
| noise | model_voi | 1 | 0.670 | 12.23 | 1.17 | 0.85 | 0.85 | 0.85 | 17.9 | [0.5, 0.6, 0.5, 0.5714] |
| noise | model_voi | 2 | 0.700 | 13.07 | 0.93 | 0.74 | 0.74 | 0.74 | 17.7 | [0.5, 0.6216, 0.5455, 0.5] |

### Mid-life change (`change`: phase A standard indices 0..49 -> phase B transfer 50..99)

`adapt` = 1-based post-change episode containing any probe of a phase-B-informative channel
(p2/p3), `None` if never; `pre/post` are means over the 50 episodes before/after change; `new
first` is the share of post-change episodes whose first probe was p2/p3; `p1 first` is the share
whose first probe was p1 (the phase-A channel that becomes noisy and expensive in phase B). Note
p2 is informative in both phases ({p1,p2} phase A, {p2,p3} phase B), so `p1 first` is not an
"old-informative" share; p1 costs 4 in phase B and all arms have 0.000 p1-first. No change flag was
given; costs are public in the observation and reliabilities are not signalled. The JSON
`change_phases` object records both schedules. Old `val` results above are untouched (the change
variant has its own derived worlds).

| agent | overall success | net | cost | probes | unnec | exp | repl | upd | mem | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.660 | 13.20 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.81 | 0.00 |
| always | 0.840 | 9.80 | 7.00 | 4.00 | 3.00 | 5.00 | 0 | 0.00 | 0.0 | 1.81 | 0.00 |
| threshold | 0.780 | 11.58 | 4.02 | 2.31 | 1.74 | 3.31 | 0 | 0.00 | 0.0 | 2.49 | 0.00 |
| cheapest_once | 0.510 | 9.20 | 1.00 | 1.00 | 1.00 | 2.00 | 0 | 0.00 | 0.0 | 3.15 | 0.00 |
| learned | 0.890 | 16.60 | 1.37 | 1.28 | 0.10 | 2.28 | 0 | 1.28 | 11.5 | 22.97 | 2.29 |
| learned_reset | 0.770 | 13.83 | 1.85 | 1.85 | 1.10 | 2.85 | 0 | 1.85 | 8.8 | 18.65 | 2.61 |
| simple_rule | 0.930 | 16.17 | 2.43 | 1.74 | 0.30 | 2.74 | 0 | 1.74 | 24.3 | 10.34 | 2.81 |
| model_voi | 0.820 | 15.21 | 1.14 | 1.14 | 0.14 | 2.14 | 0 | 1.14 | 18.0 | 21.63 | 2.44 |
| sf_voi | 0.890 | 16.60 | 1.37 | 1.28 | 0.10 | 2.28 | 0 | 1.28 | 11.5 | 54.09 | 2.37 |
| scripted (marked) | 0.940 | 17.07 | 1.73 | 1.55 | 0.00 | 2.55 | 0 | 0.00 | 5.5 | 17.78 | 0.00 |
| ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 1.91 | 0.00 |

| agent | adapted seeds | pre success | post success | post net | post cost | post unnec | post probes | new first | p1 first |
|---|---|---|---|---|---|---|---|---|---|
| never | 0/3 | 0.760 | 0.560 | 11.20 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 |
| always | 3/3 | 0.840 | 0.840 | 9.80 | 7.00 | 3.00 | 4.00 | 0.000 | 0.000 |
| threshold | 3/3 | 0.820 | 0.740 | 10.34 | 4.46 | 1.90 | 2.54 | 0.000 | 0.000 |
| cheapest_once | 0/3 | 0.540 | 0.480 | 8.60 | 1.00 | 1.00 | 1.00 | 0.000 | 0.000 |
| learned | 3/3 | 0.880 | 0.880 | 16.28 | 1.44 | 0.06 | 1.26 | 1.000 | 0.000 |
| learned_reset | 3/3 | 0.780 | 0.760 | 13.30 | 1.90 | 0.84 | 1.90 | 0.660 | 0.000 |
| simple_rule | 3/3 | 0.960 | 0.900 | 15.74 | 2.26 | 0.24 | 1.72 | 1.000 | 0.000 |
| model_voi | 3/3 | 0.800 | 0.860 | 16.16 | 1.06 | 0.00 | 1.06 | 1.000 | 0.000 |
| sf_voi | 3/3 | 0.880 | 0.880 | 16.28 | 1.44 | 0.06 | 1.26 | 1.000 | 0.000 |
| scripted (marked) | 3/3 | 0.960 | 0.920 | 16.72 | 1.68 | 0.00 | 1.68 | 1.000 | 0.000 |
| ceiling (oracle) | 0/3 | 1.000 | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 0.000 | 0.000 |

Per-seed change rows for new arms (`adapt` episode; `pre`/`post` success, net, cost, unnec, probes;
`upd` and `mem` as above; `estimates` at end of life):

| agent | seed | adapt | pre s/n/c/u/p | post s/n/c/u/p | upd | mem | estimates |
|---|---|---|---|---|---|---|---|
| learned | 0 | 1 | 0.88/16.28/1.32/0.20/1.32 | 0.92/16.96/1.44/0.06/1.26 | 1.29 | 11.5 | [0.5, 0.8689, 0.871, 0.5] |
| learned | 1 | 1 | 0.84/15.60/1.20/0.14/1.20 | 0.88/16.06/1.54/0.06/1.36 | 1.28 | 11.6 | [0.5, 0.8966, 0.8507, 0.5] |
| learned | 2 | 1 | 0.90/16.92/1.08/0.10/1.08 | 0.88/16.28/1.32/0.04/1.20 | 1.14 | 11.2 | [0.5, 0.9245, 0.8772, 0.5] |
| learned_reset | 0 | 1 | 0.76/13.80/1.40/0.84/1.40 | 0.78/13.86/1.74/0.68/1.74 | 1.57 | 7.9 | [0.5, 0.5, 0.75, 0.5] |
| learned_reset | 1 | 1 | 0.78/13.80/1.80/1.36/1.80 | 0.76/13.30/1.90/0.84/1.90 | 1.85 | 8.8 | [0.6667, 0.5, 0.5, 0.6667] |
| learned_reset | 2 | 1 | 0.86/15.24/1.96/1.34/1.96 | 0.74/12.82/1.98/0.90/1.98 | 1.97 | 9.2 | [0.6667, 0.5, 0.6667, 0.5] |
| simple_rule | 0/1/2 | 1 | 0.96/16.60/2.60/0.36/1.76 | 0.90/15.74/2.26/0.24/1.72 | 1.74 | 24.3 | [0.5, 0.6, 0.9, 0.5] |
| model_voi | 0 | 1 | 0.76/13.96/1.24/0.26/1.24 | 0.86/16.16/1.04/0.00/1.04 | 1.14 | 18.0 | [0.5, 0.8039, 0.8491, 0.5] |
| model_voi | 1 | 1 | 0.82/15.22/1.18/0.30/1.18 | 0.82/15.20/1.20/0.00/1.20 | 1.19 | 18.3 | [0.6154, 0.8478, 0.8361, 0.5] |
| model_voi | 2 | 1 | 0.80/14.90/1.10/0.22/1.10 | 0.90/16.94/1.06/0.06/1.06 | 1.08 | 18.0 | [0.5, 0.8478, 0.9057, 0.5] |

`sf_voi` rows equal `learned` rows exactly (same estimates/memory); `scripted` post success 0.92 and
net 16.72; `never` post success 0.56; marked `ceiling` 1.00/20.00. All arms had 0 timeouts and 0
replays; `exp` equals ticks; `upd` equals the observed probe outcomes per episode.

### What the results show and what they do not

- **Q1 retention vs reset.** Retaining counts lowers information cost and unnecessary probes on
  all three variants: standard learned 0.900/16.62/cost 1.38/unnec 0.20 vs `learned_reset`
  0.730/12.80/1.79/1.22 (paired success +0.183 [+0.117,+0.250], net +4.047 = rate +0.202, cost
  -0.380, unnec -0.993); transfer 0.900/16.88/1.12/0.03 vs 0.900/16.26/1.58/0.61 (success +0.013,
  net +0.733 = rate +0.037, cost -0.467, unnec -0.583); noise 0.730/14.03/0.57/0.43 vs
  0.610/10.18/2.02/1.92 (success +0.127, net +4.103 = rate +0.205, cost -1.570, unnec -1.607).
  The success differences are all below 0.2 (inconclusive by the threshold); the net-rate
  differences are >= 0.2 only for standard (+0.202) and noise (+0.205), and transfer is below 0.2.
  So retention is supported mainly as a cost/unnecessary-probe benefit, not as a >= 0.2 success
  gain; reset still solves transfer (0.900) because the built-in optimistic prior finds the cheap
  informative channel there. Live table memory is slightly higher for persistent learned than
  reset (standard 9.7 vs 8.5, transfer 8.1 vs 7.9, noise 10.3 vs 8.7 peak entries; `mem` counts
  live count cells, not fixed table capacity).
- **Q2 mid-life change.** With adaptation defined as the first post-change episode containing any
  probe of p2/p3, learned, learned_reset, simple_rule, model_voi and sf_voi all report adapt=1 on
  all three seeds (3/3); always and threshold also probe p2/p3 in the first post-change episode
  (adapt 3/3) but their new-first share is 0.000 because their first probe is not p2/p3;
  never/cheapest_once/ceiling never probe p2/p3 (adapt 0/3). The p1-first share is 0.000 for all
  arms (p1 costs 4 in phase B and is structurally avoided); p2 is informative in both phases and
  counts in new-first, so p1-first is reported separately rather than as an "old-informative"
  share. Learned stays at pre success 0.88 -> post 0.88, post cost 1.44, post unnecessary 0.06,
  new-first 1.000; scripted post 0.92/16.72/0.00 and ceiling 1.00/20.00. `learned_reset` is lower
  (post 0.76, cost 1.90, unnec 0.84, new-first share 0.660). However the learned reliability
  estimate for p1 stays high (~0.85-0.92) at end of life because p1 is never probed after its cost
  rises to 4: the cost change (public) protects behaviour while the reliability change is not
  internally revised. The adaptation metric saturates at 1 for the probing arms and does not
  separate persistent vs reset except through new-first share; this change design confounds
  reliability and cost change (next discriminating test should change reliability with cost fixed
  or return cost to low later).
- **Q3 strong simple control.** `simple_rule` (recency window 8, fixed cost/benefit threshold,
  uncertainty stop 0.85) is strong and competitive: standard 0.980/17.13/cost 2.47/unnec 0.28 vs
  learned 0.900/16.62/1.38/0.20 (learned - simple success -0.077 [-0.123,-0.037], net -0.407 =
  rate -0.020, cost -1.127, unnec -0.097); transfer 0.960/17.61/1.59/0.11 vs learned
  0.900/16.88/1.12/0.03 (-0.063 success, -0.827 net = -0.041 rate, cost -0.440); noise
  0.740/14.41/0.39/0.33 vs learned 0.730/14.03/0.57/0.43 (-0.010 success, -0.343 net, cost
  learned +0.143); change 0.930/16.17 vs learned 0.890/16.60. Every learned-simple success/net
  difference is below 0.2 (inconclusive), while learned uses less cost on standard/transfer and
  simple uses less cost on noise; simple beats `learned_reset` by +0.260 success / +4.453 net
  (rate +0.223) on standard and +4.447 net on noise, and by +0.077 success on transfer. Thus a
  strong simple rule matches or slightly beats learned VOI within the threshold; learned VOI is
  not shown superior to it.
- **Q4 small cooperation ablation.** `model_voi` (explicit per-action consequence model predicting
  each probe bit under both hidden hypotheses) works without >= 0.2 loss on standard
  (0.880/16.57/cost 1.04/unnec 0.05 vs learned 0.900/16.62/1.38/0.20; model-learned success -0.037,
  net -0.433 = rate -0.022, cost -0.300, unnec -0.100), transfer (0.890/16.69 vs 0.900/16.88;
  differences -0.003/+0.007) and change (post 0.86/16.16/cost 1.06/unnec 0.00). Its generic
  per-action table is noisier under the all-noise control: 0.680/12.93/cost 0.93/unnec 0.74 vs
  learned 0.730/14.03/0.57/0.43 (model-learned cost +0.390 and unnec +0.323, both >= 0.2; net
  -1.323 = rate -0.066 < 0.2; success -0.047). It uses more live memory (13.9 vs 9.7 standard,
  14.0 vs 8.1 transfer, 17.7 vs 10.3 noise entries) and similar CPU. `sf_voi` values two need
  consequences (task success and resource cost) with one-step SF tables and weights `(PAYOFF, 1)`
  over choice base policies; it matches learned exactly (all paired differences 0.000, same
  estimates/memory) because on this one-step task SF+GPI reduces algebraically to expected
  utility. Its action CPU is higher (51.55 vs 21.70 standard, 54.09 vs 22.97 change; shared host,
  not citable). No SF transfer or multi-step need claim is made; this is only a small
  feasibility/equivalence ablation, not a new framework.
- **Costs, memory, no curiosity reward.** Experiences are reported as `exp`=ticks (1.0-5.0 per
  episode), replays 0 for all arms, updates are observed probe outcomes (0 for fixed/scripted,
  0.27-2.18 for learned arms), peak memory ranges from 0/1 (never/ceiling) to 26.0
  (`simple_rule`) and 18.0 (`model_voi`) entries, CPU/train are listed per arm/seed (shared host,
  not citable). Memory counts live stored count cells (2 per observed property/action, max 8 for
  reliability/action tables) plus in-episode records/probes; median reset memory is 7.9-8.8 while
  persistent learned is 8.1-11.5 across variants. All arms
  receive only terminal task reward `PAYOFF*success - info_cost` (test checks net identity; no
  curiosity/exploration reward). Ceiling/floor: marked ceiling 1.00/20; `never` standard/transfer
  0.69, noise 0.74, change post 0.56; no non-privileged arm reaches the ceiling, though
  `simple_rule`/`scripted` 0.98 on standard is near it and learned vs simple differences are
  below 0.2; standard/transfer/noise learned exceeds never by >= 0.2 success (+0.213/+0.207 in
  old E5a4; change learned vs never +0.223) while noise remains at the 0.70 majority floor.
- **Not shown.** Two-object binary decision, four channels, fixed one-step payoff, three seeds,
  `val` only, no residents, no navigation/architecture verdict, scripted/ceiling marked references,
  and `change` changes cost and reliability together so internal revision of a now-unused stale
  channel is untested; `model_voi`/`sf_voi` are tiny one-step ablations.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The screen supports that retaining reliability counts reduces information cost/unnecessary probes vs per-episode reset (standard -0.380/-0.993, transfer -0.467/-0.583, noise -1.570/-1.607) at slightly higher live table memory (9.7 vs 8.5 standard, 8.1 vs 7.9 transfer, 10.3 vs 8.7 noise), with success differences below 0.2 and net-rate >= 0.2 only on standard/noise; that learned/learned_reset/simple_rule/model_voi/sf_voi all adapt=1 on all 3 seeds after the mid-life change (always/threshold probe p2/p3 in the first post-change episode too, never/cheapest_once/ceiling never do), while p1-first share is 0.000 and stale p1 estimates remain ~0.85-0.92 when p1 is priced out (cost change visible; adaptation saturated/confounded, p2 overlaps both phases); that a strong simple recency/cost rule ties or slightly beats learned within 0.2; and that the consequence-model arm works with a noise cost penalty while the one-step SF arm equals learned algebraically. It does not show a >= 0.2 learned-VOI advantage over simple_rule/scripted, general intelligence, navigation parity, or multi-step SF transfer. |
| 2-3 | Observation-only boundary holds; `learned_reset`, `simple_rule`, `model_voi`, `sf_voi` have no `set_episode`/`set_reliabilities` and learn only from own outcomes/reward; no curiosity bonus (net identity checked); `scripted`/`ceiling` marked; `test` refused by run/evaluate/evaluate_agent/CLI including `change` variant and new arms. Strong controls: reset, simple_rule, existing never/always/threshold/cheapest_once, marked scripted and ceiling; noise control shows learned_reset over-probes (cost 2.02, unnec 1.92) while simple_rule/learned cost 0.39/0.57 here (learned final block 0 in old E5a4). |
| 4-5 | Marked ceiling 1.00/20; `never` floor 0.69/0.74, change post 0.56; no non-privileged arm saturates ceiling, but standard simple_rule/scripted 0.98 is near-ceiling and learned-vs-simple differences are < 0.2 (inconclusive); matched worlds/actions/costs/prior/seeds; experiences=ticks, replays 0, updates, CPU/train and live memory reported separately per arm/seed; `learned_reset` success/transfer 0.900 vs learned 0.900 shows a success-floor/ceiling caveat for that variant; simple_rule uses more memory (26.0/23.1/18.3 vs learned 9.7/8.1/10.3 standard/transfer/noise) and less action CPU (not citable), model_voi more memory (13.9/14.0/17.7), sf_voi same memory but higher action CPU (51.6 vs 21.7 us/tick standard; 54.1 vs 23.0 change). |
| 6-7 | Held-out transfer (learned 0.900/16.88; simple_rule 0.960/17.61; model_voi 0.890/16.69) and noise causal control work; change is a new derived schedule with both phase schedules recorded under `change_phases`; per-seed rows for new arms (including seed variation for learned/model_voi; deterministic simple_rule repeats), paired per-world bootstrap 95% CIs, 20-episode block curves in JSON, pre/post change means, any-probe adaptation episode, new-first share and p1-first share reported; 0 timeouts, 0 replays; differences < 0.2 marked inconclusive. |
| 8-9 | No lifelong resident; retention live table cells (2 per observed property, max 8 slots) plus in-episode records/probes; peak memory medians persistent learned 8.1-11.5 vs reset 7.9-8.8, observed-probe updates 0.43-1.92/episode, 0 replays; mid-life change is in one uninterrupted 100-episode life and shows immediate any-probe adaptation (adapt=1 for learned/learned_reset/simple_rule/model_voi/sf_voi) but stale p1 estimate (~0.85-0.92) not revised while priced out; p1-first 0.000 and p2 is informative in both phases. Next smallest test: change reliability with costs held fixed (or restore old cost later) to separate reliability revision from cost avoidance, and test a bounded-forgetting/re-estimation rule on the same worlds; for Q4, only pursue a real multi-step need world if consequence-model/SF integration is worth it beyond this one-step equivalence (otherwise stop this toy line and do not tune `val`). |
