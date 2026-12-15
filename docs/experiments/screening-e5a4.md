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
