# P5 screening: planning under a hidden rule variant

`val` screening, not citable. Run 2026-12-14 on `task/p5unc`, `commit: local`, `dirty: yes`, image
`python:3.13.18-slim`, Python 3.13.18, 0.16-0.19 + 0.16-0.17 s CPU (run in the gate by the test, under load).
Commands and seeds: [manifest](../results/skill/p5-uncertainty-val-manifest.txt); raw JSON: `lab/runs/`.

## Design

The S0 world with one ambiguous operation. Its two hypotheses read the same condition bit and flip
the same target bit, one when it is 0 and one when it is 1, so exactly one fires. A task starts with
the condition 1 and the target 0; the goal sets the condition 0 and the target 1, so the first
hypothesis needs "condition op, ambiguous op" and the second the reverse: two steps, different first.

Both complete rule sets and the prior (0.8) are given, so rule learning (S0/S1) does not confound the
planning question; the agent never sees the drawn variant and drops a hypothesis only after a
contradicting result. Two hypotheses is the smallest set with a prior and a probe; the screen does not
test more. (a) `most_likely` plans under the surviving top hypothesis and replans after an
error. (b) `informative` plans under every hypothesis and, when the first operations differ, takes the
lowest operation whose predicted result differs. In this world that is the first step of the minority
hypothesis's plan, so (b) is "follow the minority first step, then replan", not a general probe. (c)
`knows` plans with the drawn variant (oracle). (d) `random` is uniform. A fresh agent plays every
episode.

A wrong guess costs three extra steps (five in total): the plan sets the condition, the ambiguous
operation is quiet, and the recovery flips the condition back, fires and flips it again. `cheap`
(limit 5) admits the recovery; `expensive` (limit 3) admits the correct two-step plan and the
one-step probe, but not the recovery. The costs share rules, starts, goals and draws and differ only
in this limit.

**When (a) should win, written before the run.** With a cheap error the steps are 5 - 3p for (a) and
2 + p for (b), crossing at p = 0.75. At p = 0.8 (a) should match the solved rate with fewer steps;
with an expensive error it should lose the wrong-variant episodes and (b) should win the solved rate.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does the implementation reproduce the predicted costs of "best hypothesis and replan" against "probe first" under two error costs? Two sub-0.2 s runs; this verifies the model, not whether an uncertainty mechanism is needed. |
| 1 | Supports only that the implementation matches the stated cost model on this constructed family; not learning, general intelligence, `test`, or a mechanism decision. |
| 2 | The variant is never an input and is observed only through results. Both hypotheses share condition and target; starts vary in five free bits; (b)'s "probe" is the minority plan's first step. |
| 3 | `knows` (drawn model; only action selection differs) and `random` (floor); (a) is the strong baseline under test. |
| 4 | `cheap` is a ceiling for (a) and (b), so it separates only the step cost; `expensive` separates the solved rate. The oracle is a control, not a ranking. |
| 5 | Same worlds, tasks, draws, action set, limits and seeds; only action selection differs; nodes are counted apart. |
| 6 | Held out: 30 world instances and seeded starts; one family, one prior. `val` only. |
| 7 | Per-seed rows in the JSON; (a)-(c) are deterministic, so only `random` varies over the two seeds. |
| 8 | Not applicable: no residents or episode resets; cost is actions and planning in these episodes. |
| 9 | Next: the probe-off-path world below, more hypotheses and a learned prior. |

## Results on `val` (30 worlds x 4 tasks = 120 episodes per seed; median of 2 seeds)

Means per episode; the drawn variant is the first hypothesis in 97 of the 120 episodes per seed and
the second in 23.

| cost | agent | solved | steps | nodes | info |
|---|---|---|---|---|---|
| cheap | most_likely | 1.000 | 2.575 | 7.88 | 0.00 |
| cheap | informative | 1.000 | 2.808 | 11.11 | 1.00 |
| cheap | knows | 1.000 | 2.000 | 4.48 | 0.00 |
| cheap | random | 0.096 | 4.86 | 0.00 | 0.00 |
| expensive | most_likely | 0.808 | 2.192 | 6.86 | 0.00 |
| expensive | informative | 1.000 | 2.808 | 11.11 | 1.00 |
| expensive | knows | 1.000 | 2.000 | 4.48 | 0.00 |
| expensive | random | 0.033 | 2.98 | 0.00 | 0.00 |

The cheap means are 5 - 3p = 2.575 for (a) and 2 + p = 2.808 for (b) at p = 0.808; in `expensive`
(a) is 3 - p = 2.192 because failures stop at the limit of 3.

## What it shows and what it does not

- **It verifies the implementation, not the decision.** The 5 - 3p and 2 + p formulas and the 0.75
  crossing were written before the run; the table reproduces the formulas at p = 0.808, while the
  crossing itself was not run. That says the code implements the
  stated model, not that a real resident needs an uncertainty mechanism.
- **In this world (b) is not a general probe.** It takes the first step of the minority hypothesis's
  plan, which is on the optimal path under that hypothesis and one step off it under the other. A
  mechanism that probes off every optimal path is not tested.
- **`cheap` is a ceiling.** (a) and (b) both solve 1.000; only the step means differ. The
  discriminating cell is `expensive`, where (a) fails the 23 second-hypothesis episodes.
- **Limited.** Two hypotheses, one family, one prior, `val` only; hypotheses, prior and cost are
  given, not learned. Not a mechanism ranking or `test`.

## Next

A world that would decide the question: the probe must be off every optimal path and costly (so
following the prior never reveals it for free), more than two hypotheses (so one probe does not
identify the variant), and a learned prior. Then compare "best hypothesis and replan" against
"probe first" on the same tasks.
