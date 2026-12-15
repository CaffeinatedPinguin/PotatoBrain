# LAB-008: E4 environment and `val` controls

Not an experiment entry and not citable (no training and no `test` split). Run 2026-12-14 on
`val`, image `python:3.13.18-slim`, Python 3.13.18, commit local with a dirty tree; commands,
trace hashes and the full window table are in the [manifest](../results/lab-008/e4-val-manifest.txt).
Every number below is in that manifest.

## Environment

`lab.e4.E4(change_rate, k=8)` builds a 2500-tick episode. The observation is the constant
vector `(0,)` on every tick: neither the rule nor a change is signalled, and reward is the only
channel carrying information about the hidden rule. The rule is one of eight actions; the
action matching the current rule earns reward 1 on each tick. After the first tick the rule
changes with probability `change_rate` per tick to a different rule, so it can change back to
an earlier one (it is not a fixed alternation). Seed derivation is
`derive_seed("e4", split, index)` and does not depend on `change_rate` or `k`.

## Controls (`val`, 1000 episodes, `change_rate=0.007`)

| agent | accuracy | CPU µs/act | meaning |
|---|---|---|---|
| `random` | 0.1248 | 1.13 | uniform over 8 actions; analytic chance 0.125 |
| `adaptive` | 0.9715 | 0.76 | scripted win-stay, lose-shift; rule after reward reveals it |
| `frozen` | 0.1691 | 0.75 | learns the first rewarded action, then never adapts |

`adaptive` is 97.2 % of the oracle that knows the current rule (1.0), above A2 0.95; `frozen`
is below A4 0.2. Peak RSS was about 31 MiB; `cpu_us_per_act` is a shared-machine reading, an
order of magnitude only.

## A4 depends on the change rate (`val`, 500 episodes)

Configuration condition: both `adaptive >= 0.95` and `frozen <= 0.2` hold only inside the
measured window `0.004 <= change_rate <= 0.012`. The CLI accepts any rate in `[0, 1]`; this is
a measured configuration condition, not a validation rule.

| change_rate | adaptive | frozen | both |
|---|---|---|---|
| 0 | 0.9986 | 0.9986 | no (frozen) |
| 0.001 | 0.9945 | 0.4052 | no (frozen) |
| 0.002 | 0.9906 | 0.2809 | no (frozen) |
| 0.003 | 0.9868 | 0.2333 | no (frozen) |
| 0.004 | 0.9831 | 0.1958 | yes |
| 0.005 | 0.9792 | 0.1881 | yes |
| 0.006 | 0.9754 | 0.1818 | yes |
| 0.007 | 0.9717 | 0.1692 | yes |
| 0.01 | 0.9601 | 0.1555 | yes |
| 0.012 | 0.9526 | 0.1494 | yes |
| 0.013 | 0.9488 | 0.1510 | no (adaptive) |
| 0.015 | 0.9411 | 0.1481 | no (adaptive) |
| 0.02 | 0.9228 | 0.1407 | no (adaptive) |

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does the scripted rule follower reach A2 and do the controls meet A4 on `val`? Cheap environment check; no new scientific claim, no training, no `test`. |
| 1 | Supports only the E4 mechanics and control thresholds on `val`; not learning, general intelligence, architecture ranking or `test`. Constant observation means reward is the only channel. |
| 2 | The rule, its changes and returns are not in observations; overriding the rule sequence changes only rewards. The agent sees observations and rewards only; random is the floor. |
| 3 | Controls: `random` (chance 1/8), `adaptive` (win-stay, lose-shift reference), `frozen` (no adaptation after the first reward), oracle (knows the rule, 1.0). Same actions, observations and seeds. |
| 4 | Difficulty is `change_rate`: at 0 and 0.001 `frozen` fails A4 (0.9986, 0.4052); above 0.012 `adaptive` falls below 0.95. The 0.007 point has margin; the scripted reference is near its expected ceiling. |
| 5 | All agents get the same information, action set, episode seeds and ticks; only the policy differs. No tuning of agents or of 0.007; cost is reported apart. |
| 6 | Held out: only new `val` episode seeds from the same generator; no train, no `test`, no new rule family. |
| 7 | Scripted agents are deterministic; `random` has analytic chance 0.125; one deterministic run per setting, no model seeds or bootstrap. Trace hashes are in the manifest. |
| 8 | Not applicable: no residents, continual learning or episode resets; only per-act CPU and process peak RSS. |
| 9 | Next discriminating test: context-dependent rules or probabilistic reward, after the owner resolves the deferred choices below. |

## Research validity (after)

| # | Answer |
|---|---|
| 0 | It confirms the E4 environment, A2/A4 controls and the change-rate window on `val`; the result is already clear from construction and is only a validity check. |
| 1 | Supports "on this toy environment, win-stay/lose-shift is 0.9715 of the rule oracle and a frozen agent is 0.1691 at rate 0.007"; not general adaptation, learning or `test`. |
| 2 | No leak found: rule overrides leave every observation `(0,)`; the reward is the only channel and `frozen` can only latch a rewarded action. No privileged fields exist. |
| 3 | `random` 0.1248 matches chance 0.125; `adaptive` 0.9715; `frozen` 0.1691; oracle 1.0. The strongest simple control is the adaptation-disabled `frozen` agent. |
| 4 | Thresholds hold only in the measured window 0.004-0.012; lower rates leave the old rule active too long (A4 fails), higher rates make adaptation cost too high (A2 fails). The reference near 1.0 is a ceiling by design, not a comparison. |
| 5 | Same seeds, observations, actions and ticks; deterministic agents; no tuning; per-act cost is separated. |
| 6 | Only `val` seeds; no train/test transfer or qualitative variant. |
| 7 | Exact deterministic values at 1000 episodes (window at 500); random is within 3 sigma of 0.125 in tests; trace hashes recorded; no learner seeds or timeouts. |
| 8 | Not applicable: no lifelong resident; ~31 MiB peak RSS and ~0.75-1.13 us/act in one process, not summed with other components. |
| 9 | Next: context-dependent rules or unreliable reward in a new registered protocol; no further E4 runs before the owner's decision. |

## Deferred decisions (owner, LAB-008 / issue #11)

- Deferred: rule count 8 with single-action rules and the constant observation, instead of
  context-dependent rules (2, 4, 8 rules are still the planned axis).
- Deferred: memoryless per-tick change to a different rule (returns probabilistically), instead
  of guaranteed alternation or fixed blocks.
- Deferred: 2500-tick episodes, `val` rate 0.007 and the measured window 0.004-0.012 as the
  configuration condition for A2/A4.
- Deferred: A4 0.2 interpreted as raw accuracy, and A2 compared with the rule-knowing oracle 1.0.
