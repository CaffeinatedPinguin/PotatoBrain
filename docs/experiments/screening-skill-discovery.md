# Skill discovery screening: options from own trajectories and composition

`val` screening for candidate selection, not citable; no number here is a result. Run 2026-12-15 on
branch `task/sk1`, `commit: local`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18.
Command and seeds: [manifest](../results/skill/skill-discovery-val-manifest.txt). Raw JSON stays in the
git-ignored `lab/runs/skill-discovery-val.json`; no archive is committed. CPU values are process_time
measurements from this screening run and are not citable under parallel host load.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_options --split val --worlds 10 --tasks 4 --seeds 0,1,2 \
  --budget 3 --experience 384 --train-tasks 4 --min-support 2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/skill-discovery-val.json
```

## Design

**Question.** Does a resident discover multi-step options from its own experiences, learn each
option's initiation set and effect, and compose those options to solve a new task requiring both?
This is qualitatively new relative to existing experiments: [lab/skill_fragments.py](../../lab/skill_fragments.py)
(U1, [screening-u1-fragments.md](screening-u1-fragments.md), PR #77) cuts fixed length-2/3 contiguous
sub-plans from plans with no applicability condition or effect and its result was inconclusive;
[lab/skill_hierarchy.py](../../lab/skill_hierarchy.py) (P3, [screening-p3-hierarchy.md](screening-p3-hierarchy.md))
discovers subgoals from given prefix tasks and an ideal model, with no own executed trajectories or
effects; [lab/skill_backward.py](../../lab/skill_backward.py) and
[lab/skill_dependency.py](../../lab/skill_dependency.py) study backward planning and a shared-resource
order; [lab/skill_thinking.py](../../lab/skill_thinking.py), [lab/skill_transfer.py](../../lab/skill_transfer.py)
and [lab/skill_agent.py](../../lab/skill_agent.py) study resumable thinking, transfer and the shared
planner. None learns what a discovered skill is applicable to and what it changes, then composes
discovered skills on a held-out task.

**Literature read (facts used, not guessed).**

- R. S. Sutton, D. Precup, S. Singh (1999), "Between MDPs and semi-MDPs: A framework for temporal
  abstraction in reinforcement learning", Artificial Intelligence 112:181-211,
  <https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf>. An option has a
  policy, a termination condition and an initiation set `I`; it is available only in states in `I`
  (Section 2). A fixed set of options defines an SMDP embedded in the MDP (Theorem 1), options can be
  composed in sequence, and planning with option models can reduce planning steps, though it is not
  guaranteed to be cheaper (Section 3.1, rooms example).
- A. McGovern, A. G. Barto (2001), "Automatic Discovery of Subgoals in Reinforcement Learning using
  Diverse Density", ICML,
  <https://www.eecs.berkeley.edu/~russell/classes/cs294/f05/papers/mcgovern+barto-2001.pdf>. Subgoals
  are discovered from commonalities across successful trajectories (bottlenecks; multiple-instance
  diverse density), and an option's input set is built from states visited on saved trajectories;
  discovered options can accelerate learning and transfer to related tasks.
- G. Konidaris, A. G. Barto (2009), "Skill Discovery in Continuous Reinforcement Learning Domains
  using Skill Chaining", NeurIPS / technical report,
  <https://people.csail.mit.edu/gdk/pubs/skillchain-tech.pdf>. An option is an initiation set,
  policy and termination condition; the initiation set can be learned as a classifier from
  successful and failed option executions, and skill chaining creates a chain of skills whose targets
  are the successors' initiation sets, leading to the task's salient event.

**One simplest mechanism chosen.** One 16-bit, 12-operation world (`lab/skill_options.py`) with three
seeded four-flip chains A, B, C; A's last bit enables B, B's last bit enables C (C is an unused
distractor), and one spare bit is the held-out context bit. The resident learns operation rules only
from practice observations with the existing S1 feature model. It then solves 4 distinct A and 4
distinct B training tasks (interleaved depth-4 tasks) by executing world actions and observing
results; from its own successful trajectories it groups identical action sequences and learns an
option with `initiation` = literals constant over all observed starts and `effect` = consistent
changed literals. The planner treats an applicable option as one BFS transition to its effect state.
This is the minimal part of the options/skill-chaining idea (an availability gate plus a transition
model), not a new curriculum, reward or policy-learning algorithm. All learning is observation-only;
no rules, roles, subgoals or oracle are visible to the resident. `training_tasks(..., 4)` and
`composition_tasks(..., 4)` return 4+4 distinct training pairs per world and 4 distinct held-out
pairs per world (2 known-context + 2 unseen-context); the 4 spare combinations are varied by a
pattern table, not by parity, and held-out candidates are deduplicated. Across 10 worlds there are
80 unique training pairs and 40 unique held-out pairs (20 known + 20 unseen), each held-out pair run
under 3 agent seeds (120 runs per agent); the option support is 4 distinct starts per skill/world.

**Controls.** Fair controls share the same practice/discovery observations, learned model, training
tasks and node budget B = 3: `scratch` plans with primitives only; `random` uses two random action
fragments with the same count/lengths (4) as the discovered options; `u1` uses the existing
[skill_fragments.discover](../../lab/skill_fragments.py) (lengths 2/3, min support 2) on the same
training tasks (the current strong control); `ungated` is the same U1 mechanism with `lengths=(4,)`
on the same training tasks/model, i.e. own successful length-4 action sequences without the learned
initiation/effect gate. `given` is a separate privileged marked ceiling with true rules and the two
true options supplied (per world: 2 skills, 8 ops, 10 initiation literals, 8 effect literals, 0
learned experiences, 0 practice/discovery observations); it is excluded from the fair-information
comparison. Held-out composition tasks need A then B (depth 8), balanced between training context
value 0 (known) and unseen value 1 (held out); tests are frozen (no observation/update during test,
test observations = 0), all learning is counted in practice/discovery.

**Criteria fixed before the run.** Primary: held-out composition success, per seed/world rows, plus
experiences, replays/updates, memory and CPU separate; options must exceed scratch/random/U1 by >= 0.2
on known-context composition tasks and the given ceiling should reach 1.0. The unseen context value
tests whether the learned initiation set generalizes or overfits observed context. Differences < 0.2
are inconclusive; task family must not be at the overall ceiling; `test` is refused. After review
round 2 the `ungated` length-4 control was added to separate macro length from the learned gate; the
other pre-run criteria are unchanged.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether options mined from own executed trajectories, with a learned initiation set and effect, compose on a new task, and whether their conjunction initiation generalizes to an unseen context value. Cost: 10 val worlds, 4 unique tasks/world, 3 agent seeds, about 5 s CPU; worth it as the first mechanism screen for the new discovery/composition question. |
| 1 | Would support: on this crafted chain world, discovered option macros compose A then B under B = 3 when the context matches, and a naive constant-literal initiation set fails on unseen context. Does not show general intelligence, a mechanism beyond this family, `test`, or architecture ranking. |
| 2 | Shortcuts/leakage: no oracle/roles/rules in resident or discovery; discovery reads only executed states/actions and learned predictions. Test pairs are outside training pairs; held-out context bit is never 1 in training so hidden overfitting is exposed, not hidden state. No provided subgoals; `given` is a separate privileged ceiling only. |
| 3 | Strong controls: fair controls `scratch`, `options`, `random`, `u1` and `ungated` share the same model, practice/discovery observations, tasks and B. `given` is a separate privileged ceiling with true rules/true options and 0 experiences; it is not part of the fair-information comparison. |
| 4 | Difficulty: B = 3 fixed before the run makes flat depth-8 planning fail; depth-4 training is solvable. Known-context composition is expected to be a ceiling for options/ungated/given (so cannot rank those there); unseen context prevents an overall ceiling for the learned option agent, while ungated and given are expected at the overall ceiling. No tuning on `val`. |
| 5 | Fair comparison: `scratch`/`options`/`random`/`u1`/`ungated` receive the same information (practice + discovery observations), action set and budget; only the macro representation differs. `given` is privileged with true rules/options and zero experiences, so it is reported separately and excluded from fair-information claims. Frozen test; practice, discovery steps, updates, replays, memory and CPU reported separately. |
| 6 | Held out: 10 val worlds with seeded bit/op permutations, 40 unique composition task pairs (4 per world, 20 known + 20 unseen context), and context bit value 1 unseen in training; one task family only, no `test`. |
| 7 | Outcomes: per (world, seed, agent) rows in JSON and per-seed table below; failures are node/action budget hits, not timeouts; 120 runs per agent (60 known + 60 unseen; 40 unique task pairs x 3 seeds). |
| 8 | Lifelong residents: not a long run and no episode resets in a resident stream; this is a small screening. Costs are separate: 384 practice + 32 discovery real experiences per world, 0 replays, 416 updates, memory pairs and option library counted apart from CPU. |
| 9 | Next smallest test: compare gated options against the ungated length-4 control while refitting initiation sets with negative examples or only relevant literals, same 416 experiences and unseen-context split, and compare options vs U1 at B = 4/8; otherwise record this direction negative for the family. |

## Results on `val` (10 worlds, 3 seeds; 120 runs per agent; B = 3)

| agent | solved all | known / unseen | nodes mean | plan length | memory skills / ops |
|---|---|---|---|---|---|
| scratch | 0.000 | 0.000 / 0.000 | 48.0 | — | 0 / 0 |
| options | 0.500 | 1.000 / 0.000 | 25.5 | 8.0 | 2 / 8 |
| random | 0.000 | 0.000 / 0.000 | 48.0 | — | 2 / 8 |
| u1 | 0.000 | 0.000 / 0.000 | 48.0 | — | 10 / 24 |
| ungated | 1.000 | 1.000 / 1.000 | 3.0 | 8.0 | 2 / 8 |
| given (privileged ceiling) | 1.000 | 1.000 / 1.000 | 3.0 | 8.0 | 2 / 8 supplied |

`options` nodes are 3 on solved known-context tasks and 48 on failed unseen tasks (each failed act
hits the 3-node budget); scratch/random/U1 fail every task and hit 48 per task; ungated and given
use 3. Test actions per task: scratch/random/U1 16, options 12, ungated 8, given 8. Discovery every
world: 8/8 distinct training tasks solved (80/80 total), 2 options (8 ops, support 4 each from 4
distinct starts), 20 option candidates/libraries over 10 worlds, U1 10 fragments (24 ops)/world,
ungated U1 with lengths=(4,) 2 fragments (8 ops)/world (20 fragments/80 ops over 10 worlds), 3840
practice steps total (384/world), 320 discovery steps (32/world), 416 real experiences to library per
world (mean), 4160 updates total, 0 replays; mean distinct experience memory 415.8 pairs/world;
discovery mean 28.2 nodes/task. CPU means per world: practice 56.57 ms, discovery 162.82 ms, option
learning 0.087 ms, U1 discovery 8.26 ms, ungated discovery 8.18 ms; total run about 5.1 s CPU
(process_time, screening only, not citable under parallel load).

**Per-seed rows (aggregates over 10 worlds; 40 runs per row; replays = 0 for every row; non-given
practice/discovery experiences 384/32, updates 416, experience memory 415.8; given 0/0, 0, 0).**

| agent | seed | solved | nodes | mem skills/ops | cpu ms/task |
|---|---|---|---|---|---|
| scratch | 0 | 0.000 | 48.0 | 0 / 0 | 3.650 |
| scratch | 1 | 0.000 | 48.0 | 0 / 0 | 3.719 |
| scratch | 2 | 0.000 | 48.0 | 0 / 0 | 3.700 |
| options | 0 | 0.500 | 25.5 | 2 / 8 | 2.099 |
| options | 1 | 0.500 | 25.5 | 2 / 8 | 2.110 |
| options | 2 | 0.500 | 25.5 | 2 / 8 | 2.107 |
| random | 0 | 0.000 | 48.0 | 2 / 8 | 6.115 |
| random | 1 | 0.000 | 48.0 | 2 / 8 | 6.160 |
| random | 2 | 0.000 | 48.0 | 2 / 8 | 6.105 |
| u1 | 0 | 0.000 | 48.0 | 10 / 24 | 10.596 |
| u1 | 1 | 0.000 | 48.0 | 10 / 24 | 10.548 |
| u1 | 2 | 0.000 | 48.0 | 10 / 24 | 10.573 |
| ungated | 0 | 1.000 | 3.0 | 2 / 8 | 0.416 |
| ungated | 1 | 1.000 | 3.0 | 2 / 8 | 0.462 |
| ungated | 2 | 1.000 | 3.0 | 2 / 8 | 0.417 |
| given | 0 | 1.000 | 3.0 | 2 / 8 (supplied) | 0.060 |
| given | 1 | 1.000 | 3.0 | 2 / 8 (supplied) | 0.063 |
| given | 2 | 1.000 | 3.0 | 2 / 8 (supplied) | 0.059 |

## What it shows and what it does not

- **Known-context composition is attributed to length-4 own-plan macros, not to the learned gate.**
  On 60 known-context runs options solve 60/60 (1.000) in 3 nodes, scratch/random/U1 solve 0/60,
  and ungated length-4 U1 fragments also solve 60/60 in 3 nodes; options vs ungated gap is 0.000
  (< 0.2, inconclusive), so the known-context separation from scratch/U1 does not demonstrate a
  benefit of the learned initiation/effect gate.
- **The learned gate hurts unseen context; ungated beats gated options overall.** On the 60 unseen
  runs options solve 0/60 while ungated solves 60/60 and given solves 60/60; overall ungated is
  1.000 vs options 0.500 (gap 0.500 >= 0.2, in favor of ungated). The learned conjunction contains
  the training context literal (spare bit = 0), which blocks both options when that irrelevant bit is
  1. Thus this experiment does not show a benefit from learning the applicability condition; it
  shows that plain own-trajectory length-4 macros compose and that a naive constant-literal
  initiation set only blocks the unseen split. Overall ungated and given are at ceiling; options is
  not at ceiling (0.5), so the task is not saturated for the learned mechanism.
- **Controls and budget.** U1 with lengths 2/3 and random action fragments fail at B = 3 (their
  fragments need at least 4 nodes for the two depth-4 chains, versus 3 for length-4 macros); scratch
  also hits the budget with 8 primitive steps. This is a planning-cost effect at the pre-fixed budget,
  not proof that U1 cannot solve the tasks at a larger budget, and no rank of architectures is
  supported. The ungated control was added in round 2 specifically to isolate macro length from the
  learned gate; it shares the same information and is not privileged.
- **Costs.** Two options (8 ops, support 4 distinct starts) per world required 416 real experiences
  (384 practice + 32 own discovery steps), 0 replays, 416 model updates and 415.8 distinct experienced
  pairs; U1 built 10 fragments (24 ops) and ungated built 2 length-4 fragments (8 ops) from the same
  information. Test was frozen: 0 test observations and 0 test updates; test actions are counted
  separately. CPU timings are screening process_time values, not citable under parallel host load.
- **Not shown.** No general intelligence, `test` split, lifelong resident stream, cross-family
  composition, or architecture ranking; only one crafted chain family, 10 val worlds, 3 agent seeds
  and one pre-fixed budget; the three-chain C gadget is an unused distractor; `given` is privileged
  and not a fair-information comparison.

## Research validity (after)

| # | Answer |
|---|---|
| 0-2 | `val` result: own length-4 macros compose (ungated 1.000, given 1.000), gated learned options solve only known context (options 0.500: known 1.000, unseen 0.000), scratch/random/U1 0.000. The learned gate provides no demonstrated benefit and hurts unseen context; known-context options vs ungated is 0.000 (inconclusive, ceiling), options vs ungated overall 0.500 (favor ungated). No leakage/oracle in resident; `given` privileged ceiling kept separate; gaps < 0.2 not claimed. |
| 3-5 | Fair controls `scratch`/`options`/`random`/`u1`/`ungated` share the same learned model, 416 experiences, tasks, frozen test and B = 3; random matched count/lengths, U1 used lengths 2/3, ungated used U1 lengths 4 with no gate. `given` is a privileged ceiling with true rules/options and 0 experiences (2 skills, 8 ops, 10 initiation, 8 effect literals/world), excluded from fair-information comparisons. Only one family and one budget tested, so budget-limited separation from U1 is not a general claim. |
| 6-8 | Held out: worlds/roles/op labels, 40 unique composition task pairs (4/world, 20 known + 20 unseen) and context value 1; one family only, `test` not used. Per-world/seed rows are in JSON and per-seed aggregates above; failures are budget hits, no timeouts. No long-lived resident; experiences, replays, updates, memory and CPU are reported separately. |
| 9 | Smallest next test: keep the ungated length-4 control and test a less specific initiation set (only literals that matter or negative examples) with the same 416 experiences and unseen-context split; compare options vs U1 at B = 4/8. If the gated option does not beat ungated or still overfits, record this direction negative for the family. |
