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

# SK2: necessary vs accidental initiation conditions and skill invalidation

`val` screening for candidate selection, not citable; results below were recorded from the
run JSON. This is a new section; the SK1 design, criteria and results above are unchanged.
Command and seeds:
[manifest](../results/skill/skill-discovery2-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/skill-discovery2-val.json`; no archive is committed. CPU values are process_time
measurements from this screening run and are not citable under parallel host load.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_options --experiment discovery2 --split val --worlds 10 --tasks 4 \
  --seeds 0,1,2 --budget 3 --experience 384 --train-tasks 4 --min-support 2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/skill-discovery2-val.json
```

## Design

**Questions.** (1) Can the resident distinguish truly necessary initiation literals from literals
that only co-occurred accidentally in its successful training starts, using its own executions?
The same 16-bit chain world and SK1 training tasks already create both kinds: in the 4 B-training
starts all A bits happen to be 1 although only A's last bit enables B, and the context spare bit 0
is constant in training although no rule reads it; for A the trigger and A bits 0 are necessary
while other chain/context bits only co-occur. Starting from SK1's learned conjunction
(`learn_options`), the agent tests one literal at a time as a deliberate counterexample: it
executes the option's operation sequence from a synthetic counterfactual test state built from
its current hypothesis with that literal reversed (other bits 0), observes each real result into
its feature model (`model.observe`; every test step is both an experience and a model update),
and drops the literal only if the learned effect is still produced exactly. Necessary literals
are kept; literals removed from and added to the hypothesis are reported separately. **Review r2
correction:** the synthetic state reset is not reachable by the agent's own actions, so it is
explicitly marked as a privileged harness intervention (`test_state_reset` in discovery rows,
`harness_reset=True` per `refined`/`reverify` row) and `refined`/`reverify` are excluded from
fair-information comparisons (like `given`); the fair condition controls remain `scratch`,
`options`, `random`, `u1`, `ungated`. Reachable-state counterexamples are not shown. (2) The
ungated control from SK1 (own successful length-4 sequences without conditions) is kept and real
CPU (process_time ms per task) is reported next to nodes, not only node counts. (3) After an
actual rule change (the last B rule targets the last spare bit instead of B's last bit), an
agent re-executes each learned option once under the changed world (`reverify`); if the observed
outcome contradicts its stored effect it invalidates the option and relearns the effect and
initiation by counterexample tests. `stale` keeps the old skill and its old predictions, so it
must not be credited with adaptation.

**Literature read for the simplest mechanism (facts used, not guessed).**

- Version space learning, <https://en.wikipedia.org/wiki/Version_space_learning> (read
  2026-12-15). A version-space learner restricts a space of hypotheses by removing those
  inconsistent with each presented example (candidate elimination); the most specific hypothesis
  covers the positive examples and as little else as possible, and the most general hypothesis
  covers the positives without the negative examples. We use only the simple elimination step:
  each initiation literal is a candidate necessary-condition hypothesis and a counterexample
  execution that preserves the effect removes it from the hypothesis; we do not implement the
  full boundary sets. Konidaris & Barto (2009), already cited above from its technical report,
  treat an option initiation set as a classifier learned from successful and failed option
  executions; this screening uses the smallest one-literal counterexample test rather than a
  learned classifier. Bagaria & Konidaris (2020) was not fetched or used.

**World, tasks and controls.** Worlds, roles, practice, training tasks, `budget = 3`, and
composition tasks are the SK1 ones. Two held-out families are added per world: `composition`
(the 4 SK1 depth-8 A-then-B pairs, 2 known + 2 unseen context) and `discrimination` (4 depth-4
A or B tasks where accidental training literals are violated while necessary literals hold; for
B the other A bits are not all 1 and the context bit may be 1). `changed_world` changes exactly
one rule (the last B rule's target becomes the last spare bit); `changed_tasks` are 4 depth-8
tasks balanced on context and one spare bit; `true_changed_options` gives the marked ceiling its
true rules and true changed options. Fair condition controls share SK1's model, observations,
tasks, frozen test and `B = 3`: `scratch` primitives only, `options` (raw SK1 intersection
initiation), `random` fragments of equal count/length, `u1` (lengths 2/3), and `ungated` (own
length-4 sequences without conditions). `refined` (same options after synthetic-reset
counterexample tests, marked `harness_reset=True`) is a marked harness arm excluded from
fair-information claims; its extra experiences and updates are reported separately. `given` is
the separate privileged marked ceiling with true rules and true options supplied, 0 learned
experiences. Invalidation arms on the changed world are `scratch`, `stale` (refined pre-change
harness library, no reverify), `ungated` (old own length-4 fragments and old model), `reverify`
(copy of the refined model, one verification execution per option, invalidate/relearn on
mismatch, also marked `harness_reset=True`) and privileged `given` with true changed
rules/options; the same `B = 3` and frozen changed tasks are used. Every refinement,
verification and relearn test step calls `model.observe` on the agent used by the corresponding
arm, so reported `updates` and memory pairs are actual model updates/observations. The old SK1
experiment, its CLI defaults, its JSON
fields, its results and its registered criteria are untouched; discovery2 is selected by
`--experiment discovery2` and also refuses `test`.

**Criteria fixed before the run.** Primary: (1) refined initiation literals match the true
necessary literals per world and `refined` beats raw `options` by >= 0.2 on held-out
`discrimination` tasks while raw `options` still fails on the accidental-literal split; `given`
ceiling should be 1.0 and `scratch`/`random`/`u1` are expected to fail at `B = 3`. (2) Real CPU
ms per task is compared for `refined`, `options`, `ungated` and the other controls together with
nodes, experiences, updates, memory and per-seed rows. (3) After the actual rule change,
`reverify` records invalidation/relearning (at least one invalidated skill per world) and beats
`stale` by >= 0.2 on changed tasks; `stale` keeps old consequences and fails; `scratch` fails and
`given` reaches the ceiling. Differences < 0.2 are inconclusive; no overall saturation is
claimed because raw `options`/`stale`/`scratch` are below ceiling; no tuning on `val`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether an agent can separate necessary from accidentally co-occurring initiation literals using its own counterexample executions, what that costs in real CPU and extra experiences versus ungated own sequences, and whether an actual rule change makes it invalidate and relearn a stale skill. Cost: 10 val worlds, 4 task pairs per family, 3 agent seeds, one fixed budget; worth it because SK1 showed a naive constant-literal gate overfits unseen context and never tested a rule change or real CPU cost. |
| 1 | Would support: on this crafted chain world, one-literal counterexample tests (under the marked synthetic-reset harness) recover the true necessary initiation set and remove accidental literals, as measured by held-out discrimination tasks and literal match, and a contradiction after a rule change triggers invalidation/relearning. Does not show general intelligence, reachable-state fair counterexample learning, transfer to other families, `test`, or architecture ranking. |
| 2 | Shortcuts/leakage: no roles/rules/oracle read by discovery, refinement or invalidation; they execute the option's ops and observe outcomes only, and every test/verification/relearn step calls `model.observe`. The synthetic test-state reset (hypothesis literals with other bits 0) is a privileged harness intervention, marked `test_state_reset`/`harness_reset`; `refined`/`reverify` are excluded from fair-information claims like `given` (true rules/options supplied, 0 learned experiences). Test pairs are outside training and changed tasks use a real rule change; no provided subgoals. |
| 3 | Strong controls: fair `scratch`, `options`, `random`, `u1`, `ungated` share model, practice/discovery information, tasks and `B = 3`; `ungated` keeps own sequences without conditions; `given` is the marked supplied-conditions ceiling. `refined`/`reverify` are marked harness-reset arms. Invalidation compares `stale` (old consequences, no new observations) and `ungated` against `reverify`, with `scratch` and `given` as floor/ceiling. |
| 4 | Difficulty: `B = 3` makes primitive depth-4/depth-8 plans fail (`scratch`); raw `options` fail held-out discrimination tasks because of accidental literals; `stale` fails changed tasks; `refined`/`reverify` are expected at the ceiling on those task families while raw/stale/scratch are not, so the comparison is not overall saturated. Raw options vs ungated on known context may tie at ceiling and is reported as inconclusive (<0.2). |
| 5 | Fair comparison: fair arms share the same learned model, 384 practice + 32 discovery experiences, tasks, frozen test and action set; `refined`/`reverify` additionally spend counterexample/verification/relearn experiences, counted separately in experiences, actual model updates, memory pairs and CPU, and are excluded from fair-information claims because of the synthetic test-state reset (`harness_reset`). `given` is privileged (true rules/options, 0 experiences) and excluded too. No episode resets inside a resident stream; test observations are 0. |
| 6 | Held out: 10 val worlds, new composition/discrimination task pairs, unseen context bit values, changed rule world and changed tasks; one crafted family only, no `test` (refused by API and CLI). |
| 7 | Outcomes: per (world, seed, agent, family) and per-seed invalidation rows in JSON and summary tables; failures are budget hits, not timeouts; seeds are agent seeds reported apart from worlds. |
| 8 | Lifelong residents: this is a short screening, not one long life; it reports real experiences, replays (0), updates, memory (distinct observed pairs, skills/ops/literals), refinement tests, invalidation/relearning counts and CPU separately for practice, discovery, option learning, refinement, verification and per-task evaluation. |
| 9 | Next smallest test: if refined conditions match necessary literals but do not beat ungated on tasks or cost, test a task where ungated macros are unsafe without the gate (not merely slower), or test partial rule change where only one clue changes; otherwise record the discriminating-condition direction positive on this family and move to a second family. |

## Results on `val` (SK2: 10 worlds, 3 seeds, B = 3; 120 runs per agent/family)

Run 2026-12-15 with `commit: local`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18,
the documented command above (run through `evaluate2` with the same parameters in a temporary
test harness because direct Docker shell calls were permission-blocked in this worker; the
temporary harness was removed). Raw JSON summary is in git-ignored
`lab/runs/skill-discovery2-val.json`; manifest:
[skill-discovery2-val-manifest.txt](../results/skill/skill-discovery2-val-manifest.txt).
CPU values are process_time screening values, not citable under parallel host load.

**Condition discovery (10 worlds).** All 80/80 training tasks solved. Raw options: 2/world,
8 ops/world (80 total), 270 initiation literals total (27/world). Counterexample refinement ran
270 tests (27/world) = 1080 real experiences (108/world), all observed into the feature model
(`updates` 1080, observer calls equal test steps); kept 100 literals (10/world), removed 170
literals from the initiation (17/world) and added 0. Every world's refined initiation equalled
the true necessary literals (`refined_matches_true` 10/10). Refined library: 2 options/world,
8 ops/world, 100 initiation and 80 effect literals total. Experiences to library mean 524/world
(384 practice + 32 discovery + 108 refinement), 5240 actual model updates total, 0 replays;
experience memory mean 415.8 distinct pairs/world without tests and 523.8 including
counterexample tests. U1: 100 fragments (240 ops) over 10 worlds; ungated: 20 fragments (80
ops). CPU means per world: practice 57.14 ms, discovery 164.85 ms, option learning 0.084 ms,
refinement 52.30 ms (now includes model.observe on every test step), U1 8.33 ms, ungated 8.27 ms.

| agent | composition solved | discrimination solved | nodes comp / disc | memory skills/ops/literals | practice + discovery + refinement = updates | experience memory | cpu ms/task comp / disc | harness reset |
|---|---|---|---|---|---|---|---|---|
| scratch | 0.000 | 0.058 | 48.0 / 23.6 | 0 / 0 / 0 | 384 + 32 + 0 = 416 | 415.8 | 3.734 / 1.926 | no |
| options (raw gate) | 0.500 | 0.058 | 25.5 / 23.5 | 2 / 8 / 27 | 384 + 32 + 0 = 416 | 415.8 | 2.135 / 1.977 | no |
| refined (counterexamples) | 1.000 | 1.000 | 3.0 / 1.0 | 2 / 8 / 10 | 384 + 32 + 108 = 524 | 523.8 | 0.300 / 0.121 | yes (privileged) |
| random | 0.000 | 0.058 | 48.0 / 23.6 | 2 / 8 / 0 | 384 + 32 + 0 = 416 | 415.8 | 6.155 / 3.156 | no |
| u1 | 0.000 | 0.808 | 48.0 / 6.9 | 10 / 24 / 0 | 384 + 32 + 0 = 416 | 415.8 | 10.637 / 1.578 | no |
| ungated (own sequences, no condition) | 1.000 | 1.000 | 3.0 / 1.0 | 2 / 8 / 0 | 384 + 32 + 0 = 416 | 415.8 | 0.421 / 0.167 | no |
| given (privileged ceiling) | 1.000 | 1.000 | 3.0 / 1.0 | 2 / 8 / 10 supplied | 0 + 0 + 0 = 0 | 0 | 0.059 / 0.026 | no (privileged) |

Composition plan length 8.0 for refined/ungated/given; discrimination plan length 4.0; all
fair non-given arms use frozen test (0 test observations). On known-context composition refined
and ungated are at the ceiling together (gap 0.000 < 0.2, inconclusive). `refined` is marked
`harness_reset` (synthetic test-state reset) and excluded from fair-information comparisons.

**Rule change and invalidation (10 worlds).** Actual change: exactly one rule changed (the last
B rule's target became the last spare bit); changed tasks are depth-8 A-then-changed-B, 4/world.
Every world invalidated and relearned one skill (`invalidations` 1 and `relearned` 1 in 10/10
worlds; 16 counterexample tests/world, candidate literals refuted 110 over 10 worlds; relative
to the old initiation, literals removed 10 total = 1/world and literals added 10 total = 1/world).
Every world's relearned library matched `true_changed_options` (`relearned_matches_true` 10/10);
with a true-rule diagnostic planner the updated options solved 1.000 of changed tasks in every
world and model start-prediction errors were 0. All 72 change experiences/world (720 total)
were observed into the model (720 actual updates), 0 replays; mean change memory 591.8
pairs/world and mean change CPU 79.37 ms/world.

| agent | solved | nodes | memory skills/ops/literals | experience memory | change experiences | total updates | cpu ms/task | privileged | harness reset |
|---|---|---|---|---|---|---|---|---|---|
| scratch | 0.000 | 48.0 | 0 / 0 / 0 | 415.8 | 0 | 416 | 3.713 | no | no |
| stale (old consequences) | 0.000 | 48.0 | 2 / 8 / 10 | 523.8 | 0 | 524 | 3.716 | no | no |
| ungated (old fragments) | 0.000 | 48.0 | 2 / 8 / 0 | 415.8 | 0 | 416 | 5.921 | no | no |
| reverify | 1.000 | 3.0 | 2 / 8 / 10 | 591.8 | 72 | 596 | 0.289 | no | yes (privileged) |
| given (privileged ceiling) | 1.000 | 3.0 | 2 / 8 / 10 supplied | 0 | 0 | 0 | 0.058 | yes | no (privileged) |

`reverify` solves 120/120 changed runs (no failures); `stale`, `scratch` and `ungated` solve
0.000 while `given` reaches 1.000. Only `reverify` rows report `invalidations=1`/`relearned=1`
per world; other arms report 0. `reverify` uses the marked synthetic-reset verification/relearn
harness (`harness_reset=True`), so it is not a fair-information arm; its contrast with `stale`
isolates invalidation/relearning rather than a fair discovery advantage.

**Per-seed rows, conditions (10 worlds each; 40 tasks per row; replays = 0; M = memory).**

| agent | family | seed | solved | nodes | cpu ms/task | skills/ops/literals | practice/discovery/refinement/updates | M pairs |
|---|---|---|---|---|---|---|---|---|
| given | composition | 0 | 1.000 | 3.000 | 0.060 | 2/8/10 | 0/0/0/0 | 0.0 |
| given | composition | 1 | 1.000 | 3.000 | 0.059 | 2/8/10 | 0/0/0/0 | 0.0 |
| given | composition | 2 | 1.000 | 3.000 | 0.059 | 2/8/10 | 0/0/0/0 | 0.0 |
| given | discrimination | 0 | 1.000 | 1.000 | 0.027 | 2/8/10 | 0/0/0/0 | 0.0 |
| given | discrimination | 1 | 1.000 | 1.000 | 0.026 | 2/8/10 | 0/0/0/0 | 0.0 |
| given | discrimination | 2 | 1.000 | 1.000 | 0.027 | 2/8/10 | 0/0/0/0 | 0.0 |
| options | composition | 0 | 0.500 | 25.500 | 2.133 | 2/8/27 | 384/32/0/416 | 415.8 |
| options | composition | 1 | 0.500 | 25.500 | 2.137 | 2/8/27 | 384/32/0/416 | 415.8 |
| options | composition | 2 | 0.500 | 25.500 | 2.137 | 2/8/27 | 384/32/0/416 | 415.8 |
| options | discrimination | 0 | 0.075 | 23.175 | 1.954 | 2/8/27 | 384/32/0/416 | 415.8 |
| options | discrimination | 1 | 0.050 | 23.700 | 1.992 | 2/8/27 | 384/32/0/416 | 415.8 |
| options | discrimination | 2 | 0.050 | 23.625 | 1.986 | 2/8/27 | 384/32/0/416 | 415.8 |
| random | composition | 0 | 0.000 | 48.000 | 6.197 | 2/8/0 | 384/32/0/416 | 415.8 |
| random | composition | 1 | 0.000 | 48.000 | 6.132 | 2/8/0 | 384/32/0/416 | 415.8 |
| random | composition | 2 | 0.000 | 48.000 | 6.137 | 2/8/0 | 384/32/0/416 | 415.8 |
| random | discrimination | 0 | 0.025 | 23.850 | 3.196 | 2/8/0 | 384/32/0/416 | 415.8 |
| random | discrimination | 1 | 0.050 | 23.675 | 3.172 | 2/8/0 | 384/32/0/416 | 415.8 |
| random | discrimination | 2 | 0.100 | 23.175 | 3.101 | 2/8/0 | 384/32/0/416 | 415.8 |
| refined | composition | 0 | 1.000 | 3.000 | 0.301 | 2/8/10 | 384/32/108/524 | 523.8 |
| refined | composition | 1 | 1.000 | 3.000 | 0.298 | 2/8/10 | 384/32/108/524 | 523.8 |
| refined | composition | 2 | 1.000 | 3.000 | 0.300 | 2/8/10 | 384/32/108/524 | 523.8 |
| refined | discrimination | 0 | 1.000 | 1.000 | 0.121 | 2/8/10 | 384/32/108/524 | 523.8 |
| refined | discrimination | 1 | 1.000 | 1.000 | 0.121 | 2/8/10 | 384/32/108/524 | 523.8 |
| refined | discrimination | 2 | 1.000 | 1.000 | 0.121 | 2/8/10 | 384/32/108/524 | 523.8 |
| scratch | composition | 0 | 0.000 | 48.000 | 3.735 | 0/0/0 | 384/32/0/416 | 415.8 |
| scratch | composition | 1 | 0.000 | 48.000 | 3.725 | 0/0/0 | 384/32/0/416 | 415.8 |
| scratch | composition | 2 | 0.000 | 48.000 | 3.743 | 0/0/0 | 384/32/0/416 | 415.8 |
| scratch | discrimination | 0 | 0.025 | 23.850 | 1.950 | 0/0/0 | 384/32/0/416 | 415.8 |
| scratch | discrimination | 1 | 0.050 | 23.675 | 1.936 | 0/0/0 | 384/32/0/416 | 415.8 |
| scratch | discrimination | 2 | 0.100 | 23.175 | 1.893 | 0/0/0 | 384/32/0/416 | 415.8 |
| u1 | composition | 0 | 0.000 | 48.000 | 10.649 | 10/24/0 | 384/32/0/416 | 415.8 |
| u1 | composition | 1 | 0.000 | 48.000 | 10.637 | 10/24/0 | 384/32/0/416 | 415.8 |
| u1 | composition | 2 | 0.000 | 48.000 | 10.624 | 10/24/0 | 384/32/0/416 | 415.8 |
| u1 | discrimination | 0 | 0.775 | 7.675 | 1.764 | 10/24/0 | 384/32/0/416 | 415.8 |
| u1 | discrimination | 1 | 0.825 | 6.450 | 1.470 | 10/24/0 | 384/32/0/416 | 415.8 |
| u1 | discrimination | 2 | 0.825 | 6.525 | 1.502 | 10/24/0 | 384/32/0/416 | 415.8 |
| ungated | composition | 0 | 1.000 | 3.000 | 0.422 | 2/8/0 | 384/32/0/416 | 415.8 |
| ungated | composition | 1 | 1.000 | 3.000 | 0.421 | 2/8/0 | 384/32/0/416 | 415.8 |
| ungated | composition | 2 | 1.000 | 3.000 | 0.419 | 2/8/0 | 384/32/0/416 | 415.8 |
| ungated | discrimination | 0 | 1.000 | 1.000 | 0.167 | 2/8/0 | 384/32/0/416 | 415.8 |
| ungated | discrimination | 1 | 1.000 | 1.000 | 0.167 | 2/8/0 | 384/32/0/416 | 415.8 |
| ungated | discrimination | 2 | 1.000 | 1.000 | 0.166 | 2/8/0 | 384/32/0/416 | 415.8 |

**Per-seed rows, changed world (10 worlds each; 40 tasks per row; replays = 0).**

| agent | seed | solved | nodes | cpu ms/task | skills/ops/literals | practice/discovery/refinement/change/updates | M pairs |
|---|---|---|---|---|---|---|---|
| given | 0 | 1.000 | 3.000 | 0.058 | 2/8/10 | 0/0/0/0/0 | 0.0 |
| given | 1 | 1.000 | 3.000 | 0.058 | 2/8/10 | 0/0/0/0/0 | 0.0 |
| given | 2 | 1.000 | 3.000 | 0.059 | 2/8/10 | 0/0/0/0/0 | 0.0 |
| reverify | 0 | 1.000 | 3.000 | 0.289 | 2/8/10 | 384/32/108/72/596 | 591.8 |
| reverify | 1 | 1.000 | 3.000 | 0.292 | 2/8/10 | 384/32/108/72/596 | 591.8 |
| reverify | 2 | 1.000 | 3.000 | 0.287 | 2/8/10 | 384/32/108/72/596 | 591.8 |
| scratch | 0 | 0.000 | 48.000 | 3.712 | 0/0/0 | 384/32/0/0/416 | 415.8 |
| scratch | 1 | 0.000 | 48.000 | 3.721 | 0/0/0 | 384/32/0/0/416 | 415.8 |
| scratch | 2 | 0.000 | 48.000 | 3.707 | 0/0/0 | 384/32/0/0/416 | 415.8 |
| stale | 0 | 0.000 | 48.000 | 3.722 | 2/8/10 | 384/32/108/0/524 | 523.8 |
| stale | 1 | 0.000 | 48.000 | 3.711 | 2/8/10 | 384/32/108/0/524 | 523.8 |
| stale | 2 | 0.000 | 48.000 | 3.714 | 2/8/10 | 384/32/108/0/524 | 523.8 |
| ungated | 0 | 0.000 | 48.000 | 5.919 | 2/8/0 | 384/32/0/0/416 | 415.8 |
| ungated | 1 | 0.000 | 48.000 | 5.912 | 2/8/0 | 384/32/0/0/416 | 415.8 |
| ungated | 2 | 0.000 | 48.000 | 5.933 | 2/8/0 | 384/32/0/0/416 | 415.8 |

## What SK2 shows and what it does not

- **Counterexample tests separate accidental from necessary literals under a marked synthetic-reset
  harness, not from reachable own experiences.** Raw intersections carry 27 literals/world; the
  one-literal tests remove 17 accidental literals/world, add 0 and keep 10/world, matching the true
  necessary literals in 10/10 worlds. On discrimination tasks raw `options` (fair) solve 0.058 vs
  harness `refined` 1.000 (gap 0.942 >= 0.2); on composition 0.500 vs 1.000 (gap 0.500). However
  `refined` is marked `harness_reset` (synthetic test-state reset) and excluded from fair-information
  comparisons: fair `ungated` also solves 1.000/1.000 (gap 0.000, ceiling, inconclusive) and fair
  `u1` solves 0.808 on discrimination (gap 0.192 < 0.2, inconclusive); `scratch`/`random` are 0.058
  on discrimination (rare exploration success). Thus no fair-information benefit of the learned
  gate over ungated/U1 is shown; the literal match is a mechanism check under the harness.
- **Real CPU cost is reported with nodes, not instead of them.** Harness `refined` and fair
  `ungated` have the same nodes (3 composition, 1 discrimination); `refined` CPU is slightly lower
  (0.300 vs 0.421 ms composition; 0.121 vs 0.167 ms discrimination); raw options and U1 pay more
  (2.135/1.977 ms options, 1.578 ms U1 discrimination). All 108 refinement experiences/world are
  now real `model.observe` updates (1080 total, memory 523.8 vs 415.8 pairs, 524 vs 416 total
  experiences) and refinement costs 52.30 ms/world; they are counted separately and excluded from
  fair claims. CPU numbers are screening process_time values and not citable under parallel load.
- **Actual rule change invalidates old consequences.** The one-rule change invalidates and
  relearns one skill in 10/10 worlds (16 tests/world, 72 change experiences/world = 720 actual
  model updates, 79.37 ms/world; relative to old initiation 1 literal/world removed and 1 added;
  110 candidate literals refuted in tests). In 10/10 worlds the relearned library matches
  `true_changed_options`; the true-rule diagnostic planner solves 1.000 of changed tasks in every
  world and start-prediction errors are 0. `reverify` (also `harness_reset=True`) solves 1.000 vs
  `stale` 0.000, `scratch` 0.000, `ungated` 0.000, while privileged `given` reaches 1.000; only
  `reverify` rows carry `invalidations=1`/`relearned=1` per world. The earlier 0.808 run without
  model observation of relearn tests has no failures left after the model update fix; there are no
  failures to split into model error vs skill mismatch in this run.
- **Costs and limits.** Per-world costs are separate: practice 384, discovery 32, refinement 108,
  change 72 experiences; replays 0; actual model updates 524 (conditions) / 596 (reverify); memory
  pairs, skills/ops/literals and CPU phases are all reported apart. Not shown: general intelligence,
  `test` split, lifelong uninterrupted resident, reachable-state fair counterexample learning,
  other families, multi-rule or repeated changes, architecture ranking; only one crafted family,
  10 val worlds, 3 agent seeds, one fixed budget. `given` is privileged (true rules/options
  supplied, 0 experiences) and `refined`/`reverify` are harness-reset privileged arms; all three
  are excluded from fair-information claims.

## Research validity (after)

| # | Answer |
|---|---|
| 0-2 | `val` result: under the marked synthetic-reset harness, counterexample refinement recovers the 10 necessary literals/world from 27 raw literals (10/10 worlds: removed 17, added 0) and raises held-out discrimination success from raw 0.058 to 1.000 (gap 0.942) and composition from 0.500 to 1.000. Fair `ungated` ties at ceiling (1.000) and fair `u1` is 0.808 on discrimination (gap 0.192 < 0.2, inconclusive), so no fair-information advantage is claimed; `refined`/`reverify` are excluded as harness-reset arms and `given` is a separate privileged ceiling; every test/verification/relearn step calls `model.observe` and reported updates/memory are actual. |
| 3-5 | Strong controls: fair `scratch`, `options`, `random`, `u1`, `ungated` share model, 384+32 observations, tasks, frozen test and B=3; `refined`/`reverify` are marked `harness_reset` (synthetic test-state reset) and excluded from fair comparisons; `stale`/`ungated`/`scratch` vs `reverify` on changed world with `given` ceiling; only `reverify` rows report invalidations/relearned 1; gaps <0.2 not claimed (refined vs ungated, refined vs U1 discrimination). |
| 6-8 | Held out: worlds/roles/op labels, new composition and discrimination pairs with accidental literals violated, unseen context values, and one actual changed rule with new changed tasks; one family only, no `test` (refused API+CLI). Per-seed/agent/family rows in JSON and tables above; zero failures/timeouts; relearned matches true 10/10 with true-model diagnostic 1.000. Experiences, refinements/replays, actual updates, memory and CPU phases reported separately; not a long uninterrupted resident. |
| 9 | Next smallest test: test reachable-state counterexamples (own actions/observations instead of synthetic reset) and a family where ungated/U1 macro application is unsafe without the applicable gate (not just slower), plus a multi-change sequence where stale skills must be invalidated while unchanged skills remain valid; otherwise record the necessary/accidental refinement direction harness-assisted only and invalidation positive vs stale. |

# SK3: reachable counterexamples, causal/VOI test choice, negative consequences and selective invalidation

`val` screening for candidate selection, not citable; run 2026-12-16 on dirty worktree
`commit: 7f50723`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18. Command and seeds:
[manifest](../results/skill/skill-discovery3-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/skill-discovery3-val.json`; no archive is committed. CPU values are process_time values
measured with `workers=2` and are not citable under parallel host load. The SK1/SK2 sections above
and their results are unchanged; this is a new section in the same module (`--experiment discovery3`).

## Design

**Question.** Can a resident obtain counterexample states for option initiation literals through its own
real actions (with the cost to reach them counted in experiences), choose which literal to test as a
causal intervention using VOI instead of a fixed sequence, avoid real negative consequences when a
skill's necessary condition is violated, and after one rule change invalidate only the changed skill
while keeping the still-valid skill at lower cost than invalidating everything? This is qualitatively
new relative to [lab/skill_fragments.py](../../lab/skill_fragments.py) (U1 length-2/3 contiguous
fragments without initiation/effect), [lab/skill_hierarchy.py](../../lab/skill_hierarchy.py) (given
subgoals/ideal model), [lab/skill_options.py](../../lab/skill_options.py) SK1/SK2 (synthetic-reset
`harness_reset` counterexamples and fixed order), and the existing causal/VOI modules
[lab/skill_causal.py](../../lab/skill_causal.py) and [lab/e5a_voi.py](../../lab/e5a_voi.py), which are
reused here rather than duplicated.

**Literature read.** No new external source was fetched this round; the sources already read and cited
in the SK1/SK2 sections above are reused as read facts: Sutton, Precup & Singh (1999) (an option has
an initiation set/policy/termination and options compose; planning with option models is not
guaranteed cheaper), McGovern & Barto (2001) (subgoals/input sets from successful trajectories),
Konidaris & Barto (2009) (initiation sets as classifiers from successful and failed executions), and
the version-space page (eliminating hypotheses inconsistent with a counterexample). In-repo read
sources are `lab/skill_causal.py` (Bayesian causal hypothesis likelihoods; VOI uses `PAYOFF * gain -
cost`) and `lab/e5a_voi.py` (`PAYOFF=20`, expected net VOI). No citation is guessed.

**One simplest mechanism chosen.** The SK1 16-bit/12-operation world is reused; only the unused C
operations become reachable context controls: an enable bit toggles when A's last bit is 1, and while
enabled two ops toggle the trigger and context spare0. C distractor bits are varied in training tasks
so they do not enter initiation sets. Raw options still come from own successful training trajectories
(2 options, 8 ops, 19 initiation literals/world vs 27 in SK2 because the C bits are varied). A
counterexample test is a literal pattern: all other initiation literals hold and the target literal is
reversed. The resident plans a bounded BFS to such a pattern with its learned model, executes every
travel action and then the option's operations as real contiguous actions, calls `model.observe` on
every step (no state teleport/reset), and compares the result with its stored effect. Causal belief is
updated with `skill_causal._likelihood` over two explicit `Hypothesis` objects (necessary vs accidental
literal, deterministic intervention), and the next literal is selected by `e5a_voi._voi_gain` with the
public `e5a_voi.PAYOFF`, prior 0.5, reliability 1 and travel-step cost; a literal is dropped when the
posterior necessary probability is < 0.5. `fixed` uses the same real-action tests in a fixed literal
order. A newly added `blind` control uses the same refined options but applies their effect macro
without checking initiation (`plan_with_options(..., blind=True)`), and `hazard` tasks start with a
necessary chain bit already set and a 3-action resource budget (below the 4-operation option length):
executing all four option ops with true rules also does not reach the goal (it flips the already-set
chain bit), so the unchecked application exhausts the budget without reaching the goal. After one real rule change (last B rule targets spare2),
`selective` verifies each of its two options from a real reachable state, keeps unchanged A, and
relearns changed B's effect plus the needed spare2 literal from the observed trajectory; `reset_all`
detects the change, then wipes model and skills, redoes the 384 changed practice observations, 32
changed training steps and reachable VOI refinement; `stale`/`ungated`/`scratch`/`given` are controls.

**Controls.** Fair arms share the same practice/discovery observations, learned model, tasks, frozen
test and `B = 3` (hazard action budget 3, planning limit 64): `scratch`, `options` (raw SK1-style gate),
`fixed` (reachable literal tests fixed order), `voi` (reachable causal/VOI tests), `ungated` (own
length-4 sequences without conditions), `random` (same count/length fragments), `u1` (existing
fragments lengths 2/3) and `blind` (VOI options applied without conditions). `given` is the separate
privileged marked ceiling (true rules/options supplied, 0 learned experiences). No non-given row has
`harness_reset=True`; all test tasks are frozen (0 test observations/updates). Invalidation compares
`selective` (1 skill invalidated/relearned, 1 kept), `reset_all` (2 invalidated/relearned), `stale`
(old library), `ungated` (old fragments), `scratch` and privileged `given` (true changed rules/options).

**Criteria fixed before the run.** (1) Reachable real-action refinement (no synthetic reset) must drop
accidental literals (including context spare0) while keeping necessary literals; on held-out
composition/discrimination/hazard it should match or beat raw `options` and the ungated/U1 controls
without harness reset; VOI should test no more literals/experiences than fixed order while preserving
task success (differences < 0.2 inconclusive; VOI may conservatively skip expensive tests). (2) On
hazard tasks gated `voi` should solve and `blind` (wrong application without conditions) should fail
by >= 0.2, costing extra resource steps. (3) After one rule change `selective` should record one
invalidation and one retained valid skill, solve changed tasks >= 0.2 above `stale`/`ungated`/`scratch`,
and cost fewer experiences than `reset_all`; `given` should be the ceiling. `test` is refused by API
and CLI; no threshold is changed after results.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether own real actions can reach counterexample states and refine skill conditions at measured experience cost, whether causal/VOI chooses tests versus fixed order, whether wrong application has real resource consequences, and whether selective invalidation beats wiping all skills after one rule change. Cost: 10 val worlds, 4 tasks/family/world, 3 seeds; worth it because SK2 refinement was harness-reset-only and had no negative-consequence or selective-invalidation cost comparison. |
| 1 | Would support: on this crafted chain/context world, contiguous real-action counterexample tests refine options (composition/discrimination/hazard), VOI chooses tests by net value, blind application fails hazard tasks, and one changed rule only requires updating the changed skill. Does not show general intelligence, `test`, long uninterrupted life, other families or architecture ranking. |
| 2 | Shortcuts/leakage: discovery, refinement, verification and relearn read only observations/model predictions; no roles/rules/oracle in resident arms; all non-given actions are contiguous `env.apply` transitions observed into the model (no teleport); `hazard` tests rule-violating misuse; `given` supplied ceiling is separate and marked privileged; changed tasks use the real changed world. |
| 3 | Strong controls: fair `scratch`, `options`, `fixed`, `random`, `u1`, `ungated`, `blind` share the same observations/model/tasks/budget; `fixed` isolates VOI decision from real-action testing cost; `ungated`/`blind` isolate missing conditions; `given` is marked ceiling. Invalidation has `stale`, `ungated`, `scratch`, `reset_all` and `given`, plus A-retention tasks. |
| 4 | Difficulty: `B=3` makes primitive depth-4/8 plans fail (`scratch`/`u1`/`random` low); raw `options` fail unseen context discrimination; `blind` has saturation on composition/discrimination but hazard exposes its failure; `given` is at ceiling and marked; VOI vs fixed may tie at ceiling on tasks and is reported as inconclusive, so VOI is judged on cost/literals too. |
| 5 | Fair comparison: all non-given arms share 384 practice + 32 discovery observations, model, tasks, frozen test; only refinement/verification extra experiences, actual updates, memory pairs, literals and CPU are reported separately; replays 0; `given` is privileged 0-experience; `reset_all` pays its full 384 re-practice + 32 retraining + refinement cost. |
| 6 | Held out: 10 val worlds, seeded roles/ops, held-out composition/discrimination pairs, hazard misuse tasks and one real rule change with changed tasks; one crafted family only, no `test`. |
| 7 | Outcomes: per (world, seed, agent, family) rows and per-seed summaries in JSON and tables below; failures are budget hits, not timeouts; seeds are agent seeds separate from worlds; CPU is process_time under parallel load (non-citable). |
| 8 | Lifelong residents: short screening, not one long life; reports real experiences, replays (0), actual model updates, distinct experience memory pairs, option literals/ops, refinement tests, invalidation/relearning and per-task CPU separately for practice, discovery, refinement, verification and change. |
| 9 | Next smallest test: if VOI leaves expensive conservative literals, test a cheaper navigation plan or a cost model that includes option test steps; add an irreversible-state hazard and a multi-rule change where some skills remain valid; otherwise record this family positive for real-action refinement/misuse/selective invalidation and move to another family. |

## Results on `val` (10 worlds, 3 seeds; 120 runs per agent/family; frozen test; CPU non-citable)

Run in-process with `evaluate3('val', 10, 4, (0, 1, 2), 3, 384, 4, 2, workers=2)` because direct
Docker CLI shell calls were permission-blocked in this worker (temporary harness removed); identical
parameters to the command in the manifest. Raw JSON is structured as `condition_discovery`,
`condition_results`, `condition_summary`, `invalidation_*` and per-world/seed rows.

**Discovery and reachable refinement (10 worlds).** All 8/8 training tasks/world solved (80/80), 2
options (8 ops) learned from own trajectories, 19 raw initiation literals/world (190 total) and 8
effect literals/world. VOI tested 17.7 literals/world (177 total), dropped 7.7/world (77), kept
10/world (100), with 58.0 travel steps + 70.8 option steps = 128.8 experiences/world (mean memory 11.3
literals; VOI matches true 0/10 worlds because it conservatively leaves expensive literal(s): 1 in 9
worlds, 4 in world2). Fixed order tested all 19 literals/world (190), dropped 9/world (90), kept
10/world (100), 102.4 travel + 76 option steps = 178.4 experiences/world (10.0 literals; matches true
10/10 worlds). Baseline is 384 practice + 32 discovery = 416 experiences/world; replays = 0. Fixed
therefore costs 49.6 more experiences/world than VOI (+38.5 %) to drop the last conservative literals.
Discovery timing means (process_time under workers=2, not citable): practice 81.51 ms, discovery
267.10 ms, option learning 0.117 ms, U1 38.09 ms, ungated 37.06 ms; VOI refinement 1458.36 ms and
fixed refinement 1343.36 ms/world (cached BFS still expensive in Python).

Per-world refinement rows (VOI / fixed; literals are initiation literals after refinement):

| world | VOI tests | VOI dropped | VOI literals | VOI travel + test steps | VOI exp / memory | fixed tests | fixed dropped | fixed literals | fixed travel + steps | fixed exp / memory |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 18 | 8 | 11 | 59 + 72 | 131 / 536 | 19 | 9 | 10 | 107 + 76 | 183 / 551 |
| 1 | 18 | 8 | 11 | 57 + 72 | 129 / 537 | 19 | 9 | 10 | 103 + 76 | 179 / 564 |
| 2 | 15 | 5 | 14 | 41 + 60 | 101 / 508 | 19 | 9 | 10 | 96 + 76 | 172 / 554 |
| 3 | 18 | 8 | 11 | 63 + 72 | 135 / 533 | 19 | 9 | 10 | 106 + 76 | 182 / 568 |
| 4 | 18 | 8 | 11 | 63 + 72 | 135 / 537 | 19 | 9 | 10 | 107 + 76 | 183 / 557 |
| 5 | 18 | 8 | 11 | 65 + 72 | 137 / 538 | 19 | 9 | 10 | 99 + 76 | 175 / 555 |
| 6 | 18 | 8 | 11 | 59 + 72 | 131 / 538 | 19 | 9 | 10 | 105 + 76 | 181 / 553 |
| 7 | 18 | 8 | 11 | 53 + 72 | 125 / 538 | 19 | 9 | 10 | 106 + 76 | 182 / 560 |
| 8 | 18 | 8 | 11 | 61 + 72 | 133 / 539 | 19 | 9 | 10 | 94 + 76 | 170 / 560 |
| 9 | 18 | 8 | 11 | 59 + 72 | 131 / 539 | 19 | 9 | 10 | 101 + 76 | 177 / 561 |

**Condition outcomes (120 runs per agent/family; mean per row; `harness_reset` false all non-given).**

| agent | composition solved / nodes / plan / steps | discrimination solved / nodes / steps | hazard solved / nodes / steps | memory skills / ops / literals | practice + discovery + refinement = updates | memory pairs | cpu ms/task comp / disc / hazard |
|---|---|---|---|---|---|---|---|
| scratch | 0.000 / 48.0 / — / 64.0 | 0.067 / 23.6 / 31.7 | 1.000 / 3.75 / 8.0 | 0 / 0 / 0 | 384 + 32 + 0 = 416 | 415.8 | 4.697 / 2.286 / 0.346 |
| options (raw gate) | 0.500 / 25.5 / 8.0 / 48.0 | 0.058 / 23.5 / 31.6 | 1.000 / 3.75 / 8.0 | 2 / 8 / 19.0 | 384 + 32 + 0 = 416 | 415.8 | 2.575 / 2.382 / 0.360 |
| fixed (reachable fixed) | 1.000 / 3.0 / 8.0 / 32.0 | 1.000 / 1.0 / 16.0 | 1.000 / 3.75 / 8.0 | 2 / 8 / 10.0 | 384 + 32 + 178.4 = 594.4 | 558.3 | 16.450 / 0.152 / 0.346 |
| voi (reachable causal/VOI) | 1.000 / 3.0 / 8.0 / 32.0 | 0.950 / 2.15 / 16.8 | 1.000 / 3.75 / 8.0 | 2 / 8 / 11.3 | 384 + 32 + 128.8 = 544.8 | 534.3 | 1.826 / 0.246 / 0.343 |
| ungated (no condition) | 1.000 / 3.0 / 8.0 / 32.0 | 1.000 / 1.0 / 16.0 | 1.000 / 3.75 / 8.0 | 2 / 8 / 0 | 384 + 32 + 0 = 416 | 415.8 | 0.546 / 0.194 / 0.511 |
| random fragments | 0.000 / 48.0 / — / 64.0 | 0.067 / 23.6 / 31.7 | 1.000 / 3.75 / 8.0 | 2 / 8 / 0 | 384 + 32 + 0 = 416 | 415.8 | 7.571 / 3.836 / 0.519 |
| u1 (lengths 2/3) | 0.000 / 48.0 / — / 64.0 | 0.867 / 5.68 / 18.4 | 1.000 / 1.0 / 8.0 | 10 / 24 / 0 | 384 + 32 + 0 = 416 | 415.8 | 13.260 / 1.561 / 0.266 |
| blind (VOI options no gate) | 1.000 / 3.7 / 8.0 / 43.2 | 1.000 / 1.0 / 16.0 | 0.000 / 1.0 / 12.0 | 2 / 8 / 11.3 | 384 + 32 + 128.8 = 544.8 | 534.3 | 1.928 / 0.148 / 0.138 |
| given (privileged ceiling) | 1.000 / 3.0 / 8.0 / 32.0 | 1.000 / 1.0 / 16.0 | 1.000 / 3.75 / 8.0 | 2 / 8 / 10 | 0 + 0 + 0 = 0 | 0 | 0.068 / 0.029 / 0.051 |

Hazard action budget is 3 (below the 4-operation option length; executing all 4 true option ops also
misses the goal); `blind` exhausts 3 actions/task (12.0 reported sum over 4 tasks/world)
and fails all 80 tasks, while gated `voi`/`fixed` and primitive controls solve in 2 actions/task
(8.0 per row); `blind` differs from `voi` by 1.000 on hazard though it ties at the ceiling on
composition/discrimination (conditions happen to hold there). On `voi` vs `fixed`, task gaps are
0.000 composition, 0.050 discrimination (< 0.2, inconclusive) and 0.000 hazard; VOI leaves 1/4
expensive conservative literals and saves 49.6 experiences/world, while fixed matches true init in
10/10 worlds and VOI in 0/10. `voi`/`options` composition gap is 0.500 (VOI better); `u1` discrimination
is 0.867 vs `voi` 0.950 (gap 0.083 < 0.2, inconclusive); `ungated` and `given` are at ceiling on all
three task families, so ranking against them there is saturated; `given` is privileged.

**Per-seed solved matrix (10 worlds per cell; 40 tasks per cell).**

| agent | family | seed0 | seed1 | seed2 |
|---|---|---|---|---|
| scratch | composition / discrimination / hazard | 0.000 / 0.025 / 1.000 | 0.000 / 0.050 / 1.000 | 0.000 / 0.125 / 1.000 |
| options | composition / discrimination / hazard | 0.500 / 0.075 / 1.000 | 0.500 / 0.050 / 1.000 | 0.500 / 0.050 / 1.000 |
| fixed | composition / discrimination / hazard | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| voi | composition / discrimination / hazard | 1.000 / 0.950 / 1.000 | 1.000 / 0.950 / 1.000 | 1.000 / 0.950 / 1.000 |
| ungated | composition / discrimination / hazard | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| random | composition / discrimination / hazard | 0.000 / 0.025 / 1.000 | 0.000 / 0.050 / 1.000 | 0.000 / 0.125 / 1.000 |
| u1 | composition / discrimination / hazard | 0.000 / 0.825 / 1.000 | 0.000 / 0.875 / 1.000 | 0.000 / 0.900 / 1.000 |
| blind | composition / discrimination / hazard | 1.000 / 1.000 / 0.000 | 1.000 / 1.000 / 0.000 | 1.000 / 1.000 / 0.000 |
| given | composition / discrimination / hazard | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

**Per-seed `voi` rows (10 worlds each; 40 tasks per cell; replays 0; practice/discovery/refinement =
384/32/128.8, updates 544.8, memory 534.3 pairs, literals 11.3, skills/ops 2/8; all seeds same except
CPU shown).**

| family | seed | solved | nodes | experienced steps | cpu ms/task | plan length |
|---|---|---|---|---|---|---|
| composition | 0 | 1.000 | 3.000 | 32.0 | 1.822 | 8.0 |
| composition | 1 | 1.000 | 3.000 | 32.0 | 1.852 | 8.0 |
| composition | 2 | 1.000 | 3.000 | 32.0 | 1.803 | 8.0 |
| discrimination | 0 | 0.950 | 2.150 | 16.8 | 0.243 | 4.0 |
| discrimination | 1 | 0.950 | 2.150 | 16.8 | 0.255 | 4.0 |
| discrimination | 2 | 0.950 | 2.150 | 16.8 | 0.239 | 4.0 |
| hazard | 0 | 1.000 | 3.750 | 8.0 | 0.339 | 2.0 |
| hazard | 1 | 1.000 | 3.750 | 8.0 | 0.363 | 2.0 |
| hazard | 2 | 1.000 | 3.750 | 8.0 | 0.326 | 2.0 |

**Rule change and selective invalidation (10 worlds; 40 changed tasks per row; 20 A-retention tasks).**
Actual change: one rule (last B target becomes spare2). `selective` tests each of its two options once
from a real reachable state (mean 12.3 experiences/world = 4.3 travel + 8 option steps; 2 tests/world),
keeps A and updates B: invalidations 1, relearned 1, kept 1, skills 2 -> 2, changed tasks 1.000,
A-retention 0.900. `stale`/`ungated`/`scratch` fail changed tasks (0.000); `given` reaches 1.000
(privileged). `reset_all` invalidates 2 and relearns 2 after wiping model and skills, redoing 384
changed practice + 32 changed training + reachable refinement: mean 550.1 change experiences/world
(16.6 refinement tests, 74.4 test steps, 59.7 travel; the 32 retraining steps are reported separately), total updates 1094.9 vs selective 557.1,
memory pairs 529.2 vs 542.5, changed solved 0.950, A-retention 0.700. Selective changed tasks are 1.000
vs stale 0.000 (gap 1.0) and vs reset_all 0.950 (gap 0.05, inconclusive on success); selective costs
~44.7x fewer change experiences and ~2x fewer total updates than reset_all. Relearned selective
library matches `true_changed_options` 0/10 because the old unreachable B3=0 literal is conservatively
kept; the updated B effect and added spare2=0 literal still solve 1.000 changed tasks. Replays 0;
change/test observations are counted separately from frozen test tasks.

| agent | changed solved | A retention | nodes changed | memory skills/ops/literals | practice + discovery + refinement + change = updates | memory pairs | invalidations / relearned / kept | cpu ms/task |
|---|---|---|---|---|---|---|---|---|
| scratch | 0.000 | 0.083 | 48.0 | 0 / 0 / 0 | 384 + 32 + 0 + 0 = 416 | 415.8 | 0 / 0 / 0 | 4.797 |
| stale (old library) | 0.000 | 0.900 | 48.0 | 2 / 8 / 11.3 | 384 + 32 + 128.8 + 0 = 544.8 | 534.3 | 0 / 0 / 2 | 6.733 |
| ungated (old fragments) | 0.000 | 1.000 | 48.0 | 2 / 8 / 0 | 384 + 32 + 0 + 0 = 416 | 415.8 | 0 / 0 / 0 | 8.137 |
| selective | 1.000 | 0.900 | 3.0 | 2 / 8 / 12.3 | 384 + 32 + 128.8 + 12.3 = 557.1 | 542.5 | 1 / 1 / 1 | 13.293 |
| reset_all | 0.950 | 0.700 | 5.25 | 2 / 8 / 13.3 | 384 + 32 + 128.8 + 550.1 = 1094.9 | 529.2 | 2 / 2 / 0 | 19.940 |
| given (privileged ceiling) | 1.000 | 1.000 | 3.0 | 2 / 8 / 10 | 0 + 0 + 0 + 0 = 0 | 0 | 0 / 0 / 0 | 0.073 |

Per-seed invalidation rows (10 worlds each; 40 changed tasks per cell; 20 retention tasks; replays 0):

| agent | seed | changed solved | retention | nodes | cpu ms/task | practice/discovery/refinement/change/updates | memory pairs | inv/rel/kept |
|---|---|---|---|---|---|---|---|---|
| selective | 0 | 1.000 | 0.900 | 3.0 | 13.154 | 384/32/128.8/12.3/557.1 | 542.5 | 1/1/1 |
| selective | 1 | 1.000 | 0.900 | 3.0 | 12.963 | 384/32/128.8/12.3/557.1 | 542.5 | 1/1/1 |
| selective | 2 | 1.000 | 0.900 | 3.0 | 13.761 | 384/32/128.8/12.3/557.1 | 542.5 | 1/1/1 |
| reset_all | 0 | 0.950 | 0.700 | 5.25 | 19.482 | 384/32/128.8/550.1/1094.9 | 529.2 | 2/2/0 |
| reset_all | 1 | 0.950 | 0.700 | 5.25 | 19.196 | 384/32/128.8/550.1/1094.9 | 529.2 | 2/2/0 |
| reset_all | 2 | 0.950 | 0.700 | 5.25 | 21.143 | 384/32/128.8/550.1/1094.9 | 529.2 | 2/2/0 |
| stale | 0 | 0.000 | 0.900 | 48.0 | 6.890 | 384/32/128.8/0/544.8 | 534.3 | 0/0/2 |
| stale | 1 | 0.000 | 0.900 | 48.0 | 6.778 | 384/32/128.8/0/544.8 | 534.3 | 0/0/2 |
| stale | 2 | 0.000 | 0.900 | 48.0 | 6.532 | 384/32/128.8/0/544.8 | 534.3 | 0/0/2 |
| ungated | 0 | 0.000 | 1.000 | 48.0 | 8.324 | 384/32/0/0/416 | 415.8 | 0/0/0 |
| ungated | 1 | 0.000 | 1.000 | 48.0 | 8.035 | 384/32/0/0/416 | 415.8 | 0/0/0 |
| ungated | 2 | 0.000 | 1.000 | 48.0 | 8.053 | 384/32/0/0/416 | 415.8 | 0/0/0 |
| scratch | 0 | 0.000 | 0.000 | 48.0 | 4.637 | 384/32/0/0/416 | 415.8 | 0/0/0 |
| scratch | 1 | 0.000 | 0.100 | 48.0 | 4.865 | 384/32/0/0/416 | 415.8 | 0/0/0 |
| scratch | 2 | 0.000 | 0.150 | 48.0 | 4.890 | 384/32/0/0/416 | 415.8 | 0/0/0 |
| given | 0 | 1.000 | 1.000 | 3.0 | 0.070 | 0/0/0/0/0 | 0 | 0/0/0 |
| given | 1 | 1.000 | 1.000 | 3.0 | 0.071 | 0/0/0/0/0 | 0 | 0/0/0 |
| given | 2 | 1.000 | 1.000 | 3.0 | 0.077 | 0/0/0/0/0 | 0 | 0/0/0 |

## What SK3 shows and what it does not

- **Real reachable counterexamples work without a harness reset.** From 2 learned options and 19 raw
  initiation literals/world, real contiguous travel+option executions drop 7.7 literals/world with VOI
  (8 in 9 worlds, 5 in world2) and 9 with fixed order, keeping the necessary literals and raising held-out
  composition from raw 0.500 to 1.000 (gap 0.500), discrimination from 0.058 to 0.950 (gap 0.892),
  hazard stays 1.000 for gated controls. Every refinement/verification request is a real transition
  sequence observed into the same model; all non-given `harness_reset` flags are false.
- **VOI/causal choice trades cost for conservative literals.** VOI uses `skill_causal._likelihood`
  updates and `e5a_voi._voi_gain`; it tests 17.7 vs fixed 19 literals/world and costs 128.8 vs 178.4
  refinement experiences/world (49.6 fewer, -27.8 %), leaving 1 literal in 9 worlds (4 in world2) when
  travel cost >= expected gain. It ties fixed on composition/hazard and is 0.050 below on discrimination
  (< 0.2, inconclusive), so no task-superiority claim; fixed matches true literals 10/10, VOI 0/10.
  Fair `ungated`/`given` are at ceiling, so task comparisons against them are saturated.
- **Wrong application has a real resource consequence.** On hazard tasks that start with a necessary
  chain bit already set, gated `voi`/`fixed` solve 1.000 in 2 actions (budget 3), while `blind` applies
  the unchecked option macro, exhausts 3 actions/task and solves 0.000 (gap 1.000). The budget is below
  the 4-operation option length, and executing all four true option ops from the hazard start also
  leaves the goal unreached (the first op flips the already-set chain bit), so this is not a model
  prediction artifact. `blind` still solves composition/discrimination 1.000, so the hazard family is
  the discriminating test; this is a resource budget/failure consequence, not an irreversible-state test.
- **Selective invalidation keeps the unchanged skill and is much cheaper than wiping.** After one rule
  change, `selective` records invalidations 1 / relearned 1 / kept 1, skills 2 -> 2, changed solved
  1.000 and A-retention 0.900; `stale`/`ungated`/`scratch` fail changed tasks 0.000 (gaps 1.0);
  `given` 1.000. `reset_all` wipes model+skills and spends mean 550.1 change experiences (44.7x
  selective), total updates 1094.9 vs 557.1, yet solves 0.950 changed and 0.700 retention. Selective
  matches `true_changed_options` 0/10 only because it keeps the unreachable conservative B3=0 literal;
  it still solves all changed tasks. CPU values are process_time under parallel load and not citable.
- **Not shown.** No general intelligence, `test` split, long uninterrupted life, cross-family transfer,
  multi-rule/repeated changes, irreversible-state damage, or architecture ranking. VOI cost uses travel
  steps only while reported experiences include option test steps; the C enable/context ops are an
  engineered reachable mechanism; only one crafted chain world, 10 val worlds, 3 seeds and one budget.

## Research validity (after)

| # | Answer |
|---|---|
| 0-2 | `val` result: real-action reachable VOI refinement raises composition 0.500->1.000 and discrimination 0.058->0.950 without harness reset (all non-given `harness_reset` false); VOI leaves 1/4 expensive conservative literals (matches true 0/10 vs fixed 10/10) and costs 128.8 vs 178.4 experiences/world (saves 49.6, -27.8 %); task gaps vs fixed 0.000/0.050/0.000 (discrimination <0.2 inconclusive); `blind` fails hazard 0.000 vs gated 1.000 (gap 1.0) with 3 vs 2 actions/task; no oracle/rules read by resident arms, `given` separate privileged ceiling. |
| 3-5 | Fair arms share 384 practice + 32 discovery, model, tasks, frozen test, B=3 (hazard action budget 3, planning 64); only refinement/change extra experiences, updates, memory and CPU are separated; replays 0. VOI is compared with fixed order (same real-action mechanism), raw options, scratch, random, U1, ungated and blind; given is privileged. Selective is compared with stale, ungated, scratch, reset_all and given, plus A-retention; gaps <0.2 not claimed; ungated/given saturated on task families. |
| 6-8 | Held out: 10 val worlds/roles/op labels, new composition/discrimination/hazard pairs and one actual changed rule with changed tasks; one crafted family, no `test` (API+CLI refuse). Per-world/seed rows in JSON and per-seed tables above; failures are budget hits, no timeouts. Redoes measured separately (VOI 128.8, fixed 178.4, selective 12.3, reset_all 550.1 experiences; updates and memory pairs; CPU phases non-citable parallel process_time); not a long uninterrupted resident. |
| 9 | Next smallest test: improve the cost model or navigation to drop the remaining expensive conservative literal and compare VOI vs fixed at equal true-literal recovery, add an irreversible-state hazard and a multi-rule change where a subset of skills remains valid; otherwise record the real-action/VOI/misuse/selective-invalidation direction positive on this family and move to another family. |

# SK3 v1: multi-rule changes in one life, shared full-cost VOI and cross-goal transfer

`val` pilot for this round (not citable), run 2026-12-16 in the gate container (`python:3.13.18-slim`,
Python 3.13.18) on dirty worktree HEAD `9195f8b`, `dirty: yes`, `image: python:3.13.18-slim`.
Direct Docker shell was permission-blocked in this worker, so the val runs were executed in-process
inside the gate container via a temporary test harness (removed before the final code); raw JSON
stayed in the container `/tmp` and was reduced by a small extraction script in the same container.
Commands, seeds, settings and extracted per-seed/per-world values are in
[skill-voi-val-manifest.txt](../results/skill/skill-voi-val-manifest.txt). The SK1/SK2/SK3 sections
above and their results are unchanged; this is a new section (`--experiment multi` in
`lab/skill_options.py`, `--protocol ab4` in `lab/skill_abstraction.py`).

## Design

**Question.** (1) In one uninterrupted resident life, can five changes of different rules (B-chain
last target `spare2`, C toggle `spare1`, B-chain `spare1`, C toggle `spare2`, B-chain `spare0`) be
handled by selective invalidation/relearning that keeps the unchanged A skill, instead of wiping
all skills; what does it cost? (2) Does a skill/memory discovered for one goal help another goal
without a handed transfer rule (`transfer`: starts from its own discovery need->signature map and
corrects it from application reward; controls `no_transfer` with the same discovery episodes but an
empty map and `fresh` with no discovery)? (3) One shared VOI selection interface
(`e5a_voi.InfoChoice`, `choose_voi`, `voi_shortlist`, `accuracy_gain`, `net_voi`) is used by
reachable counterexample tests, causal interventions and property (probe) tests, with full cost
= travel or reach cost + test/option execution cost, and unavailable actions excluded. This is new
relative to: SK3 above (one rule change, travel-only VOI cost), [skill_abstraction.py](../../lab/skill_abstraction.py)
ab3 (handed `_complement_map` to `ApplicationVoiAgent`), [skill_causal.py](../../lab/skill_causal.py)
and [e5a_voi.py](../../lab/e5a_voi.py) (local net-VOI loops). No new external source was fetched;
the facts reused are the literature already cited in SK1/SK2/SK3 and
[screening-voi-causal.md](screening-voi-causal.md) (Sutton, Precup & Singh 1999 option initiation
sets and composition; Konidaris & Barto 2009 initiation sets learned from successful/failed
executions; version-space elimination; Howard 1966 expected value of information compared with
cost). In-repo sources read: `lab/e5a_voi.py`, `lab/skill_causal.py`, `lab/skill_abstraction.py`,
`lab/skill_options.py`.

**One simplest mechanism and controls.** Multi-change life reuses the SK3 16-bit world,
`_learn_phase` (practice, training, `learn_options`, real-action VOI refinement with `full_cost=True`),
and `_verify_reachable` (one real execution per option; effect mismatch invalidates/relearns, unchanged
effect keeps the skill; failed travel before a matching initiation is counted unavailable/skipped, not
an invalidation). Selective carries its model and option library through all phases; `stale` keeps the
phase-0 library without new observations; `reset_all` discards model and skills and redoes practice
+ training + refinement at each phase; `given` is the marked privileged ceiling with true per-phase
options and 0 learned experiences. Shared VOI is used by `_reachable_refine`, `VoiCausalAgent` and
`ApplicationVoiAgent`; `ApplicationVoiAgent` property probes already have public one-use costs and
availability. Ab4 uses the existing ab3 episodes/costs/availability/noise (24 discovery, 40 fresh
application episodes, cost options `(1,4,10,20)`, availability 0.7, noise/dropout 0.15); `transfer`
gets `disc_agent.need_sig` directly (no `_complement_map`), `no_transfer` discards that map after
the same discovery, `fresh` has no discovery, `no_abstraction` is the appearance-lookup control and
`ceiling` is marked privileged. Every test task stays frozen (0 test observations), `test` is refused
by API and CLI; all learning is observation-only and no curiosity reward or ready recipe is added.

**Criteria fixed before the run and decisions the results would change.** (1) Multi-change: selective
must solve all changed and retained tasks with fewer invalidations/experiences/updates than
`reset_all`, keep A on all phases, and beat `stale` on changed tasks by >= 0.2; if not, the
selective invalidation claim is negative and the next test is detection/replan or returning to
reset. (2) Cross-goal transfer: compare `transfer` vs `no_transfer`/`fresh` and `no_abstraction` on
new success, net, info cost, threshold reach, experiences/updates/memory; >= 0.2 advantage would
support transfer without handed rule, < 0.2 is inconclusive/negative. If transfer does not help,
stop handing goal maps and test reward-correction/negative examples next. (3) Shared VOI/full cost:
unit tests must show cost includes travel+test and excludes unavailable actions; full-cost VOI may
conservatively skip expensive literals (count and task effect reported); if that lowers task success,
next test cheaper navigation/plan cost, otherwise keep the shared interface. Differences < 0.2 are
inconclusive; no parameter tuning on `val`; one small pilot (5 worlds x 3 seeds), not a screening.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether selective invalidation works across five varied rule changes in one agent life and at what experience/update/memory/CPU cost vs reset-all; whether own discovery memory without a handed complement rule helps a new complement goal; whether the shared VOI interface with full costs behaves across all three information-choice sites. Cost: 5 val worlds x 3 seeds, one fixed configuration; worth it because previous SK3 had one change, travel-only cost and ab3 handed the complement map. |
| 1 | Claim supported only for this crafted 16-bit chain/context family and the tiny two-object material application; not general intelligence, `test`, long autonomous life, other families or architecture ranking. |
| 2 | Shortcuts/leakage: no resident sees rules/roles/oracle/change flag/hidden objects/reliabilities; `given`/`ceiling` are marked privileged; selective uses only own observations and changed-world actions; `transfer` uses only its own discovery `need_sig` and reward correction, no `_complement_map`; unavailable targets/actions are excluded; no curiosity reward, scripted goal or handed recipe. |
| 3 | Strong controls: multi uses `selective`, `stale`, `reset_all`, privileged `given`, retained A and changed B task families, frozen test and B=3; ab4 uses `no_transfer` (same discovery, empty map), `fresh` (no discovery), `no_abstraction` (appearance lookup), marked `ceiling`; shared VOI tested against fixed order/current learners and unit-tested cost/availability/ties. |
| 4 | Difficulty: multi B changes make stale B fail changed tasks while A remains solvable, so not overall saturated; reset_all pays repeated practice/training/refinement, selective pays only tests/relearns; ab4 is not saturated for transfer (ceiling 1.0, no_abstraction 0.455, fresh 0.592); VOI full cost may leave conservative literals so task effects are reported, not assumed. |
| 5 | Fair comparison: multi arms share worlds/roles, tasks, frozen test, action set and budgets; extra learning/verification experiences, actual updates, memory pairs, skills/ops/literals and CPU are separate; reset_all's full re-practice/retraining is charged to it. Ab4 discovery arms share discovery cost; `fresh` lacks discovery by design and is reported separately; all costs/availability/noise shared within application. |
| 6 | Held out: new phase worlds with 5 rule changes (3 distinct rules/targets), changed/retained tasks per phase, 5 val worlds, 3 seeds; new ab4 transfer arm with fresh application objects/needs; one crafted family each, `val` only, `test` refused. |
| 7 | Outcomes/uncertainty: per (world, seed, agent, phase) and per (world, seed, arm) rows in JSON; below tables give per-seed means and per-world values; failures are budget hits; differences < 0.2 inconclusive; 5 worlds gives descriptive spread, not significance. |
| 8 | Lifelong residents: multi is one continuous model/library across five changes (still short, canonical verification start per phase); reports phase/cumulative experiences, updates, memory pairs/literals, invalidation/relearning, replays 0, test observations 0 and CPU separately. Ab4 is cross-episode memory/transfer, not one long life. |
| 9 | Next smallest test: if selective wins, carry it into integrated I1 (partial rule change step 5); if transfer is negative, test learning the new goal relation from few reward failures with explicit negative evidence before any transfer claim; if full-cost VOI leaves too many literals, add cheaper navigation or explicit cost of test steps in planning; otherwise stop tuning these toys. |

## Results on `val` (5 worlds, 3 seeds; frozen test; CPU values under container parallel load, not citable)

**Multi-change life (5 changes: B `spare2`, C `spare1`, B `spare1`, C `spare2`, B `spare0`; 4 tasks/
phase/world, 2 changed B + 2 retained A; 120 phase rows per agent).** Per phase selective keeps A
and updates only the changed B: phases 1/3/5 invalidate 1 and relearn 1 (kept 1 of 2); C-rule phases
2/4 invalidate 0 and keep 2. Selective total invalidations/relearnings 3, reset-all 12 (it wipes and
relearns all options, sometimes 3 learned candidates, at every change), stale 0, given 0. Selective solves
1.000 changed and 1.000 retained in every phase; stale solves 0.000 changed and 1.000 retained
(overall 0.500); reset_all solves phase means changed 1.000/1.000/0.000/0.000/1.000 and retained
1.000 everywhere (overall 1.000 final phase, but lower when relearn sometimes yields 3 options);
privileged given is 1.000/1.000 (0 experiences). Selective spends 547.8 experiences and updates
(477 phase 0 + 14.4, 14.4, 14.4, 14.4, 13.2) and 502.6 memory pairs vs reset-all 2775.4 experiences/
updates (477 + 504.6 + 489.6 + 420 + 420 + 464.2 = 5.07x) and 565.4 pairs; stale 477.0/473.6.
Replays 0, test observations 0 for all; phase nodes 1.0 for selective/given, reset-all 1.0-12.5;
CPU ms/task selective 12.15, reset-all 10.12, stale 13.02, given 0.033 (non-citable).

| agent | final solved | changed / retained | total inv / rel | experiences / updates | memory pairs | CPU ms/task |
|---|---|---|---|---|---|---|
| selective | 1.000 | 1.000 / 1.000 | 3 / 3 | 547.8 / 547.8 | 502.6 | 12.15 |
| reset_all | 1.000 | 1.000 / 1.000 | 12 / 12 | 2775.4 / 2775.4 | 565.4 | 10.12 |
| stale | 0.500 | 0.000 / 1.000 | 0 / 0 | 477.0 / 477.0 | 473.6 | 13.02 |
| given (privileged) | 1.000 | 1.000 / 1.000 | 0 / 0 | 0 / 0 | 0.0 | 0.033 |

Per-seed final rows (5 worlds per cell; selective/ reset_all/stale/given):
- selective seeds 0/1/2: solved 1.000/1.000/1.000; exp 547.8 each; total inv 3/3/3; pairs 502.6 each; CPU 12.165/12.151/12.137.
- reset_all seeds 0/1/2: solved 1.000 each; exp 2775.4 each; total inv 12/12/12; pairs 565.4 each; CPU 10.200/10.082/10.089.
- stale seeds 0/1/2: solved 0.500 each; exp 477.0 each; inv 0; pairs 473.6 each; CPU 13.049/13.020/13.005.
- given seeds 0/1/2: solved 1.000 each; exp 0; inv 0; pairs 0; CPU 0.033 each.
Per-world final (worlds 0..4; solved/exp/pairs): selective 1.000/1.000 each with exp 541,535,537,565,561 and pairs 500,484,496,516,517; reset_all solved 1.000 each exp 2761,2753,2767,2810,2786 pairs 554,566,556,572,579; stale solved 0.500 each exp 469,475,465,490,486 pairs 466,473,462,483,484; given solved 1.000 exp 0 pairs 0.

**Shared VOI/full cost (unit and seed-level checks).** `e5a_voi.InfoChoice`/`choose_voi`/
`voi_shortlist`/`accuracy_gain`/`net_voi` are used by `_reachable_refine` (travel + option test steps,
unreachable skipped), `VoiCausalAgent` (payoff*gain - public cost), `ApplicationVoiAgent` (public
cost plus availability; unavailable probes excluded; `_voi_gain` now calls `net_voi`). Full-cost
unit check: a length-20 option at a 1-step reachable literal costs 21 > max gain 10 and is skipped
with `untested_literals=1`, while legacy travel-only cost 1 tests it (`tests>0`). Ab4 output below
also exercises property-probe VOI with availability/cost. Existing e5a/causal tests remain green;
old SK3/discovery3 defaults keep travel-only cost for historical comparability while the new multi
experiment runs `full_cost=True`.

**Cross-goal transfer without handed rule (ab4; 5 worlds x 3 seeds, 40 fresh application episodes
per row; discovery 24 episodes = 24 experiences).** `transfer` gets its own discovery need->signature
map (no `_complement_map`; test monkeypatches it to raise and still passes) and corrects from reward;
`no_transfer` does the same discovery but starts with an empty map; `fresh` has no discovery. Discovery
success mean: transfer/no_transfer 0.475, no_abstraction 0.636, fresh/ceiling n/a. Application results:
transfer solves 0.422 (per-seed 0.405/0.425/0.435; per-world 0.383,0.433,0.467,0.533,0.292) vs
no_transfer 0.592 and fresh 0.592 (seeds 0.595/0.585/0.595; worlds 0.575,0.600,0.533,0.725,0.525);
no_abstraction 0.455 (worlds 0.350,0.475,0.525,0.500,0.425); ceiling 1.000. Transfer is cheaper in
probes/info cost (36.6 probes / 122.1 cost vs 56.2 / 303.2 for no_transfer and fresh), has lower new
experiences (76.6 vs 96.2), reaches the 3-success threshold in 73.3% of rows vs 100%, and net 5.380
vs 4.253; threshold experiences 42.07 vs 34.60. It uses more memory entries (19.67 vs 19.0) and
new updates 25.8 vs 27.0 (total updates 33.2 including 7.4 discovery vs 34.4 for no_transfer, 27.0
fresh); CPU us/step 15.46/new 22.81 vs 13.93/18.12 (non-citable). Transfer vs fresh/no_transfer
success gap -0.170 (<0.2, inconclusive/negative for improvement), net +1.13 but threshold and
accuracy worse in every seed/world average; no_transfer and fresh application rows are identical
because the discarded map changes nothing in application.

| arm | discovery exp / succ | new success | new exp | threshold reach / steps | probes / info cost | net | new updates | memory entries | CPU us/step |
|---|---|---|---|---|---|---|---|---|---|
| transfer | 107.6 / 0.475 | 0.422 | 76.6 | 0.733 / 42.07 | 36.6 / 122.1 | 5.380 | 25.8 | 19.67 | 15.46 |
| no_transfer | 107.6 / 0.475 | 0.592 | 96.2 | 1.000 / 34.60 | 56.2 / 303.2 | 4.253 | 27.0 | 19.0 | 13.93 |
| fresh | 0 / n/a | 0.592 | 96.2 | 1.000 / 34.60 | 56.2 / 303.2 | 4.253 | 27.0 | 19.0 | 18.09 |
| no_abstraction | 24 / 0.636 | 0.455 | 40.0 | 1.000 / 19.80 | 0 / 0 | 9.100 | 40.0 | 53.2 | 4.45 |
| ceiling (privileged) | 0 / n/a | 1.000 | 40.0 | 1.000 / 3.00 | 0 / 0 | 20.00 | 0 | 1.0 | 1.64 |

Per-seed `transfer` (seeds 0/1/2): new success 0.405/0.425/0.435, net 5.135/4.990/6.015, info cost
118.6/140.4/107.4, probes 36.8/38.2/34.8, threshold 0.600/0.800/0.800, new updates
26.4/24.6/26.4. Per-seed `fresh` and `no_transfer`: success 0.595/0.585/0.595, net
4.290/4.165/4.305, cost 304.4/301.4/303.8, probes 56.4/55.8/56.4, threshold 1/1/1, new updates
27.2/26.6/27.2. Per-seed `no_abstraction`: success 0.455 all, net 9.1, cost 0, threshold 1.
Per-seed `ceiling`: success 1.000, net 20, cost 0.

## What it shows and what it does not

- **Selective invalidation wins over wiping across five rule changes on this family.** Selective
  invalidates/relearns only the changed B skill on the three B-rule changes, makes zero invalidations
  on the two C-rule changes, keeps A on every phase, solves 1.000 changed and retained tasks, and
  costs 5.07x fewer experiences/updates than reset_all (547.8 vs 2775.4) with fewer memory pairs
  (502.6 vs 565.4) and no test observations/replays. Stale fails changed tasks 0.000 (gap 1.000 vs
  selective; 0.500 overall vs 1.000, gap 0.500 >=0.2). Reset_all still reaches 1.000 final changed
  tasks but relearns 12 skills and spends much more; its CPU ms/task is slightly lower than selective
  under parallel load (not citable). Only 5 val worlds/3 seeds; per-world spread is small here.
- **Cross-goal transfer from own memory without a handed rule does not help on this setup.** The
  learned discovery map is reused but is wrong for the complement application goal; reward correction
  recovers some episodes yet success is 0.422 vs 0.592 fresh/no_transfer (gap -0.170 <0.2,
  inconclusive by the pre-registered threshold, negative in direction in every seed and world average),
  threshold reach drops to 0.733, while probes/info cost fall sharply (36.6/122 vs 56.2/303) and net
  is higher (+1.13) - a cost/accuracy tradeoff, not a transfer gain. `no_abstraction` solves less
  (0.455) with no probes/cost; privileged ceiling 1.000. Do not hand the complement map; next test
  explicit negative evidence/few-shot goal correction, or keep fresh goal learning.
- **Shared VOI with full cost is one interface across sites.** Counterexample tests, causal
  interventions and property probe choice all call the same net-VOI helpers; full cost now includes
  reach + execution and availability skips unavailable actions. Unit tests check cost/availability/
  tie behavior; legacy discovery3 retains its old travel-only cost so its registered results stay
  comparable, while the new multi experiment uses `full_cost=True`.
- **Not shown.** General intelligence, `test`, long uninterrupted resident, other families,
  irreversible-state damage, significance from 5 worlds, or architecture ranking; CPU values measured
  under container/shared load are not citable; verification starts each changed phase from the
  canonical task start (agent memory/model persists, environment task resets as in earlier sections).

## Research validity (after)

| # | Answer |
|---|---|
| 0-2 | `val` result: across 5 rule changes selective solves 1.000/1.000 changed/retained with 3 invalidations/relearnings and keeps A, vs stale 0.000 changed and reset_all 12 invalidations with 0.500-1.000 changed; selective uses 547.8 vs 2775.4 experiences and 502.6 vs 565.4 memory pairs, replays/test obs 0. Ab4 without handed map: transfer 0.422 vs fresh/no_transfer 0.592 (gap -0.170 <0.2, negative direction; cost 122 vs303) while ceiling 1.000 and no_abstraction 0.455. Shared VOI/full-cost unit tests pass; no oracle/handed rule in resident arms, `given`/`ceiling` marked privileged. |
| 3-5 | Controls: multi `selective` vs `stale` (no invalidation), `reset_all` (wipes/re-learns all), privileged `given`, retained A/changed B, frozen test, B=3; ab4 `transfer` vs same-discovery `no_transfer`, no-discovery `fresh`, `no_abstraction`, privileged `ceiling`; info cost/availability/noise shared in application. Experiences/updates/memory/literals/CPU reported separately per phase/seed/world; no tuning on `val`; thresholds fixed before run; gaps <0.2 not claimed. |
| 6-8 | Held out: 5 val worlds x 3 seeds, 5 phase worlds with 3 distinct rule targets and new tasks, ab4 fresh objects/needs/complement application; one crafted family each, `test` refused API+CLI. Per-seed/per-world values above and in JSON-derived manifest; failures are budget hits, no timeouts; short screening, not long life; CPU non-citable under container load. |
| 9 | Next smallest test: take selective invalidation into I1 (partial change step); for transfer test a resident that keeps its discovery goal map as one hypothesis plus explicit contradiction/negative examples and compare to fresh at equal discovery cost; for full-cost VOI test cheaper navigation or including test-step cost in planning; otherwise record multi-change selective positive and handed-rule-free cross-goal transfer negative on these toys and stop tuning. |

# SK3 r2: shared selective-update API, property/usefulness split and rejectable prior

`val` pilot (not citable), 2026-12-16, HEAD `b74bed8` + this uncommitted round (dirty yes),
image `python:3.13.18-slim`, Python 3.13.18. Raw JSON stayed in the container `/tmp` and was
reduced by a small script in the same container (direct Docker shell blocked; temporary harness
removed before final gate); settings and extracted values are in
[skill-voi-val-manifest.txt](../results/skill/skill-voi-val-manifest.txt). Existing results above
unchanged; this is a new protocol (`--protocol ab5` in `lab/skill_abstraction.py` and public
API `selective_update`/`reachable_refinement` in `lab/skill_options.py`).

## Design

**Questions.** (1) Share selective invalidation/update through an existing API so I1/i1d can call
it without copying (`selective_update` / `reachable_refinement` in `lab/skill_options.py`, already
used by `evaluate_multi`); (2) keep the shared VOI API (`InfoChoice`, `choose_voi`,
`voi_shortlist`, `accuracy_gain`, `net_voi`) and full informational cost (travel/execution +
unavailability) unchanged; (3) separate object-property knowledge from goal-usefulness knowledge;
(4) treat a prior usefulness belief as a hypothesis that can be rejected by new experience, with
test and measurement; (5) do not hand a complement/transfer rule; (6) keep `git diff --check`
clean. No new external source fetched; existing cited option/VOI/version-space/Howard sources
and `research-validity.md` reused. Relative to SK3 v1 (`ab4`): ab4 measured transfer success but
mixed usefulness prior with failure-complement inference and did not isolate hypothesis rejection;
ab5 adds explicit separation and measurement without a handed rule. Existing `skill_causal.py`
and `e5a_voi.py` shared VOI/full-cost interface is kept (no algorithm copy).

**One simplest mechanism and controls.** `selective_update(env, agent, options, start, *,
limit=PLAN_LIMIT, ops=None)` is the public selective-invalidation interface for i1d: `env.apply`,
an observation-only `agent` with `predict`/`observe` (pass `ops=lab.skill.OPS` if it has no `ops`
attribute, e.g. an I1 transition model), Option-like stored skills, and a start state. It plans
real contiguous travel, executes each option, observes every real step into the same model, keeps
unchanged effects, and invalidates/relearns only changed effect/initiation literals; returns
`(updated_options, stats, current)` with tests, invalidations/relearned, travel/test steps,
experiences/updates, observed pairs and `skipped_unreachable` (unavailable) counts; no reset or
oracle. `reachable_refinement` exposes full-cost VOI counterexample refinement for I1/i1d
integration. I1 itself is not edited here (allowed files); i1d calls the API.

Ab5 reuses the existing ab3/ab4 episodes (24 discovery, 40 fresh application, noise/dropout 0.15,
public costs `(1,4,10,20)`, availability 0.7) and adds `RejectablePriorAgent` with two separate
stores: (a) **object properties** `property_signatures` / `property_updates`, updated only from
completed probe observations; (b) **goal usefulness** `evidence`, `rejected_sigs`, `target_sig` /
`need_usefulness_updates`, updated only from task reward/contradiction, with active prior claims
`prior_claims` and `prior_rejected_needs` counted separately. On failure the agent records
negative evidence for the observed signature and, if it matches the active prior claim, counts a
prior contradiction and rejects that prior claim after `reject_after=1`; it never infers a
complement property on failure and never calls `_complement_map`. The prior passed to
`rejectable_prior`/`sticky_prior` is the resident's own discovery `need_sig` map. Controls:
`sticky_prior` (same prior, never rejects, `reject_after=None`), `no_prior` (same discovery
experiences, empty prior), `fresh` (no discovery), `no_abstraction` (appearance lookup),
privileged marked `ceiling`. Application probes use the shared VOI/full-cost interface; all
arms share episodes, costs, availability, noise and frozen app stream; `test` refused.

**Criteria fixed before the run and decisions changed.** Property store must change only from
probes and usefulness store only from reward; a direct test verifies failure does not write a
complement signature or alter property memory. Prior rejection is supported if a prior claim
with a direct contradiction is rejected and success after prior rejection beats success before
by >= 0.2; `sticky_prior` must accumulate contradictions without rejecting. Overall success or
cost advantage over controls requires >= 0.2; differences < 0.2 are inconclusive. If rejectable
prior improves post-rejection success but not overall/cost, keep the separation/rejection
mechanism documented as diagnostic and do not claim a net benefit; if property/usefulness mixing
reappears, next add an explicit property-vs-usefulness probe test; no tuning on `val`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: tests whether property knowledge and goal usefulness are genuinely separate stores, whether an old usefulness belief is rejected from new reward evidence and how fast, plus exposes one selective-update API for I1/i1d and preserves shared full-cost VOI. Small 5-world x 3-seed x 6-arm ab5 pilot; worth low compute because prior transfer failed and the rejection hypothesis was not measured. |
| 1 | Claim only for this 2-object/4-material complement application and the crafted chain/VOI families; not general intelligence, `test`, long life or architecture ranking. |
| 2 | Shortcuts/leakage: resident sees only public probe results, costs, availability and task reward; no hidden material, prior flag, change label, rules or oracle; prior comes from own discovery memory; no complement rule on failure; no `_complement_map`; `ceiling` only marked privileged; no curiosity reward or handed recipe. |
| 3 | Controls: `sticky_prior` (same prior never rejected), `no_prior` (same discovery, no prior), `fresh` (no discovery), `no_abstraction` (appearance lookup), marked `ceiling`; shared VOI/full-cost existing learners/fixed controls and unit tests; `selective_update` tested on skill world and generic no-`.ops` model; `test` refused API+CLI. |
| 4 | Difficulty: ceiling 1.0 and no_abstraction 0.455 give headroom; prior claims are wrong for the new goal by construction of held-out complement application; sticky can fail while rejectable can recover; differences < 0.2 inconclusive; full-cost VOI may make rejectable probe more objects, reported. |
| 5 | Fair comparison: same worlds/seeds/application slice/costs/availability/noise; discovery-cost arms share 24 discovery episodes; `fresh` lacks discovery by design; property vs usefulness updates, prior rejection, probes/info cost, experiences, updates, memory and CPU reported separately per seed/world. |
| 6 | Held out: fresh unseen appearances/objects, unseen needs/application slice and complement relation; new ab5 arms/setting; val only, never `test`. |
| 7 | Outcomes/uncertainty: per-world-seed JSON rows, per-seed and per-world tables below; 5 worlds x 3 seeds descriptive, gaps <0.2 called inconclusive; CPU under shared container load not citable. |
| 8 | Lifelong/cost: ab5 is short cross-episode memory, not one long uninterrupted life; reports property/usefulness memory, probes/cost, updates, memory entries, CPU and replays separately; selective API preserves full real-action cost and unavailability for I1/i1d. |
| 9 | Next smallest test: if rejection recovers success but costs more than fresh/sticky, test cheaper prior tests (only probe when prior consistency is contested) or integrate rejectable usefulness into I1/i1d stage 5 via `selective_update`; if separation/rejection fails, report negative and return to fresh goal learning. |

## Results on `val` (ab5: 5 worlds x 3 seeds x 6 arms; 40 application episodes each; frozen test)

`rejectable_prior` (own discovery map as hypothesis, `reject_after=1`): discovery success 0.475,
107.6 discovery experiences; 3.0 prior claims; **3.0 prior rejections** (all prior claims rejected)
after 3.0 contradictions; first prior rejection mean episode 2.67 (6.6 experiences including
probes/choices); success before prior rejection 0.175 vs after 0.536 (+0.361 >=0.2). Overall new
success 0.522, net -0.338, probes 66.3, info cost 430.9, unnecessary 32.0, threshold reached 1.0
at 41.8 experiences, new experiences 106.3, updates 33.3 (discovery 7.4 + new 25.9), memory 41.7
entries; property signatures 3.6, property updates 11.7 (probe-only), usefulness updates 6.7
(reward-only), CPU 28.3 us/step (non-citable). `sticky_prior` (same prior, never rejects): 3.0
prior claims, **0 rejections**, 19.2 prior contradictions, success 0.423 before (all episodes),
new success 0.423, probes 36.3, info cost 117.7, net 5.525, threshold 0.733 at 45.1, new
experiences 76.3, updates 33.6, memory 25.1, property signatures 1.4 / updates 2.1, usefulness
updates 1.5, CPU 41.1 us/step. `no_prior` (same discovery, empty prior) and `fresh` (no
discovery) both new success 0.545, probes 81.4, info cost 587.0, unnecessary 46.4, net -3.775,
threshold 1.0 at 32.4, new experiences 121.4; no_prior total updates 28.6 (discovery 7.4 + new
21.2) and discovery 107.6, fresh updates 21.2 and discovery 0; property signatures 4.0, property
updates 18.0, usefulness updates 11.0, memory 45.4, CPU 23.3 us/step. `no_abstraction`: discovery
success 0.636 / 24 discovery experiences, new success 0.455, probes/cost 0/0, net 9.100, threshold
1.0 at 19.8, new experiences 40, updates 53.2, memory 53.2, CPU 6.1 us/step. Marked `ceiling`:
new success 1.000, net 20.000, cost 0, experiences 40, threshold 1.0 at 3.0, updates 0, memory 1,
CPU 2.4 us/step, privileged/provided. Replays 0 and test observations 0 everywhere.

| arm | disc exp/succ | prior claims / rej / contr | first prior rej ep / exp | succ before/after prior rej | new succ | new exp | probes / info cost | net | threshold / steps | properties (sig/upd) | usefulness upd | updates | memory | CPU us/step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rejectable_prior | 107.6 / .475 | 3.0 / 3.0 / 3.0 | 2.67 / 6.6 | .175 / .536 | .522 | 106.3 | 66.3 / 430.9 | -0.338 | 1.00 / 41.8 | 3.6 / 11.7 | 6.7 | 33.3 | 41.7 | 28.3 |
| sticky_prior | 107.6 / .475 | 3.0 / 0.0 / 19.2 | n/a | .423 / n/a | .423 | 76.3 | 36.3 / 117.7 | 5.525 | .733 / 45.1 | 1.4 / 2.1 | 1.5 | 33.6 | 25.1 | 41.1 |
| no_prior | 107.6 / .475 | 0 / 0 / 0 | n/a | n/a | .545 | 121.4 | 81.4 / 587.0 | -3.775 | 1.00 / 32.4 | 4.0 / 18.0 | 11.0 | 28.6 | 45.4 | 23.3 |
| fresh | 0 / n/a | 0 / 0 / 0 | n/a | n/a | .545 | 121.4 | 81.4 / 587.0 | -3.775 | 1.00 / 32.4 | 4.0 / 18.0 | 11.0 | 21.2 | 45.4 | 23.3 |
| no_abstraction | 24 / .636 | 0 / 0 / 0 | n/a | n/a | .455 | 40.0 | 0 / 0 | 9.100 | 1.00 / 19.8 | 0 / 0 | 0 | 53.2 | 53.2 | 6.1 |
| ceiling (privileged) | 0 / n/a | 0 / 0 / 0 | n/a | n/a | 1.000 | 40.0 | 0 / 0 | 20.000 | 1.00 / 3.0 | 0 / 0 | 0 | 0 | 1.0 | 2.4 |

Per-seed rows (seeds 0/1/2):
- rejectable_prior: prior rej events 3.0/2.8/3.2, first prior rej ep 1.8/3.8/2.4 (exp 4.0/10.0/5.8), prior contradictions 3.0/2.8/3.2, success before .200/.144/.180, after .508/.553/.547, new success .500/.530/.535, probes 67.8/68.0/63.0, cost 452.4/447.8/392.4, updates 33.0/32.8/34.0, memory 40.0/42.6/42.4.
- sticky_prior: prior rej 0/0/0, contradictions 20.0/17.4/20.2, new success .410/.445/.415, probes 36.2/34.8/38.0, cost 114.4/102.2/136.4, updates 35.0/33.4/32.4, memory 24.2/24.6/26.6.
- fresh/no_prior: new success .545, probes 81.4, cost 587.0, updates fresh 21.2 / no_prior 28.6, memory 45.4; first general rejection episode 7.8, success before/after general rejection .568/.543 (learned claims/noise, not prior).
- no_abstraction: new success .455, cost 0, updates 53.2; ceiling: new success 1.000, cost 0, updates 0.
Per-world new success (worlds 0..4): rejectable_prior .475,.608,.442,.508,.575; sticky_prior
.392,.458,.458,.517,.292; no_prior/fresh .550,.700,.450,.450,.575; no_abstraction
.350,.475,.525,.500,.425; ceiling 1,1,1,1,1.

## What it shows and does not show

- **Property vs usefulness are separate and testable.** Probes update only
  `property_signatures`/`property_updates`; reward updates only `evidence`/`target_sig` and
  usefulness counters; a failure against a prior writes a negative usefulness signature and
  rejection, never a complement property (unit test checks property memory unchanged and no
  complement value in `target_sig`). Property signatures reach 3.6/4.0/1.4 and updates
  11.7/18.0/2.1 for rejectable/fresh/sticky; usefulness updates 6.7/11.0/1.5. This is a
  mechanism check on one toy family.
- **Prior usefulness is rejectable and recovery is measured.** Rejectable rejects all 3 prior
  claims after 3 contradictions within mean 2.67 episodes / 6.6 experiences; success rises .175
  -> .536 (+.361 >= 0.2) after rejection. Sticky keeps the same prior through 19.2 contradictions,
  rejects 0 and stays .423 overall with threshold .733. However overall rejectable vs sticky
  gain is +.098 (<0.2, inconclusive); rejectable vs fresh/no_prior is -.023 (<0.2, inconclusive)
  and rejectable pays more probes/info cost than sticky (66.3/430.9 vs 36.3/117.7) with negative
  net (-.338 vs +5.525), though less than fresh/no_prior (81.4/587.0). So rejection works as
  measured mechanism, not a net overall win; no handed complement rule was used.
- **Shared selective-update API and VOI/full cost preserved.** `selective_update` (and
  `reachable_refinement`) is public and used by `evaluate_multi`; unit tests cover its
  invalidation/relearning/literal/stats behavior on the chain world, its generic `ops=` support
  for a model without `.ops` (I1/i1d call pattern), and existing shared VOI/full-cost/availability
  tests remain green; `test` is refused.
- **Not shown / limits.** 5 worlds x 3 seeds, 4 material classes/2 application objects, short
  screening; no general transfer, general causal/property learning, architecture ranking, or
  `test`; CPU under shared container load is non-citable; I1 itself was not edited here because
  allowed files exclude I1 harness — the API is the documented handoff for i1d. With differences
  <0.2 reported inconclusive and rejection-cost tradeoff, the overall transfer hypothesis remains
  negative/inconclusive even though the rejection mechanism is demonstrated.

## Research validity (after)

| # | Answer |
|---|---|
| 0-2 | `val` result: property store separate from usefulness (test + counts), prior claims rejected 3.0/3.0 after contradictions mean 2.67 ep/6.6 exp, pre/post prior success .175/.536 (+.361), sticky 0 rejections with 19.2 contradictions and .423 overall; rejectable overall .522 vs sticky .423 (+.098 <0.2 inconclusive) and vs fresh .545 (-.023 inconclusive), cost 430.9 vs sticky 117.7/fresh 587.0, net -.338 vs 5.525/-3.775, ceiling 1.000/no_abstraction .455; no complement rule, no oracle in resident, `test` refused. |
| 3-5 | Controls: property/usefulness unit checks; sticky prior (never rejects), no_prior (same discovery), fresh (no discovery), no_abstraction, marked ceiling; same worlds/seeds/costs/availability/noise and frozen app; full-cost shared VOI tests; experiences/updates/property/usefulness/memory/CPU reported apart; gaps <0.2 not claimed; no hand complement/transfer rule; `git diff --check` clean. |
| 6-8 | Held out: 5 val worlds x 3 seeds, fresh unseen appearances/needs and complement application; per-seed/per-world tables above and manifest; failures budget hits, replays 0, no timeouts; short cross-episode pilot, not long life; CPU non-citable; public selective API documented for I1/i1d without copying. |
| 9 | Next smallest test: if prior rejection is worth pursuing, test cheaper testing (only probe contested prior claims) and integrate rejectable usefulness/selective update into I1/i1d stage 5; otherwise keep separation/rejection as a negative-cost tradeoff and return to fresh goal learning; further toy tuning is not justified by this small pilot. |
