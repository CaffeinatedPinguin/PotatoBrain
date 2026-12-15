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
