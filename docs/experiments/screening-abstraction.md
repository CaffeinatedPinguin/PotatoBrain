# ab1 screening: behavioural material abstraction and transfer (`val`, not citable)

Run 2026-12-15 on `task/ab1`, image `python:3.13.18-slim` (Python 3.13.18); shared
host/Docker, CPU timings are not citable; raw JSON stays outside git in `lab/runs/` (not
committed); worlds, seeds and command in the
[manifest](../results/skill/abstraction-val-manifest.txt).

## Design

**New question.** Can one resident discover, without material labels or a provided feature
vector, that different-looking objects share a hidden property from their behaviour under
actions, build a behaviour-prototype representation, link abstract needs to prototypes by
reward, and transfer that knowledge to unseen objects (new look / same property, and the
appearance trap: same look / different property)? Existing experiments do not answer this:
`screening-e5a*.md` (`lab/e5a.py`, `lab/e5a_agents.py`, `lab/e5a_learn.py`,
`lab/e5a_acquire.py`, `lab/e5a_voi.py`) deliver or probe properties keyed by appearance in
a grid; `screening-s8-analogy.md`/`screening-u2a-analogy.md` (`lab/skill_analogy.py`)
rename an 8-bit rule world and transfer rules; `fewshot*.py` test object streams with shown
or rewarded actions. None learns object-property prototypes from behaviour and tests them
on unseen objects with an appearance trap.

**Sources actually read this round.** Santoro et al. 2017, *A simple neural network module
for relational reasoning* (arXiv:1706.01427, <https://arxiv.org/abs/1706.01427>): relation
networks are a plug-and-play module for relational reasoning and can implicitly discover
and learn to reason about entities and their relations (we take the high-level relational
question, not the network). Gentner's structure-mapping summary (<https://en.wikipedia.org/wiki/Structure-mapping_theory>, citing Gentner 1983): analogy maps relationships rather
than object attributes, with a systematicity preference for connected relation systems.
Rosch prototype-theory summary (<https://en.wikipedia.org/wiki/Prototype_theory>, citing
Rosch 1973/1975/1978 and Hampton): categories are represented around prototypes/correlated
feature bundles rather than only necessary-and-sufficient attributes. LISA/DORA, Doumas et
al. 2008 and Anderson's rational model were named in the task context but were not fetched
in this round and are not used as factual claims here.

**One mechanism (`prototypes`).** Four material classes have four distinct 2-bit behaviour
signatures over two probe actions (all four bit pairs). Each episode shows four objects
with visible appearance IDs and an abstract need code (0..3); the mapping need -> material
is a seeded permutation per world and is never shown. An action probes one object with one
action (`obj*2+probe`, revealing one reaction bit, no reward) or chooses an object
(`8+obj`, ending the episode; reward 1 iff its material is the needed one). Budget is
`OBJECTS+1=5` steps: at most four probes plus the choice. The resident stores the set of
discovered 2-bit behaviour prototypes, a need -> prototype map confirmed by reward and a
per-need exclusion set; an object's signature is known only from both probe reactions, it
probes only viable objects, prefers actions that discriminate the target prototype, and
ignores appearance. No oracle, no material labels, no provided feature vector. One life per
world: 24 experience episodes (8 experienced appearance IDs, two per material, fixed per
world) then 24 transfer episodes (8 per kind, shuffled): `same_look` (target material on an
experienced appearance plus three fresh looks), `new_look` (four fresh appearance IDs, one
per material), `trap` (two experienced appearances of the target material have their
material replaced by two other materials; the true target and the other object use fresh
appearance IDs). Appearance IDs are opaque random integers drawn from one world pool;
every non-experienced transfer appearance is globally fresh and appears in that transfer
episode only (never reused within transfer), so within-transfer memorisation cannot help.
The observation is the same 9 numbers in every episode (`appearances, need, last_obj,
last_probe, last_reaction, steps_left`); there is no explicit phase/kind flag, range-coded
ID or material label. First-seen novelty is part of the unknown-object condition, not a
kind flag. The resident also keeps an ablation `no_prototypes` with the same need map,
reward learning and probing policy but no stored prototype set or prototype scoring; this
checks whether the prototype set is load-bearing beyond the learned need -> 2-bit outcome
lookup (the four possible signatures are exhaustive, so after discovery the scoring ties).

**Controls on identical worlds/seeds/actions.** `appearance_memory` is our current
solution adapted from E5a (`lab/e5a_agents.py` property memory by appearance): same
prototype/need learning and probing policy, but it stores appearance -> behaviour signature
and trusts a remembered appearance without probing it. `no_transfer` learns only an
appearance -> need lookup from rewards and never probes or transfers behaviour to unseen
appearances. `random_grouping` keeps the same probing/policy structure and budget but
clusters objects by uniform random 2-bit labels instead of observed reactions.
`ceiling` is marked provided knowledge: it receives the true material properties and
need -> material map, chooses directly with 0 probes and 0 updates; it is counted
separately as provided, not as a learner.

**Measures.** Success in experience and in each transfer kind (`same_look`, `new_look`,
`trap`) and overall transfer; `wrong_generalizations` = number of transfer episodes with
reward != 1 (wrong choice or timeout); experiences = total environment steps per life
(and steps in transfer), replays = 0 (no replay buffer), `updates` = all persistent
state-entry writes, split separately into `pupd` = prototype additions, `nupd` = need-map/
exclusion changes and `aupd` = appearance/lookup entries (appearance_memory and
no_transfer), prototypes = discovered clusters, memory entries = peak stored prototypes +
need map/exclusions + appearance map (if any) + episodic partial probes, decision CPU per
step and update-branch CPU per episode. Per-world/per-seed rows and per-seed medians are in
the JSON; differences < 0.2 are inconclusive.

**Review corrections (r3).** After review r2, transfer got globally fresh appearance IDs
(no appearance reuse within transfer; random opaque IDs instead of an ID range) and the
`no_prototypes` ablation was added, and update counters were split by event type. The
pre-registered criteria are unchanged; `val` was rerun from the changed code and results
below are from that JSON report.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether a resident can ground an abstract property in behaviour prototypes, link abstract needs to them by reward, and transfer to unseen objects including an appearance trap; small val pilot (10 worlds x 3 seeds x 6 agents, 48 episodes/life), not architecture selection. |
| 1 | Supports only this four-material/two-probe/noise-free object-choice task on val: behaviour signatures learned from probing and reward, transfer to fresh unseen appearances and an appearance trap; not grid navigation, general intelligence, lifelong world competence or a mechanism beyond online prototypes plus the need map. |
| 2 | Shortcuts/leakage: observation has only appearance IDs, abstract need, last probe/reaction and steps left; no explicit kind/phase flag, material, target or world truth reaches resident agents. Appearance IDs are opaque random ints from one pool; fresh non-experienced transfer IDs are unique per transfer episode (never reused within transfer). Appearances in experience are fixed per material so appearance memory is a strong control; transfer includes fresh appearances and deliberate same-look/different-material traps. Ceiling is marked provided; `test` refused in `episodes`/`evaluate`/CLI; units check agents have no `set_episode`/`privileged`. |
| 3 | Controls: appearance-keyed property memory (current E5a solution, strong on consistent appearances, fails traps), no-transfer appearance lookup, random grouping with the same action/budget/policy structure, `no_prototypes` ablation for the prototype set, plus marked provided-property ceiling. Not only random. |
| 4 | Discriminating difficulty: four materials with the full 2-bit square mean no single probe identifies a signature; with four probes per episode the resident cannot always confirm every object, so it should not saturate past ceiling. The prototype set is exhaustive after discovery and may be inert; `no_prototypes` measures that directly. Transfer kinds separate new-look transfer, same-look and trap; appearance memory is expected near/at ceiling on consistent appearances and at/near chance on traps. |
| 5 | Fair comparison: same worlds, streams, action set, budget, reward and seeds; controls receive same observations; no tuning budget; experiences, replays (0), update components, prototypes, memory, decision CPU and update CPU reported separately; ceiling marked as provided knowledge. |
| 6 | Held out: fresh appearance IDs unique per transfer episode, same-appearance/different-material traps, new seeds/worlds; one synthetic task family only; val only, never test. |
| 7 | Outcomes/uncertainty: 10 worlds x 3 model seeds, per-world/per-seed rows, medians and min-max; deterministic mechanisms repeat per seed except seed tie-breaks; report failures/timeouts and wrong generalizations; differences <0.2 marked inconclusive. |
| 8 | Lifelong/cost: no full long-lived world resident; one uninterrupted life of 48 episodes per world without knowledge reset, measuring cross-episode prototype/need carry, real experiences (steps), 0 replays, update components and memory; no offline training. |
| 9 | Pre-registered criteria: `prototypes` traps >= `appearance_memory` traps + 0.2, `prototypes` new-look >= `no_transfer` new-look + 0.2, `prototypes` overall transfer >= `random_grouping` overall + 0.2; else report negative/inconclusive. Next smallest discriminator: a novel behaviour signature absent from experience, more objects with tighter probe budget, or partial/noisy reactions. |

## Results on `val`

Recorded 2026-12-15 from the JSON report of `evaluate("val", worlds=10, seeds=(0,1,2))`
called in `lab/tests/test_skill_abstraction.py` by the fast gate (365 s including all lab
tests; the CLI command in the [manifest](../results/skill/abstraction-val-manifest.txt)
reproduces the same JSON). 180 per-world/per-seed rows, 6 summary cells, 18 per-seed
cells; raw JSON stays outside git. Medians over 10 worlds and seeds 0-2 (30 lives per
agent; per-seed medians below). Columns: `exp` = experience-phase success, `same`, `new`,
`trap` = transfer-kind success, `trans` = overall transfer success, `wrong` = transfer
episodes with reward != 1 (wrong choice or timeout), `steps` = experiences (environment
steps/life), `tr_steps` = steps in transfer, `upd` = total persistent state writes,
`pupd`/`nupd`/`aupd` = prototype / need-map / appearance-lookup write components,
`proto` = discovered prototypes, `app` = appearance entries, `mem` = peak memory entries,
`cpu` = decision CPU us/step, `ucpu` = update-branch CPU us/episode (shared host load;
timings not citable). Replays are 0 for every agent (no replay buffer).

| agent | given | exp | same | new | trap | trans | wrong | steps | tr_steps | upd | pupd | nupd | aupd | proto | app | mem | cpu | ucpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prototypes | no | 0.792 | 1.000 | 0.875 | 0.875 | 0.917 | 2.0 | 200.0 | 101.0 | 12.0 | 4.0 | 8.0 | 0.0 | 4.0 | 0.0 | 16.0 | 11.37 | 0.365 |
| no_prototypes | no | 0.792 | 1.000 | 0.875 | 0.875 | 0.875 | 3.0 | 200.0 | 102.5 | 7.5 | 0.0 | 7.5 | 0.0 | 0.0 | 0.0 | 11.5 | 10.78 | 0.286 |
| appearance_memory | no | 0.792 | 1.000 | 0.875 | 0.000 | 0.625 | 9.0 | 99.0 | 56.0 | 30.0 | 4.0 | 9.0 | 17.0 | 4.0 | 17.0 | 34.0 | 11.71 | 0.907 |
| no_transfer | no | 0.646 | 0.750 | 0.313 | 0.000 | 0.375 | 15.0 | 48.0 | 24.0 | 28.0 | 0.0 | 0.0 | 28.0 | 0.0 | 0.0 | 28.0 | 4.53 | 0.909 |
| random_grouping | no | 0.333 | 0.500 | 0.250 | 0.250 | 0.292 | 17.0 | 210.0 | 106.0 | 13.0 | 4.0 | 9.0 | 0.0 | 4.0 | 0.0 | 16.0 | 12.14 | 0.443 |
| ceiling (provided) | yes | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 48.0 | 24.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.36 | 0.000 |

Per-seed medians over 10 worlds (model seeds 0/1/2; deterministic ceiling repeats by seed):

| agent | seed | same | new | trap | trans | wrong | steps | upd | pupd | nupd | aupd | proto | mem | cpu | ucpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prototypes | 0 | 1.000 | 0.875 | 0.875 | 0.875 | 3.0 | 202.0 | 12.0 | 4.0 | 8.0 | 0.0 | 4.0 | 16.0 | 11.36 | 0.368 |
| prototypes | 1 | 0.875 | 0.875 | 0.875 | 0.896 | 2.5 | 199.5 | 12.0 | 4.0 | 8.0 | 0.0 | 4.0 | 16.0 | 11.19 | 0.363 |
| prototypes | 2 | 1.000 | 0.875 | 0.875 | 0.917 | 2.0 | 199.0 | 12.0 | 4.0 | 8.0 | 0.0 | 4.0 | 16.0 | 11.38 | 0.353 |
| no_prototypes | 0 | 1.000 | 0.938 | 0.875 | 0.917 | 2.0 | 200.5 | 7.0 | 0.0 | 7.0 | 0.0 | 0.0 | 11.0 | 10.77 | 0.293 |
| no_prototypes | 1 | 0.938 | 0.875 | 0.750 | 0.875 | 3.0 | 201.0 | 6.5 | 0.0 | 6.5 | 0.0 | 0.0 | 10.5 | 10.81 | 0.266 |
| no_prototypes | 2 | 1.000 | 0.875 | 0.875 | 0.917 | 2.0 | 200.0 | 9.0 | 0.0 | 9.0 | 0.0 | 0.0 | 13.0 | 10.79 | 0.270 |
| appearance_memory | 0 | 1.000 | 0.938 | 0.000 | 0.646 | 8.5 | 96.0 | 28.5 | 4.0 | 9.0 | 16.0 | 4.0 | 32.5 | 11.66 | 0.924 |
| appearance_memory | 1 | 1.000 | 0.938 | 0.000 | 0.646 | 8.5 | 98.5 | 30.0 | 4.0 | 9.5 | 16.0 | 4.0 | 34.0 | 11.38 | 0.892 |
| appearance_memory | 2 | 1.000 | 0.875 | 0.000 | 0.625 | 9.0 | 100.5 | 31.5 | 4.0 | 9.0 | 18.5 | 4.0 | 35.0 | 11.85 | 0.919 |
| no_transfer | 0 | 0.875 | 0.188 | 0.000 | 0.375 | 15.0 | 48.0 | 27.5 | 0.0 | 0.0 | 27.5 | 0.0 | 27.5 | 4.51 | 0.907 |
| no_transfer | 1 | 0.750 | 0.375 | 0.000 | 0.396 | 14.5 | 48.0 | 29.5 | 0.0 | 0.0 | 29.5 | 0.0 | 29.5 | 4.55 | 0.955 |
| no_transfer | 2 | 0.813 | 0.313 | 0.000 | 0.375 | 15.0 | 48.0 | 27.5 | 0.0 | 0.0 | 27.5 | 0.0 | 27.5 | 4.38 | 0.888 |
| random_grouping | 0 | 0.500 | 0.250 | 0.250 | 0.313 | 16.5 | 212.5 | 13.5 | 4.0 | 9.5 | 0.0 | 4.0 | 17.0 | 11.83 | 0.514 |
| random_grouping | 1 | 0.438 | 0.250 | 0.125 | 0.292 | 17.0 | 207.0 | 12.5 | 4.0 | 8.5 | 0.0 | 4.0 | 16.0 | 12.19 | 0.414 |
| random_grouping | 2 | 0.500 | 0.250 | 0.250 | 0.313 | 16.5 | 214.0 | 12.0 | 4.0 | 8.0 | 0.0 | 4.0 | 16.0 | 12.27 | 0.381 |
| ceiling (provided) | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 48.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.37 | 0.000 |
| ceiling (provided) | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 48.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.36 | 0.000 |
| ceiling (provided) | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 48.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.36 | 0.000 |

Process manifest peak RSS 99,648 KiB (whole test process), Python 3.13.18.

### What the results show and what they do not

- **Pre-registered criteria met.** `prototypes` trap 0.875 vs `appearance_memory` trap
  0.000 (+0.875 >= 0.2); `prototypes` new-look 0.875 vs `no_transfer` new-look 0.3125
  (+0.563 >= 0.2); `prototypes` overall transfer 0.917 vs `random_grouping` 0.292
  (+0.625 >= 0.2). With fresh per-episode appearance IDs, transfer cannot lean on
  appearance memorised during transfer.
- **Current appearance memory is a strong control on consistent looks, and fails the
  trap.** `appearance_memory` reaches 1.000 on `same_look` and 0.875 on `new_look` (equal
  to `prototypes` on new-look; difference 0.000, inconclusive), because on new looks it
  probes fresh objects like the behaviour resident and has no opportunity to reuse those
  IDs across transfer episodes. It uses fewer experiences (99 vs 200 steps/life) by
  trusting cached experienced looks on same-look, but on traps it trusts the stale
  appearance and scores 0.000 (seeds 0.000/0.000/0.000), while `prototypes` stays 0.875;
  it also writes more update entries (30: 4 prototype + 9 need + 17 appearance) and uses
  more memory (34 vs 16 entries).
- **No-transfer and random-grouping controls are far below.** `no_transfer` (appearance
  -> need lookup only, no probing/transfer) gets 0.313 new-look, 0.000 trap and 0.375
  overall; `random_grouping` gets 0.250 new-look, 0.250 trap and 0.292 overall. Their
  probing/memory costs are reported separately; `prototypes` stays >=0.5 above them on
  the pre-registered criteria.
- **Prototype-set ablation shows the set is not load-bearing after discovery.**
  `no_prototypes` (same need-map/reward learning and probing, no stored prototype set or
  prototype scoring) gets 0.875 new-look, 0.875 trap, 0.875 overall vs `prototypes` 0.917
  overall (-0.042 < 0.2, inconclusive), with 0 prototypes, 0 prototype writes and 11.5
  memory entries vs 4 prototypes and 16 entries. The four 2-bit signatures are exhaustive,
  so once they are discovered `_pick_probe` ties and the stored set affects cost/memory
  only; the transfer score is driven by the learned need -> 2-bit outcome map plus fresh
  probing. Therefore this pilot does **not** show that a discovered prototype set by
  itself improves decisions; it supports need grounding by behaviour signatures and
  robustness to appearance traps (both `prototypes` and `no_prototypes` beat
  `appearance_memory` trap and `no_transfer` new-look by >=0.2).
- **Ceiling/limits.** Marked `ceiling` (provided true materials, 0 probes/updates) is
  1.000 on every split; `prototypes` overall 0.917 is 0.083 below it (< 0.2, inconclusive
  against the provided ceiling). Same-look and new-look cells are at or near ceiling for
  prototype residents (1.000/0.875) and appearance memory (1.000/0.875), so they separate
  the residents from no-transfer/random controls only; traps separate behaviour from
  appearance memory. Experience-phase success is 0.792 for prototypes/appearance/no-
  prototypes vs 0.333 random (+0.458 >= 0.2) and 0.646 no-transfer; wrong transfer answers
  are 2 (prototypes), 3 (no_prototypes), 9 (appearance_memory), 15 (no_transfer), 17
  (random_grouping), 0 (ceiling).
- **Costs separately.** `prototypes`: 200 experiences/life (101 in transfer), 0 replays,
  12 updates (4 prototype + 8 need + 0 appearance), 16 peak memory entries, 11.37 us/step
  decision CPU and 0.365 us/episode update CPU. `no_prototypes`: 200/102.5, 0 replays,
  7.5 updates (0/7.5/0), 11.5 entries, 10.78/0.286. `appearance_memory`: 99/56, 0, 30
  (4/9/17), 34 entries, 11.71/0.907. `no_transfer`: 48/24, 0, 28 (0/0/28), 28 entries,
  4.53/0.909. `random_grouping`: 210/106, 0, 13 (4/9/0), 16 entries, 12.14/0.443.
  `ceiling`: 48/24 choices, 0 replays, 0 writes, 1 entry, 1.36/0.000 (provided knowledge,
  not learning). Timings are from a shared host and are not citable.
- **Not shown.** One synthetic object-choice family with four materials, two actions and
  deterministic reactions, val only, 10 worlds x 3 seeds, no residents in a world, no
  noisy/partial reactions, no architectures compared, no unique extra capability from a
  stored prototype set beyond the reward-learned outcome map. Appearance IDs are not a
  phase/kind signal, but first-seen novelty is observable (the intended unknown-object
  condition). A negative or near-ceiling cell is not evidence of general abstraction.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The val pilot supports that an observation-only resident can link abstract needs to 2-bit behaviour signatures learned from probing/reward, transfer to globally fresh appearances and same-look/different-material traps, beating appearance memory on traps (+0.875), no-transfer on new looks (+0.563) and random grouping overall (+0.625); `no_prototypes` shows the stored prototype set itself is not load-bearing (transfer -0.042 <0.2 from `prototypes`, and same traps/new). It does not show grid/navigation competence, noisy/partial reactions, lifelong world residents, general intelligence or an architecture winner; differences <0.2 (new-look prototypes vs appearance 0.000, vs no_prototypes -0.042, vs provided ceiling -0.083) are inconclusive. |
| 2-3 | Observation-only boundary and `test` refusal hold in `episodes`/`evaluate`/CLI; resident agents have no `set_episode`/`privileged`/`provided`, ceiling is the only marked provided oracle; appearance memory is a strong E5a-style control (1.000 same, 0.875 new, 0.000 trap), no-transfer, random grouping with matched probing/policy, `no_prototypes` ablation and provided ceiling all reported; units verify trap behaviour, random grouping ignoring reactions, update-component sums and fresh per-transfer appearances. |
| 4-5 | Discriminating difficulty: no non-provided agent saturates all kinds (`prototypes` 0.917 overall, 0.875 trap/new; `appearance_memory` 0.000 trap; controls 0.292-0.625 overall; `no_prototypes` 0.875); same/new cells are near ceiling for prototypes/appearance and cannot rank architectures, traps separate representation from appearance, and the ablation separates the stored set from the need map. Same worlds/observations/actions/budget/seeds; experiences reported separately (200 vs 99 vs 48 vs 210 vs provided 48), replays 0, update components split (prototype/need/appearance: 4/8/0, 0/7.5/0, 4/9/17, 0/0/28, 4/9/0, 0/0/0), memory 16/11.5/34/28/16/1, decision and update CPU separate and not citable; ceiling gets true properties as provided knowledge. |
| 6-7 | Held out: fresh appearance IDs unique per transfer episode and never reused within transfer, same-appearance/different-material traps, 10 independent lives x 3 model seeds; 180 per-world/per-seed rows and per-seed table reported; seed variation visible in transfer/trap/wrong answers and deterministic ceiling repeats; wrong transfer answers reported (2/3/9/15/17/0); no tuning on test, val only. |
| 8-9 | No full world resident; one uninterrupted life of 48 episodes per world without knowledge reset shows cross-episode carry of need -> signature map (and prototypes when kept) at 16 memory entries, 12 updates (4/8/0), 0 replays, 200 experiences, ~0.36 us/episode update CPU. Pre-registered criteria met; next smallest discriminator is a novel behaviour signature absent from experience (making the stored prototype set load-bearing), tighter probe budget or noisy/partial reactions, not more seeds of saturated same/new cells; if that fails, report negative rather than widen scope. |

# ab2 screening: simpler noisy/partial abstraction, unknown objects and new-experience savings (`val`, not citable)

Run 2026-12-15 on the checked-out task branch, image `python:3.13.18-slim` (Python
3.13.18); shared host/Docker, CPU timings are not citable; raw JSON stays outside git in
`lab/runs/` (not committed); commit, worlds, seeds and command are in the new
[manifest](../results/skill/abstraction2-val-manifest.txt). The ab1 sections above are
unchanged.

## ab2 Design

**Questions and differences from existing experiments.** (1) Does the simpler resident
without a stored prototype set (`NoPrototypeSetAgent`) stay within 0.2 of the stored-set
resident (`PrototypeAgent`) under noise/partial reactions, or is the extra set now useful?
(2) Can one observation-only resident still learn and transfer when probe reactions are
partly missing and partly wrong and the new objects are all unseen? (3) Does property
knowledge discovered in the discovery application transfer to a different object/scene
application using the same property and need->material map? (4) How many new experiences
to a success threshold does the new application take, compared with no abstraction and a
fresh same-class individual? Existing `lab/skill_abstraction.py` (ab1 above) has clean
reactions, experienced looks in discovery and the same 4-material/1-each transfer scenes;
its "not shown" list explicitly includes noisy/partial reactions and its next smallest
discriminator mentions them. `lab/e5a*.py` (`screening-e5a*.md`) shows material properties
keyed by appearance/grid probes, not noisy/partial 2-bit behaviour signatures on unknown
objects; `lab/skill_analogy.py`/`screening-u2a-analogy.md` renames an 8-bit rule world;
`lab/fewshot*.py` does not discover object properties from reactions. No new agent,
prototype or dependency is added: ab2 reuses the ab1 agents and only adds a reaction noise
generator, an ignored missing-reaction sentinel in `_ingest`, a fresh-object application
stream, and the threshold/cost rows.

**Sources actually read this round (fetched, not inferred).**
- Prototype theory, Wikipedia (<https://en.wikipedia.org/wiki/Prototype_theory>, fetched
  2026-12-15): categories are represented around prototypes or bundles of correlated
  features rather than only necessary-and-sufficient attributes, and category membership
  can be graded; Hampton's bundle view and Rosch 1973/1975 are cited there. We use only the
  high-level prototype/bundle question, not a psychological claim.
- Transfer learning, Wikipedia (<https://en.wikipedia.org/wiki/Transfer_learning>, fetched
  2026-12-15): knowledge learned on a source task/domain is reused to improve learning of
  a related target task/domain; the article notes both positive and negative transfer,
  including Zoph et al. 2020 that pre-training can hurt accuracy. This motivates the
  fresh/no-transfer controls and the strict inconclusive band.
- Observational error, Wikipedia (<https://en.wikipedia.org/wiki/Observational_error>,
  fetched 2026-12-15): random error varies between repeated measurements and can be
  estimated/reduced by repeated measurements or averaging, while systematic error does
  not average away. Our per-probe noise is random and independent; the doc notes that
  systematic bias is not tested.

**One mechanism and noise model.** Four materials have the four 2-bit behaviour
signatures over two probes; needs 0..3 map to materials by a seeded world permutation.
The simplest resident is the ab1 `NoPrototypeSetAgent` (need->signature map/exclusions,
probing/choice policy, **no stored prototype set**); `PrototypeAgent` is the existing
resident with the prototype set. Each ab2 `Episode` carries `noise`, `dropout` and a
deterministic `noise_seed`. On each probe action one RNG roll is drawn: `< dropout` gives
missing reaction `-1` (the tick and budget are still consumed; `_ingest` ignores `-1`
so it never becomes a bit); `< dropout + noise` flips the true bit; otherwise the true
bit is returned. Choice reward is exact (noise only corrupts probe observations). The
pilot fixes `noise=0.15`, `dropout=0.15` (70 % true, 15 % wrong, 15 % missing per probe);
all rates are configurable in `Episode`/CLI and validated in `[0, 1]` with
`noise+dropout <= 1`.

**Unknown objects and the new application.** Discovery is the 24 ab1 experience episodes
(8 experienced appearance IDs, 4 materials per scene) with the same noisy/partial
reactions. The new application B is 40 episodes (cap) with all appearance IDs freshly
drawn from a disjoint opaque pool (`10,000,000..20,000,000`), globally unique across B
and unseen in discovery. Each B scene has one object of the need's target material and
three objects of the complement material `target ^ 3` (signature bitwise opposite in
both probes), object order shuffled; the need->material mapping and the reward rule
(choose the need's material) are the same as discovery. B tests transfer of the learned
material-signature map to fresh unknown objects and a new scene composition under
noise/partial reactions, not a new reward relation (a limit below).

**New-experience measure.** In B we count environment steps (probes and choices) and
episodes until the first run of `success_streak=3` consecutive successful B episodes,
within `new_episodes=40`; `new_experiences_to_threshold` / `new_episodes_to_threshold`
stop at the threshold episode. If the threshold is not reached, the value is the total
B steps/episodes (censored) and `threshold_reached=false`; `threshold_share` reports the
fraction of lives reaching it, so censored step medians are not read alone. Also reported
separately: discovery success/steps, new success and failures, total and phase-split
experiences, replays (0, no replay buffer), updates split into prototype/need/appearance
components, peak memory entries, decision CPU per step and update-branch CPU per episode
(total and B-only), per-world/per-seed rows, per-seed medians and trace hashes.

**Controls on identical worlds/seeds/episodes.** `simple` = `NoPrototypeSetAgent` (no
prototype set), `prototypes` = `PrototypeAgent` (same policy/learning with stored set),
`appearance_memory` = current E5a-style appearance-keyed memory/probing solution,
`no_transfer` = appearance->need lookup only, no probing/abstraction, `fresh` = the same
`simple` class reset before B with zero discovery episodes, and `ceiling` = marked
provided true target properties (0 probes/updates, not a learner).

**Pre-registered criteria (written before the recorded val run).** Difference in a rate
or share >= 0.2 is the decision band; < 0.2 is inconclusive.
- C1 (noise/partial check): configured reactions actually produce missing `-1` and
  flipped bits; missing reactions do not enter `_partial`; deterministic ab1 tests and
  worlds are unchanged.
- C2 (simpler variant): keep `simple` if its `discovery_success`, `new_success` and
  `threshold_share` are within 0.2 of `prototypes`, and its median
  `new_experiences_to_threshold` is within 20 % of `prototypes`; otherwise record the
  demonstrated utility of the stored set.
- C3 (transfer/experience savings): supported only if `simple` beats every non-provided
  control (`appearance_memory`, `no_transfer`, `fresh`) by >= 0.2 on `new_success` and
  its median new experiences to threshold is <= 80 % of both `fresh` and
  `appearance_memory` (with `threshold_share` reported); otherwise report negative or
  inconclusive, not a widened scope.
- C4 (discriminating difficulty/ceiling): `ceiling` is marked provided with
  `new_success=1`, `updates=0`, `threshold_share=1`; no learner may be at the 1.0 ceiling;
  if learners are also at floor or at ceiling the comparison is inconclusive.
- C5 (positive range under noise): `simple` has `discovery_success` >= 0.4 and
  `new_success` >= 0.3 (above a floor) without saturating; if not, report negative and
  do not tune thresholds after seeing results.

## ab2 Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: whether the simpler no-prototype resident survives noisy/partial reactions and fresh unknown objects, whether its discovered map transfers to a new scene application, and how many new experiences it needs versus no-abstraction and fresh controls. One small val pilot (6 agents x 10 worlds x 3 seeds, 24 discovery + 40 application episodes max); worth one run, no architecture matrix and no tuning. |
| 1 | Claim and limits: supports only this four-material/two-probe/noise-0.15/dropout-0.15 synthetic object-choice family on val, with a new scene of one target and three complement decoys; not general noise robustness (systematic/state-dependent noise untested), not a new reward relation, not grid/world/lifelong competence or general intelligence. A negative or <0.2 difference is a valid outcome. |
| 2 | Shortcuts/leakage: observations are the same 9 numbers (appearances, need, last obj/probe/reaction, steps left) with no material label, target, phase/kind flag or true property; missing reaction is only the observable `-1`; new look IDs are opaque and disjoint/unique; reward is exact and reveals only success/failure; ceiling is marked provided, not a resident; `test` is refused in `episodes2`/`evaluate_ab2`/CLI. |
| 3 | Controls: `prototypes` (same policy with stored set), `appearance_memory` (current E5a-style solution), `no_transfer` (no abstraction), `fresh` (same simple class with zero discovery), `ceiling` marked provided; not only random. Noise/partial rate is explicit in world data and verified by tests. |
| 4 | Discriminating difficulty: noise 15 % missing + 15 % wrong per probe degrades discovery relative to ab1's clean 0.79; scene has one target among three same-material decoys so chance is 0.25; `ceiling` is 1.0; B can fail and needs repeated episodes, so learners should be between floor and ceiling; if all at floor/ceiling the report says inconclusive. |
| 5 | Fair comparison: same worlds, need->material map, discovery/application streams, observations, actions, budget and reward for all learner arms; fresh gets the same B episodes but zero discovery; no tuning budget; experiences, replays (0), update components, memory, decision CPU and update CPU split separately; no new labels or feature vectors; no prototype-set mechanism added. |
| 6 | Generalization: held out are fresh opaque appearances unique to B, a new 1-target/3-complement-decoy scene composition, noisy/partial reactions, and new worlds/seeds; one synthetic family only; val only, never test. |
| 7 | Outcomes/uncertainty: 10 worlds x 3 model seeds = 30 lives per arm; per-world/per-seed rows plus per-seed medians; threshold reached/censored share and wrong-new failure counts reported; deterministic mechanisms repeat across runs (trace hash checked); differences <0.2 are inconclusive; CPU timings on shared host are not citable. |
| 8 | Lifelong/cost: one uninterrupted life per world carries the need->signature map from discovery into the new application without reset; no full world resident; experiences, replays (0), update components, memory entries and CPU reported separately; no offline training. |
| 9 | Next experiment: if C3 fails, the smallest discriminator is a genuinely new reward relation/application (for example an avoidance/complement-choice relation requiring the same learned property, or new need labels) and/or systematic partial probe availability, not more seeds of the current scene; if noise is too destructive, test one lower noise/dropout pair before a new mechanism. |

## ab2 Results on `val`

Recorded 2026-12-15 from the JSON report produced by the CLI in the fast gate (the test
writes the report JSON to a temporary file inside the read-only container and prints the
tables below from that parsed JSON; raw JSON is not archived). 180 per-world/per-seed
rows, 6 summary cells and 18 per-seed cells; `simple` is `NoPrototypeSetAgent`,
`prototypes` is `PrototypeAgent`. Medians over 30 lives per arm. Columns: `disc` =
discovery success, `disc_exp` = discovery environment steps, `new` = new-application B
success, `new_exp` = total B steps, `thr_exp` = B experiences to 3-success threshold
(censored at B cap), `thr_ep` = B episodes to threshold, `thr_share` = fraction of lives
reaching threshold, `upd` = total persistent writes split `pupd`/`nupd`/`aupd` =
prototype/need/appearance, `proto` = discovered prototypes, `mem` = peak memory entries,
`cpu` = decision CPU us/step, `ucpu`/`nucpu` = update CPU us/episode total / B-only
(shared host; not citable). Replays are 0 for every agent.

| agent | given | disc | disc_exp | new | new_exp | thr_exp | thr_ep | thr_share | upd | pupd | nupd | aupd | proto | mem | cpu | ucpu | nucpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| simple | no | 0.521 | 106.0 | 0.4875 | 186.0 | 53.5 | 11.5 | 0.900 | 8.0 | 0.0 | 8.0 | 0.0 | 0.0 | 12.0 | 19.53 | 0.305 | 0.069 |
| prototypes | no | 0.542 | 105.0 | 0.5000 | 187.5 | 57.5 | 12.5 | 0.833 | 13.0 | 4.0 | 9.0 | 0.0 | 4.0 | 16.0 | 19.46 | 0.474 | 0.100 |
| appearance_memory | no | 0.625 | 47.0 | 0.5250 | 186.0 | 66.0 | 14.5 | 0.900 | 49.5 | 4.0 | 9.0 | 36.0 | 4.0 | 52.5 | 24.47 | 1.830 | 1.749 |
| no_transfer | no | 0.646 | 24.0 | 0.2375 | 40.0 | 40.0 | 40.0 | 0.233 | 53.0 | 0.0 | 0.0 | 53.0 | 0.0 | 53.0 | 8.27 | 2.083 | 2.472 |
| fresh | no | - | 0.0 | 0.4125 | 187.0 | 72.0 | 15.5 | 0.967 | 8.0 | 0.0 | 8.0 | 0.0 | 0.0 | 12.0 | 17.20 | 0.565 | 0.565 |
| ceiling (provided) | yes | - | 0.0 | 1.0000 | 40.0 | 3.0 | 3.0 | 1.000 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 2.42 | 0.000 | 0.000 |

Per-seed medians over 10 worlds (model seeds 0/1/2):

| agent | seed | new | thr_exp | thr_share | upd | nupd | pupd | mem |
|---|---|---|---|---|---|---|---|---|
| simple | 0 | 0.5125 | 38.5 | 1.0 | 8.5 | 8.5 | 0.0 | 11.5 |
| simple | 1 | 0.5000 | 32.0 | 0.9 | 8.5 | 8.5 | 0.0 | 12.5 |
| simple | 2 | 0.4500 | 84.0 | 0.8 | 7.5 | 7.5 | 0.0 | 11.5 |
| prototypes | 0 | 0.5000 | 37.0 | 1.0 | 13.0 | 9.0 | 4.0 | 16.0 |
| prototypes | 1 | 0.5125 | 41.5 | 0.7 | 13.0 | 9.0 | 4.0 | 16.5 |
| prototypes | 2 | 0.4875 | 75.5 | 0.8 | 13.0 | 9.0 | 4.0 | 16.0 |
| appearance_memory | 0 | 0.4125 | 93.5 | 0.8 | 49.0 | 9.5 | 4.0 | 51.5 |
| appearance_memory | 1 | 0.5375 | 34.5 | 0.9 | 50.5 | 8.5 | 4.0 | 52.5 |
| appearance_memory | 2 | 0.5375 | 64.0 | 1.0 | 51.0 | 9.0 | 4.0 | 52.5 |
| no_transfer | 0 | 0.2500 | 40.0 | 0.3 | 52.5 | 0.0 | 0.0 | 52.5 |
| no_transfer | 1 | 0.2125 | 40.0 | 0.2 | 54.0 | 0.0 | 0.0 | 54.0 |
| no_transfer | 2 | 0.2250 | 40.0 | 0.2 | 52.5 | 0.0 | 0.0 | 52.5 |
| fresh | 0 | 0.4125 | 73.5 | 1.0 | 8.0 | 8.0 | 0.0 | 12.0 |
| fresh | 1 | 0.4000 | 85.0 | 1.0 | 8.0 | 8.0 | 0.0 | 12.0 |
| fresh | 2 | 0.4250 | 63.0 | 0.9 | 8.0 | 8.0 | 0.0 | 11.5 |
| ceiling (provided) | 0 | 1.0000 | 3.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| ceiling (provided) | 1 | 1.0000 | 3.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 |
| ceiling (provided) | 2 | 1.0000 | 3.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 |

Process manifest peak RSS in the recorded fast-gate container: 387,468 KiB (whole test
process, not citable), Python 3.13.18.

### ab2 What the results show and what they do not

- **C1/C5 (noise/partial and range).** The noise tests verify missing `-1` and flipped
  reactions actually occur and missing reactions do not enter `_partial`; the deterministic
  ab1 section above still reproduces its recorded numbers. Under 15 % missing + 15 %
  wrong probe reactions, `simple` discovery is 0.521 (vs ab1 clean 0.792) and B success is
  0.4875 (chance 0.25, provided ceiling 1.0); `prototypes` is 0.542/0.500, so learners are
  between floor and ceiling (C5 met; no saturation at 1.0). This does not show resilience
  to systematic or correlated noise; only independent per-probe noise is tested.
- **C2 (simpler variant preferred).** `simple` is within 0.2 of `prototypes` on
  `discovery_success` (-0.021), `new_success` (-0.0125) and `threshold_share` (+0.067),
  and its median threshold steps are 53.5 vs 57.5 (-7 %); the stored prototype set adds
  4 prototypes, 5 update writes (13 vs 8), 4 memory entries (16 vs 12) and more update CPU
  (not citable) with no >=0.2 accuracy gain. **Keep the simpler no-prototype variant**
  for ab2; the extra set is not demonstrated useful under noise/partial reactions either.
- **C3 (transfer and experience savings): negative/inconclusive.** Against no abstraction,
  `simple` is +0.250 `new_success` (0.4875 vs 0.2375) and +0.667 `threshold_share` (0.90 vs
  0.233) above `no_transfer`, whose threshold steps are censored at 40 (1 choice per
  episode, threshold reached in only 23 % of lives); this supports only that the simple
  property map beats a no-probing lookup under the new scene/noise. Against `fresh` the
  new-success difference is +0.075 (0.4875 vs 0.4125, <0.2, inconclusive); `simple` has
  fewer median threshold steps (53.5 vs 72.0, -26 %, meeting the 80 % band against fresh)
  and 11.5 vs 15.5 threshold episodes, while `fresh` reaches threshold slightly more often
  (0.967 vs 0.900), because a noisy discovery map can be wrong while fresh learns from
  clean B rewards. Against `appearance_memory` the `new_success` difference is -0.0375
  (<0.2, inconclusive) and its median threshold steps 66.0 vs 53.5 (-19 %, below the
  pre-registered 20 % band), while appearance memory uses 4.4x memory (52.5 vs 12.0) and
  more updates (49.5 vs 8.0). The pre-registered C3 conjunctive criterion is **not met**:
  no >=0.2 new-success lead over fresh/appearance memory and no <=80 % threshold-step
  reduction against both. Do not claim an experience-saving transfer yet.
- **Transfer between applications is limited by design.** Application B keeps the same
  need->material map and reward rule as discovery and changes scene composition
  (1 target + 3 complement decoys), fresh unknown appearance IDs and probe noise. It
  tests reuse of the learned material-signature map on unknown objects, not a new reward
  relation or new action semantics; the ab1 probe->choice distinction remains. A genuinely
  new application relation is the next test (validity before item 9).
- **Costs separately (medians).** `simple`: 106 discovery + 186 B environment steps
  (threshold at 53.5 steps / 11.5 episodes), 0 replays, 8 updates (0 prototype + 8 need + 0
  appearance), 12 peak memory entries, 19.53 us/step decision CPU, 0.305 us/episode update
  CPU total (0.069 B-only). `prototypes`: 105 + 187.5 steps (threshold 57.5 / 12.5),
  0 replays, 13 updates (4/9/0), 16 entries, 19.46 us/step, 0.474/0.100 update CPU.
  `appearance_memory`: 47 discovery steps (trusts experienced appearances), 186 B steps,
  0 replays, 49.5 updates (4/9/36), 52.5 entries, 24.47 us/step, 1.830/1.749 update CPU.
  `no_transfer`: 24 + 40 steps, 0 replays, 53 updates (0/0/53), 53 entries, 8.27 us/step,
  2.083/2.472 update CPU. `fresh`: 0 discovery + 187 B steps (threshold 72.0 / 15.5),
  0 replays, 8 updates (0/8/0), 12 entries, 17.20 us/step, 0.565/0.565 update CPU.
  `ceiling`: 0 discovery + 40 choices (threshold 3 steps / 3 episodes), 0 updates, 1
  entry, 2.42 us/step. CPU timings are from a shared host and are not citable.
- **Not shown.** One synthetic family, val only, 10 worlds x 3 seeds; four materials, two
  probes, independent 15 % dropout + 15 % flip, one fixed new scene composition; no
  systematic noise, no novel behaviour signature absent from discovery, no new reward
  relation/application, no lifelong world resident, no architectures compared. A
  difference <0.2 (all fresh/appearance/prototype comparisons above) is inconclusive, not
  evidence of equality or of general abstraction.

## ab2 Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The val pilot answers the four ab2 questions: simpler no-prototype resident ties the stored-set resident within 0.2 and cheaper (keep simpler); both learn above chance/floor under 15 % missing + 15 % wrong reactions on fresh unknown objects (discovery 0.52/0.54, B 0.488/0.500 vs ceiling 1.0); transfer of the learned map beats no-abstraction lookup (`new_success` +0.250, threshold share +0.667) but does not beat fresh or appearance memory by >=0.2 (+0.075 vs fresh, -0.0375 vs appearance memory), and the pre-registered experience-saving criterion C3 is not met (fresh reaches threshold slightly more often; simple threshold steps are 26 % lower than fresh but only 19 % lower than appearance memory). It shows no general noise robustness, new reward-relation transfer, world competence or architecture winner. |
| 2-3 | Observation-only 9-number boundary holds; missing reaction is an observable `-1` and is ignored by `_ingest`; fresh B IDs are disjoint/unique; no material/phase labels or feature vectors; ceiling is marked provided only; `test` refused in `episodes2`/`evaluate_ab2`/CLI; controls `prototypes`, `appearance_memory`, `no_transfer`, `fresh`, marked `ceiling`; tests verify noise occurrence, missing handling, fresh-scene composition, threshold helper, per-seed rows and refusals. |
| 4-5 | Range: simple 0.521/0.488, prototypes 0.542/0.500, appearance 0.625/0.525, no_transfer 0.646/0.238, fresh -/0.413, ceiling -/1.0; no learner at 1.0, no_transfer near floor on B; same worlds/streams/actions/budget/reward; experiences, replays (0), update components (simple 0/8/0, prototypes 4/9/0, appearance 4/9/36, no_transfer 0/0/53, fresh 0/8/0, ceiling 0), memory (12/16/52.5/53/12/1) and decision/update CPU separate and not citable; ceiling gets true properties as provided knowledge. |
| 6-7 | Held out: fresh opaque appearance IDs unique to B, new 1-target/3-complement-decoy scene, noisy/partial reactions, 10 independent worlds x 3 model seeds; 180 per-world/per-seed rows and per-seed table reported; threshold reached share and censored values reported; deterministic traces repeat; differences <0.2 (all fresh/appearance/prototype comparisons) inconclusive; no test tuning. |
| 8-9 | One uninterrupted life per world carries need->signature knowledge from discovery into fresh-object application with 12-16 memory entries, 8-13 updates, 0 replays and ~53-58 threshold steps (simple/prototypes); no full world resident. Pre-registered C3 failed; next smallest discriminator is a genuinely new application reward relation (e.g. complement/avoidance choice using the same learned property) or systematic partial probe availability, not more seeds of this scene; if that fails report negative rather than widen scope. |

# ab3 screening: new application of the learned property with paid/unavailable tests and VOI (`val`, not citable)

Run 2026-12-16 on the checked-out task branch, image `python:3.13.18-slim` (Python
3.13.18); shared host/Docker, CPU timings are not citable; raw JSON stays outside git in
`lab/runs/` (not committed); commit, worlds, seeds and command are in the new
[manifest](../results/skill/abstraction3-val-manifest.txt). The ab1 and ab2 sections
above are unchanged.

## ab3 Design

**Question and difference from existing experiments.** Can a resident use a property it
learned while solving a discovery need (which material satisfies a need, grounded in 2-bit
probe reactions) for a *new* goal that was never rewarded during discovery: choose the
material that is the bitwise complement of that need's discovery material (avoid/oppose
the discovery material rather than approach it), on two globally fresh objects, when
testing an object costs public payoff units and is sometimes unavailable? Does the
existing value-of-information mechanism decide whether to test, and how many new
experiences to a success threshold does this take versus fresh, no-abstraction,
appearance-memory and simple-heuristic controls? Existing experiments do not answer this:
ab1/ab2 (`lab/skill_abstraction.py`, sections above) apply the same need->material choice
rule on new appearances/scenes without paid/unavailable tests or a new goal relation;
`lab/e5a_voi.py` (`screening-e5a4.md`) has the general two-object VOI choice with public
costs/hidden reliabilities but no learned material abstraction or new-application
transfer; `lab/e5a*.py` (`screening-e5a*.md`) key properties by appearance/grid probes;
`lab/skill_analogy.py` (`screening-u2a-analogy.md`) renames an 8-bit rule world. No new
agent mechanism is added beyond composing the existing simplest resident
(`NoPrototypeSetAgent`) with the existing `e5a_voi` belief/VOI functions and reliability
estimator.

**Sources actually read this round (fetched 2026-12-16, not inferred).**
- Value of information, Wikipedia (<https://en.wikipedia.org/wiki/Value_of_information>):
  VOI is the amount a decision maker would be willing to pay for information before
  making a decision; imperfect information (e.g. a forecast) is distinct from perfect
  information, VOI can never be negative, and observing multiple evidences has
  diminishing/non-additive value; it is computed from the utility with and without the
  information. We use only this high-level expected-gain-minus-cost decision, not a
  theorem about our noisy task.
- Transfer learning, Wikipedia (<https://en.wikipedia.org/wiki/Transfer_learning>):
  knowledge learned on a source task is reused to improve learning on a related target
  task; the article notes positive and negative transfer (including Zoph et al. 2020
  that pre-training can hurt accuracy). This motivates the fresh/no-abstraction controls
  and reporting a negative/inconclusive outcome rather than assuming a benefit.

**One mechanism (`voi`) and new application.** Discovery is the unchanged ab2 stream:
24 noisy/partial discovery episodes (`noise=0.15` flipped, `dropout=0.15` missing `-1`)
with the existing `NoPrototypeSetAgent` (need->signature map, no stored prototype set),
giving the learned discovery material signature `s` for each need. The new application
(40 episodes max) has **two objects** with globally fresh opaque appearance IDs
(disjoint pool `20,000,000..30,000,000`, unique across application and unseen in
discovery) and exactly two materials: the target is the complement `m ^ 3` of the
discovery need material `m` (its signature is the bitwise complement of `s`), and the
other object is the discovery need material `m` (the decoy). Object order is shuffled.
The resident computes the expected target signature as the complement of its learned
discovery signature, so the discovery property is reused for a new reward relation
(complement/avoidance) rather than the old approach rule. Each application episode has
four one-use probe actions `(object, probe)` with public integer costs drawn from
`(1, 4, 10, 20)` and public availability flags (each available with probability 0.7);
budget is 5 steps (up to four probes plus the final choice). Probe reactions use the ab2
per-probe noise/dropout model; a probe of an available action costs its public cost
even when the reaction is missing. Terminal reward is `20 * success - probe_cost`
(`20` is the existing `e5a_voi.PAYOFF`; success is exact choice of the complement
object). The `ApplicationVoiAgent` uses `e5a_voi._update_belief` and
`e5a_voi._voi_gain` on the binary belief "object 0 is the target" with the public cost
and an online reliability estimate from an `e5a_voi.LearnedVoiAgent` counter updated
from its own episode outcomes; it probes the available unused action with the largest
positive expected net VOI and otherwise chooses directly. Thus it should test when the
abstracted signature alone cannot tell which fresh object is the target and testing is
worth its cost, and refuse/avoid tests that are unavailable or priced above expected
gain (no oracle; the target map comes from discovery, reliability from own outcomes).
An unknown-target fallback (fresh before any target signature exists) probes the
cheapest available bits to identify one object and learns the target signature from the
choice outcome (success -> chosen signature, failure -> its complement).

**Controls on identical worlds/seeds/episodes.** `voi` is the mechanism above (existing
`NoPrototypeSetAgent` discovery, then `ApplicationVoiAgent` VOI policy). `fresh` is the
same `ApplicationVoiAgent` class with **zero** discovery episodes and an empty target
map (same application stream/costs/availability). `no_abstraction` runs the existing
`NoTransferAgent` discovery (appearance->need lookup) and then an application
appearance->need lookup that never probes (no property abstraction). `appearance_memory`
runs the existing `AppearanceMemoryAgent` discovery (our current E5a-style solution) and
then the same complement target map with a non-VOI confirm policy that probes until an
object's full signature matches the expected target and ignores costs (current
solution as a strong control). `heuristic` uses the same discovered target map and
public costs/availability but probes the cheapest available action once (the existing
`e5a_voi` `cheapest_once` idea) with no VOI, then chooses. `ceiling` is marked provided:
it receives the true target object, chooses directly with 0 probes, 0 cost and 0
updates, and is reported separately, not as a learner. No arm sees material labels,
target/true properties, phase flags or the hidden world; `ceiling` is the only
privileged arm.

**Measures.** Discovery success/steps; application `new_success`, total `new_experiences`
and steps/episodes to the first 3-success streak within 40 episodes
(`new_experiences_to_threshold`, `new_episodes_to_threshold`, `threshold_share`;
censored values reported), mean net payoff `net = 20*new_success - info_cost/40`,
`probes`, `info_cost`, `probe_episodes`, `no_probe_episodes`, `unnecessary_probes`
(probes whose true net VOI at the evaluator's public-cost/true-reliability belief is
<=0), `available_probes`, `replays` (0, no replay buffer), update components
(prototype/need/reliability/appearance), discovered prototypes, appearance entries,
peak memory entries, decision CPU/step (total and new phase) and update CPU/episode
(total and new phase), per-world/per-seed rows, per-seed medians and trace hashes.
Differences < 0.2 in a rate or share are inconclusive; cost/CPU timings are not
citable.

## ab3 Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: whether learned material-property knowledge transfers to a qualitatively new complement/avoidance goal on fresh objects when tests are paid and sometimes unavailable, whether the existing VOI policy chooses tests appropriately and saves new experiences versus fresh/no-abstraction/simple controls, and whether it beats/saves cost versus non-VOI current appearance memory. One small val pilot (6 arms x 10 worlds x 3 seeds, 24 discovery + 40 application episodes max) worth one run; no architecture matrix or tuning. |
| 1 | Claim and limits: supports only this four-material two-probe noisy/partial synthetic task with a two-object complement relation, public costs `(1,4,10,20)` and availability 0.7 on val; not general transfer, real-world property use, systematic noise, other cost/reliability distributions, lifelong world competence or general intelligence. A negative or <0.2 difference is a valid result. |
| 2 | Shortcuts/leakage: observations contain only two opaque fresh appearance IDs, need code, last probe action/reaction, steps left, public four costs and four availability flags; no material/signature/target label, phase/kind flag or true reliability; discovery material is mapped to the complement target by the world, not given; application appearance IDs are globally fresh and disjoint from discovery/other episodes; probe reactions are noisy/partial like ab2 and reward reveals only net success/cost; `ceiling` is marked provided; `test` is refused in `episodes3`/`evaluate_ab3`/CLI; resident agents have no `set_episode`/`privileged`/`provided`. |
| 3 | Controls: same-policy `fresh` (zero discovery), `no_abstraction` (appearance->need lookup, no probing), `appearance_memory` (current E5a-style solution, non-VOI confirm policy), `heuristic` (same learned map and public costs, cheapest-once probe, no VOI), plus marked provided `ceiling`; not only random. Same worlds, streams, observations, actions, budget, costs, availability and reward for all non-provided arms. |
| 4 | Discriminating difficulty: target order is shuffled (chance 0.5), costs can exceed expected gain (e.g. 10/20 vs ~7 payoff units at prior), some probes unavailable, reactions noisy/partial (15% missing + 15% flipped), so learners should be between floor and ceiling; if all learners are at floor/ceiling or ceiling is not marked 1.0 the comparison is inconclusive. |
| 5 | Fair comparison: discovery/application streams, noises, seeds, costs/availability and budget identical for all arms; fresh has the same application stream with zero discovery; no tuning budget; supervision (only marked ceiling) separate; reported separately: experiences/steps, replays (0), update components, memory entries, decision CPU, update CPU, info cost and probes. |
| 6 | Held out: globally fresh opaque appearances unique to application, complement/avoidance penalty goal not rewarded in discovery, new two-object scene with public costs/availability, new worlds/seeds; one synthetic family only; val only, never test. |
| 7 | Outcomes/uncertainty: 10 worlds x 3 model seeds = 30 lives per arm; per-world/per-seed rows and per-seed medians, threshold share and censoring, probe/non-probe and unnecessary-probe counts; deterministic traces repeat; differences <0.2 inconclusive; CPU timings on shared host not citable. |
| 8 | Lifelong/cost: one uninterrupted life per world carries the need->signature map from discovery into the new application without reset; no full world resident; real experiences, replays (0), update components, memory, probe cost and CPU reported separately; no offline training. |
| 9 | Pre-registered criteria (before the recorded val run; differences >=0.2 are decision-relevant): C1 mechanism: complement target differs from discovery material, application appearances fresh/unique, public costs/availability and one-use probes, `test` refusal, high-cost/unavailable direct choice, low-cost probing, fresh target learning, and no-oracle residents hold in unit tests. C2 transfer: `voi` beats `fresh` by >=0.2 `new_success` OR uses <=80% of fresh median `new_experiences_to_threshold`, and beats `no_abstraction` by >=0.2 `new_success` (with `threshold_share` reported); else report negative/inconclusive. C3 VOI cost decision: `voi` has median `unnecessary_probes` <=80% of `appearance_memory` and median `info_cost` <=80% of `appearance_memory` while `new_success` is within 0.2 of it; else report negative. C4 VOI versus simple heuristic: claim no VOI superiority unless `voi` beats `heuristic` by >=0.2 `new_success` OR <=80% threshold steps (or >=0.2 net); otherwise report inconclusive/negative about VOI beyond cheapest-once. C5 range: `ceiling` is marked provided with `new_success=1`, 0 probes/updates, `threshold_share=1`; no learner at 1.0 and learners above floor 0.5; else inconclusive. If a criterion fails, report it and do not widen scope or tune thresholds after results. |

## ab3 Results on `val`

Recorded 2026-12-16 from the JSON report produced by the CLI in
`lab/tests/test_skill_abstraction.py` (fast gate 514 s including all lab tests; same
CLI/`evaluate_ab3` call as the manifest command; raw JSON stays outside git). 180
per-world/per-seed rows, 6 summary cells, 18 per-seed cells. Medians over 30 lives per
arm. Columns: `disc` = discovery success (24 noisy/partial episodes; `disc_exp` = its
steps), `new` = application success, `net` = mean terminal payoff per application
episode (`20*success - probe_cost`), `thr_exp`/`thr_ep` = application steps/episodes to
first 3-success streak (censored at 40), `thr_share` = share reaching it, `probes` =
application probes per life, `cost` = paid probe costs per life, `p_ep`/`no_p` =
episodes with/without a probe, `no_p_max` = max no-probe episodes in a life, `unnec` =
probes with true VOI <= 0, `unnec_max` = max per life, `upd` = total writes split
`pupd`/`nupd`/`rupd`/`aupd` = prototype/need/reliability/appearance, `mem` = peak
memory entries, `cpu` = decision CPU us/step, `ucpu` = update-branch CPU us/episode
(shared host; timings not citable). Replays are 0 for every arm and row. Application
experiences per life = probes + 40 choices (so medians `new_exp` are 80.0, 92.0, 40.0,
133.0, 83.0, 40.0 in table order); discovery experiences medians are 106.0
(voi/heuristic), 47.0 (appearance_memory), 24.0 (no_abstraction), 0 (fresh/ceiling),
matching the unchanged ab2 discovery stream above.

| agent | given | disc | new | net | thr_exp | thr_ep | thr_share | probes | cost | p_ep | no_p | no_p_max | unnec | unnec_max | upd | pupd | nupd | rupd | aupd | mem | cpu | ucpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| voi | no | 0.5208 | 0.6625 | 10.6375 | 11.5 | 5.5 | 1.000 | 40.0 | 114.5 | 33.5 | 6.5 | 15 | 3.0 | 28 | 36.0 | 0.0 | 7.5 | 29.0 | 0.0 | 18.5 | 11.67 | 1.290 |
| fresh | no | - | 0.5875 | 5.1625 | 35.0 | 10.0 | 1.000 | 52.0 | 299.0 | 35.0 | 5.0 | 9 | 19.5 | 31 | 27.0 | 0.0 | 4.0 | 23.0 | 0.0 | 20.0 | 11.46 | 1.651 |
| no_abstraction | no | 0.6458 | 0.4875 | 9.7500 | 12.0 | 12.0 | 1.000 | 0.0 | 0.0 | 0.0 | 40.0 | 40 | 0.0 | 0 | 53.0 | 0.0 | 0.0 | 0.0 | 53.0 | 53.0 | 4.48 | 1.320 |
| appearance_memory | no | 0.6250 | 0.6750 | -6.6125 | 11.5 | 4.0 | 1.000 | 93.0 | 807.0 | 40.0 | 0.0 | 1 | 69.0 | 76 | 99.5 | 4.0 | 12.0 | 76.0 | 7.0 | 24.0 | 10.09 | 2.211 |
| heuristic | no | 0.5208 | 0.6750 | 9.1875 | 13.0 | 6.0 | 1.000 | 43.0 | 184.0 | 40.0 | 0.0 | 1 | 8.5 | 30 | 38.0 | 0.0 | 7.5 | 32.0 | 0.0 | 18.5 | 9.15 | 1.357 |
| ceiling (provided) | yes | - | 1.0000 | 20.0000 | 3.0 | 3.0 | 1.000 | 0.0 | 0.0 | 0.0 | 40.0 | 40 | 0.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 1.58 | 0.000 |

Per-seed medians over 10 worlds (model seeds 0/1/2; columns: new, net, thr_exp, thr_ep,
thr_share, probes, cost, no_p, unnec, upd, rupd, mem; deterministic ceiling repeats):

| agent | seed | new | net | thr_exp | thr_ep | thr_share | probes | cost | no_p | unnec | upd | rupd | mem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| voi | 0 | 0.6625 | 10.6375 | 10.0 | 5.0 | 1.0 | 39.5 | 117.5 | 7.0 | 2.0 | 35.0 | 28.0 | 18.5 |
| voi | 1 | 0.6875 | 10.9500 | 12.5 | 5.5 | 1.0 | 41.0 | 132.0 | 5.5 | 3.5 | 36.5 | 29.0 | 20.0 |
| voi | 2 | 0.6500 | 9.9625 | 12.0 | 6.5 | 1.0 | 39.0 | 97.5 | 7.0 | 3.0 | 37.5 | 29.0 | 18.0 |
| fresh | 0 | 0.5875 | 5.1125 | 36.5 | 11.0 | 1.0 | 51.5 | 299.0 | 5.0 | 19.5 | 27.0 | 23.0 | 20.0 |
| fresh | 1 | 0.5875 | 5.2000 | 29.0 | 8.0 | 1.0 | 52.0 | 299.5 | 5.0 | 19.5 | 26.5 | 22.5 | 20.0 |
| fresh | 2 | 0.5875 | 5.1625 | 29.0 | 8.0 | 1.0 | 51.5 | 297.5 | 4.5 | 19.5 | 26.5 | 22.5 | 20.0 |
| no_abstraction | 0 | 0.4875 | 9.7500 | 12.0 | 12.0 | 1.0 | 0.0 | 0.0 | 40.0 | 0.0 | 52.5 | 0.0 | 52.5 |
| no_abstraction | 1 | 0.4875 | 9.7500 | 12.0 | 12.0 | 1.0 | 0.0 | 0.0 | 40.0 | 0.0 | 54.0 | 0.0 | 54.0 |
| no_abstraction | 2 | 0.4875 | 9.7500 | 12.0 | 12.0 | 1.0 | 0.0 | 0.0 | 40.0 | 0.0 | 52.5 | 0.0 | 52.5 |
| appearance_memory | 0 | 0.6750 | -8.1750 | 13.0 | 4.0 | 1.0 | 95.0 | 852.5 | 0.0 | 71.0 | 103.0 | 76.0 | 24.0 |
| appearance_memory | 1 | 0.6875 | -6.3250 | 11.0 | 3.0 | 1.0 | 92.0 | 820.5 | 0.0 | 69.0 | 98.5 | 76.0 | 24.0 |
| appearance_memory | 2 | 0.7000 | -6.1125 | 12.5 | 4.0 | 1.0 | 92.5 | 790.5 | 0.0 | 69.0 | 98.5 | 75.5 | 24.0 |
| heuristic | 0 | 0.7000 | 9.0625 | 12.0 | 5.5 | 1.0 | 41.5 | 187.5 | 0.0 | 8.0 | 38.5 | 32.0 | 18.0 |
| heuristic | 1 | 0.6750 | 9.5000 | 13.0 | 5.5 | 1.0 | 43.0 | 184.5 | 0.0 | 9.0 | 38.0 | 31.0 | 20.0 |
| heuristic | 2 | 0.6375 | 8.1125 | 20.0 | 8.5 | 1.0 | 42.5 | 181.0 | 0.0 | 9.5 | 38.5 | 32.0 | 18.0 |
| ceiling (provided) | 0/1/2 | 1.0000 | 20.0000 | 3.0 | 3.0 | 1.0 | 0.0 | 0.0 | 40.0 | 0.0 | 0.0 | 0.0 | 1.0 |

Process manifest peak RSS in the recorded fast gate: 388,624 KiB (whole test process,
not citable), Python 3.13.18. Per-world/per-seed rows (180) are in the JSON report.

### ab3 What the results show and what they do not

- **C1 (mechanism/new application) met.** Unit tests verify the complement target, fresh
  unique appearances, public costs/availability, one-use probes, `test` refusal, VOI
  choosing a probe at low cost and choosing directly at cost 100 or with all probes
  unavailable, VOI using the existing `e5a_voi` functions/estimator, fresh target
  signature learning, and no privileged resident agents. In the recorded lives `voi`
  probed in a median 33.5/40 episodes and chose without probing in 6.5 (max 15),
  showing the VOI decision not to test when available probes are priced above expected
  gain; all arms respected availability.
- **C2 (transfer): partial / not met as registered.** Against `fresh`, `voi` cuts median
  new experiences to the 3-success threshold from 35.0 to 11.5 (32.9 %, <=80 %) while
  `new_success` is 0.6625 vs 0.5875 (+0.075, <0.2, inconclusive) and net 10.64 vs 5.16.
  Against `no_abstraction`, `voi` has `new_success` 0.6625 vs 0.4875 (+0.175, below the
  pre-registered +0.2 band; inconclusive/negative on that clause), threshold steps 11.5
  vs 12.0 (95.8 %, not <=80 %) and threshold episodes 5.5 vs 12.0 (no_abstraction uses
  one step/episode); therefore the pre-registered conjunction is not fully met and no
  stronger transfer claim is made. `fresh` also learns the target map in application
  (4 need updates, 0.5875 new success) and pays much higher cost (299 vs 114.5).
- **C3 (VOI cost decision) met against current appearance memory.** `voi` reaches
  `new_success` 0.6625 vs `appearance_memory` 0.6750 (-0.0125, within 0.2), with median
  `info_cost` 114.5 vs 807.0 (14.2 %, <=80 %) and `unnecessary_probes` 3.0 vs 69.0
  (4.3 %, <=80 %). `appearance_memory` has negative net (-6.61) because its non-VOI
  confirm policy probes despite `(10, 20)` costs; `voi` has positive net 10.64.
- **C4 (VOI versus simple heuristic).** `voi` new success 0.6625 vs `heuristic` 0.6750
  (-0.0125, <0.2, inconclusive); threshold steps 11.5 vs 13.0 (88.5 %, not <=80 %); net
  10.6375 vs 9.1875 (+1.45 payoff units, above the literal pre-registered absolute 0.2
  net clause, but only 7.3 % of the 20-unit payoff scale), with lower info cost (114.5
  vs 184.0), fewer probes (40 vs 43) and fewer unnecessary probes (3.0 vs 8.5). So the
  only pre-registered clause passed is the small net advantage; there is no >=0.2
  success or <=80 % threshold-step advantage over the cheap one-probe heuristic.
- **C5 (range/ceiling) met.** Marked `ceiling` is provided with `new_success=1.0`, 0
  probes/cost/updates, `threshold_share=1.0`, net 20.0; no learner saturates at 1.0
  (best 0.6750) and property-abstraction learners are above the 0.5 chance floor
  (0.5875-0.6750); `no_abstraction` is at chance (0.4875).
- **Costs separately (medians).** Application new experiences = probes + 40 choices:
  `voi` 80 steps (40 probes, cost 114.5), `fresh` 92 (52, 299.0), `no_abstraction` 40
  (0, 0.0), `appearance_memory` 133 (93, 807.0), `heuristic` 83 (43, 184.0), `ceiling`
  40 (0, 0.0); replays 0 everywhere. Updates `voi` 36 (0 prototype + 7.5 need + 29
  reliability + 0 appearance), `fresh` 27 (0/4/23/0), `no_abstraction` 53 (0/0/0/53),
  `appearance_memory` 99.5 (4/12/76/7), `heuristic` 38 (0/7.5/32/0), `ceiling` 0.
  Peak memory 18.5/20/53/24/18.5/1 entries; decision CPU 11.67/11.46/4.48/10.09/9.15/1.58
  us/step and update CPU 1.29/1.65/1.32/2.21/1.36/0.00 us/episode (shared host,
  not citable). Per-row sums of update components hold; medians of components need not
  add exactly to the median of the sum.
- **Not shown.** One synthetic four-material/two-probe family with one complement
  application relation, costs `(1,4,10,20)`, availability 0.7 and 15 % missing + 15 %
  flipped probe reactions on val; no general transfer, no other cost/reliability
  distributions, no systematic noise, no new reward relation beyond complement choice,
  no world/lifelong resident, no architecture selection. Differences <0.2 in rates or
  shares (e.g. `voi` vs `fresh` success +0.075, vs `heuristic` -0.0125) are
  inconclusive, not evidence of equality or superiority; raw CPU timings are not
  citable.

## ab3 Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The val pilot shows an observation-only resident can carry a discovery-learned material signature into a new complement/avoidance choice on globally fresh objects with public probe costs/availability, using the existing `e5a_voi` belief/VOI functions: it reaches 0.6625 application success (ceiling 1.0, chance/floor ~0.5), cuts new experiences to the 3-success threshold to 11.5 vs fresh 35.0 (32.9 %), and cuts info cost/unnecessary probes to 114.5/3.0 vs current appearance memory 807.0/69.0 with net 10.64 vs -6.61. It does not show >=0.2 success transfer over no_abstraction (+0.175, below band), a >=0.2 success or <=80 % threshold-step advantage over the cheap one-probe heuristic (net +1.45 only, 7.3 % of payoff scale), general transfer, other costs/noise, or world competence; <0.2 rate differences are inconclusive. |
| 2-3 | Observation-only boundary holds: two opaque fresh appearance IDs, need, last probe action/reaction, steps left, public costs and availability only; no material/signature/target label, phase flag or reliability; application IDs disjoint/unique; probe reactions noisy/partial; exact terminal net reward only; `ceiling` is the only marked provided oracle; `test` refused in `episodes3`/`evaluate_ab3`/CLI; resident agents have no privileged/set_episode. Controls `fresh`, `no_abstraction`, `appearance_memory`, `heuristic` and marked `ceiling` run on identical worlds/streams/actions/budget/costs/availability; tests verify mechanism decisions, costs/availability, target learning, complement/fresh scenes and refusal. |
| 4-5 | Range: `voi` 0.6625, `fresh` 0.5875, `no_abstraction` 0.4875, `appearance_memory` 0.6750, `heuristic` 0.6750, provided `ceiling` 1.0; no learner saturates, costs sometimes exceed expected gain (no-probe decisions 6.5/40 median, max 15), so learners sit between floor and ceiling. Fair: same worlds/streams/actions/reward/budget/costs/availability; experiences, replays 0, update components, memory and CPU split separately; costs/net and probes reported separately; ceiling provided only. |
| 6-7 | Held out: complement/avoidance target never rewarded in discovery, globally fresh opaque appearances, new two-object scene with public costs/availability, 10 independent worlds x 3 model seeds; 180 per-world/per-seed rows and 18 per-seed medians reported; threshold share 1.0 all arms (no censoring in these lives), probe/non-probe and unnecessary-probe counts reported; deterministic traces repeat; common random worlds across arms; CPU shared host not citable; val only, never test. |
| 8-9 | One uninterrupted life per world carries need->signature knowledge from 24 noisy discovery episodes into the new application with 18-24 peak memory entries for abstraction arms, 27-99.5 updates, 0 replays, 40-133 new experiences and ~9-12 us/step decision CPU; no full world resident. Pre-registered outcomes: C1 met, C2 only partial/not met vs no_abstraction +0.175 (<0.2), C3 met (cost/unnecessary probes), C4 only literal small net +1.45 (success/threshold inconclusive), C5 met. Next smallest discriminator: test one higher-cost/availability regime or a second qualitatively different use of the same discovered property with a stronger no-probe/state-machine control, not more seeds of this scene and not a widened platform; if that fails report negative rather than widen scope. |
