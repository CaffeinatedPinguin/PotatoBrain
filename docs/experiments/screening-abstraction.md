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
