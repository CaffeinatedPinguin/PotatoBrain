# I1 integrated life protocol: stages 1-6 and stages 1-3 `val` pilot (not citable)

Run 2026-12-15 on `task/i1a`, commit `local (not published)`, dirty: yes; image
`python:3.13.18-slim` (Python 3.13.18); shared host, so CPU/train timings are not citable.
Raw JSON stays outside git (git-ignored `lab/runs/`, not archived); settings, seeds and command:
[manifest](../results/i1-val-manifest.txt). Stages 1-3 were run as a small `val` pilot; stages
4-6 are registered here and not run. `test` is refused by `lab.i1_env` and `lab.i1_life`.

## Question and relation to existing experiments

Question: can one resident object with one uninterrupted life carry state from knowledge
acquisition through skill A to qualitatively different skill B using the existing components,
and which component or budget fails first? The new unit is the **integration of skills in one
resident/life stream with failure-cause ablations**, not another earlier single-mechanism
variant. Existing experiments compared one mechanism at a time: I0 one-stream context/overwrite
(`docs/experiments/screening-i0.md`), SF successor features/needs
(`screening-successor-features.md`, `screening-sf-extend.md`, `screening-sf-transfer.md`,
`screening-sf-dynamic.md`), E5a4 value-of-information choice (`screening-e5a4.md`), belief
currency (`screening-belief-currency.md`) and W3/new-skill retention (`screening-lab008.md`). I1
reuses those components through their public interfaces (no algorithm copies) and adds a
composite task C whose two required subtasks are a conjunction.

### Sources actually read (2026-12-15)

- Value-of-information entry, [Wikipedia](https://en.wikipedia.org/wiki/Value_of_information):
  "Value of information (VOI or VoI) is the amount a decision maker would be willing to pay for
  information prior to making a decision"; it cites Howard (1966), "Information Value Theory",
  IEEE Transactions on Systems Science and Cybernetics 2(1):22-26,
  doi:10.1109/TSSC.1966.300074 (the original paper was not independently read).
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  models "discover the structure in ensembles of items if learning of each item is gradual and
  interleaved with learning about other items"; the hippocampal system "permits rapid learning of
  new items without disrupting this structure". This motivates measuring valid old knowledge and
  interference in one life; it is not claimed as a tested mechanism here.

## Selected mechanism and environment

One simplest mechanism: a single `Resident` object holds both existing components for one
uninterrupted life: `skill_i0.I0Agent` around `skill_belief.TrackedContext` (or `ModelAgent`
overwrite ablation) for environment knowledge and skill A, plus the existing VOI agents for
information choice skill B. `lab/i1_env.py` provides the controlled family: an unknown 8-bit
transition world with hidden rules, a hidden 2-object/4-channel property world (public costs and
probe results, hidden good object and reliabilities), skill A depth-4 tasks, skill B episodes,
partial rule change (`CHANGED=2` via `skill_transfer.target_world`), a new detour family for
stage 6, and composite task C. C is explicitly a **conjunction** of two required subtasks
(identify the hidden good object and reach the transition goal), not an interaction; C episodes
are balanced between `hidden=0` and `hidden=1` by `lab/i1_env.balanced_episodes` so the 0.70
prior cannot solve it without skill B. The resident sees observations and task reward only, never
rules, reliabilities, the hidden object, stage labels or an experience order; no ready subgoals
or recipes are given. `ceiling` is the only marked oracle (true rules + privileged hidden
object); `scripted` is the marked scripted VOI reference.

## Registered protocol: stages 1-6

Stages 1-3 were run in this round; stages 4-6 are registered with criteria fixed here and not run.
"Delivered" counts observation events sent to the resident; "acquired" counts what the resident
can use on new probes/tasks/episodes without further learning. Counters are rendered separately:
per stage lived transitions, delivered observations, updates (model/reliability changes),
predictions (I0 predictor calls in stages 1-2; stage 3 has no predictor interface), replays
(measured `TrackedContext.replays`; VOI agents have no replay mechanism), timeouts, CPU, memory
(transition memory and VOI memory reported as separate fields of the same resident).

| Stage | Goal | Measure | Controls | Delivered vs acquired | Registered criterion before run |
|---|---|---|---|---|---|
| 1 knowledge | Learn hidden transition rules of the unknown world from a 32-pair stream | Held-out pair prediction accuracy on 16 unseen `(item, op)` pairs; lived/delivered/updates/predictions/replays; model memory; CPU | Context resident, overwrite ablation; scratch (no stage-1 stream, 0 delivered); random; marked true-rule ceiling | Delivered = 32 observations; acquired = held-out accuracy and updates, not delivery count | Acquired if held-out accuracy >= 0.5, >= scratch/random + 0.2, updates > 0; ceiling must be 1.0; ceiling gap >= 0.2 means below ceiling, else inconclusive |
| 2 skill A | Solve new depth-4 transition tasks with the learned model and planner | Solved rate on 4 life tasks (online observations) and 8 held-out tasks with learning disabled (after vs fresh), with per-world solved/task counts; experiences/delivered/updates/predictions/replays; CPU/memory | Resident, overwrite memory ablation, scratch planning from zero (no stage-1 knowledge), random floor, fresh individual on same held-out tasks, marked ceiling | Delivered = lived transition observations in tasks; acquired = held-out solved rate after vs fresh | Acquired if after-check >= 0.5, >= scratch/fresh + 0.2, ceiling after = 1.0; resident-ceiling gap < 0.2 or floor gap < 0.2 is inconclusive |
| 3 skill B | Learn which probe channels are informative under public costs/noise and infer the hidden good object across episodes | Success, net payoff, probes, info cost, unnecessary probes, timeouts on 30 episodes; 5-episode early/late learning curve; frozen held-out 10-episode after-life vs fresh; directly counted ticks/experiences/delivered, reliability updates, replays; CPU/memory | Resident `LearnedVoiAgent`, `no_voi` never-probe prior-majority, existing `always`, `threshold`, `cheapest_once`, marked `scripted` (true reliabilities), random action floor, scratch/fresh individual, marked privileged ceiling | Delivered = observed VOI ticks/probes; acquired = held-out success with fixed counts after life, plus reliability updates/counts | Acquired if after-life held-out success >= `no_voi`/fresh + 0.2 and > random, ceiling = 1.0; life success gap < 0.2 reported inconclusive; update count alone is not acquisition |
| 4 problem C (registered, not run) | Solve an unknown composite problem requiring object identification and transition planning (conjunction) | Composite success (both hidden object correct and transition goal reached) on hidden-balanced episodes, probe-choice and transition sub-scores, per-world counts, ticks/delivered/updates/replays, CPU/memory | A-only prior-majority (fixed object 0 + transition planning; ~0.5 on balanced hidden), B-only (VOI choice, no transition planning), random, fresh individual, marked ceiling (true rules + hidden object) | Delivered = all VOI and transition observations; acquired = joint success, which neither single skill achieves | C considered discriminating only if resident success >= 0.5 and exceeds both A-only and B-only by >= 0.2; ceiling = 1.0; balanced hidden and both hidden values in the unit test; unit test of the mechanism only does not count as a result |
| 5 partial rule change (registered, not run) | Adapt to a partial rule change (`CHANGED=2`) while keeping still-valid knowledge | Unchanged-rule accuracy/tasks, changed-rule recovery time/experiences, retention, contexts/replays/updates, CPU/memory | Context `TrackedContext`, overwrite `ModelAgent` ablation, existing belief `BeliefAgent`, fresh-on-changed control, marked true changed-rule ceiling | Delivered = continued life experiences after change; acquired = unchanged-valid knowledge retained plus changed rules recovered | Unchanged knowledge >= 0.8 and changed-rule held-out accuracy >= 0.8 within a fixed experience budget; context/belief loss > 0.2 vs control is a failure; ceiling/floor gaps < 0.2 inconclusive |
| 6 new problem vs fresh (registered, not run) | Solve a new detour-family problem after life and compare with a fresh individual given equal new experiences | Held-out detour solved rate fresh vs after-life, experiences needed, earlier A/B/C retention, CPU/memory | Fresh individual with same components and equal new experiences, random, overwrite/context, marked new-world true-rule ceiling | Delivered = equal new detour experiences for both; acquired = solved rate from life history plus retained earlier knowledge | After-life >= fresh + 0.2 on solved rate (or a recorded negative); if fresh >= 0.9 the comparison is ceiling-inconclusive |

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether existing knowledge/planning/VOI components compose in one resident object and uninterrupted life without recipes, and which stage/component first fails; one small `val` pilot (5 worlds x 3 seeds x 10 variants = 150 runs, stages 1-3), worth its low compute; not an architecture decision. |
| 1 | Claim: only this controlled 8-bit transition + 2-object/4-channel VOI family on `val`, stages 1-3; no claim about stages 4-6, `test`, general intelligence, or new algorithms; I1 integrates existing components and C is a conjunction. |
| 2 | Shortcuts/leakage: resident receives observations and task rewards only (items/ops/results; last probe action/result and public costs); no rules, reliabilities, hidden object, stage label, phase key or experience order; held-out pairs, tasks and episodes; `test` refused; composite observations never expose hidden object and C episodes are hidden-balanced; only marked ceiling has true rules/privileged object; deadlines/limits fixed. |
| 3 | Controls: random floor, scratch planning from zero (0 stage-1 delivery), strong simple VOI controls from `lab.e5a_voi` (`no_voi`, `always`, `threshold`, `cheapest_once`), marked `scripted`, fresh individual on held-out A/B, overwrite memory ablation, marked ceiling; the current solution (`TrackedContext` + `I0Agent` + `LearnedVoiAgent`) is the resident, not a new algorithm. |
| 4 | Discriminating difficulty: planned ceiling solves, random/scratch/fresh weak, resident between; stage-1 accuracy, A solved and B success all have headroom by construction; balanced C plus unit test rejects A-only prior-majority and B-only on both hidden values. |
| 5 | Fair comparison: same worlds, seeds, streams, tasks, episodes, action limits and budgets; experiences/delivered/updates/replays/CPU/memory apart; scratch intentionally has fewer stage-1 experiences and reports 0 delivered; fresh assessed without learning on the same held-out blocks; ceiling marked privileged and scripted marked scripted. |
| 6 | Generalization: held-out unseen pairs, task starts outside practice, held-out tasks/episodes (8 held-out tasks), new rules and detour family registered; only `val`, never `test`. |
| 7 | Outcomes/uncertainty: per-world-seed rows in JSON, per-seed medians with per-world task counts/spread in tables, fixed limits and timeouts, differences < 0.2 inconclusive; 5 worlds, 3 seeds, 8 held-out tasks and 10 held-out B episodes are small, boundary values flagged; timings on shared host are not citable. |
| 8 | Lifelong/cost: one `Resident` object per run with no reset between stages, transition and VOI memory separated; contexts/observations/log, VOI counts/memory, lived/delivered/updates/predictions, measured replays, CPU per stage; no offline training in the resident. |
| 9 | Next smallest discriminator: stage-4 composite C pilot with balanced-hidden A-only/B-only/fresh/ceiling controls; for B, longer life (30 -> 100 episodes) or larger held-out block because the 0.2 rule is not met on 30 episodes and strong simple controls tie on success; stage 5 is the first test of the context/overwrite ablation. |

## Results on `val` (stages 1-3; 5 worlds x seeds 0,1,2; per-seed medians over 5 worlds)

Tables below are rendered from the report JSON by `lab.i1_life.render_report`; values are medians
over 5 worlds per seed unless a per-world list is shown. `k_*` is stage 1, `A_*` stage 2 (solved
on life tasks; `A_after`/`A_fresh` on the frozen 8-task held-out block), `B_*` stage 3 (mean
per-episode success on 30 life episodes; `B_after`/`B_fresh` on the frozen 10-episode held-out
block; `B_early`/`B_late` first/last 5-episode block median across worlds; `B_curve` 5-episode
block medians). `exp`/`upd` are directly counted total ticks/observations and total updates in
the stage; `rep` is measured replays (0 in stages 1-3); predictions are I0 model.predict calls;
CPU is summed per stage in microseconds; shared-host timings are not citable.

| variant | seed | k_acc | k_lived | k_del | k_upd | k_pred | k_rep | A_solved | A_after | A_fresh | A_exp | A_upd | A_pred | A_rep | A_cpu_us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resident | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16660.5 |
| resident | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 19404.0 |
| resident | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 16890.4 |
| overwrite | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16313.4 |
| overwrite | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 18592.8 |
| overwrite | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 16587.2 |
| scratch | 0 | 0.000 | 0 | 0 | 0 | 16 | 0 | 0.000 | 0.250 | 0.000 | 26 | 26 | 3050 | 0 | 15327.6 |
| scratch | 1 | 0.000 | 0 | 0 | 0 | 16 | 0 | 0.250 | 0.125 | 0.000 | 27 | 27 | 3592 | 0 | 17139.6 |
| scratch | 2 | 0.000 | 0 | 0 | 0 | 16 | 0 | 0.000 | 0.250 | 0.000 | 30 | 30 | 3551 | 0 | 18179.4 |
| no_voi | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16605.9 |
| no_voi | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 19031.8 |
| no_voi | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 16815.3 |
| always | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16670.2 |
| always | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 18988.9 |
| always | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 16877.0 |
| threshold | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16597.0 |
| threshold | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 18964.4 |
| threshold | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 17072.2 |
| cheapest_once | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16603.8 |
| cheapest_once | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 18988.0 |
| cheapest_once | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 16837.7 |
| scripted | 0 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 21 | 21 | 1863 | 0 | 16650.6 |
| scripted | 1 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.625 | 0.000 | 24 | 24 | 2228 | 0 | 18959.4 |
| scripted | 2 | 0.625 | 32 | 32 | 32 | 16 | 0 | 0.750 | 0.875 | 0.000 | 23 | 23 | 2010 | 0 | 16860.2 |
| random | 0 | 0.000 | 32 | 32 | 0 | 16 | 0 | 0.000 | 0.000 | 0.000 | 32 | 0 | 0 | 0 | 190.5 |
| random | 1 | 0.000 | 32 | 32 | 0 | 16 | 0 | 0.000 | 0.000 | 0.000 | 32 | 0 | 0 | 0 | 193.0 |
| random | 2 | 0.000 | 32 | 32 | 0 | 16 | 0 | 0.000 | 0.000 | 0.000 | 32 | 0 | 0 | 0 | 192.4 |
| ceiling | 0 | 1.000 | 32 | 32 | 0 | 16 | 0 | 1.000 | 1.000 | 1.000 | 16 | 0 | 842 | 0 | 882.2 |
| ceiling | 1 | 1.000 | 32 | 32 | 0 | 16 | 0 | 1.000 | 1.000 | 1.000 | 16 | 0 | 842 | 0 | 893.9 |
| ceiling | 2 | 1.000 | 32 | 32 | 0 | 16 | 0 | 1.000 | 1.000 | 1.000 | 16 | 0 | 842 | 0 | 883.5 |

| variant | seed | B_success | B_net | B_cost | B_probes | B_unnec | B_exp | B_upd | B_timeouts | B_after | B_fresh | B_early | B_late | B_curve | B_cpu_us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| resident | 0 | 0.833 | 15.47 | 1.20 | 1.20 | 0.27 | 66 | 36 | 0 | 1.000 | 0.800 | 0.600 | 0.800 | 0.60->0.80->0.80->1.00->1.00->0.80 | 1437.7 |
| resident | 1 | 0.867 | 16.27 | 1.07 | 1.07 | 0.17 | 62 | 32 | 0 | 1.000 | 0.700 | 0.600 | 0.800 | 0.60->1.00->0.80->1.00->0.80->0.80 | 1355.0 |
| resident | 2 | 0.867 | 15.97 | 1.13 | 1.13 | 0.27 | 64 | 34 | 0 | 1.000 | 0.800 | 0.600 | 0.800 | 0.60->0.80->1.00->1.00->0.80->0.80 | 1389.7 |
| overwrite | 0 | 0.833 | 15.47 | 1.20 | 1.20 | 0.27 | 66 | 36 | 0 | 1.000 | 0.800 | 0.600 | 0.800 | 0.60->0.80->0.80->1.00->1.00->0.80 | 1435.7 |
| overwrite | 1 | 0.867 | 16.27 | 1.07 | 1.07 | 0.17 | 62 | 32 | 0 | 1.000 | 0.700 | 0.600 | 0.800 | 0.60->1.00->0.80->1.00->0.80->0.80 | 1310.0 |
| overwrite | 2 | 0.867 | 15.97 | 1.13 | 1.13 | 0.27 | 64 | 34 | 0 | 1.000 | 0.800 | 0.600 | 0.800 | 0.60->0.80->1.00->1.00->0.80->0.80 | 1350.5 |
| scratch | 0 | 0.833 | 15.47 | 1.20 | 1.20 | 0.27 | 66 | 36 | 0 | 1.000 | 0.800 | 0.600 | 0.800 | 0.60->0.80->0.80->1.00->1.00->0.80 | 1395.6 |
| scratch | 1 | 0.867 | 16.27 | 1.07 | 1.07 | 0.17 | 62 | 32 | 0 | 1.000 | 0.700 | 0.600 | 0.800 | 0.60->1.00->0.80->1.00->0.80->0.80 | 1303.0 |
| scratch | 2 | 0.867 | 15.97 | 1.13 | 1.13 | 0.27 | 64 | 34 | 0 | 1.000 | 0.800 | 0.600 | 0.800 | 0.60->0.80->1.00->1.00->0.80->0.80 | 1349.0 |
| no_voi | 0 | 0.700 | 14.00 | 0.00 | 0.00 | 0.00 | 30 | 0 | 0 | 0.700 | 0.700 | 0.800 | 0.600 | 0.80->0.60->1.00->0.40->0.80->0.60 | 53.6 |
| no_voi | 1 | 0.700 | 14.00 | 0.00 | 0.00 | 0.00 | 30 | 0 | 0 | 0.700 | 0.700 | 0.800 | 0.600 | 0.80->0.60->1.00->0.40->0.80->0.60 | 54.4 |
| no_voi | 2 | 0.700 | 14.00 | 0.00 | 0.00 | 0.00 | 30 | 0 | 0 | 0.700 | 0.700 | 0.800 | 0.600 | 0.80->0.60->1.00->0.40->0.80->0.60 | 53.5 |
| always | 0 | 0.867 | 10.33 | 7.00 | 4.00 | 3.00 | 150 | 0 | 0 | 0.900 | 0.900 | 1.000 | 0.800 | 1.00->0.80->1.00->0.80->0.80->0.80 | 243.2 |
| always | 1 | 0.867 | 10.33 | 7.00 | 4.00 | 3.00 | 150 | 0 | 0 | 0.900 | 0.900 | 1.000 | 0.800 | 1.00->0.80->1.00->0.80->0.80->0.80 | 242.8 |
| always | 2 | 0.867 | 10.33 | 7.00 | 4.00 | 3.00 | 150 | 0 | 0 | 0.900 | 0.900 | 1.000 | 0.800 | 1.00->0.80->1.00->0.80->0.80->0.80 | 243.1 |
| threshold | 0 | 0.800 | 12.43 | 3.53 | 2.03 | 1.53 | 91 | 0 | 0 | 0.800 | 0.800 | 0.800 | 0.800 | 0.80->0.80->1.00->0.80->0.80->0.80 | 212.5 |
| threshold | 1 | 0.800 | 12.43 | 3.53 | 2.03 | 1.53 | 91 | 0 | 0 | 0.800 | 0.800 | 0.800 | 0.800 | 0.80->0.80->1.00->0.80->0.80->0.80 | 212.0 |
| threshold | 2 | 0.800 | 12.43 | 3.53 | 2.03 | 1.53 | 91 | 0 | 0 | 0.800 | 0.800 | 0.800 | 0.800 | 0.80->0.80->1.00->0.80->0.80->0.80 | 211.3 |
| cheapest_once | 0 | 0.500 | 9.00 | 1.00 | 1.00 | 1.00 | 60 | 0 | 0 | 0.500 | 0.500 | 0.400 | 0.400 | 0.40->0.40->0.40->0.40->0.40->0.40 | 186.9 |
| cheapest_once | 1 | 0.500 | 9.00 | 1.00 | 1.00 | 1.00 | 60 | 0 | 0 | 0.500 | 0.500 | 0.400 | 0.400 | 0.40->0.40->0.40->0.40->0.40->0.40 | 187.2 |
| cheapest_once | 2 | 0.500 | 9.00 | 1.00 | 1.00 | 1.00 | 60 | 0 | 0 | 0.500 | 0.500 | 0.400 | 0.400 | 0.40->0.40->0.40->0.40->0.40->0.40 | 185.7 |
| scripted | 0 | 0.967 | 17.43 | 1.87 | 1.47 | 0.00 | 74 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00->1.00->1.00->1.00->1.00->1.00 | 1255.7 |
| scripted | 1 | 0.967 | 17.43 | 1.87 | 1.47 | 0.00 | 74 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00->1.00->1.00->1.00->1.00->1.00 | 1251.4 |
| scripted | 2 | 0.967 | 17.43 | 1.87 | 1.47 | 0.00 | 74 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00->1.00->1.00->1.00->1.00->1.00 | 1260.9 |
| random | 0 | 0.467 | 4.93 | 4.40 | 2.80 | 2.10 | 114 | 0 | 0 | 0.300 | 0.600 | 0.400 | 0.600 | 0.40->0.60->0.60->0.40->0.40->0.60 | 260.6 |
| random | 1 | 0.600 | 6.83 | 5.17 | 2.97 | 2.23 | 118 | 0 | 1 | 0.500 | 0.400 | 0.400 | 0.600 | 0.40->0.60->0.60->0.40->0.60->0.60 | 269.0 |
| random | 2 | 0.600 | 7.90 | 4.10 | 2.40 | 1.80 | 102 | 0 | 0 | 0.400 | 0.600 | 0.600 | 0.600 | 0.60->0.60->0.80->0.60->0.60->0.60 | 236.6 |
| ceiling | 0 | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 30 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00->1.00->1.00->1.00->1.00->1.00 | 57.3 |
| ceiling | 1 | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 30 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00->1.00->1.00->1.00->1.00->1.00 | 57.5 |
| ceiling | 2 | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 30 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00->1.00->1.00->1.00->1.00->1.00 | 57.8 |

| variant | seed | cpu_us | replays | contexts | obs | rules | log | voi_counts | voi_memory |
|---|---|---|---|---|---|---|---|---|---|
| resident | 0 | 20382.3 | 0 | 1.0 | 53.0 | 0.0 | 53.0 | 36 | 12.0 |
| resident | 1 | 22793.8 | 0 | 1.0 | 56.0 | 0.0 | 56.0 | 32 | 12.0 |
| resident | 2 | 20539.8 | 0 | 1.0 | 55.0 | 0.0 | 55.0 | 34 | 14.0 |
| overwrite | 0 | 19864.2 | 0 | 1.0 | 53.0 | 0.0 | 0.0 | 36 | 12.0 |
| overwrite | 1 | 21850.7 | 0 | 1.0 | 56.0 | 0.0 | 0.0 | 32 | 12.0 |
| overwrite | 2 | 20068.8 | 0 | 1.0 | 55.0 | 0.0 | 0.0 | 34 | 14.0 |
| scratch | 0 | 16904.4 | 0 | 1.0 | 26.0 | 0.0 | 26.0 | 36 | 12.0 |
| scratch | 1 | 18478.9 | 0 | 1.0 | 27.0 | 0.0 | 27.0 | 32 | 12.0 |
| scratch | 2 | 19697.3 | 0 | 1.0 | 30.0 | 0.0 | 30.0 | 34 | 14.0 |
| no_voi | 0 | 18916.9 | 0 | 1.0 | 53.0 | 0.0 | 53.0 | 0 | 0.0 |
| no_voi | 1 | 20898.5 | 0 | 1.0 | 56.0 | 0.0 | 56.0 | 0 | 0.0 |
| no_voi | 2 | 19121.2 | 0 | 1.0 | 55.0 | 0.0 | 55.0 | 0 | 0.0 |
| always | 0 | 19174.0 | 0 | 1.0 | 53.0 | 0.0 | 53.0 | 0 | 0.0 |
| always | 1 | 21113.3 | 0 | 1.0 | 56.0 | 0.0 | 56.0 | 0 | 0.0 |
| always | 2 | 19360.1 | 0 | 1.0 | 55.0 | 0.0 | 55.0 | 0 | 0.0 |
| threshold | 0 | 19064.7 | 0 | 1.0 | 53.0 | 0.0 | 53.0 | 0 | 0.0 |
| threshold | 1 | 21006.3 | 0 | 1.0 | 56.0 | 0.0 | 56.0 | 0 | 0.0 |
| threshold | 2 | 19522.7 | 0 | 1.0 | 55.0 | 0.0 | 55.0 | 0 | 0.0 |
| cheapest_once | 0 | 19091.1 | 0 | 1.0 | 53.0 | 0.0 | 53.0 | 0 | 0.0 |
| cheapest_once | 1 | 21046.1 | 0 | 1.0 | 56.0 | 0.0 | 56.0 | 0 | 0.0 |
| cheapest_once | 2 | 19283.6 | 0 | 1.0 | 55.0 | 0.0 | 55.0 | 0 | 0.0 |
| scripted | 0 | 20103.0 | 0 | 1.0 | 53.0 | 0.0 | 53.0 | 0 | 6.0 |
| scripted | 1 | 22095.7 | 0 | 1.0 | 56.0 | 0.0 | 56.0 | 0 | 6.0 |
| scripted | 2 | 20408.9 | 0 | 1.0 | 55.0 | 0.0 | 55.0 | 0 | 6.0 |
| random | 0 | 573.5 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0.0 |
| random | 1 | 586.5 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0.0 |
| random | 2 | 553.2 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 0.0 |
| ceiling | 0 | 1113.0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 |
| ceiling | 1 | 1130.3 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 |
| ceiling | 2 | 1113.8 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 1.0 |

Per-world lists (world order): A life solved/tasks, A held-out after hits/tasks, B life success.

| variant | seed | A_life_worlds | A_after_worlds | B_success_worlds |
|---|---|---|---|---|
| resident | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 0.90,0.80,0.83,0.83,0.83 |
| resident | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 0.90,0.80,0.87,0.87,0.90 |
| resident | 2 | 3/4,0/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 0.83,0.77,0.87,0.87,0.87 |
| overwrite | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 0.90,0.80,0.83,0.83,0.83 |
| overwrite | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 0.90,0.80,0.87,0.87,0.90 |
| overwrite | 2 | 3/4,0/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 0.83,0.77,0.87,0.87,0.87 |
| scratch | 0 | 0/4,1/4,0/4,0/4,2/4 | 2/8,1/8,3/8,6/8,0/8 | 0.90,0.80,0.83,0.83,0.83 |
| scratch | 1 | 1/4,0/4,2/4,1/4,0/4 | 0/8,2/8,3/8,1/8,1/8 | 0.90,0.80,0.87,0.87,0.90 |
| scratch | 2 | 2/4,0/4,0/4,0/4,0/4 | 1/8,2/8,2/8,2/8,1/8 | 0.83,0.77,0.87,0.87,0.87 |
| no_voi | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 0.73,0.70,0.70,0.67,0.67 |
| no_voi | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 0.73,0.70,0.70,0.67,0.67 |
| no_voi | 2 | 3/4,0/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 0.73,0.70,0.70,0.67,0.67 |
| always | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 0.93,0.87,0.90,0.80,0.83 |
| always | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 0.93,0.87,0.90,0.80,0.83 |
| always | 2 | 3/4,0/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 0.93,0.87,0.90,0.80,0.83 |
| threshold | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 0.80,0.80,0.80,0.70,0.77 |
| threshold | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 0.80,0.80,0.80,0.70,0.77 |
| threshold | 2 | 3/4,0/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 0.80,0.80,0.80,0.70,0.77 |
| cheapest_once | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 0.57,0.47,0.53,0.37,0.50 |
| cheapest_once | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 0.57,0.47,0.53,0.37,0.50 |
| cheapest_once | 2 | 3/4,1/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 0.57,0.47,0.53,0.37,0.50 |
| scripted | 0 | 3/4,1/4,3/4,3/4,3/4 | 8/8,8/8,5/8,3/8,4/8 | 1.00,0.97,0.97,0.97,0.93 |
| scripted | 1 | 3/4,1/4,2/4,3/4,3/4 | 8/8,6/8,5/8,3/8,4/8 | 1.00,0.97,0.97,0.97,0.93 |
| scripted | 2 | 3/4,0/4,3/4,3/4,3/4 | 8/8,7/8,7/8,5/8,4/8 | 1.00,0.97,0.97,0.97,0.93 |
| random | 0 | 0/4,0/4,0/4,0/4,0/4 | 0/8,0/8,0/8,0/8,0/8 | 0.47,0.57,0.37,0.33,0.60 |
| random | 1 | 0/4,0/4,0/4,0/4,0/4 | 0/8,0/8,0/8,0/8,0/8 | 0.60,0.63,0.50,0.53,0.60 |
| random | 2 | 0/4,0/4,0/4,0/4,0/4 | 0/8,0/8,0/8,0/8,0/8 | 0.57,0.60,0.67,0.77,0.57 |
| ceiling | 0 | 4/4,4/4,4/4,4/4,4/4 | 8/8,8/8,8/8,8/8,8/8 | 1.00,1.00,1.00,1.00,1.00 |
| ceiling | 1 | 4/4,4/4,4/4,4/4,4/4 | 8/8,8/8,8/8,8/8,8/8 | 1.00,1.00,1.00,1.00,1.00 |
| ceiling | 2 | 4/4,4/4,4/4,4/4,4/4 | 8/8,8/8,8/8,8/8,8/8 | 1.00,1.00,1.00,1.00,1.00 |

### What the pilot shows and what it does not

- **Stage 1 knowledge is acquired above floor but below ceiling.** Resident/overwrite/`no_voi`/
  control variants reach held-out accuracy 0.625 on all seeds (32 delivered = 32 lived, 32
  updates, 16 predictions, 0 measured replays) versus scratch/random 0.000 and marked ceiling
  1.000; gap to ceiling 0.375 > 0.2. Delivered events (32) are not the acquired measure: 0.625
  held-out accuracy is partial knowledge.
- **Skill A works after stage 1; planning from zero fails; seed 2 is ceiling-inconclusive.**
  Resident solves 0.750 of life tasks and held-out medians 0.625/0.625/0.875 (after vs fresh
  0.000 on all seeds; ceiling 1.000). Seeds 0-1 are below ceiling (gap 0.375 > 0.2); seed 2 has
  gap 0.125 < 0.2 and is **ceiling-inconclusive** under the registered criterion. The 8-task
  block has 0.125 steps and per-world counts show spread (some worlds 8/8 at ceiling, some
  3/8); no single-task claim is made. Scratch (no stage-1 stream) solves 0.000/0.250/0.000 life
  and 0.250/0.125/0.250 held-out; random 0.000. The failure cause of scratch is absent prior
  knowledge, not the planner: resident and scratch share the same `I0Agent`/`TrackedContext`
  code; replays are measured (0 in stages 1-3 because no contradiction; unit test forces a
  context switch and observes replays > 0).
- **Context/overwrite ablation is inactive in stages 1-3.** Resident and overwrite match every
  stage 1-3 metric because no rule change was encountered; the context component can only be
  tested by stage 5. This is a recorded negative/untested boundary, not evidence that context
  helps.
- **Skill B learns useful channels; strong simple controls tie or differ within 0.2 on
  success.** Resident success is 0.833/0.867/0.867, net 15.47/16.27/15.97, cost/probes
  1.07-1.20, unnecessary 0.17-0.27, 32-36 reliability updates, 0 timeouts; early block 0.600 ->
  late 0.800 on all seeds (curve rises, though noisy). Comparisons on the same 30 episodes:
  `no_voi` 0.700 (gap 0.133-0.167 < 0.2 inconclusive; net 14.00); `always` 0.867 (ties
  success, but cost 7.00, probes 4.00, unnecessary 3.00, net 10.33); `threshold` 0.800 (gap
  0.067 < 0.2; cost 3.53, unnecessary 1.53, net 12.43); `cheapest_once` 0.500 (gap 0.333-0.367
  > 0.2 better); marked `scripted` 0.967 given true reliabilities (gap 0.100-0.133 < 0.2;
  net 17.43, cost 1.87, unnecessary 0.00); random 0.467-0.600 (gap > 0.2 on all seeds; one
  timeout on seed 1); marked ceiling 1.000 (gap 0.133-0.167 < 0.2 inconclusive). After-life
  held-out success is 1.000 vs fresh 0.800/0.700/0.800 and `no_voi` 0.700 (fresh gap 0.100-0.300,
  median 0.200 exactly at the boundary; no_voi gap 0.300; 10-episode block is small), so the
  acquired-reliability claim is at the boundary, not decisive, and the life success gain is
  inconclusive.
- **Environment range and controls.** Random, scratch and fresh controls are weak (A floor
  0-0.25; B 0.47-0.60), the marked ceiling solves 1.0 on all stages, and the resident is
  intermediate on stage 1/A; on B success the resident is close to strong controls and
  ceiling (gaps < 0.2) while paying far less than `always`/`threshold`, so B is not a decisive
  separator at 30 episodes. `scripted` is marked as given true reliabilities and is not a
  resident competitor.
- **Cost and memory.** Resident total CPU is about 20-23 ms per life run (x1000 us; random
  about 0.55-0.59 ms), observation memory is 53-56 exact entries in one context plus 32-36 VOI
  reliability counts and 12-14 VOI memory entries (always/threshold/cheapest/scripted have 0
  learned counts), measured replays 0, predictions/updates/timeouts reported apart; timings are
  from a shared host and not citable.
- **Not shown / not run:** stages 4-6; C is explicitly a conjunction and is only unit-tested
  on balanced hidden episodes (A-only prior-majority succeeds on hidden=0 and fails hidden=1,
  B-only fails both, combined succeeds both); its success rate is not measured. Also not run:
  `test`, larger worlds, longer B life, and any architecture ranking.

## Research validity (after)

| # | Check against the recorded runs |
|---|---|
| 0-1 | New knowledge: one `Resident` object carries both components through stages 1-3 without reset; stage 1 gives partial knowledge (0.625 vs 0/1), stage A is above scratch/fresh and below ceiling on seeds 0-1, seed 2 is ceiling-inconclusive (gap 0.125), and stage B succeeds above random/cheapest but is inconclusive (<0.2) versus `no_voi`, `always`, `threshold`, marked `scripted` and ceiling; net/cost/unnecessary separate the controls. Claim limited to this 8-bit/2-object val family, stages 1-3. |
| 2-3 | No hidden state, rule, reliability, stage label or phase key reaches the resident; unit tests check the resident VOI has no `set_episode`/`set_reliabilities`, only ceiling has `TrueRules`/`PrivilegedVoiAgent`, and C episodes are hidden-balanced with both hidden values tested. Strong controls include existing `no_voi`, `always`, `threshold`, `cheapest_once`, marked `scripted`, random, scratch, fresh and marked ceiling; overwrite equals resident because no change occurred yet (stage 5 registered). |
| 4-5 | Range: floor controls 0-0.25 A and 0.47-0.60 B, resident 0.75 A and 0.867 B, ceiling 1.0; B success resident-ceiling gap 0.133 < 0.2 and B life gaps to `no_voi`/`always`/`threshold`/`scripted` < 0.2 are explicitly inconclusive; A seed 2 ceiling gap 0.125 is ceiling-inconclusive; A per-world counts expose spread. Same worlds/tasks/episodes/budgets; delivered, updates, predictions, replays, timeouts, CPU and separate transition/VOI memory reported; scratch's missing stage-1 delivery explicit. |
| 6-8 | Held-out pairs, starts outside practice, 8 held-out tasks, 10 held-out B episodes, `val` only; 5 worlds x 3 seeds per-seed rows in JSON, per-world lists in tables; small world/episode limits flagged. One uninterrupted resident per run; no reset between stages (tested with patched stages asserting one object identity); transition and VOI memory separate; measured replays 0 in stages 1-3. |
| 9 | Unresolved: stage-4 composite C not measured; B needs a longer life (100 episodes) or a larger held-out block to separate from `always`/`threshold`/`scripted`/ceiling; context/belief memory awaits stage 5. Next smallest test: run registered stage 4 with balanced-hidden A-only/B-only/fresh/ceiling controls; then repeat stage 3 at 100 episodes if B discrimination is needed before stage 4. |
