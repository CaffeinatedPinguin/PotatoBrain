# Causal screening: own interventions and counterfactuals (`val`, not citable)

Run 2026-12-15 on `task/ca1`, commit `local (not published)` (base `7f47e39`); dirty: yes;
image `python:3.13.18-slim` (Python 3.13.18); shared host/Docker, CPU/train timings are not
citable; raw JSON stays outside git (`lab/runs/causal-val.json`, not committed); commands, seeds
and settings are in the [manifest](../results/skill/causal-val-manifest.txt).

## Design

**Question.** Can an observer that only ever sees two correlated events tell whether the
correlation is one direction of causation, the reverse direction, or a latent common cause
(and in a new three-variable family distinguish chain directions from a fork), by choosing its
own interventions, and can it then answer a simple counterfactual "what if I had done..."?
This is a qualitatively new question, not another memory, planning or successor-feature variant:
`lab/e5a_voi.py` / [screening-e5a4.md](screening-e5a4.md) choose information actions about an
unknown object property with given binary schema, `lab/e5a*.py`, `lab/skill_evidence.py` and
`lab/skill_belief.py` update feature/rule memories under noise or change; none represents
causal structure, treats observation and intervention as different data, or evaluates a
counterfactual. The new module is `lab/skill_causal.py`; it reuses `lab.env` split/seed handling
and the net-VOI rule/payoff (`PAYOFF * expected accuracy gain - cost`) from `lab/e5a_voi.py`
(PR #123) in the `voi` control, generalized from a binary object to the posterior over causal
structures.

**Literature read (2026-12-15, metadata/abstracts through OpenAlex/DOI; no guessing).**
Pearl (2009), *Causality: Models, Reasoning, and Inference* (2nd ed., Cambridge University
Press, ISBN 978-0521895606; confirmed via the 2nd-edition review https://arxiv.org/abs/2308.05451):
structural causal models distinguish observation from intervention (`do`) and support
counterfactuals; this pilot uses the simple abduction-action-prediction form on its tiny
structural models. Gopnik, Glymour, Sobel, Schulz, Kushnir & Danks (2004), "A theory of causal
learning in children: causal maps and Bayes nets", *Psychological Review* 111(1):3-32,
https://doi.org/10.1037/0033-295X.111.1.3: children recover causal maps/Bayes nets and
2-4-year-olds construct new maps consistent with the formalism. Bramley, Dayan, Griffiths &
Lagnado (2017), "Formalizing Neurath's ship: Approximate algorithms for online causal learning",
*Psychological Review*, https://doi.org/10.1037/rev0000061: online causal structure learning
with informative intervention choices. Bramley, Gerstenberg, Mayrhofer & Lagnado (2018),
"Time in causal structure learning", *Journal of Experimental Psychology: Learning, Memory, and
Cognition*, https://doi.org/10.1037/xlm0000548: temporal order and intervals inform Bayesian
chain/fork structure. Eberhardt & Scheines (2007), "Interventions and Causal Inference",
*Philosophy of Science* 74(5):981-995, https://doi.org/10.1086/525638: hard and soft
interventions; the optimal intervention depends on the experimental setup and assumptions.

**One simplest mechanism.** Binary structural causal models with one uniform root (or one latent
uniform root) and independent copy-with-flip edges; the noise probability is a public task
parameter (0.0, 0.1, 0.25), as costs are public. All chain edges and the directed `pair` edges
`x->y` / `y->x` use that public noise; the `pair` common-cause hypothesis has an edge-specific
noise parameter: `c->x` is deterministic (noise 0) and `c->y` uses the public noise, which makes
its passive joint `P(x=y)=1-noise` identical to `x->y` and `y->x` (built into the candidate
schema and documented in the manifest). Every hypothesis in a variant has the *same*
passive joint distribution, so passive observation carries zero structural information; only
`do(variable=value)` cuts the incoming edge and separates them. `pair` (`x, y`, costs `x=1,y=2`)
has hypotheses `x->y`, `y->x`, latent common cause `c->x,c->y`; `chain` (`x, m, y`, costs
`x=1,m=2,y=3`) has `x->m->y`, `y->m->x` and fork `m->x,m->y` (all three have the same undirected
path factorization, hence the same passive distribution). The agent (`causal`) keeps a Bayesian
posterior by exact likelihoods, picks the intervention with the largest expected reduction of
0-1 explanation loss, stops at posterior `>= 0.9` or after 12 interactions, and answers the
explanation. The counterfactual query gives a passive context and `do(variable=flipped value)`,
asks for a target variable; the agent runs abduction (infer hidden noise bits from the context),
action, prediction on its MAP structure. Built in: candidate structures, binary schema, noise
rate, costs, Bayesian likelihood and counterfactual equations; learned in life: all posterior
weights from the agent's own observation/intervention outcomes; there is no oracle, no hidden
truth access, no curiosity reward (all non-terminal step rewards are 0; the terminal reward is 1
only for the correct explanation), no delivered trial sequence. The marked `ceiling` knows the
hidden structure and answers immediately.

**Controls, variants, measures.** Controls on identical worlds/actions/costs/prior:
`correlational` (same Bayesian schema but only passive observations, 0 interventions),
`random` (same schema/stopping rule, uniformly random interventions), `voi` (same learner and
expected accuracy gain but net VOI `PAYOFF=20` from `lab/e5a_voi.py` minus public intervention
cost), plus marked `ceiling`. Variants: `pair` and held-out new structure `chain`; noises
0.0/0.1/0.25; 3 model seeds (seeded RNG for action and tie choices; `random` draws its whole
intervention trajectory from it) x 120 `val` episodes with balanced hypotheses.
Measures: explanation accuracy, counterfactual accuracy, interventions, cost, passive actions,
experiences/ticks, replays (0), updates, action and update-branch CPU, peak memory entries,
timeouts, per-seed rows, per-episode spread and paired per-world bootstrap 95% CIs; differences
below 0.2 are inconclusive. `test` is refused in `evaluate`, `run`, `evaluate_agent` and CLI.

**Pilot criteria fixed before the run.** At noise 0.1 on both `pair` and `chain`, `causal`
should exceed `correlational` by at least 0.2 in explanation accuracy and in counterfactual
accuracy; `ceiling` should be 1.0/1.0 with 0 interventions and 0 cost; report robustness at
noise 0.0 and 0.25, intervention counts/costs, and per-seed results. A negative result at any
level is a valid outcome; no parameter tuning or `test` split will be used.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether the resident mechanism can turn its own interventions into causal-structure identification and counterfactual answers on observationally equivalent graphs, at bounded cost and under noise; one small `val` pilot, not an architecture decision. |
| 1 | Claim: supports only these tiny binary structural families, known noise/cost schema and terminal explanation reward; not general causal discovery, real-world causal inference, resident integration or general intelligence. |
| 2 | Shortcuts/leakage: passive distribution identical across hypotheses (verified in tests), so correlation without intervention is at chance; observations carry values only, hidden structure is never passed; agents have no `set_episode` (only marked `ceiling`), no hidden truth/seed/split; no curiosity reward; `test` refused; costs and noise public equally to all arms. |
| 3 | Controls: correlational (no intervention), random interventions with same learner/stopping rule, net-VOI evidence-action control generalized from `lab/e5a_voi.py`, marked ceiling; all use the same worlds, action set and feedback. |
| 4 | Discriminating difficulty: passive chance is 1/3 explanation; marked ceiling 1.0; 3 hypotheses require more than one variable intervention for `common` and fork/chain, so a fixed one-variable shortcut is insufficient; noise 0/0.1/0.25 tests degradation without saturating all controls; differences <0.2 inconclusive. |
| 5 | Fair comparison: identical hidden worlds, action set, costs, noise and seeds; same observation-only feedback and stopping rule for causal/random/voi; experiences, replays (0), updates, CPU and memory reported separately; no tuning budget to rescue a sub-0.2 difference. |
| 6 | Generalization: held-out `chain` structure family (three observed variables, fork vs two chain orientations) uses the same agent code/schema without refitting; noise levels 0/0.1/0.25; `val` only, never `test`. |
| 7 | Outcomes/uncertainty: 3 model seeds x 120 episodes (40 per hypothesis) per variant/noise, per-seed rows, per-episode worlds, per-episode spread, paired per-world bootstrap 95% CIs, block curves, failures/timeouts; differences below 0.2 inconclusive. |
| 8 | Lifelong/cost: no lifelong residents; episodes reset the structural posterior because the hidden structure changes per episode, so this measures within-episode acquisition cost: experiences, interventions and their public cost, updates, CPU, memory; cross-episode carry is not claimed. |
| 9 | Next smallest discriminator: if causal separates all structures and counterfactuals above correlational by >=0.2 at noise 0.1 and stays robust at 0.25, next test non-stationary structure/reversal and integration into one resident's uninterrupted life; if it fails, report the failure and test richer structure/hypothesis learning instead of tuning `val`. |

## Results on `val`

Raw JSON stays outside git (`lab/runs/causal-val.json`, not archived); canonical compact JSON
hash `080302766b1297c491026a8a00b3f6a31ca5a7cd6b4900e1a3063cfd85a6c9b1`; command, seeds and
settings in the [manifest](../results/skill/causal-val-manifest.txt). All tables and the hash
below come from this one JSON run. 120 `val` episodes per
seed x 3 model seeds (360 per agent/variant/noise; hypotheses
balanced 120 each over seeds); medians over seeds. Columns: `expl` explanation accuracy, `cf`
counterfactual accuracy, `intr` interventions/episode, `cost` intervention-cost units/episode,
`exp` experiences (world samples)/episode, `repl` replays (always 0), `upd` posterior updates,
`mem` peak memory entries, `cpu` action microseconds/act, `train` update-branch microseconds/
episode (shared host, timings not citable). `ceiling` is the marked privileged oracle.

| variant | noise | agent | expl | cf | intr | cost | exp | repl | upd | mem | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pair | 0.0 | causal | 0.950 | 0.975 | 4.875 | 7.24 | 5.875 | 0 | 4.875 | 5 | 64.3 | 34.0 |
| pair | 0.0 | correlational | 0.325 | 0.525 | 0.000 | 0.00 | 13.000 | 0 | 0.000 | 5 | 3.4 | 0.0 |
| pair | 0.0 | random | 0.925 | 0.958 | 7.600 | 11.47 | 8.600 | 0 | 5.250 | 5 | 13.2 | 52.1 |
| pair | 0.0 | voi | 0.825 | 0.892 | 3.217 | 4.27 | 4.217 | 0 | 3.217 | 5 | 75.5 | 22.6 |
| pair | 0.0 | ceiling | 1.000 | 1.000 | 0.000 | 0.00 | 1.000 | 0 | 0.000 | 4 | 2.5 | 0.0 |
| pair | 0.1 | causal | 0.733 | 0.833 | 3.950 | 6.08 | 4.950 | 0 | 3.950 | 5 | 75.7 | 28.1 |
| pair | 0.1 | correlational | 0.325 | 0.525 | 0.000 | 0.00 | 13.000 | 0 | 0.000 | 5 | 3.4 | 0.0 |
| pair | 0.1 | random | 0.817 | 0.892 | 9.967 | 14.78 | 10.967 | 0 | 9.967 | 5 | 13.5 | 69.0 |
| pair | 0.1 | voi | 0.642 | 0.733 | 2.633 | 3.66 | 3.633 | 0 | 2.633 | 5 | 79.3 | 18.8 |
| pair | 0.1 | ceiling | 1.000 | 1.000 | 0.000 | 0.00 | 1.000 | 0 | 0.000 | 4 | 2.5 | 0.0 |
| pair | 0.25 | causal | 0.492 | 0.658 | 3.117 | 4.67 | 4.117 | 0 | 3.117 | 5 | 76.2 | 22.3 |
| pair | 0.25 | correlational | 0.325 | 0.525 | 0.000 | 0.00 | 13.000 | 0 | 0.000 | 5 | 3.4 | 0.0 |
| pair | 0.25 | random | 0.658 | 0.800 | 11.942 | 17.93 | 12.942 | 0 | 11.942 | 5 | 13.7 | 83.4 |
| pair | 0.25 | voi | 0.342 | 0.533 | 1.000 | 1.00 | 2.000 | 0 | 1.000 | 5 | 78.3 | 7.3 |
| pair | 0.25 | ceiling | 1.000 | 1.000 | 0.000 | 0.00 | 1.000 | 0 | 0.000 | 4 | 2.5 | 0.0 |
| chain | 0.0 | causal | 0.975 | 1.000 | 3.067 | 6.13 | 4.067 | 0 | 3.067 | 5 | 138.9 | 22.6 |
| chain | 0.0 | correlational | 0.325 | 0.533 | 0.000 | 0.00 | 13.000 | 0 | 0.000 | 5 | 3.4 | 0.0 |
| chain | 0.0 | random | 0.967 | 0.983 | 5.875 | 11.75 | 6.875 | 0 | 4.992 | 5 | 13.3 | 42.0 |
| chain | 0.0 | voi | 0.908 | 0.950 | 2.142 | 4.28 | 3.142 | 0 | 2.142 | 5 | 153.2 | 15.7 |
| chain | 0.0 | ceiling | 1.000 | 1.000 | 0.000 | 0.00 | 1.000 | 0 | 0.000 | 4 | 2.5 | 0.0 |
| chain | 0.1 | causal | 0.767 | 0.842 | 2.758 | 5.40 | 3.758 | 0 | 2.758 | 5 | 179.7 | 19.8 |
| chain | 0.1 | correlational | 0.325 | 0.533 | 0.000 | 0.00 | 13.000 | 0 | 0.000 | 5 | 3.4 | 0.0 |
| chain | 0.1 | random | 0.867 | 0.925 | 8.992 | 18.14 | 9.992 | 0 | 8.992 | 5 | 13.8 | 63.6 |
| chain | 0.1 | voi | 0.700 | 0.800 | 1.700 | 3.24 | 2.700 | 0 | 1.700 | 5 | 185.4 | 12.4 |
| chain | 0.1 | ceiling | 1.000 | 1.000 | 0.000 | 0.00 | 1.000 | 0 | 0.000 | 4 | 2.6 | 0.0 |
| chain | 0.25 | causal | 0.567 | 0.692 | 2.325 | 4.67 | 3.325 | 0 | 2.325 | 5 | 184.9 | 17.5 |
| chain | 0.25 | correlational | 0.325 | 0.533 | 0.000 | 0.00 | 13.000 | 0 | 0.000 | 5 | 3.4 | 0.0 |
| chain | 0.25 | random | 0.650 | 0.800 | 11.592 | 23.23 | 12.592 | 0 | 11.592 | 5 | 14.0 | 82.4 |
| chain | 0.25 | voi | 0.483 | 0.683 | 1.125 | 2.12 | 2.125 | 0 | 1.125 | 5 | 188.7 | 8.8 |
| chain | 0.25 | ceiling | 1.000 | 1.000 | 0.000 | 0.00 | 1.000 | 0 | 0.000 | 4 | 2.5 | 0.0 |

### Per-seed rows (seeds 0/1/2 as slash-separated arrays) for all non-privileged agents

`causal`, `correlational` and `voi` differ across seeds through seeded tie breaks; `random` draws
its whole intervention trajectory from the model-seed RNG, not only ties. `ceiling` behavior is
identical across seeds (1.000/1.000, 0 interventions, 0 cost, 1 experience, 0 updates, 4 memory
entries) and only its timing varies. All agents have `timeouts=0`, `replays=0`, peak memory 5
entries for the non-ceiling agents, `passive=0` except `correlational` (`passive=12`,
`experiences=13`); for the other agents `experiences=1+interventions`. Arrays are seeds 0/1/2.

| variant | noise | agent | expl | cf | intr | cost | exp | upd | cpu | train |
|---|---|---|---|---|---|---|---|---|---|---|
| pair | 0.0 | causal | 0.958/0.925/0.950 | 0.975/0.967/0.983 | 4.88/4.80/4.88 | 7.28/7.17/7.24 | 5.88/5.80/5.88 | 4.88/4.80/4.88 | 64.7/64.3/64.3 | 34.6/33.8/34.0 |
| pair | 0.0 | correlational | 0.325/0.300/0.392 | 0.508/0.525/0.625 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 13.00/13.00/13.00 | 0.00/0.00/0.00 | 3.4/3.4/3.4 | 0.0/0.0/0.0 |
| pair | 0.0 | random | 0.908/0.925/0.925 | 0.975/0.958/0.950 | 7.35/7.60/7.68 | 10.99/11.51/11.47 | 8.35/8.60/8.68 | 5.33/5.03/5.25 | 13.3/13.2/13.2 | 50.9/52.1/52.5 |
| pair | 0.0 | voi | 0.867/0.825/0.825 | 0.900/0.892/0.875 | 3.17/3.22/3.25 | 4.20/4.28/4.27 | 4.17/4.22/4.25 | 3.17/3.22/3.25 | 74.6/75.5/75.8 | 22.5/22.6/23.1 |
| pair | 0.1 | causal | 0.725/0.733/0.742 | 0.833/0.808/0.850 | 3.79/3.95/4.13 | 5.76/6.08/6.38 | 4.79/4.95/5.13 | 3.79/3.95/4.13 | 75.7/75.7/75.5 | 27.0/28.1/29.2 |
| pair | 0.1 | correlational | 0.325/0.300/0.392 | 0.508/0.525/0.625 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 13.00/13.00/13.00 | 0.00/0.00/0.00 | 3.4/3.4/3.4 | 0.0/0.0/0.0 |
| pair | 0.1 | random | 0.825/0.817/0.775 | 0.892/0.875/0.900 | 9.87/10.35/9.97 | 14.77/15.70/14.78 | 10.87/11.35/10.97 | 9.87/10.35/9.97 | 13.6/13.5/13.4 | 69.0/71.4/68.9 |
| pair | 0.1 | voi | 0.642/0.608/0.700 | 0.733/0.717/0.825 | 2.62/2.63/2.67 | 3.60/3.66/3.74 | 3.62/3.63/3.67 | 2.62/2.63/2.67 | 79.3/79.4/79.0 | 18.8/18.6/18.9 |
| pair | 0.25 | causal | 0.475/0.542/0.492 | 0.658/0.717/0.650 | 3.12/3.13/3.08 | 4.66/4.94/4.67 | 4.12/4.13/4.08 | 3.12/3.13/3.08 | 76.4/76.2/76.0 | 22.4/22.3/21.9 |
| pair | 0.25 | correlational | 0.325/0.300/0.392 | 0.508/0.525/0.625 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 13.00/13.00/13.00 | 0.00/0.00/0.00 | 3.4/3.4/3.4 | 0.0/0.0/0.0 |
| pair | 0.25 | random | 0.658/0.675/0.600 | 0.775/0.800/0.800 | 11.94/11.95/11.88 | 17.93/18.06/17.73 | 12.94/12.95/12.88 | 11.94/11.95/11.88 | 13.8/13.7/13.7 | 84.1/83.4/82.7 |
| pair | 0.25 | voi | 0.342/0.342/0.325 | 0.533/0.550/0.533 | 1.00/1.00/1.00 | 1.00/1.00/1.00 | 2.00/2.00/2.00 | 1.00/1.00/1.00 | 78.7/78.3/78.2 | 7.6/7.3/7.3 |
| chain | 0.0 | causal | 0.967/0.975/0.983 | 0.992/1.000/1.000 | 3.07/3.15/3.01 | 6.13/6.30/6.02 | 4.07/4.15/4.01 | 3.07/3.15/3.01 | 139.7/138.9/137.0 | 22.6/22.6/21.5 |
| chain | 0.0 | correlational | 0.325/0.300/0.392 | 0.500/0.533/0.592 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 13.00/13.00/13.00 | 0.00/0.00/0.00 | 3.4/3.4/3.4 | 0.0/0.0/0.0 |
| chain | 0.0 | random | 0.983/0.967/0.967 | 0.983/0.992/0.983 | 5.84/5.94/5.88 | 11.40/11.93/11.75 | 6.84/6.94/6.88 | 5.01/4.90/4.99 | 13.8/13.3/13.3 | 43.0/42.0/41.7 |
| chain | 0.0 | voi | 0.892/0.917/0.908 | 0.908/0.950/0.967 | 2.13/2.14/2.17 | 4.27/4.28/4.35 | 3.13/3.14/3.17 | 2.13/2.14/2.17 | 154.3/152.2/153.2 | 15.7/15.5/15.7 |
| chain | 0.1 | causal | 0.733/0.767/0.792 | 0.800/0.842/0.875 | 2.56/3.07/2.76 | 5.07/6.02/5.40 | 3.56/4.07/3.76 | 2.56/3.07/2.76 | 180.0/178.3/179.7 | 18.7/22.0/19.8 |
| chain | 0.1 | correlational | 0.325/0.300/0.392 | 0.500/0.533/0.592 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 13.00/13.00/13.00 | 0.00/0.00/0.00 | 3.4/3.4/3.4 | 0.0/0.0/0.0 |
| chain | 0.1 | random | 0.867/0.867/0.892 | 0.917/0.925/0.950 | 8.80/9.08/8.99 | 17.48/18.28/18.14 | 9.80/10.08/9.99 | 8.80/9.08/8.99 | 13.9/13.8/13.8 | 62.5/64.0/63.6 |
| chain | 0.1 | voi | 0.658/0.700/0.708 | 0.783/0.817/0.800 | 1.77/1.70/1.70 | 3.37/3.23/3.24 | 2.77/2.70/2.70 | 1.77/1.70/1.70 | 185.4/185.2/185.4 | 13.2/12.4/12.3 |
| chain | 0.25 | causal | 0.483/0.575/0.567 | 0.650/0.692/0.692 | 2.24/2.33/2.43 | 4.48/4.67/4.92 | 3.24/3.33/3.43 | 2.24/2.33/2.43 | 185.0/184.9/182.2 | 16.8/17.5/17.9 |
| chain | 0.25 | correlational | 0.325/0.300/0.392 | 0.500/0.533/0.592 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 13.00/13.00/13.00 | 0.00/0.00/0.00 | 3.4/3.4/3.4 | 0.0/0.0/0.0 |
| chain | 0.25 | random | 0.650/0.725/0.617 | 0.758/0.808/0.800 | 11.61/11.59/11.46 | 23.23/23.51/23.00 | 12.61/12.59/12.46 | 11.61/11.59/11.46 | 14.1/14.0/14.0 | 83.2/82.4/81.4 |
| chain | 0.25 | voi | 0.483/0.492/0.458 | 0.683/0.683/0.667 | 1.12/1.10/1.15 | 2.12/2.10/2.15 | 2.12/2.10/2.15 | 1.12/1.10/1.15 | 190.2/188.7/187.4 | 8.8/8.3/8.8 |

### Per-world paired explanation differences averaged over the 3 model seeds

For each episode index each agent's binary explanation correctness is averaged over seeds 0/1/2,
then the 120 paired world differences `causal - control` are bootstrapped (deterministic 95% CI).
These are per-world paired differences averaged over seeds, not single-seed CIs.

| variant | noise | causal - correlational | causal - random | causal - voi |
|---|---|---|---|---|
| pair | 0.0 | +0.606 [+0.547, +0.664] | +0.025 [-0.014, +0.064] | +0.106 [+0.061, +0.150] |
| pair | 0.1 | +0.394 [+0.311, +0.475] | -0.072 [-0.142, -0.006] | +0.083 [+0.017, +0.147] |
| pair | 0.25 | +0.164 [+0.092, +0.236] | -0.142 [-0.225, -0.056] | +0.167 [+0.078, +0.261] |
| chain | 0.0 | +0.636 [+0.583, +0.686] | +0.003 [-0.022, +0.025] | +0.069 [+0.031, +0.103] |
| chain | 0.1 | +0.425 [+0.344, +0.503] | -0.111 [-0.178, -0.047] | +0.075 [+0.022, +0.131] |
| chain | 0.25 | +0.203 [+0.125, +0.283] | -0.122 [-0.197, -0.042] | +0.064 [-0.017, +0.144] |

### What the results show and what they do not

- **Primary pilot criteria at noise 0.1 are met.** On `pair`, `causal` explanation accuracy is
  0.733 vs `correlational` 0.325 (median-table difference +0.408; paired per-world mean
  difference averaged over seeds +0.394 [+0.311, +0.475], >= 0.2), and counterfactual 0.833 vs
  0.525 (median-table difference +0.308). On the new `chain` structure, explanation is 0.767 vs
  0.325 (median-table +0.442; paired per-world mean +0.425 [+0.344, +0.503]) and counterfactual
  0.842 vs 0.533 (median-table difference +0.309). The marked `ceiling` is 1.000/1.000 with 0
  interventions, 0 cost and 1 experience, while `correlational` stays at chance explanation
  (0.325, 0 interventions, 0 cost) despite 12 free passive observations: passive correlation
  alone does not identify the structure.
- **The learned model and counterfactuals work at noise 0.0 and generalize to the new
  structure.** At noise 0.0 `causal` reaches explanation 0.950 (`pair`) and 0.975 (`chain`) and
  counterfactual 0.975/1.000 with 4.88/3.07 interventions (cost 7.24/6.13), vs `correlational`
  0.325/0.325 and 0.525/0.533. The same agent code handles the unseen three-variable `chain`
  family without refitting (mechanism test and full run); this is within-family structural
  generalization, not evidence of open-ended causal discovery.
- **Noise 0.25 is a negative/limited robustness result.** At noise 0.25 `causal` drops to
  explanation 0.492 (`pair`) / 0.567 (`chain`) and counterfactual 0.658/0.692. The paired
  per-world mean explanation difference vs `correlational` is +0.164 [+0.092, +0.236] on `pair`
  (< 0.2, inconclusive) and +0.203 [+0.125, +0.283] on `chain`; the median-table counterfactual
  differences are +0.133/+0.159 (< 0.2). Median interventions fall to 3.12/2.33 because under
  noise the myopic expected-gain agent becomes confident early; `voi` stops even earlier
  (1.00/1.13 interventions, cost 1.00/2.12) and is near chance (0.342/0.483 explanation).
  `random` spends the budget (11.94/11.59 interventions, cost 17.93/23.23) and reaches
  0.658/0.650 explanation and 0.800/0.800 counterfactual; the paired per-world mean
  `causal - random` differences are -0.142 [-0.225, -0.056] and -0.122 [-0.197, -0.042]
  (magnitude < 0.2, inconclusive). No tuning was done after seeing this per the fixed protocol.
- **Controls and cost tradeoffs.** `random` has high accuracy at moderate noise (0.1: median
  0.817/0.867 explanation) but pays 2.4-3.4x the median intervention cost of `causal`
  (14.78/18.14 vs 6.08/5.40); the paired per-world mean `causal - random` explanation
  difference is -0.072 [-0.142, -0.006] / -0.111 [-0.178, -0.047] (magnitude < 0.2,
  inconclusive). `voi` (net VOI rule from `lab/e5a_voi.py`, `PAYOFF=20`, public costs) uses the
  least cost at noise 0.1 (3.66/3.24; 2.63/1.70 interventions); the paired per-world mean
  `causal - voi` explanation difference is +0.083 [+0.017, +0.147] / +0.075 [+0.022, +0.131]
  (< 0.2, inconclusive), and at noise 0.0 it is +0.106/+0.069 (< 0.2); its early-stop net VOI
  threshold is the limiting choice under noise. `causal` pays 5.40-7.24 cost units at noise
  0/0.1 (4.67-7.24 including noise 0.25) vs ceiling/correlational 0. Experiences, updates,
  memory and CPU are reported separately: for `causal` experiences equal 1 + interventions,
  updates equal interventions (posterior changed on each interventional observation), replays
  0, peak memory 5 entries, action CPU ~64-185 us/act and update-branch CPU ~18-34 us/episode
  on the shared host (not citable); `correlational`/`ceiling` are ~2.5-3.5 us/act, `random`
  ~13-14 us/act, `voi` ~75-189 us/act.
- **Not shown / limits.** Tiny binary structural families with a known public noise rate
  (`pair` common has the documented deterministic `c->x` edge and public-noise `c->y` edge),
  public costs and terminal explanation reward; structural posterior resets every episode (no
  uninterrupted-life resident integration or cross-episode structure learning); `ceiling` is a
  marked privileged oracle and is never available to other agents; `test` was never run;
  results do not establish general causal reasoning, human-like causal maps, or an architecture
  choice, and high-noise identification fails the 0.2 criterion on the primary pair family.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Value: `val` pilot shows that own interventions, not passive correlation, identify tiny observationally equivalent causal structures and support counterfactual answers within the MAP model at noise 0/0.1 and on a new three-variable structure, with costs measured; it does not show general causal discovery, lifelong resident capability, noise-robust identification at 0.25, or architecture superiority. |
| 2-3 | Passive equivalence verified by exact likelihood tests and `correlational` held at 0.325 explanation (0 interventions, 0 cost, 12 passive observations); agents have no hidden truth access/`set_episode`, only marked `ceiling` does; no curiosity reward; `test` refusal tested at evaluate/run/evaluate_agent/CLI; controls correlational, random, net-VOI from `lab.e5a_voi.py` and marked ceiling all run on identical worlds/actions/costs; marked ceiling 1.0/1.0 with 0 cost. |
| 4-5 | Primary comparisons are not floor-limited: at noise 0.1 paired per-world mean `causal - correlational` explanation is +0.394/+0.425 (95% CIs exclude 0 and mean >= 0.2; median-table differences +0.408/+0.442); ceiling is 1.0 while causal is 0.733/0.767, so no non-privileged saturation; fair shared schema/seeds/costs/noise/stopping, experiences, replays (0), updates, CPU, memory reported separately; many differences (random accuracy, VOI accuracy, noise-0 differences) are <0.2 and called inconclusive. |
| 6-7 | Held-out `chain` structure family (three variables, fork vs two chain orientations) works at noise 0.1 (paired mean +0.425 explanation vs correlational; cf 0.842 vs 0.533); per-seed rows for all non-privileged agents (causal/correlational/voi seed ties, random seeded trajectory) and identical ceiling behavior, per-world paired bootstrap CIs averaged over seeds, medians and all 0 timeouts reported; noise 0.0/0.1/0.25 axis reported with the .25 negative result explicit; differences <0.2 marked inconclusive. |
| 8-9 | No lifelong residents; per-episode posterior reset means this measures within-episode acquisition cost only (experiences, interventions/cost, updates, CPU, memory; no cross-episode carry claimed). Next smallest discriminator: noise-adaptive/less myopic stopping or sampling allocation at noise 0.25, then non-stationary structure/reversal and integration of this causal model into one resident's uninterrupted life; otherwise stop this toy line rather than tuning `val`. |
