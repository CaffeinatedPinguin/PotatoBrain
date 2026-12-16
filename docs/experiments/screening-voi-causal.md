# VOI and causality follow-up: separated change, stale-belief verification, causal transfer and combined choice (`val`, not citable)

Run 2026-12-15 on task branch `task/vc2`, base commit `548269b` with an uncommitted
worktree (dirty: yes, see the manifest); image `python:3.13.18-slim` (Python 3.13.18);
shared host/Docker, so CPU/train timings are not citable. Raw JSON stays outside git
(`lab/runs/`, not committed). Commands, seeds, settings and the extraction script are in the
[manifest](../results/skill/voi-causal-val-manifest.txt). Only `val` is used; `test` is
refused in code and CLI. Existing E5a4/E5a5 and causal screening results/manifests are left
unchanged; this is a new document on the existing `lab/e5a_voi.py` and `lab/skill_causal.py`.

## Design

**Question.** Four owner questions, one small pilot on the existing worlds:
(1) separate a change of information **cost** from a change of source **reliability**
(ablations cost-only and reliability-only, plus the existing both-change control) and check
whether the resident reacts to each appropriately; (2) when a belief about a source is old
or the source became unreliable, does the agent choose a verifying test itself by VOI,
without an oracle change flag; (3) do causal structure models discovered in problem 1 get
carried into problem 2 with a partially changed structure and checked there, and how many
interventions are needed versus a fresh learner; (4) combine causal intervention choice
with VOI and memory as one choice rule (value of information with intervention cost and
what memory already contains)? The rule "no ready explanations, no curiosity reward" holds:
every e5a episode pays only `PAYOFF * success - information_cost`, and causal episodes pay 1
only for the correct final explanation.

**Difference from existing experiments.** `lab/e5a_voi.py` and
[screening-e5a4.md](screening-e5a4.md) already had `standard`, `transfer`, `noise` and one
`change` variant that changed costs and reliabilities together at episode 50; the E5a5
results noted that this confounded cost and reliability and that the learned p1 estimate
stayed high because p1 was never probed after its cost rose. Here the payload splits that
existing `change` into `cost_change` (only costs change to the `transfer` costs, standard
reliabilities stay) and `reliability_change` (only reliabilities change to `transfer`,
standard costs stay), keeping `change` as the both-change control. The new `StaleVoiAgent`
adds age-decayed reliability evidence (half-life 8 episodes, declared before running) so an
old/noisy channel regains uncertainty and becomes worth a VOI-positive verification probe;
it is an ablation of the existing `LearnedVoiAgent`, not a new framework. In
`lab/skill_causal.py` and [screening-causal.md](screening-causal.md), all agents reset the
structure posterior every episode and the `voi` control only used the net-VOI rule within
one episode; the new `partial` variant alternates chain `forward` (problem 1) and `fork`
(problem 2, sharing the `m->y` edge) in blocks of 10 episodes, and `memory`/`memory_voi`
carry the posterior across problems mixed 50/50 with the uniform prior so the carried model
is checked rather than blindly trusted. `memory_voi` uses that same carried posterior in the
existing net-VOI rule `e5a_voi.PAYOFF * expected_gain - public_cost` (one mechanism for
value of information, intervention cost and memory).

**Literature read this round (specific pages fetched; only metadata/title/abstract or
landing-page text was read, not full books/articles).** Howard (1966), "Information Value
Theory", *IEEE Transactions on Systems Science and Cybernetics* 2(1):22-26,
https://doi.org/10.1109/TSSC.1966.300074 (landing-page citation fetched): value of
information compares expected gain from information with its cost, the basis of the net-VOI
rule. Pearl (2009), *Causality: Models, Reasoning, and Inference* (2nd ed.), as summarised
by the fetched review https://arxiv.org/abs/2308.05451 (abstract fetched): structural causal
models separate observation from intervention and support counterfactuals. Gopnik, Glymour,
Sobel, Schulz, Kushnir & Danks (2004), "A Theory of Causal Learning in Children: Causal Maps
and Bayes Nets", *Psychological Review* 111(1):3-32, https://doi.org/10.1037/0033-295X.111.1.3
(landing-page citation fetched): causal maps/Bayes nets recovered from evidence. Bramley,
Dayan, Griffiths & Lagnado (2017), "Formalizing Neurath's ship: Approximate algorithms for
online causal learning", *Psychological Review* 124(3):301-338,
https://doi.org/10.1037/rev0000061 (landing-page citation fetched): online causal structure
learning with informative intervention choices. No claim is made to have read the full
texts.

**One simplest mechanism and controls.** For e5a: keep the existing binary schema, public
prior/costs, Bayesian belief and expected-VOI formula; add only the two separated change
schedules and the age-decayed reliability evidence in `StaleVoiAgent`; current
`learned`/`learned_reset`/`simple_rule` remain strong controls, `scripted` (true
reliabilities) and `ceiling` (oracle hidden object) are marked references, and `never` is
the majority floor. For causal: keep the existing Bayesian structure learner, candidate
hypothesis sets and expected-gain/net-VOI action rules; add only the `partial` schedule and
the 50/50 carried-prior mix in `MemoryCausalAgent` and `MemoryVoiCausalAgent`; `causal`
(fresh max-gain), `voi` (fresh net-VOI), `correlational` (passive), `random` and marked
`ceiling` are controls.

**Criteria fixed before the run.** 3 model seeds (0,1,2); e5a: 100 `val` worlds per seed,
50 pre-change / 50 post-change episodes, agents `never,learned,learned_reset,stale,
simple_rule,scripted,ceiling`, variants `standard,cost_change,reliability_change,change`;
causal: 40 `val` episodes per seed (four 10-episode blocks alternating forward/fork), noise
0.1, agents `causal,correlational,random,voi,memory,memory_voi,ceiling`, variant `partial`.
(1) Separation is checked by exact per-variant phase configs and post-change first-probe
shares: on `cost_change` the appropriate post-change reaction is first-probing cheap
informative p2 (and not expensive p1) by at least 0.2; on `reliability_change` the newly
informative source is p3 (p1 becomes noise), and `scripted`/`ceiling` are marked references.
(2) Verification criterion: on `reliability_change`, `stale` post-change p3 first-probe share
or post-change success/net advantage over `learned` of at least 0.2 counts as support;
differences below 0.2 are inconclusive/negative. (3) On `partial`, compare mean
interventions in changed (problem-2) blocks and all episodes for `memory` vs fresh `causal`
and report explanation/counterfactual accuracy; accuracy differences below 0.2 are
inconclusive. (4) Compare `memory_voi` vs fresh `voi` and `memory`: report interventions,
cost, accuracy, experiences, updates, memory and CPU; a drop of 0.2 accuracy or more is a
negative result. No parameter tuning, no `test`, no post-hoc threshold change.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: separates cost vs reliability change confounded in E5a5, tests a self-chosen verification probe for stale reliability beliefs, and tests whether a discovered causal model is carried and checked across a partially changed problem with a combined VOI+cost+memory rule; one small `val` pilot, not an architecture decision. |
| 1 | Claim: supports only these two-object/four-channel binary VOI worlds and three-variable chain/fork causal families with known public schema, noise and costs; not general causal discovery, open-ended lifelong intelligence, navigation parity or an architecture verdict. |
| 2 | Shortcuts/leakage: no agent gets hidden object, true reliabilities, phase/change flag, hidden graph, episode truth or seed; `scripted`/`ceiling` are marked only; `stale` uses only its own episode ages and outcomes; `memory`/`memory_voi` see only their own previous observations/posterior; no curiosity reward; early cheap index shortcuts remain controlled by `never`/`simple_rule` and the moving informative property; `test` refusal is covered by tests and CLI. |
| 3 | Controls: current `learned`/`learned_reset` and strong `simple_rule` (recency window, fixed cost/benefit rule) for VOI; current `causal` fresh, fresh `voi` net-VOI, `correlational` passive, `random` intervention and marked `ceiling` for causal; marked `scripted` true reliability and marked oracle ceilings; all arms share worlds, action sets, costs, seeds and feedback. |
| 4 | Discriminating difficulty: e5a majority floor `never` ~0.70 and marked ceiling 1.0 with non-trivial cost; separated phases make the appropriate cheap/informative channel differ; causal `partial` has 3 hypotheses with passive chance 1/3 and fresh learner non-saturated at noise 0.1; ceiling 1.0; differences < 0.2 are inconclusive, ceilings/floors reported explicitly. |
| 5 | Fair comparison: identical worlds/action sets/costs/noise/prior/seeds within each comparison; same observation-only feedback; experiences/ticks, replays (0), updates, memory and CPU reported separately per seed; only the declared stale half-life and 50/50 carry mixing are fixed beforehand and never tuned. |
| 6 | Generalization: held-out new schedules `cost_change`, `reliability_change` and `change` at episode 50 on `val`-derived worlds; new `partial` causal family (forward->fork sharing one edge) on `val`-derived worlds; `val` only, never `test`; old variants/results untouched. |
| 7 | Outcomes/uncertainty: 3 model seeds x 100 e5a worlds per variant/arm and 3 seeds x 40 causal episodes (per-seed rows, per-world lists, pre/post summaries, curves, spreads, paired bootstrap CIs where applicable); failures/timeouts and all cost columns reported; differences < 0.2 marked inconclusive. |
| 8 | Lifelong/cost: not a full resident life; measures cross-episode carry in one uninterrupted agent run (persistent reliability counts with age, carried structure posterior) with experiences, 0 replays, updates, update/action CPU, peak memory and information/intervention cost counted apart; shared-host timings are not citable. |
| 9 | Next smallest discriminator: if stale improves reliability-change recovery by >= 0.2, next test adaptive forgetting/change detection under mixed cost+reliability changes; if causal memory reduces changed-problem interventions without >= 0.2 accuracy loss, next test a longer multi-problem life with partial structure changes; if all arms tie or fail, report negative and stop tuning this toy line. |

## Results on `val`

Run 2026-12-15 in the read-only Docker gate container (`python:3.13.18-slim`, Python
3.13.18, shared host, timings not citable); commands, bases, seeds, settings and extraction
script are in the [manifest](../results/skill/voi-causal-val-manifest.txt). Raw JSON stayed
in the container's `/tmp` and is not archived (the gate mount is read-only); the tables below
were printed by the extraction script from those JSON files in the same container, and the
run is deterministic from the recorded worktree/commit and commands. This run is on a
dirty uncommitted worktree (`548269b` base, dirty yes), so it is a screening, not a final
citable result. All e5a arms had 0 replays and 0 timeouts; experiences=tick counts,
updates=observed outcomes incorporated. Differences in rates below 0.2 are called
inconclusive.

### e5a medians (seeds 0-2, 100 worlds per seed = 300 episodes per arm)

Columns: `s` success, `n` net payoff (max 20), `c` information cost, `p` probes, `u`
unnecessary probes, `e` experiences/ticks, `r` replays, `up` updates, `m` peak memory
entries, `cpu` action us/tick, `tr` update-branch us/episode (timings on shared host, not
citable). `scripted` is marked true-reliability reference, `ceiling` marked oracle.

Cost-only change (`cost_change`: phase A costs `(1,1,4,1)`, phase B costs `(1,4,1,1)`;
reliabilities stay `(0.50,0.90,0.95,0.50)`):

| agent | s | n | c | p | u | e | r | up | m | cpu | tr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.750 | 15.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 2.42 | 0.00 |
| learned | 0.910 | 17.16 | 1.05 | 1.05 | 0.08 | 2.05 | 0 | 1.05 | 11.0 | 42.00 | 3.86 |
| learned_reset | 0.740 | 12.77 | 1.97 | 1.97 | 1.39 | 2.97 | 0 | 1.97 | 9.1 | 33.22 | 4.66 |
| stale | 0.910 | 17.11 | 1.09 | 1.09 | 0.10 | 2.09 | 0 | 1.09 | 16.1 | 46.39 | 3.92 |
| simple_rule | 0.990 | 17.84 | 1.96 | 1.54 | 0.16 | 2.54 | 0 | 1.54 | 24.4 | 18.15 | 4.89 |
| scripted (marked) | 0.990 | 18.19 | 1.61 | 1.40 | 0.00 | 2.40 | 0 | 0.00 | 5.4 | 32.00 | 0.00 |
| ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 3.30 | 0.00 |

Reliability-only change (`reliability_change`: costs stay `(1,1,4,1)`, phase A
reliabilities `(0.50,0.90,0.95,0.50)`, phase B `(0.50,0.50,0.90,0.80)`):

| agent | s | n | c | p | u | e | r | up | m | cpu | tr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.650 | 13.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.73 | 0.00 |
| learned | 0.830 | 15.19 | 1.27 | 1.27 | 0.33 | 2.27 | 0 | 1.27 | 10.3 | 21.46 | 2.35 |
| learned_reset | 0.690 | 11.97 | 1.92 | 1.92 | 1.28 | 2.92 | 0 | 1.92 | 8.9 | 18.38 | 2.55 |
| stale | 0.810 | 14.91 | 1.33 | 1.33 | 0.40 | 2.33 | 0 | 1.33 | 15.6 | 25.18 | 2.35 |
| simple_rule | 0.650 | 12.76 | 0.24 | 0.12 | 0.08 | 1.12 | 0 | 0.12 | 13.9 | 11.30 | 1.48 |
| scripted (marked) | 0.890 | 16.33 | 1.47 | 1.41 | 0.00 | 2.41 | 0 | 0.00 | 5.4 | 17.25 | 0.00 |
| ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 1.82 | 0.00 |

Both-change control (`change`, existing variant: costs and reliabilities both switch to
`transfer` at episode 50):

| agent | s | n | c | p | u | e | r | up | m | cpu | tr |
|---|---|---|---|---|---|---|---|---|---|---|---|
| never | 0.660 | 13.20 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 0.0 | 1.70 | 0.00 |
| learned | 0.890 | 16.60 | 1.37 | 1.28 | 0.10 | 2.28 | 0 | 1.28 | 11.5 | 22.57 | 2.35 |
| learned_reset | 0.770 | 13.83 | 1.85 | 1.85 | 1.10 | 2.85 | 0 | 1.85 | 8.8 | 18.15 | 2.53 |
| stale | 0.880 | 16.31 | 1.37 | 1.37 | 0.17 | 2.37 | 0 | 1.37 | 16.7 | 25.52 | 2.33 |
| simple_rule | 0.930 | 16.17 | 2.43 | 1.74 | 0.30 | 2.74 | 0 | 1.74 | 24.3 | 10.39 | 2.91 |
| scripted (marked) | 0.940 | 17.07 | 1.73 | 1.55 | 0.00 | 2.55 | 0 | 0.00 | 5.5 | 17.48 | 0.00 |
| ceiling (oracle) | 1.000 | 20.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0 | 0.00 | 1.0 | 1.83 | 0.00 |

### e5a per-seed rows (seeds 0/1/2 slash-separated; only seeded arms vary)

| variant | agent | success | net | cost | probes | unnec | updates | memory | first p1/p2/p3 post | any p1/p2/p3 post | adapt | estimates (end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cost_change | learned | .910/.890/.930 | 17.16/16.68/17.55 | 1.04/1.12/1.05 | 1.04/1.12/1.05 | .06/.08/.08 | 1.04/1.12/1.05 | 10.98/11.22/11.04 | 0/1/0, 0/1/0, 0/.98/.02 | 0/1/0, 0/1/0, 0/.98/.02 | 1/1/2 | [.5,.918,.943,.5] / [.5,.873,.943,.5] / [.5,.898,.981,.5] |
| cost_change | stale | .890/.920/.910 | 16.73/17.29/17.11 | 1.07/1.11/1.09 | 1.07/1.11/1.09 | .10/.12/.10 | 1.07/1.11/1.09 | 16.04/16.18/16.14 | 0/1/0, 0/.96/.02, 0/.98/.02 | 0/1/.02, 0/.98/.02, 0/1/.02 | 1/2/1 | [.5,.918,.923,.5] / [.5,.885,.962,.5] / [.5,.92,.925,.5] |
| cost_change | learned_reset | .730/.740/.750 | 12.67/12.77/13.03 | 1.93/2.03/1.97 | 1.93/2.03/1.97 | 1.39/1.46/1.33 | 1.93/2.03/1.97 | 8.96/9.34/9.12 | 0/.28/.26, 0/.36/.38, 0/.40/.30 | 0/.46/.44, 0/.50/.56, 0/.56/.52 | 1/1/1 | [.5,.5,.667,.5] / [.5,.5,.5,.5] / [.5,.5,.667,.5] |
| reliability_change | learned | .840/.830/.740 | 15.53/15.19/13.55 | 1.27/1.41/1.25 | 1.27/1.41/1.25 | .23/.33/.63 | 1.27/1.41/1.25 | 10.48/8.54/10.30 | .18/0/.82, .28/0/.72, .72/0/0 | .26/0/.84, .40/0/.78, .72/0/0 | 9/7/None | [.5,.803,.5,.804] / [.5,.741,.5,.804] / [.5,.701,.5,.5] |
| reliability_change | stale | .810/.810/.840 | 14.91/14.87/15.31 | 1.29/1.33/1.49 | 1.29/1.33/1.49 | .32/.42/.40 | 1.29/1.33/1.49 | 15.56/15.56/15.78 | .32/0/.66, .38/0/.60, .22/0/.78 | .34/0/.70, .44/0/.66, .28/0/.82 | 12/7/3 | [.5,.782,.5,.787] / [.5,.716,.5,.792] / [.5,.774,.5,.845] |
| reliability_change | learned_reset | .720/.610/.690 | 12.48/10.23/11.97 | 1.92/1.97/1.83 | 1.92/1.97/1.83 | 1.28/1.39/1.27 | 1.92/1.97/1.83 | 8.94/9.10/8.74 | .30/.32, .36/.26, .26/.30 (p1/p3) | .46/.52, .52/.48, .46/.50 | 1/1/2 | [.5,.5,.5,.5] / [.5,.5,.5,.5] / [.5,.667,.5,.667] |
| change | learned | .900/.860/.890 | 16.62/15.83/16.60 | 1.38/1.37/1.20 | 1.29/1.28/1.14 | .13/.10/.07 | 1.29/1.28/1.14 | 11.52/11.56/11.16 | 0/1/0, 0/1/0, 0/.94/.06 | 0/1/0, 0/1/0, 0/.94/.06 | 1/1/1 | [.5,.869,.871,.5] / [.5,.897,.851,.5] / [.5,.925,.877,.5] |
| change | stale | .860/.890/.880 | 15.68/16.43/16.31 | 1.52/1.37/1.29 | 1.46/1.37/1.29 | .23/.17/.17 | 1.46/1.37/1.29 | 16.86/16.74/16.54 | 0/.98/.02, 0/1/0, 0/.96/.02 | 0/1/.04, 0/1/.02, 0/.98/.04 | 1/1/1 | [.5,.871,.846,.5] / [.5,.887,.883,.5] / [.64,.893,.864,.5] |
| change | learned_reset | .770/.770/.800 | 13.83/13.55/14.03 | 1.57/1.85/1.97 | 1.57/1.85/1.97 | .76/1.10/1.12 | 1.57/1.85/1.97 | 7.86/8.76/9.24 | 0/.32/.34, 0/.42/.34, 0/.28/.34 | 0/.48/.58, 0/.58/.56, 0/.50/.62 | 1/1/1 | [.5,.5,.75,.5] / [.667,.5,.5,.667] / [.667,.5,.667,.5] |

Deterministic arms repeat their identical rows across model seeds 0/1/2: on `cost_change`,
`simple_rule` s .990/net 17.84/cost 1.96, `scripted` .990/18.19/1.61; on
`reliability_change`, `simple_rule` .650/12.76/cost .24 (never probes p3: `first` and
`any` p3 are 0), `scripted` .890/16.33/1.47 with post p3-first 1.0; on `change`,
`simple_rule` .930/16.17/2.43, `scripted` .940/17.07/1.73. `never` and `ceiling` repeat
their medians above.

### e5a paired per-world differences (mean, bootstrap 95% CI; seeds averaged per world)

| variant | pair | success | net | info_cost | unnecessary_probes |
|---|---|---|---|---|---|
| cost_change | learned - learned_reset | +0.170 [+0.103,+0.240] | +4.307 [+2.833,+5.733] | -0.907 [-1.067,-0.763] | -1.320 [-1.457,-1.183] |
| cost_change | learned - never | +0.160 [+0.067,+0.253] | +2.130 [+0.263,+4.020] | +1.070 [+1.037,+1.110] | +0.073 [+0.020,+0.137] |
| cost_change | learned - scripted | -0.080 [-0.127,-0.040] | -1.060 [-1.943,-0.323] | -0.540 [-0.813,-0.313] | +0.073 [+0.020,+0.137] |
| cost_change | learned - simple_rule | -0.080 [-0.120,-0.047] | -0.710 [-1.380,-0.170] | -0.890 [-1.287,-0.573] | -0.087 [-0.167,-0.013] |
| cost_change | stale - learned | -0.003 [-0.030,+0.023] | -0.087 [-0.663,+0.453] | +0.020 [-0.023,+0.073] | +0.033 [-0.007,+0.090] |
| reliability_change | learned - learned_reset | +0.130 [+0.050,+0.207] | +3.197 [+1.530,+4.797] | -0.597 [-0.767,-0.427] | -0.917 [-1.083,-0.750] |
| reliability_change | learned - never | +0.153 [+0.057,+0.257] | +1.757 [-0.170,+3.813] | +1.310 [+1.220,+1.413] | +0.397 [+0.290,+0.507] |
| reliability_change | learned - scripted | -0.087 [-0.140,-0.033] | -1.573 [-2.653,-0.503] | -0.160 [-0.343,+0.007] | +0.397 [+0.290,+0.507] |
| reliability_change | learned - simple_rule | +0.153 [+0.057,+0.260] | +1.997 [+0.043,+4.063] | +1.070 [+0.773,+1.307] | +0.317 [+0.197,+0.437] |
| reliability_change | stale - learned | +0.017 [-0.023,+0.057] | +0.273 [-0.523,+1.103] | +0.060 [-0.040,+0.157] | -0.017 [-0.103,+0.063] |
| reliability_change | stale - simple_rule | +0.170 [+0.070,+0.273] | +2.270 [+0.267,+4.360] | +1.130 [+0.867,+1.333] | +0.300 [+0.193,+0.403] |
| change | learned - learned_reset | +0.103 [+0.027,+0.173] | +2.547 [+1.053,+3.940] | -0.480 [-0.670,-0.277] | -0.893 [-1.020,-0.773] |
| change | learned - never | +0.223 [+0.123,+0.320] | +3.150 [+1.193,+5.070] | +1.317 [+1.190,+1.477] | +0.100 [+0.043,+0.167] |
| change | learned - scripted | -0.057 [-0.103,-0.013] | -0.720 [-1.627,+0.090] | -0.413 [-0.673,-0.183] | +0.100 [+0.043,+0.167] |
| change | learned - simple_rule | -0.047 [-0.093,+0.003] | +0.180 [-0.733,+1.200] | -1.113 [-1.613,-0.653] | -0.200 [-0.343,-0.070] |
| change | stale - learned | -0.007 [-0.040,+0.027] | -0.210 [-0.857,+0.387] | +0.077 [-0.040,+0.207] | +0.090 [+0.030,+0.170] |

### Causal partial-structure results (variant `partial`, noise 0.1, 40 episodes x seeds 0-2)

`partial` alternates 10-episode blocks of `forward` (problem 1, even blocks) and `fork`
(problem 2, odd blocks; shares the `m->y` edge). Medians over seeds (40 episodes each):

| agent | expl | cf | intr | cost | exp | repl | upd | mem | cpu | train | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|
| causal (fresh) | 0.700 | 0.850 | 2.300 | 4.42 | 3.30 | 0 | 2.30 | 5.0 | 180.73 | 17.17 | 0 |
| correlational | 0.425 | 0.650 | 0.000 | 0.00 | 13.00 | 0 | 0.00 | 5.0 | 3.33 | 0.00 | 0 |
| random | 0.900 | 0.950 | 8.750 | 17.80 | 9.75 | 0 | 8.75 | 5.0 | 13.97 | 64.16 | 0 |
| voi (fresh) | 0.625 | 0.800 | 1.600 | 3.10 | 2.60 | 0 | 1.60 | 5.0 | 186.79 | 12.67 | 0 |
| memory | 0.825 | 0.925 | 3.650 | 6.67 | 4.65 | 0 | 3.65 | 5.0 | 173.04 | 26.74 | 0 |
| memory_voi | 0.675 | 0.850 | 1.375 | 1.95 | 2.38 | 0 | 1.38 | 4.9 | 187.34 | 10.54 | 0 |
| ceiling (oracle) | 1.000 | 1.000 | 0.000 | 0.00 | 1.00 | 0 | 0.00 | 4.0 | 2.64 | 0.00 | 0 |

Per-seed rows (seeds 0/1/2 slash-separated; experiences=1+interventions per episode for
all non-correlational arms, replays 0, timeouts 0):

| agent | expl | cf | intr | cost | exp | upd | mem |
|---|---|---|---|---|---|---|---|
| causal | .650/.700/.725 | .775/.850/.850 | 2.225/2.300/2.825 | 4.35/4.425/5.325 | 3.225/3.300/3.825 | 2.225/2.300/2.825 | 5/5/5 |
| correlational | .325/.425/.475 | .525/.725/.650 | 0/0/0 | 0/0/0 | 13/13/13 | 0/0/0 | 5/5/5 |
| random | .900/.875/.900 | .950/.975/.950 | 8.75/8.625/9.325 | 17.80/17.775/18.825 | 9.75/9.625/10.325 | 8.75/8.625/9.325 | 5/5/5 |
| voi | .600/.675/.625 | .775/.800/.800 | 1.600/1.700/1.525 | 3.100/3.225/2.975 | 2.600/2.700/2.525 | 1.600/1.700/1.525 | 5/5/5 |
| memory | .775/.825/.950 | .900/.925/.950 | 4.100/3.625/3.650 | 7.650/6.675/6.575 | 5.100/4.625/4.650 | 4.100/3.625/3.650 | 5/5/5 |
| memory_voi | .675/.550/.700 | .850/.700/.850 | 1.400/1.375/1.275 | 2.175/1.950/1.900 | 2.400/2.375/2.275 | 1.400/1.375/1.275 | 4.95/4.925/4.90 |
| ceiling | 1/1/1 | 1/1/1 | 0/0/0 | 0/0/0 | 1/1/1 | 0/0/0 | 4/4/4 |

Partial blocks (base=problem-1 forward blocks, changed=problem-2 fork blocks; means per
seed 0/1/2; changed row shows first 4 changed-block world intervention counts for context):

| agent | base intr | changed intr | base expl | changed expl | base cf | changed cf | base cost | changed cost |
|---|---|---|---|---|---|---|---|---|
| causal | 2.15/2.10/3.35 | 2.30/2.50/2.30 | .80/.80/.90 | .50/.60/.55 | .80/.85/.90 | .75/.85/.80 | 4.15/3.90/6.05 | 4.55/4.95/4.60 |
| correlational | 0/0/0 | 0/0/0 | .35/.45/.60 | .30/.40/.35 | .40/.60/.65 | .65/.85/.65 | 0/0/0 | 0/0/0 |
| random | 8.90/7.65/8.35 | 8.60/9.60/10.30 | .90/.90/.90 | .90/.85/.90 | .90/.95/.90 | 1/1/1 | 18.70/16.25/16.90 | 16.90/19.30/20.75 |
| voi | 1.60/1.80/1.45 | 1.60/1.60/1.60 | .65/.80/.70 | .55/.55/.55 | .75/.80/.80 | .80/.80/.80 | 3.00/3.25/2.75 | 3.20/3.20/3.20 |
| memory | 3.55/3.40/2.75 | 4.65/3.85/4.55 | .70/.80/1.00 | .85/.85/.90 | .90/.90/1.00 | .90/.95/.90 | 5.70/5.45/4.25 | 9.60/7.90/8.90 |
| memory_voi | 1.45/1.65/1.40 | 1.35/1.10/1.15 | .75/.85/.95 | .60/.25/.45 | .85/.85/.95 | .85/.55/.75 | 2.00/2.20/1.75 | 2.35/1.70/2.05 |
| ceiling | 0/0/0 | 0/0/0 | 1/1/1 | 1/1/1 | 1/1/1 | 1/1/1 | 0/0/0 | 0/0/0 |

### What the results show and what they do not

- **Q1 cost vs reliability are now separated.** On `cost_change`, the public cost change
  moves every probing arm's first post-change probe to the newly cheap informative p2:
  `learned`/`stale`/`simple_rule`/`scripted` post first-p2 shares are 1.000 (learned seeds
  1.000/1.000/0.980, adapt 1/1/2); p1 is never probed post-change; learned post success
  is .960/.960/.980 vs pre .860/.820/.880 and post cost 1.02/1.02/1.04 (overall cost 1.05
  vs 1.38 in the existing standard reference). On `reliability_change` costs are unchanged
  and the source p1 becomes noise while p3 becomes informative; `scripted` switches post
  first probe to p3 (1.000 all seeds), but `learned` only does so on seeds 0/1
  (post p3-first .820/.720) and seed 2 fails to ever probe p3 post (0.000, adaptation
  `None`), keeping p1-first .720 and ending with `[.5,.701,.5,.5]` (p3 and p2 at 0.5)
  while `stale` probes p3 on all three seeds (post p3-first .660/.600/.780, adaptation
  12/7/3, ending p3 estimates .787/.792/.845). The both-change control behaves like the
  cost change (post p2-first 1.000/1.000/.940) and again leaves learned's old p1 estimate
  high (~.87-.92) because expensive p1 is never probed post; stale's extra age decay does
  not lower raw p1 counts either. Thus each scenario isolates its axis, but the current
  `learned` control does not reliably adapt to reliability-only change on its own.
- **Q2 stale-belief verification is supported mechanically but inconclusive on the
  pre-registered 0.2 criterion.** Unit tests show an aged all-noise count regains
  uncertainty and a VOI-positive verification probe where unaged `learned` chooses
  immediately; in the run `stale` verified p3 on all seeds while `learned` missed it on
  seed 2. However aggregate `stale-learned` differences are below 0.2: success +0.017
  [-0.023,+0.057], net +0.273 (~rate +0.014), post p3-first share +0.170, any-post-p3
  +0.187, and `stale` overall success 0.810 vs learned 0.830. Taken literally this is
  inconclusive/negative for a >=0.2 benefit, while the seed-2 failure of `learned` is a
  concrete verification weakness. `stale` pays more memory (15.6 vs 10.3 entries) and
  action CPU (25.18 vs 21.46 us/tick, not citable). `simple_rule` probes almost nothing
  on reliability-only change (cost .24, success .650 = majority-like) and is not a strong
  reliability-change control there.
- **Q3 causal memory between problems is a negative on intervention economy.**
  `memory` carries the structure posterior across problems and checks it (the mixed
  posterior is below the 0.9 stop threshold), yet it needs **more** interventions than
  fresh `causal`: overall 3.65 vs 2.30, changed blocks 4.65/3.85/4.55 vs 2.30/2.50/2.30
  (per-seed), cost 6.67 vs 4.42. It does improve explanation accuracy on changed blocks
  (.85/.85/.90 vs .50/.60/.55, +0.317) and overall 0.825 vs 0.700 (+0.125 < 0.2,
  inconclusive), and counterfactual 0.925 vs 0.850 (+0.075 < 0.2). So carrying the model
  is used and helps changed-structure accuracy somewhat, but the 50/50 mixing prevents
  reuse from saving probes in this pilot; `random` is at 0.900 explanation but pays 8.75
  interventions and cost 17.80.
- **Q4 one VOI+cost+memory choice rule works but is not superior.** `memory_voi` uses the
  same carried posterior in the existing net-VOI rule with public intervention costs.
  Against fresh `voi`: overall explanation .675 vs .625 (+0.05 < 0.2), counterfactual .850
  vs .800 (+0.05), changed-block explanation .433 vs .550 (-0.117 < 0.2), interventions
  1.375 vs 1.600 (-0.225), cost 1.95 vs 3.10, updates 1.38 vs 1.60, experiences 2.38 vs
  2.60, memory 4.9 vs 5.0, action CPU 187.34 vs 186.79 and train CPU 10.54 vs 12.67 us
  (not citable); per-seed changed-block explanation drops to .250 on seed 1. The single
  mechanism is therefore feasible and cheaper, but no >= 0.2 accuracy advantage and a
  seed-level changed-block weakness are reported; ceiling remains marked 1.000/1.000 with
  0 interventions and 0 cost, and passive `correlational` is at chance 0.425 explanation.
- **Not shown / limits.** Tiny two-object/four-channel binary VOI worlds and tiny
  three-variable chain/fork structural families with public schema/noise/costs; no full
  resident life, no navigation or open-ended causal discovery, no architecture verdict;
  `val` only (never `test`); run on an uncommitted worktree (not a final citable proof);
  shared-host CPU/train timings are not citable; differences < 0.2 are inconclusive.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Value: separates cost vs reliability change (cost_change adapts first-probe to cheap p2 by 1.0, reliability_change exposes learned's failure on seed 2 and stale verifies p3 on all seeds), tests carried causal memory and one VOI+cost+memory rule on a partially changed structure; claim limited to tiny binary VOI and chain/fork worlds, not general intelligence, lifelong resident capability or architecture choice. |
| 2-3 | No hidden truth/phase flag/oracle in non-marked agents; `stale` uses only age+own outcomes; `memory`/`memory_voi` only carry prior posterior mixed 0.50 with uniform; `scripted`/`ceiling` marked; no curiosity reward; `test` refused in tests/CLI for new variants/agents; controls include current learned/learned_reset/simple_rule, fresh causal/voi, passive, random and marked ceilings. |
| 4-5 | Floor/ceiling reported: e5a never .650-.750 vs ceiling 1.000; `scripted` .890-.990; causal correlational .425 vs ceiling 1.000 and random .900 at high cost; fair same worlds/actions/costs/seeds/feedback; experiences, replays (0), updates, memory, CPU separate; pre-registered 0.2 threshold kept and all sub-0.2 results called inconclusive (Q2 stale-learned success +.017/any-p3 +.187; Q3 overall expl +.125; Q4 +.05/-.117). |
| 6-7 | Held-out new schedules cost_change/reliability_change/change at episode 50 and partial forward->fork structure family on val-derived worlds; 3 model seeds x 100 e5a worlds and x40 causal episodes, per-seed rows, partial block summaries, paired bootstrap CIs for e5a, failures/timeouts (0 timeouts except none; all replays 0); old variants/results untouched; run is dirty screening not final citable proof. |
| 8-9 | Cross-episode carry measured without full residents: e5a persistent counts have higher memory (~10-17 entries) and updates; causal memory uses more interventions in this pilot (3.65 vs 2.30) despite changed-block accuracy +0.317, memory_voi lowers cost 1.95 vs 3.10 with overall accuracy +0.05 (<0.2) and seed-1 changed drop; next smallest discriminator: change detection/re-testing policy that lowers p3 verification and memory cost without extra probes, and a causal carry rule that saves interventions on partially changed problems (e.g. test-and-revise on contradiction) before any longer integrated life; otherwise stop this toy line rather than tuning val. |

## SK3 v1 follow-up: one shared VOI interface and full informational cost

`val` pilot (not citable), 2026-12-16, HEAD `9195f8b` dirty yes, image `python:3.13.18-slim`.
This is a new subsection appended to the unchanged results above; full design, before/after
research validity and val tables are in the SK3 v1 section of
[screening-skill-discovery.md](screening-skill-discovery.md) with manifest
[skill-voi-val-manifest.txt](../results/skill/skill-voi-val-manifest.txt).

**Question and change.** The existing E5a4/VOI and causal modules had local candidate loops, and the
SK3 counterexample test charged only travel steps while property probes had public cost/availability.
`lab/e5a_voi.py` now exposes `accuracy_gain`, `net_voi`, `InfoChoice`, `voi_shortlist` and `choose_voi`
(shared rule: available actions only, value = payoff * expected gain - full cost, ties by rng/order);
`_voi_gain` delegates to it. `lab/skill_causal.VoiCausalAgent`, `lab/skill_abstraction.
ApplicationVoiAgent` (property tests with public costs and availability) and
`lab/skill_options._reachable_refine` (counterexample tests with full cost = travel + option test
steps, unreachable targets counted unavailable) all call the shared interface. Existing causal/e5a
behavior and results are unchanged; unit tests cover cost, availability, ties and the full-cost
skip (`tests=0` at cost 21 > gain 10, legacy cost 1 tests); the multi-life val pilot in the linked
manifest reports selective invalidation/full-cost outcomes and the ab4 transfer check. No new
external source was fetched; Howard (1966) VOI net-cost rationale and the earlier cited sources
stand. Not shown: general causal discovery, architecture ranking, `test` (refused) or long life;
CPU values under container load are not citable; next test is cheaper navigation/test-cost planning
if full-cost VOI leaves conservative literals.
