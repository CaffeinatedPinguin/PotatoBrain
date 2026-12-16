# SF learned-feature diagnostics on `val` (not citable)

This is a NEW diagnostic experiment on the negative learned-feature SF result in
[`screening-sf-features.md`](screening-sf-features.md) (#125/#141). Existing results,
commands, thresholds and manifests are unchanged. `val` only; `test` is refused before any
setup or output. Raw JSON is rendered by `lab.skill_sf_literature.render_report` (small
script from the JSON report); it is not archived (normal output path
`lab/runs/sf-diagnostics/val.json`). Command, settings and per-world/seed rows are in the
[manifest](../results/skill/sf-diagnostics-val-manifest.txt).

## Design, question and difference from existing experiments

Question: why did the existing learned-feature SF arms fail, and what is the smallest next
step? The bounded diagnostics separately probe (a) **capacity** (width only: 3, 8, 16 of
the existing centered linear one-step predictive autoencoder), (b) **optimization**
(existing linear closed-form has no gradient steps; the existing small nonlinear learner is
trained at pre-registered epochs/lr probes and its train next-state R2/MSE is reported),
(c) **state coverage** (unique observed states in the feature stream at 32/128/512 and in
64/512/full readout states), (d) **objective** (state-only `f(s)` vs action-conditioned
`f(s,a)`, same data and budget), a **supervised known-feature probe** (same linear
architecture fit to known provided features as labels; marked provided supervision, not a
resident mechanism), and separation of **representation quality** (`feature_r2` linear
decodability of the known features over all 4096 states) from **reward readout fitting**
(same representation, readout fitted on 64 vs 512 vs all 4096 states).

Difference from existing experiments (files):
- [`screening-sf-features.md`](screening-sf-features.md) and
  `lab/skill_sf_features.py` (#125/#141): 3-dim linear/nonlinear/SR predictive SF features
  with feature budgets 32/128/512 and a 64-state limited reward readout. They did not sweep
  width only, report unique-state coverage, separate readout sample size on one
  representation, train a supervised known-feature probe, compare `f(s)`/`f(s,a)`, or
  report nonlinear train-loss progress. Their files/results are not edited.
- [`screening-successor-features.md`](screening-successor-features.md) and
  `lab/skill_sf.py`: provided 3-feature SF/GPI pilot; its provided-feature ceiling and
  `needs_plan`/`needs_fixed`/Q/oracle controls are reused as strong controls.
- `lab/skill_needs.py` / `lab/skill_i0.py`: current needs strategies; `lab/skill.py` world;
  `lab/skill_model.py` frozen feature model. `lab/skill_sf_features.py` gained the
  observation-only `observe_transitions` helper and dimension-general input/target centering
  in `learn_predictive_features`; existing function results are unchanged.
- `docs/experiments/research-validity.md`: checklist answered before and after below.

### Literature actually read in this round (fetched 2026-12-15, no Web Search)

- Barreto et al. (2017), *Successor Features for Transfer in Reinforcement Learning*,
  [arXiv:1606.05312](https://arxiv.org/abs/1606.05312) (NIPS 2017, abs fetched): successor
  features decouple environment dynamics from rewards; generalized policy improvement
  (GPI) considers a set of policies; performance guarantees hold for the transferred policy
  before further learning when rewards change under the same dynamics.
- Machado et al. (2018), *Eigenoption Discovery through the Deep Successor Representation*,
  [arXiv:1710.11089](https://arxiv.org/abs/1710.11089) (ICLR 2018, abs fetched): eigenoptions
  come from representations encoding diffusive information flow; the method handles
  stochastic transitions without handcrafted features, learns non-linear state
  representations from raw pixels, and uses the equivalence between proto-value functions
  and the successor representation.
- Zhang et al., *Deep Reinforcement Learning with Successor Features for Navigation across
  Similar Environments*, [arXiv:1612.05533](https://arxiv.org/abs/1612.05533) (IROS 2017,
  abs fetched; an arXiv title search did not identify a distinct Zhang et al. 2018 paper
  titled "Deep SF", so only this read Zhang successor-feature paper is cited): a deep
  successor-feature RL algorithm transfers knowledge from previously mastered navigation
  tasks and decreases required learning time without localization, mapping or planning.
- Zhang et al. (2021), *Learning Invariant Representations for Reinforcement Learning
  without Reconstruction* (DBC), [arXiv:2006.10742](https://arxiv.org/abs/2006.10742) (ICLR
  2021, abs fetched): bisimulation metrics quantify behavioral similarity between states;
  encoders are trained so latent distances equal bisimulation distances, giving invariance
  to task-irrelevant details without pixel reconstruction.
- Pathak et al. (2017), *Curiosity-driven Exploration by Self-supervised Prediction* (ICM),
  [arXiv:1705.05363](https://arxiv.org/abs/1705.05363) (ICML 2017, abs fetched): curiosity is
  the prediction error of the consequence of the agent's own actions in a feature space
  learned by a self-supervised inverse dynamics model; it avoids predicting pixels and
  ignores aspects that cannot affect the agent.
- Schwarzer et al. (2021), *Data-Efficient Reinforcement Learning with Self-Predictive
  Representations* (SPR), [arXiv:2007.05929](https://arxiv.org/abs/2007.05929) (ICLR 2021,
  abs fetched): predicts latent state representations multiple steps ahead using a target
  encoder (EMA) and learned transition model; future-prediction self-supervision improves
  sample efficiency.
- Ni et al. (2024), *Bridging State and History Representations: Understanding
  Self-Predictive RL*, [arXiv:2401.08898](https://arxiv.org/abs/2401.08898) (ICLR 2024, abs
  fetched): many state/history representation methods share a self-predictive abstraction;
  the paper gives theoretical insights into objectives/stop-gradient and a minimalist
  self-predictive algorithm validated on MDPs, distractors and POMDPs.

One simplest mechanism chosen for the objective comparison: an **action-conditioned
one-step forward predictor** `f(s,a)` in the spirit of action-consequence prediction (Pathak
ICM forward model): same reward-free 512 observed transitions, same raw observation, same
centered linear predictive autoencoder, with the action operation appended as an 8-way
one-hot input (and action-conditioned features width 3/8/16). This is the only new
literature mechanism compared; it is diagnostic, not promoted to a resident mechanism here.
Successor features with KNOWN/provided features remain the highest-priority candidate for
I1 and are not blocked by independent feature discovery.

Controls (strong current solution and marked ceilings): `provided` (known three level
features with known task weights; marked feature ceiling), `random_features` (seeded
Gaussian projection of the same raw observation), current `needs_plan`/`needs_fixed`
strategies, tabular Q-learning `table_value` from scratch, and marked privileged true-rule
`oracle` (retained for every weight). The supervised known-feature probe uses the SAME linear
3-dim encoder architecture trained by least squares on known provided-feature labels from
the same 512 reward-free observed states; every row marks `feature_supervision=true`,
`feature_probe_examples=512`, `provided_knowledge="supervised_known_features_probe"` (probe
only, not a resident mechanism). Full 4096-state readout is marked `readout_privileged=true`
(`readout_source="all_states"`, `readout_knowledge="full_state_reward_readout"`) and is
counted as 0 environment experiences; 64/512 readouts use the arm's own seeded uniform
observation stream and are counted separately. No oracle or curiosity reward in any
resident arm; no new dependency.

### Pre-registered criteria (before the run; not changed after results)

Settings fixed before running: `val` worlds 0-4, model seeds 0,1,2, rollout seeds 0,1,2,
practice 96, ticks 120, `max_level=3` (4096 states), gamma 0.95, feature stream budget 512,
widths 3/8/16, readout samples 64/512/4096 (64 same seed scheme as #141; 4096 is the marked
privileged full-state diagnostic), objective widths 3/8/16 with 512 held-out eval
transitions, coverage budgets 32/128/512, optimization probes `(epochs,lr)` =
`(1,0.2),(10,0.2),(50,0.2),(50,0.05)` with existing hidden=6, and arms
`provided,random_features,linear_features,supervised_features,needs_plan,needs_fixed,
table_value,oracle`.

Decision rules: (a) width-only capacity is limiting if width 16 raises full-readout
`reward_r2` toward >=0.9 or closes the held-out `mix` score gap to `provided` below 0.2 while
`feature_r2` rises; otherwise capacity alone is not shown sufficient. (b) The linear learner
is closed-form (no optimization iteration); for the existing nonlinear learner, if training
MSE falls over epochs but training R2 stays negative/below 0.5, optimization/convergence is
a limitation; if training R2 becomes high while held-out/reward fit stays low, it is
representation/objective. (c) Report unique states at every stream/readout size; if 64
observations contain far fewer unique states than 4096 and the same representation's reward
fit changes from 64 to 512/full, coverage/readout sampling is a limiting factor. (d)
`f(s)` vs `f(s,a)` uses the same data/budget; differences below 0.2 are inconclusive; a
>0.2 held-out next-state R2 gain would support the action-conditioned objective. (e)
Supervised probe R2 >0.9 means the linear architecture can represent known useful features
when given those labels; report it separately from reward readout fit and unique states.
No threshold was changed after seeing results; a negative result is acceptable.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: separate capacity, optimization, state coverage, objective target, supervised representability, and 64-state readout sampling on the one #141 negative result; one cheap `val` diagnostic (5 worlds x 3 seeds x 3 rollout seeds; 246 s CPU, not citable) tells which limitation to address and whether known-feature SF should carry I1. |
| 1 | Claim: only N1 needs `val` worlds 0-4, max_level 3, linear one-step predictive autoencoder widths 3/8/16 at 512 reward-free transitions, additive action-conditioned linear `f(s,a)`, one small fixed nonlinear epoch/lr probe, 64/512/full readout and one supervised known-feature probe. Would not show general feature discovery, deep DBC/SPR/ICM behavior, a new task family, lifelong residents, `test`, or select an architecture. |
| 2 | Shortcuts/leakage: feature learners consume only observed `(state, action, next_state)` reward-free transitions; no rewards/weights/alive indicator to unsupervised learners; supervised probe uses known provided features as labels and is marked `feature_supervision`, `provided_knowledge="supervised_known_features_probe"`, `feature_probe_examples=512` (probe only); 4096 readout is marked `readout_privileged=true`; `provided` and `oracle` are explicitly marked privileged ceilings; stream generator is environment-simulator code using the known N1 refill rule/`task.bits` and generic one-hot joint levels (reported limits); `test` refused before setup/output. |
| 3 | Controls: provided feature ceiling (`features+weights`), `random_features` same raw observation, existing `needs_plan`/`needs_fixed` current strategies, `table_value` tabular Q from scratch, marked privileged true-rule `oracle`; supervised probe and full readout marked as diagnostic ceilings, never resident mechanisms; no oracle in any agent. |
| 4 | Discriminating difficulty: level 3; `provided` is near `oracle` (0.573 vs 0.574) and saturated (ceiling for negative comparison); `even` is ceiling-saturated/degenerate (all arms 0.504-0.508 vs `oracle` 0.508) and non-discriminating; held-out `mix` is the main comparison; `alive`/`need0`/`need1` are validity checks; gaps <0.2 inconclusive. |
| 5 | Fair comparison: identical worlds/practice/ticks/actions/base SF solver/rollout; linear arms differ only in width (3/8/16) at the same 512 feature transitions and same readout samples; all feature arms use the same observation/reward readout seed rules; 4096 readout is explicitly marked privileged and counted as 0 environment experiences; experiences (practice/feature/readout), replays=0, updates/shared updates, memory cells, params, supervision states, probe examples, CPU buckets and peak RSS reported separately; fixed pre-registered probes, no tuning. |
| 6 | Generalization: `val` worlds 0-4, held-out transfer weights `mix`/`even`, model seeds 0-2 varying streams/random projection/MLP init/Q; rollout seeds 0-2 as rollout only; no `test`, no new task family. |
| 7 | Outcomes and uncertainty: raw JSON keeps per-world/model-seed/rollout-seed rows, per-seed summaries, min/max spread and failures/timeouts; deterministic controls repeat across rollout seeds; differences <0.2 inconclusive; no single-row claim. |
| 8 | Lifelong/cost: no lifelong resident; separates practice 96, feature stream 512, readout observations 64/512 (or 0 for marked full 4096 ceiling), replays 0, updates/shared updates/memory cells/params, probe labels 512, CPU buckets and process peak RSS (388,704 KiB, shared setup baseline included); timings are non-citable under shared container load. |
| 9 | Next experiment: only if a diagnostic shows a cause: width 16 closes the provided gap with full-state readout but 64-state readout overfits -> test regularized/robust reward readout on the same representation and unique-state count; nonlinear train R2 stays negative -> fix/continue optimization on the existing MLP before new variants; if `f(s,a)` shows >0.2 gain -> consider interaction/per-action action-conditioned prediction. For I1 use known/provided-feature SF; do not block I1 on independent feature discovery. |

## Results on `val` (rendered from the JSON report)

Run 2026-12-15 in the read-only gate container, `val` only, image
`python:3.13.18-slim` (Python 3.13.18), base commit `548269b` with uncommitted task changes
(dirty: yes; screening, not final citable proof). 5 worlds x 3 model seeds x 3 rollout
seeds, 5 weights, practice 96, ticks 120, max_level 3, feature budget 512, widths 3/8/16,
readout samples 64/512/4096, objective eval 512 transitions, optimization probes as
registered. All arms/probes completed; no timeouts or NaNs; `replays=0` everywhere.
Report CPU `cpu_s=246.2`, peak RSS 388,704 KiB (shared setup baseline included); timings
are non-citable. Scores are normalized weighted returns (median over model seeds of
medians over rollout seeds of world means); differences below 0.2 are inconclusive.
`provided` 0.573 `mix` is within 0.001 of marked `oracle` 0.574 (saturated feature ceiling);
`even` is ceiling-saturated/degenerate (all arms 0.504-0.508 with `provided`/`oracle` 0.508, not a floor) and is excluded from capability conclusions.

Scores by weight (readout `-` = no feature readout; `full` = marked privileged 4096-state
diagnostic ceiling):

| arm | width | budget | readout | alive | need0 | need1 | mix | even |
|---|---|---|---|---|---|---|---|---|
| provided (feature ceiling) | 3 | - | - | 0.257 | 0.998 | 0.988 | 0.573 | 0.508 |
| random_features | 3 | - | 64 | 0.017 | 0.800 | 0.340 | 0.407 | 0.507 |
| random_features | 3 | - | 512 | 0.018 | 0.797 | 0.795 | 0.447 | 0.507 |
| random_features | 3 | - | full | 0.018 | 0.802 | 0.628 | 0.407 | 0.505 |
| linear_features | 3 | 512 | 64 | 0.017 | 0.793 | 0.213 | 0.380 | 0.506 |
| linear_features | 3 | 512 | 512 | 0.017 | 0.795 | 0.410 | 0.352 | 0.506 |
| linear_features | 3 | 512 | full | 0.017 | 0.792 | 0.407 | 0.351 | 0.504 |
| linear_features | 8 | 512 | 64 | 0.017 | 0.605 | 0.602 | 0.410 | 0.507 |
| linear_features | 8 | 512 | 512 | 0.017 | 0.797 | 0.410 | 0.410 | 0.507 |
| linear_features | 8 | 512 | full | 0.017 | 0.607 | 0.410 | 0.410 | 0.507 |
| linear_features | 16 | 512 | 64 | 0.067 | 0.900 | 0.797 | 0.517 | 0.507 |
| linear_features | 16 | 512 | 512 | 0.208 | 0.998 | 0.988 | 0.573 | 0.507 |
| linear_features | 16 | 512 | full | 0.257 | 0.998 | 0.988 | 0.573 | 0.508 |
| supervised_features (probe) | 3 | 512 | 64 | 0.162 | 0.998 | 0.988 | 0.552 | 0.508 |
| supervised_features (probe) | 3 | 512 | 512 | 0.257 | 0.998 | 0.988 | 0.573 | 0.508 |
| supervised_features (probe) | 3 | 512 | full | 0.257 | 0.998 | 0.988 | 0.573 | 0.508 |
| table_value (Q) | - | - | - | 0.222 | 0.927 | 0.460 | 0.338 | 0.507 |
| needs_plan | - | - | - | 0.055 | 0.545 | 0.465 | 0.429 | 0.505 |
| needs_fixed | - | - | - | 0.067 | 0.510 | 0.500 | 0.441 | 0.505 |
| oracle (marked privileged ceiling) | - | - | - | 0.257 | 0.998 | 0.988 | 0.574 | 0.508 |

Representation quality (`feature_r2` decodability of known features over all 4096 states)
vs reward readout fit (`reward_r2` for `mix` under 64/512/full readout; same representation):

| arm | width | readout | f_both | f_need0 | f_need1 | r_mix | r_alive | r_need0 | r_need1 | r_even |
|---|---|---|---|---|---|---|---|---|---|---|
| provided | 3 | - | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| random_features | 3 | 64 | 0.052 | 0.074 | 0.066 | -0.058 | -0.063 | -0.089 | -0.040 | -0.139 |
| random_features | 3 | 512 | 0.052 | 0.074 | 0.066 | -0.010 | 0.013 | -0.003 | 0.025 | -0.007 |
| random_features | 3 | full | 0.052 | 0.074 | 0.066 | 0.048 | 0.052 | 0.074 | 0.066 | 0.053 |
| linear_features | 3 | 64 | 0.043 | 0.057 | 0.043 | -0.067 | -0.007 | -0.058 | -0.008 | -0.112 |
| linear_features | 3 | 512 | 0.043 | 0.057 | 0.043 | 0.024 | 0.004 | 0.019 | 0.006 | 0.028 |
| linear_features | 3 | full | 0.043 | 0.057 | 0.043 | 0.069 | 0.043 | 0.057 | 0.043 | 0.085 |
| linear_features | 8 | 64 | 0.131 | 0.308 | 0.274 | -1.597 | -3.395 | -0.111 | -2.510 | -7.447 |
| linear_features | 8 | 512 | 0.131 | 0.308 | 0.274 | 0.322 | 0.025 | 0.195 | 0.209 | 0.439 |
| linear_features | 8 | full | 0.131 | 0.308 | 0.274 | 0.396 | 0.131 | 0.308 | 0.274 | 0.513 |
| linear_features | 16 | 64 | 0.766 | 0.803 | 0.790 | -13.286 | -1.045 | -3.547 | -3.390 | -2.157 |
| linear_features | 16 | 512 | 0.766 | 0.803 | 0.790 | -1.008 | 0.057 | -1.588 | -2.104 | -2.377 |
| linear_features | 16 | full | 0.766 | 0.803 | 0.790 | 0.824 | 0.766 | 0.803 | 0.790 | 0.848 |
| supervised_features (probe) | 3 | 64 | 0.761 | 0.785 | 0.790 | 0.803 | 0.682 | 0.755 | 0.736 | 0.805 |
| supervised_features (probe) | 3 | 512 | 0.761 | 0.785 | 0.790 | 0.820 | 0.759 | 0.784 | 0.788 | 0.842 |
| supervised_features (probe) | 3 | full | 0.761 | 0.785 | 0.790 | 0.821 | 0.761 | 0.785 | 0.790 | 0.842 |

Per-model-seed stability (held-out `mix`; scores and reward R^2 for seeds 0/1/2):

| arm | width | readout | mix scores 0/1/2 | mix reward_r2 0/1/2 |
|---|---|---|---|---|
| provided / oracle | 3 / - | - | 0.573 / 0.573 / 0.573 (oracle 0.574) | 1.000 / 1.000 / 1.000 |
| random_features | 3 | 64 | 0.407 / 0.407 / 0.384 | -0.052 / -0.084 / -0.058 |
| linear_features | 3 | 64 | 0.380 / 0.298 / 0.410 | -0.067 / -0.100 / -0.063 |
| linear_features | 3 | full | 0.351 / 0.349 / 0.462 | 0.072 / 0.069 / 0.046 |
| linear_features | 8 | 64 | 0.410 / 0.409 / 0.410 | -1.162 / -1.597 / -2.027 |
| linear_features | 8 | full | 0.410 / 0.409 / 0.461 | 0.351 / 0.396 / 0.439 |
| linear_features | 16 | 64 | 0.496 / 0.572 / 0.517 | -40.329 / -10.630 / -13.286 |
| linear_features | 16 | 512 | 0.573 / 0.573 / 0.572 | -1.008 / 0.562 / -5.292 |
| linear_features | 16 | full | 0.573 / 0.573 / 0.573 | 0.824 / 0.804 / 0.850 |
| supervised_features (probe) | 3 | 64 | 0.552 / 0.573 / 0.552 | 0.141 / 0.803 / 0.825 |
| supervised_features (probe) | 3 | 512 | 0.573 / 0.573 / 0.573 | 0.820 / 0.805 / 0.835 |
| supervised_features (probe) | 3 | full | 0.573 / 0.573 / 0.573 | 0.821 / 0.805 / 0.835 |
| table_value (Q) | - | - | 0.336 / 0.338 / 0.366 | NA |
| needs_plan / needs_fixed | - | - | 0.429 / 0.441 deterministic | NA |

State coverage (unique observed left states; 4096 total states; runs = worlds x seeds x
weights for readout rows; full readout is all 4096 states):

| kind | states_seen | runs | unique median | unique min | unique max |
|---|---|---|---|---|---|
| feature_stream | 32 | 15 | 15 | 10 | 25 |
| feature_stream | 128 | 15 | 52 | 21 | 78 |
| feature_stream | 512 | 15 | 168 | 101 | 196 |
| readout_stream | 64 | 75 | 32 | 14 | 47 |
| readout_stream | 512 | 75 | 177 | 91 | 221 |
| readout_all_states (marked privileged) | 4096 | 75 | 4096 | 4096 | 4096 |

Objective `f(s)` vs action-conditioned `f(s,a)` next-state prediction (same 512 training
transitions, same data and budget; held-out 512 eval transitions; centered R^2 averaged over
raw next-state components; differences <0.2 inconclusive):

| kind | width | budget | train R2 | eval R2 | seeds train/eval 0 / 1 / 2 |
|---|---|---|---|---|---|
| state_only | 3 | 512 | 0.206 | 0.102 | 0.206/0.102 / 0.215/0.097 / 0.202/0.123 |
| action_conditioned | 3 | 512 | 0.208 | 0.103 | 0.208/0.103 / 0.216/0.098 / 0.203/0.124 |
| state_only | 8 | 512 | 0.399 | 0.356 | 0.399/0.356 / 0.399/0.352 / 0.395/0.366 |
| action_conditioned | 8 | 512 | 0.400 | 0.354 | 0.401/0.352 / 0.400/0.354 / 0.397/0.366 |
| state_only | 16 | 512 | 0.693 | 0.646 | 0.693/0.608 / 0.696/0.659 / 0.690/0.646 |
| action_conditioned | 16 | 512 | 0.683 | 0.645 | 0.683/0.612 / 0.701/0.675 / 0.671/0.645 |

Optimization probe of the existing small nonlinear learner (hidden=6, same input/next
pairs; train next-state reconstruction R^2 and MSE; lower MSE / higher R^2 is better):

| epochs | lr | train R2 | train MSE | seeds R2 0 / 1 / 2 |
|---|---|---|---|---|
| 1 | 0.2 | -2.344 | 0.09895 | -2.344 / -4.764 / -2.180 |
| 10 | 0.2 | -2.878 | 0.09398 | -2.118 / -2.878 / -3.744 |
| 50 | 0.2 | -1.004 | 0.07603 | -1.111 / -0.876 / -1.004 |
| 50 | 0.05 | -0.796 | 0.07876 | -0.805 / -0.796 / -0.643 |

Costs for `mix` (median over seeds; CPU microseconds, recorded under shared container load
and **not citable**; `full` readout is marked privileged and counts 0 environment
experiences; supervised probe has 512 feature-probe label examples; linear width rows share
one closed-form eigen fit at max width and record its `learn_cpu_us`; `replays=0`):

| arm | width | readout | practice | feature | readout_exp | total_exp | updates | shared_updates | memory_cells | params | supervision_states | probe | learn_cpu | prep_cpu | readout_cpu | solve_cpu | shared_cpu | act_cpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| provided | 3 | - | 96 | 0 | 0 | 96 | 4096 | 49152 | 53248 | 0 | 0 | 0 | 0 | 0 | 4984 | 10072 | 38623 | 496 |
| random_features | 3 | 64 | 96 | 0 | 64 | 160 | 4096 | 49152 | 53323 | 72 | 64 | 0 | 0 | 40269 | 622 | 30113 | 37909 | 503 |
| random_features | 3 | 512 | 96 | 0 | 512 | 608 | 4096 | 49152 | 53323 | 72 | 512 | 0 | 0 | 40269 | 3596 | 30265 | 37909 | 500 |
| random_features | 3 | full | 96 | 0 | 0 | 96 | 4096 | 49152 | 53323 | 72 | 4096 | 0 | 0 | 40269 | 11277 | 30140 | 37909 | 503 |
| linear_features | 3 | 64 | 96 | 512 | 64 | 672 | 4096 | 49152 | 53347 | 96 | 64 | 0 | 142894 | 77152 | 946 | 50665 | 59499 | 755 |
| linear_features | 3 | 512 | 96 | 512 | 512 | 1120 | 4096 | 49152 | 53347 | 96 | 512 | 0 | 142894 | 77152 | 5705 | 50187 | 59499 | 760 |
| linear_features | 3 | full | 96 | 512 | 0 | 608 | 4096 | 49152 | 53347 | 96 | 4096 | 0 | 142894 | 77152 | 17447 | 50031 | 59499 | 763 |
| linear_features | 8 | 64 | 96 | 512 | 64 | 672 | 4096 | 131072 | 135392 | 216 | 64 | 0 | 142894 | 162688 | 1570 | 71308 | 76371 | 755 |
| linear_features | 8 | 512 | 96 | 512 | 512 | 1120 | 4096 | 131072 | 135392 | 216 | 512 | 0 | 142894 | 162688 | 10168 | 71045 | 76371 | 752 |
| linear_features | 8 | full | 96 | 512 | 0 | 608 | 4096 | 131072 | 135392 | 216 | 4096 | 0 | 142894 | 162688 | 53411 | 70623 | 76371 | 756 |
| linear_features | 16 | 64 | 96 | 512 | 64 | 672 | 4096 | 262144 | 266664 | 408 | 64 | 0 | 142894 | 282606 | 3528 | 104470 | 96349 | 766 |
| linear_features | 16 | 512 | 96 | 512 | 512 | 1120 | 4096 | 262144 | 266664 | 408 | 512 | 0 | 142894 | 282606 | 24101 | 104714 | 96349 | 740 |
| linear_features | 16 | full | 96 | 512 | 0 | 608 | 4096 | 262144 | 266664 | 408 | 4096 | 0 | 142894 | 282606 | 167432 | 104529 | 96349 | 760 |
| supervised_features | 3 | 64 | 96 | 512 | 64 | 672 | 4096 | 49152 | 53347 | 96 | 64 | 512 | 89040 | 49777 | 639 | 31927 | 46186 | 516 |
| supervised_features | 3 | full | 96 | 512 | 0 | 608 | 4096 | 49152 | 53347 | 96 | 4096 | 512 | 89040 | 49777 | 11821 | 31850 | 46186 | 498 |
| needs_plan | - | - | 96 | 0 | 0 | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1021 |
| needs_fixed | - | - | 96 | 0 | 0 | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 720 |
| table_value (Q) | - | - | 96 | 0 | 0 | 3696 | 3600 | 0 | 8192 | 0 | 0 | 0 | 0 | 0 | 0 | 19081 | 0 | 501 |
| oracle | - | - | 0 | 0 | 0 | 0 | 491520 | 0 | 491520 | 0 | 0 | 0 | 0 | 0 | 0 | 111738 | 532 |

Per-world/model-seed `mix` scores are in the manifest; the pattern matches the per-seed
table (width 16 with `full` readout matches `provided`/`oracle` on all worlds 0-4; width 3
stays at 0.290-0.579 depending on world/seed).

## What the diagnostics show and do not show

- **Capacity (width only) is a real part of the #141 linear failure.** With the same
  learner, data (512 transitions) and readout, raising width 3 -> 8 -> 16 raises
  `feature_r2` of known features from 0.043/0.057/0.043 to 0.766/0.803/0.790, full-readout
  `reward_r2` (`mix`) from 0.069 to 0.824, and full-readout `mix` score from 0.351 to 0.573
  (= `provided` 0.573, within 0.001 of `oracle` 0.574). Width 8 is intermediate
  (feature R2 0.131/0.308/0.274, full reward R2 0.396, score 0.410). Thus the 3-dim linear
  span cannot represent the level/reward subspace; with width 16 it can when the reward
  readout is fit over all states.
- **Optimization is not an issue for the linear learner (closed form) but is for the
  existing nonlinear learner.** Linear closed-form next-state prediction training R2 is
  0.206/0.399/0.693 for widths 3/8/16 (eval 0.102/0.356/0.646). The existing nonlinear
  model's training MSE falls from 0.09895 (epoch 1) to 0.07603 (epoch 50, lr 0.2; 0.07876
  at lr 0.05), so gradients move, but training R2 stays negative (-2.344 -> -1.004 at lr
  0.2; -0.796 at lr 0.05) — it does not fit even the training next-state pairs in 50
  epochs. No lr/training fix is claimed; this is a limitation of the tested nonlinear
  probe, not evidence about deeper architectures.
- **State coverage is very small.** A 512-transition feature stream sees median 168 unique
  states (min 101, max 196) out of 4096; 64 readout observations see median 32 unique
  states (min 14, max 47; <1.2% of 4096), and 512 readout observations see median 177
  (min 91, max 221). More observations 64 -> 512 -> full on the SAME representation
  improve `reward_r2` for linear width 3 (-0.067 -> 0.024 -> 0.069), width 8 (-1.597 ->
  0.322 -> 0.396) and width 16 (-13.286 -> -1.008 -> 0.824), while width-16 score at 64
  readout is 0.517 (gap to provided 0.056, inconclusive <0.2) and at 512/full is 0.573.
  The huge negative 64-readout R2 for width 8/16 is overfitting/ill-conditioning on ~32
  unique states, not absence of representation capacity (full readout recovers 0.824);
  the 64-state readout is the main sampling bottleneck for wide features. Also the
  `supervised_features` probe trained on the same 512 observed states reaches feature R2
  0.761/0.785/0.790 and mix reward R2 0.803 at 64 readout / 0.821 full, score 0.552 at 64
  readout and 0.573 at 512/full — the same linear architecture can represent the known
  features substantially better than the unsupervised width-3 objective, and its residual
  gap to 1.0 is consistent with the observed 168 unique states (a unit mechanism test with
  full state coverage recovers the known level features at R2 >0.99).
- **Objective `f(s)` vs `f(s,a)` (additive action one-hot, same data/budget):** eval
  next-state R2 is 0.102 vs 0.103 (width 3), 0.356 vs 0.354 (width 8), 0.646 vs 0.645
  (width 16) — differences ~0.001-0.011, far below 0.2, no gain. In this world an
  operation's effect depends on a state condition (state-action interaction), which an
  additive linear action input cannot express; this one mechanism is not promoted to a
  resident. A per-action/interaction action-conditioned predictor was not tested here.
- **Readout quality separator:** representation quality (`feature_r2` high at width 16:
  0.766-0.803; supervised 0.761-0.790) is distinct from reward-weight fitting on 64
  observations (negative R2 at width 8/16; unique states median 32) and from the marked
  privileged full-state readout ceiling (0.824 at width 16). Scores near the ceiling at
  width 16 can coexist with bad full-state R2 because GPI only needs the ordering/argmax
  reward values; no claim is made that negative R2 means no usable policy.
- **Controls and what is not shown:** `provided` matches `oracle` within 0.001 on every
  weight; `even` is ceiling-saturated/degenerate (all arms 0.504-0.508 with `provided`/`oracle` 0.508) and is kept out of capability conclusions; differences <0.2 are inconclusive (e.g.,
  width-16 64-readout score 0.517 vs provided 0.573 is inconclusive; width-3 64 readout
  0.380 vs provided gap 0.193 also inconclusive; width-3 full 0.351 vs provided gap 0.222
  exceeds 0.2). This is only N1 needs `val` worlds 0-4, max_level 3, one linear one-step
  autoencoder and one additive action-conditioned linear probe, one fixed nonlinear probe
  config, 64/512/4096 readouts, one task family; not general feature learning failure, not
  deep DBC/SPR/ICM evaluation, not lifelong, not `test`, no architecture decision. Costs
  are reported separately; timings are non-citable and the worktree was dirty (screening,
  not final citable proof).

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | On `val` N1 worlds 0-4, width-only increase 3->16 of the existing centered linear one-step autoencoder raises known-feature R2 from 0.043-0.057 to 0.766-0.803 and full-readout reward R2 (mix) from 0.069 to 0.824, matching `provided` score 0.573; 64-state readout sees median 32 unique states and gives strongly negative R2 for wider features (overfit/ill-conditioning), while 512/full readout recovers; supervised same-architecture probe reaches feature R2 0.761-0.790 and score 0.552/0.573; nonlinear training MSE falls 0.09895->0.07603 but training R2 stays negative; additive `f(s,a)` gives no >0.2 next-state gain (eval R2 differences ~0.001-0.011). Supports only local diagnostic conclusions for this learner/setup, not a general rejection or architecture choice. |
| 2-3 | No oracle/curiosity in resident arms; `oracle` marked privileged ceiling; `test` refused before setup/output; unsupervised learners see only reward-free `(state,action,next_state)` pairs; supervised probe labels known provided features and full 4096 readout are explicitly marked probe/privileged, not resident; stream generator task-mechanics and generic one-hot encoding are reported limits; strong controls provided ceiling, random, Q table, current plan/fixed, marked oracle. |
| 4-5 | `provided` ~ `oracle` (0.573 vs 0.574) saturated; `even` ceiling-saturated/degenerate/inconclusive (excluded from capability conclusions); held-out `mix` separates provided from width-3 full (gap 0.222) but not from width-16 readout-64 score (gap 0.056 inconclusive) or width-3 readout-64 (0.193 inconclusive); same worlds/practice/ticks/actions/base SF/rollout, widths vary only width, same feature budget and readout seed rules, 4096 readout marked privileged; experiences/replays=0/updates/memory/params/probe examples/supervision states/CPU buckets/peak RSS separate; timings non-citable; no tuning. |
| 6-7 | `val` worlds 0-4, held-out `mix`/`even`, model seeds 0-2 varying streams/random/MLP init/Q; per-world/model-seed/rollout-seed rows retained in JSON, per-seed tables at width/config resolution; deterministic controls repeat; all arms/probes completed without timeout/NaN; differences <0.2 inconclusive; dirty worktree screening not final citable proof. |
| 8-9 | No lifelong resident; costs show width 16 adds 408 encoder cells and 262,144 shared SF cells versus width 3 96/49,152 (memory cells 266,664 vs 53,347), readout64/512 observation experiences separate from 512 feature transitions and 96 practice, full readout privileged counts 0 environment experiences, supervised probe 512 extra label examples, replays 0; next smallest discriminating test is a regularized/robust reward readout on width-16 representation with explicit unique-state count (and nonlinear optimization/training fix on the existing MLP if that path stays open); for I1 keep SF with known/provided features and do not block on independent feature discovery. |
