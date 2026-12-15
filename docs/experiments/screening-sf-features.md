# Learned-feature SF pilot on `val` (not citable)

`val` pilot, not citable; no experiment is registered. Raw JSON stays outside git
(git-ignored `lab/runs/sf-features/` in a normal run; this round ran in the read-only gate
container and rendered the tables below from the JSON by script). The command and fixed
settings are in the [manifest](../results/skill/sf-features-val-manifest.txt). This is a
small pilot on the existing N1 needs task (`lab/skill_needs.py`, `lab/skill_sf.py`), not a
framework or an architecture decision.

## Literature review and method choice

Sources checked 2026-12-15 (arXiv abstracts and, for Dayan, the Crossref record abstract):

- Dayan (1993), *Improving Generalization for Temporal Difference Learning: The Successor Representation*, Neural Computation 5(4):613-624, DOI [10.1162/neco.1993.5.4.613](https://doi.org/10.1162/neco.1993.5.4.613) (Crossref abstract). Estimation of returns over time constrains good representations; appropriate generalization between states is determined by how similar their successors are, and TD machinery can learn such representations (navigation example).
- Barreto et al. (2017), *Successor Features for Transfer in Reinforcement Learning*, [arXiv:1606.05312](https://arxiv.org/abs/1606.05312) (NIPS 2017). Successor features decouple environment dynamics from rewards and generalized policy improvement (GPI) considers a set of policies; transfer works when rewards change under the same dynamics, with guarantees before further learning.
- Barreto et al. (2018), *Transfer in Deep Reinforcement Learning Using Successor Features and Generalised Policy Improvement*, [arXiv:1901.10964](https://arxiv.org/abs/1901.10964) (ICML 2018). Relaxes the linear-in-fixed-features constraint to any set of tasks differing in reward; reward functions themselves can be used as features for future tasks, removing the need to specify features beforehand.
- Kulkarni et al. (2016), *Deep Successor Reinforcement Learning*, [arXiv:1606.02396](https://arxiv.org/abs/1606.02396). DSR learns a deep successor map of expected future state occupancy and a reward predictor end-to-end from raw pixels; the value is their inner product; it reports distal-reward sensitivity and bottleneck/subgoal extraction under a random policy.
- Borsa et al. (2019), *Universal Successor Features Approximators*, [arXiv:1812.07626](https://arxiv.org/abs/1812.07626). USFAs combine universal value function approximators, instant successor-feature inference and GPI for generalization to unseen tasks whose description is an input.
- Machado et al. (2018), *Eigenoption Discovery through the Deep Successor Representation*, [arXiv:1710.11089](https://arxiv.org/abs/1710.11089) (ICLR 2018). Eigenoptions come from representations encoding diffusive information flow; the method handles stochastic transitions without handcrafted features by learning nonlinear state representations from raw pixels, using the equivalence between proto-value functions and the successor representation.
- Touati and Ollivier (2021), *Learning One Representation to Optimize All Rewards*, [arXiv:2103.07945](https://arxiv.org/abs/2103.07945). The forward-backward representation learns two representations from reward-free interactions; a posterior reward representation yields an explicit policy without planning, with suboptimality proportional to unsupervised approximation error.
- Lehnert and Littman (2018), *Transfer with Model Features in Reinforcement Learning*, [arXiv:1807.01736](https://arxiv.org/abs/1807.01736); and (2019), *Successor Features Combine Elements of Model-Free and Model-based Reinforcement Learning*, [arXiv:1901.11437](https://arxiv.org/abs/1901.11437). Model features cluster behaviorally equivalent states and are equivalent to a model reduction; learning SF is shown equivalent to learning a model reduction; features predictive of future reward outcomes generalize across variations in both transitions and rewards.

Chosen method (ONE simplest): a **centered linear autoencoder of one-step observed
consequences**, solved in closed form as a whitened predictive PCA of centered
covariance/cross-covariance (`lab/skill_sf_features.py`; revised after review r3 to center
x and the next observation instead of using uncentered second moments). From a
reward-free stream of observed `(state, next_state)` transitions it learns a `m -> 3` linear
encoder `W` and the current-observation mean; the 3 features are `W^T (x - mean)` of the
raw observation (`x` = 8 item bits + one-hot joint pair of need levels). Why this one: it
uses only stdlib linear algebra, needs no neural network or graph eigendecomposition,
follows the predictive/SR view (Dayan 1993; Lehnert and Littman), and directly tests whether
useful features can be learned without the hand-made level indicators. Deep USFA/FB, DSR
and eigenoptions are richer but need function approximation/deep learning outside this
small stdlib pilot.

## Design

Same N1 needs task, `val` worlds 0-4, `PILOT_MAX_LEVEL=3` (harder pre-registered level;
level 4 is non-discriminating per the existing SF pilot), 120 ticks, 96-pair shared practice
stream fitting one frozen `FeatureModelAgent(0)` per world (as in `lab/skill_sf.py`). The
same four base need policies (`need0`, `need1`, `greedy`, `plan`), exact discounted SF
(`gamma=0.95`) and GPI are used through the public `lab.skill_sf` functions; this module
does not edit `lab/skill_sf.py`. Goal weights are the existing N1 weight set: sanity/aligned
`alive (1,0,0)`, `need0 (0,1,0)`, `need1 (0,0,1)` and held-out `mix (0.5,1,2)`,
`even (0,1,1)`.

Feature arms (all 3-dimensional, same base policies and evaluation):
- `provided` (marked feature ceiling): the existing hand-made `(both_alive, need0_alive,
  need1_alive)` level indicators, with the task weights known directly (provided knowledge).
- `random_features`: a seeded Gaussian random projection of the same raw observation to 3
  dimensions; no feature learning experiences.
- `learned_features`: the predictive autoencoder encoded from a seeded reward-free
  observation stream (uniform random operations from `task.start` and full levels) at
  feature experience budgets `32, 128, 512`; model seeds 0-2 vary the exploration stream.
  The stream generator (`observe_stream`) is environment-simulator code: it applies the
  known N1 refill rule and `task.bits` to the observed item transitions to produce observed
  `(state, next_state)` pairs (task-mechanics knowledge, reported as a limit and not hidden
  from the feature learner). The feature learner itself (`learn_predictive_features`)
  consumes only those raw observation pairs; it receives no rewards, task weights or alive
  indicators.

Controls: `needs_plan` and `needs_fixed` are the current `skill_needs` strategies (the
latter is the needs phase choice used by `skill_i0`); `table_value` is tabular Q-learning
from scratch per weight on real task interactions (`lab.skill_sf.q_learning`, same
`TD_EPISODES=30`, `alpha=0.2`, `epsilon=0.1`, `gamma=0.95`, own `30*ticks` transitions per
weight reported); `oracle` is the marked privileged true-rule exact constrained DP ceiling
(evaluation only). For non-provided feature arms, the new goal reward `r(s)=phi_true(s).w`
is mapped to linear readout weights over the arm's features by least-squares regression with
intercept over all 4096 states. This full-state reward readout is **provided knowledge /
supervision**, marked per row as `provided_knowledge="full_state_reward_readout"`,
`supervision=true`, `supervision_states=4096` per goal-weight row (5x4096 per
world/seed/budget; its readout CPU is reported separately); it
is not counted as environment experience, and the negative result is therefore under this
privileged readout. `reward_r2` and `feature_r2` are centered (incremented) R^2 with
intercept, recording how much of the goal reward and each provided feature variation is in
the arm's linear span (the readout intercept is omitted from the GPI weight vector because
a state-independent constant reward cancels in the action comparison). Differences below
0.2 are inconclusive. Model seeds 0-2 vary feature learning/random features and Q training;
rollout seeds 0-2 are episode/rollout seeds only (deterministic arms repeat). Experiences
are reported separately as `practice_experiences`, `feature_experiences` and TD
transitions; replays, updates, shared successor updates, memory cells, feature learning/
readout/SF solve/rollout CPU, supervision states and per-arm peak RSS are separate fields.
Timings were recorded in containers under shared host load and are not citable.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: learn whether 3-dimensional features discovered from reward-free one-step consequences can replace hand-made level indicators for SF/GPI transfer on held-out N1 goals, and at what experience cost; one small `val` pilot (5 worlds x 3 seeds x 3 budgets), cheap enough to decide the next feature-learning test. |
| 1 | Claim: only the N1 needs task, `val` worlds 0-4, linear predictive features of dimension 3, one raw observation encoding, one random exploration stream, one SF/GPI setup. It would not show general feature discovery, deep USFA/FB/eigenoption behavior, a new task family, lifelong residents, or `test` performance; no architecture is selected. |
| 2 | Shortcuts/leakage: no oracle inside any resident arm; the learned feature learner (`learn_predictive_features`) receives only observed `(state, next_state)` pairs (raw item bits and one-hot level pair), no rewards/weights/alive indicator; the stream generator is environment-simulator code that applies the known N1 refill rule and `task.bits` to produce those pairs (task-mechanics knowledge, explicitly a limit); the one-hot level encoding is generic raw observation encoding, not a hand-made alive feature (reported as a risk); `provided` is explicitly marked provided knowledge and feature ceiling; `oracle` is marked privileged evaluation-only; the full-state reward readout for non-provided feature arms is explicitly marked provided-knowledge supervision (`provided_knowledge`, `supervision_states=4096` per row) and uses no environment interactions; `test` refused. |
| 3 | Controls: strong simple baselines `provided` features (marked ceiling), `random_features` same raw observation, `learned_features` at three experience budgets, `table_value` tabular Q from scratch, current `needs_plan`/`needs_fixed` strategies, and marked privileged true-rule `oracle`; no oracle in agent. |
| 4 | Discriminating difficulty: `PILOT_MAX_LEVEL=3` (level 4 was saturated for N1 needs); `even` is expected floor-like/non-discriminating as in the existing SF pilot, and `provided` may equal `oracle`; the discriminating comparison is `learned_features` vs `provided`/`random_features`/controls on held-out `mix`, with `alive`/`need0`/`need1` validity checks. |
| 5 | Fair comparison: identical worlds/tasks/practice/ticks/actions/base policies/SF solver/rollout for feature arms; all feature arms use dimension 3 and the same frozen consequence model; `provided` receives known weights, learned/random receive the same full-state reward readout marked as provided-knowledge supervision; experiences (practice, feature, TD), supervision states, replays, updates/shared updates, memory cells/params, CPU and RSS reported separately; Q budget larger and reported; no post-hoc tuning. |
| 6 | Generalization: held-out `val` worlds 0-4, held-out transfer weights `mix`/`even` not matching base policies, model seeds 0-2 varying the feature stream/random projection; no `test`, no new task family. |
| 7 | Outcomes and uncertainty: per-world/model-seed/rollout-seed rows, per-model-seed summaries, medians/min/max, failures/timeouts if any, stability across three feature seeds; model seeds are not episode seeds; deterministic controls repeat across rollout seeds; no single-row claim and no tuning. |
| 8 | Lifelong/cost: no lifelong resident; measures feature learning cost at 32/128/512 experiences separately from practice (96) and TD (3600 transitions/weight), no replays, SF shared solve/memory, CPU buckets and peak RSS per arm in separate processes. |
| 9 | Next experiment: with the centered predictive learner and intercept readout already in place, if centered learned features still have weak reward-span R^2 and a >0.2 score gap to `provided`, test the smallest richer learner (nonlinear predictive features or principal components of the SR/diffusion operator) and a larger reward-free stream; if they match `provided` within 0.2 on `mix`, test a new held-out task family/goal subspace and report the experience threshold; stop and keep the simple provided features otherwise. |

## Results on `val`

Run 2026-12-15 on `val`, commit `local` (not published), `dirty: yes`, image
`python:3.13.18-slim` (Python 3.13.18); 5 worlds x 3 model seeds x 3 rollout seeds, 3
feature budgets, 5 weights. Raw JSON was produced and rendered by a small script inside the
read-only gate container (not archived; normal output is git-ignored
`lab/runs/sf-features/val.json`). All arms completed, no timeouts. This run uses the
centered predictive learner, the intercept/centered R^2 readout, and the marked full-state
reward-readout supervision added after review r3. Scores are normalized weighted returns;
the summary computes, for score/alive/R^2, median over model seeds 0-2 of median over
rollout seeds of the mean over worlds (costs use mean over rollout seeds instead of
median), and per-seed rows are in the JSON. Rollout seeds
repeat identical rows here; columns are deterministic per model seed. `provided` is within
0.001 of the marked privileged `oracle` (`mix` 0.573 vs 0.574; other weights identical to
displayed precision; saturated for the provided feature arm), and `even` is floor-like/
non-discriminating.

Scores by weight (median over model seeds; budget `-` = no feature learning):

| arm | budget | alive | need0 | need1 | mix | even |
|---|---|---|---|---|---|---|
| provided (feature ceiling) | - | 0.257 | 0.998 | 0.988 | 0.573 | 0.508 |
| random_features | - | 0.018 | 0.802 | 0.628 | 0.407 | 0.505 |
| learned_features | 32 | 0.017 | 0.800 | 0.407 | 0.407 | 0.506 |
| learned_features | 128 | 0.017 | 0.797 | 0.408 | 0.406 | 0.505 |
| learned_features | 512 | 0.017 | 0.792 | 0.407 | 0.351 | 0.504 |
| table_value (Q) | - | 0.222 | 0.927 | 0.460 | 0.338 | 0.507 |
| needs_plan | - | 0.055 | 0.545 | 0.465 | 0.429 | 0.505 |
| needs_fixed | - | 0.067 | 0.510 | 0.500 | 0.441 | 0.505 |
| oracle (marked privileged ceiling) | - | 0.257 | 0.998 | 0.988 | 0.574 | 0.508 |

Feature quality (`feature_r2` of each provided feature and `reward_r2` of goal rewards,
centered/intercept R^2 in the arm's feature span, median over seeds; `provided` is 1.000 by
construction):

| arm | budget | f_both | f_need0 | f_need1 | r_alive | r_need0 | r_need1 | r_mix | r_even |
|---|---|---|---|---|---|---|---|---|---|
| random_features | - | 0.052 | 0.074 | 0.066 | 0.052 | 0.074 | 0.066 | 0.048 | 0.053 |
| learned_features | 32 | 0.162 | 0.225 | 0.136 | 0.162 | 0.225 | 0.136 | 0.244 | 0.300 |
| learned_features | 128 | 0.046 | 0.107 | 0.121 | 0.046 | 0.107 | 0.121 | 0.163 | 0.199 |
| learned_features | 512 | 0.043 | 0.057 | 0.043 | 0.043 | 0.057 | 0.043 | 0.069 | 0.085 |

Budget curve (learned features; no budget reaches reward or feature R^2 >= 0.9, so the
experience count to learn a useful feature representation is **not reached within 512**;
centered R^2 is small positive, not negative):

| feature experiences | mix score | mix reward R^2 | r_alive | f_both | f_need0 | f_need1 |
|---|---|---|---|---|---|---|
| 32 | 0.407 | 0.244 | 0.162 | 0.162 | 0.225 | 0.136 |
| 128 | 0.406 | 0.163 | 0.046 | 0.046 | 0.107 | 0.121 |
| 512 | 0.351 | 0.069 | 0.043 | 0.043 | 0.057 | 0.043 |

Per-seed stability (three feature/model seeds; deterministic controls repeat):

| arm | budget | weight | seed 0 | seed 1 | seed 2 | min | max |
|---|---|---|---|---|---|---|---|
| random_features | - | mix | 0.373 | 0.407 | 0.459 | 0.373 | 0.459 |
| learned_features | 32 | mix | 0.407 | 0.352 | 0.408 | 0.352 | 0.408 |
| learned_features | 128 | mix | 0.406 | 0.409 | 0.406 | 0.406 | 0.409 |
| learned_features | 512 | mix | 0.351 | 0.349 | 0.462 | 0.349 | 0.462 |
| learned_features | 32 | alive | 0.018 | 0.017 | 0.017 | 0.017 | 0.018 |
| learned_features | 128 | alive | 0.017 | 0.017 | 0.017 | 0.017 | 0.017 |
| learned_features | 512 | alive | 0.017 | 0.017 | 0.018 | 0.017 | 0.018 |
| provided / oracle | - | mix | 0.573 / 0.574 | 0.573 / 0.574 | 0.573 / 0.574 | 0.573 / 0.574 | 0.573 / 0.574 |

Learned per-seed `reward_r2` on `mix` is 0.244/0.222/0.344 (budget 32),
0.178/0.163/0.109 (128), 0.072/0.069/0.046 (512) for seeds 0/1/2; quality falls rather
than rising with more experiences. Costs (median over seeds of per-world means; CPU in
microseconds, timings recorded under shared container load and **not citable**; peak RSS
per arm is the fork child process high-water in KiB and includes the shared precomputed
world-setup baseline; the parent process peak was 97,012 KiB; `replays=0` for every arm;
`supervision_states=4096` for random/learned full-state reward readout, 0 otherwise):

| arm | budget | peak_rss_kib | practice_exp | feature_exp | total_exp | updates | shared_updates | memory_cells | params | supervision_states | learn_cpu | prep_cpu | readout_cpu | solve_cpu | shared_cpu | act_cpu |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| provided | - | 39412 | 96 | 0 | 96 | 4096 | 49152 | 53248 | 0 | 0 | 0 | 0 | 4799 | 8819 | 16857 | 482 |
| random_features | - | 41584 | 96 | 0 | 96 | 4096 | 49152 | 53320 | 72 | 4096 | 0 | 39846 | 10173 | 8835 | 15411 | 481 |
| learned_features | 32 | 43748 | 96 | 32 | 128 | 4096 | 49152 | 53344 | 96 | 4096 | 23524 | 48648 | 10356 | 8951 | 15515 | 489 |
| learned_features | 128 | 43748 | 96 | 128 | 224 | 4096 | 49152 | 53344 | 96 | 4096 | 46426 | 48635 | 10334 | 9037 | 15826 | 487 |
| learned_features | 512 | 43748 | 96 | 512 | 608 | 4096 | 49152 | 53344 | 96 | 4096 | 95435 | 48636 | 10318 | 9017 | 15644 | 489 |
| table_value (Q) | - | 33464 | 96 | 0 | 3696 | 3600 | 0 | 8192 | 0 | 0 | 0 | 0 | 0 | 18259 | 0 | 479 |
| needs_plan | - | 33464 | 96 | 0 | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 956 |
| needs_fixed | - | 33464 | 96 | 0 | 96 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 666 |
| oracle | - | 33872 | 0 | 0 | 0 | 491520 | 0 | 491520 | 0 | 0 | 0 | 0 | 0 | 107955 | 0 | 487 |

Gaps (`left - right`; `inconclusive` = |gap| < 0.2; learned512 = budget 512):

| weight | provided - learned512 | inconclusive | learned512 - random | inc. | learned512 - plan | inc. | learned512 - table | inc. | provided - plan | inc. |
|---|---|---|---|---|---|---|---|---|---|---|
| alive | +0.240 | no | -0.002 | yes | -0.038 | yes | -0.205 | no | +0.202 | no |
| need0 | +0.207 | no | -0.010 | yes | +0.247 | no | -0.135 | yes | +0.453 | no |
| need1 | +0.582 | no | -0.222 | no | -0.058 | yes | -0.053 | yes | +0.523 | no |
| mix | +0.221 | no | -0.055 | yes | -0.078 | yes | +0.014 | yes | +0.144 | yes |
| even | +0.004 | yes | -0.001 | yes | -0.001 | yes | -0.002 | yes | +0.003 | yes |

## What it shows and what it does not

- **Negative result for this centered simplest method:** the 3-dimensional centered linear
  predictive autoencoder from observed one-step consequences still does **not** capture the
  provided level/reward subspace adequately: centered/intercept `feature_r2`/`reward_r2`
  are only 0.043-0.300 (small positive, not zero, not negative) at 32/128/512 experiences
  and across three seeds, and no budget reaches 0.9. On held-out `mix` the final learned
  score (0.351) is 0.221 below `provided` (0.573) in the same SF/GPI setup. More
  experiences do not help (`mix` 0.407/0.406/0.351; quality falls after budget 32).
- **Scope of the negative claim:** this is under centered covariance/cross-covariance
  features and a **privileged full-state reward readout** (all 4096 state rewards fitted
  for non-provided feature arms; marked `full_state_reward_readout`/`supervision_states`),
  so the readout privilege cannot explain the negative score gap. The small nonzero R^2
  does not prove the reward subspace is absent; it shows the learned span explains too
  little of the variation. Raw observations mix 8 item bits with the one-hot level pair;
  a linear 3-dim predictive encoder spends its dimensions on broad observation dynamics
  rather than the nonlinear alive thresholds. This is qualitative, not proven here.
- **Controls:** provided features are within 0.001 of the marked true-rule oracle ceiling
  on every weight (0.257/0.998/0.988/0.573/0.508 vs 0.257/0.998/0.988/0.574/0.508), so the
  SF/GPI machinery and task work; `even` is floor-like for all arms (0.504-0.508) and
  inconclusive; `table_value` (Q) is above `learned512` on `alive` (+0.205) while
  `need0`/`need1`/`mix`/`even` gaps are < 0.2 (inconclusive); `learned512` vs
  `needs_plan` is below 0.2 on `alive`/`need1`/`mix`/`even` (on `need0` learned is higher
  by 0.247); `provided` vs `needs_plan` clears 0.2 on `alive`/`need0`/`need1` but not on
  held-out `mix` (+0.144, inconclusive). `random_features` is higher than `learned512` on
  `need1` (-0.222 for learned) and within 0.2 on other weights.
- **Stability/cost:** learned `mix` score spread across seeds is small at 32/128
  (<=0.056) and larger at 512 (0.113, min 0.349 max 0.462); centered R^2 stays small
  positive on all seeds. Costs are separated: learned features add 32/128/512 observed
  transitions to the shared 96 practice observations plus 96 encoder/mean parameters
  (53344 memory cells with SF tables and states), versus `table_value` 3696
  experiences/3600 TD updates/8192 cells per weight and current strategies 96 experiences
  with no value table; `needs_plan`/`needs_fixed` have **higher** act CPU (956/666 us)
  than feature/table/oracle arms (479-489 us) in this non-citable timing. Per-arm RSS is
  39,412-43,748 KiB for feature arms vs 33,464-33,872 KiB for table/needs/oracle arms
  (shared setup baseline included). Supervision is counted per row as 4096 reward states
  per goal weight (5x4096 per world/seed/budget) for random/learned readout, 0 for
  provided/controls.
- **Not shown:** that feature discovery fails generally; that a nonlinear/deeper/SR
  decomposition method or a different raw encoding/dimension fails; a new task family,
  lifelong residents, `test`, or citable timings; no architecture is chosen or rejected.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | On `val`, the centered 3-d linear one-step predictive feature learner produced only small centered R^2 (0.043-0.300) for every provided feature and goal reward at 32/128/512 experiences, and its SF/GPI transfer on held-out `mix` was 0.351 vs provided 0.573 (gap +0.221, above 0.2). This supports a negative result for this simplest linear method/raw encoding/dimension under privileged full-state reward readout on N1 `val`, not a general rejection of learned features; no general-intelligence/lifelong/test claim. |
| 2-3 | No oracle in resident arms; `oracle` marked privileged; `test` refused; the learned feature learner consumes only observed reward-free `(state,next_state)` pairs (no rewards/weights/alive indicator), while the stream generator is environment-simulator code using the known N1 refill rule/`task.bits` (task-mechanics knowledge reported as a limit); generic one-hot level encoding is a reported risk/limit; the non-provided readout's full-state reward is explicitly marked provided-knowledge supervision (`provided_knowledge`, `supervision_states=4096` per goal-weight row, separate CPU) so the negative result is under that privilege; controls were strong `provided` feature ceiling, random projection, `table_value` Q, current `needs_plan`/`needs_fixed`, and marked true-rule `oracle`. |
| 4-5 | `provided` is within 0.001 of `oracle` (saturated; `mix` 0.573 vs 0.574); `even` is floor-like (0.504-0.508, inconclusive); discriminating held-out `mix` separates provided vs learned by 0.221, while learned vs current plan/table/random is below 0.2 on `mix` (inconclusive) and worse than Q on `alive` (-0.205). Same worlds/practice/ticks/actions/base SF/rollout/dim=3; centered learner and centered/intercept R^2; experiences, supervision states, replays (0), updates/shared updates/memory/params, CPU buckets and per-arm RSS separated; Q budget larger and reported; no tuning. |
| 6-7 | `val` worlds 0-4, held-out weights `mix`/`even`, three model seeds varying feature stream/random projection/Q training; per-seed rows kept; deterministic controls repeat; all arms finished without timeouts; R^2 and scores per seed show weak capture/stable failure; timings non-citable. |
| 8-9 | No lifelong residents; costs show learned feature stream adds only 32-512 transitions and a small 96-parameter linear encoder (plus 4096-state privileged readout), but does not capture the level subspace adequately; next smallest discriminating test is a richer reward-free feature learner (nonlinear predictive features or a larger feature dimension/SR-PCA) on the same `val` setup, checking whether centered `feature_r2`/reward R^2 rises above 0.9 before considering a new task family; otherwise keep provided features and stop. |
