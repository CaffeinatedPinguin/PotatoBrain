# Observatory behavior discovery methods (OBS-004)

Research/design only for [#84](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/84), parent
[#82](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/82). Linked implementation pilot:
[OBS-005 #88](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/88). Sources were opened on
2026-12-14; implementation licenses were checked on GitHub/CRAN. No service, dependency, world, or
code is part of this task.

## What must be distinguished

| Phenomenon | Observable evidence | Not sufficient |
|---|---|---|
| Stochastic novelty | rare action/n-gram/transition count above a stationary null, with sampling uncertainty | one novel event, noise, or a fixed rare-behavior prior |
| Persistent strategy shift | sustained change in action/transition/outcome distribution over windows, with effect size and uncertainty | transient noise or one unusual episode |
| Newly acquired skill | task success/performance changes with experience after controls for opportunity and difficulty | action novelty without outcome change |
| Specialization | repeated measures show an individual differs from the population over time/contexts | one episode or pooled population mean |
| Interactions | co-occurrence/sequence between agents beyond a permutation null, with time/spatial context | static correlation or uncalibrated association index |
| Population-level pattern | distribution over individuals/populations changes; divergence needs independent populations | a single resident or one seed |

All are candidate evidence, never intent. Labels are evaluator-only and never detector inputs. Discovery
(hypothesis generation, exploratory scan) is separate from confirmation (frozen, preregistered test).

## Literature, implementations and fit

| Area / primary source | Implementation and license | Fit, limits, domain mismatch | Decision |
|---|---|---|---|
| Cheap baselines: action/transition counts, sliding windows, empirical multinomial distributions, G-test/log-likelihood change scores, CUSUM on success | Python standard library only | Few assumptions, interpretable, tiny CPU/RSS/disk; weak for long-range/hidden-state structure; thresholds need null calibration | **Keep** as first-line detectors |
| Offline multiple change points: PELT ([Killick et al. 2012](https://arxiv.org/abs/1101.1438)); review ([Truong et al. 2020](https://arxiv.org/abs/1801.00718)) | [ruptures](https://github.com/deepcharles/ruptures) BSD-2-Clause (Python/NumPy); R `changepoint` GPL-2/3 | Exact optimum for a chosen cost/penalty; penalty and independence assumptions; offline; symbolic categories need custom cost; linear cost is claimed under mild conditions | **Keep** idea; **defer** library until baseline fails |
| Online BOCPD ([Adams & MacKay 2007](https://arxiv.org/abs/0710.3742)) | [hildensia](https://github.com/hildensia/bayesian_changepoint_detection) MIT | Run-length posterior and uncertainty; hazard/prior and segment model must be chosen; independent-segment assumption; no symbolic model out of the box | **Defer** to online/long-stream stage |
| Behavioral change point analysis ([Gurarie et al. 2009](https://doi.org/10.1111/j.1461-0248.2009.01293.x)) | R [bcpa](https://cran.r-project.org/web/packages/bcpa/index.html), CRAN license "Unlimited" | Designed for autocorrelated, gappy continuous movement; robust/efficient there; domain mismatch with discrete lab actions | **Reject** for OBS-005; defer to spatial/movement stage |
| Categorical sequence analysis: TraMineR ([Gabadinho et al. 2011](https://www.jstatsoft.org/article/view/v040i04)) | R, GPL-2 or later | Strong descriptive distances/clustering/plots for categorical sequences; offline, not a streaming detector; R dependency | **Defer** as comparison/reporting tool |
| Sequential pattern mining: PrefixSpan ([Pei et al. 2001](https://doi.org/10.1109/ICDE.2001.914830)) | [PrefixSpan-py](https://github.com/chuanconggao/PrefixSpan-py) MIT | Finds frequent subsequences, gaps allowed; threshold/threshold-explosion and multiple testing; not calibrated evidence | **Defer** until n-gram baseline is insufficient |
| HMM / AR-HMM ([Wiltschko et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4708087/); [VAME](https://www.nature.com/articles/s42003-022-04080-7)) | [hmmlearn](https://github.com/hmmlearn/hmmlearn) BSD-3-Clause; MoSeq/Keypoint-MoSeq licenses restrictive | Needs features, state-count/model selection and big data; label switching; pose/continuous domain; no evidence learned latent states beat counts on symbolic traces | **Reject** for OBS-005; **defer** if continuous sensors arrive |
| Pose-based unsupervised ethology: MotionMapper ([Berman et al. 2014](https://doi.org/10.1098/rsif.2014.0672)), B-SOiD ([Hsu & Yttri 2021](https://www.nature.com/articles/s41467-021-25420-x)), VAME, Keypoint-MoSeq ([Weinreb et al. 2024](https://doi.org/10.1038/s41592-024-02318-2)) | [MotionMapper](https://github.com/gordonberman/MotionMapper) has no license file (GitHub API: null); [B-SOiD](https://github.com/YttriLab/B-SOID) GPL-3.0; [VAME](https://github.com/LINCellularNeuroscience/VAME) GPL-3.0; [Keypoint-MoSeq](https://github.com/dattalab/keypoint-moseq/blob/main/LICENSE.md) non-commercial academic use only | Video/keypoint inputs, UMAP/PyTorch/heavy dependencies; B-SOiD paper reports under five minutes for one hour of 60 fps data on a 128 GB RAM CPU; VAME trains on ~1.3M samples; no video/pose stream in current lab; licence blocks reuse for some tools | **Reject** now; **defer** only with pose/video data |
| Clustering (`k-means`, HDBSCAN) | [scikit-learn](https://github.com/scikit-learn/scikit-learn) BSD-3-Clause | Metric/cluster-number choices, no ground truth, internal validity biased; pose studies show method-dependent "behaviors" | **Reject** as first-line detector; **defer** exploratory only |
| Social/network analysis: randomization test ([Bejder et al. 1998](https://doi.org/10.1006/anbe.1998.0802)), `asnipe` ([Farine 2013](https://cran.r-project.org/web/packages/asnipe/index.html)) GPL-2, null models ([Farine 2017](https://doi.org/10.1111/2041-210X.12772)), Leiden ([Traag et al. 2019](https://www.nature.com/articles/s41598-019-41695-z)) | [leidenalg](https://github.com/vtraag/leidenalg) GPL-3.0 | Needs association/observation-bias-aware permutation nulls and multiple-testing control; no multi-agent traces yet; community detection is descriptive, not intent | **Defer** to multi-agent stage |
| Artificial-life novelty search ([Lehman & Stanley 2011](https://doi.org/10.1162/EVCO_a_00025)); MAP-Elites ([Mouret & Clune 2015](https://arxiv.org/abs/1504.04909)) | Algorithms generate/illuminate diverse solutions | Optimizes or archives novelty in a chosen behavior space; does not test persistence or label evidence; no standard ALife behavior-discovery benchmark found in this scoped search | **Reject** as detector; keep the warning that novelty differs from adaptation |
| Rare-behavior sampling ([Bar et al. 2024](https://arxiv.org/abs/2412.03452)) | Graph anomaly scores prioritize human annotation | Reports average 70% improvement over random sampling on pose/acceleration datasets; needs pose/video and annotation budget; wrong input domain here | **Defer** to rare-event annotation support |

### Negative results and domain mismatch

- Seven unsupervised mapping methods differed considerably; higher-dimensional clustering performed
  better (Todd et al. 2017, [DOI](https://doi.org/10.1088/1478-3975/14/1/015002)).
- Four pose tools produced different cluster counts and durations; VAME had label-transfer limits, and
  internal validation metrics were biased; different methods sometimes lacked a common behavior cluster
  (Mlost et al. 2025, [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12142628/)).
- VAME reports three experts agreed on 71.93% of frames and all three disagreed on 14.47%
  ([paper](https://www.nature.com/articles/s42003-022-04080-7)); Keypoint-MoSeq shows keypoint jitter
  creates flicker and smoothing blurs real transitions
  ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10055085/)). Human labels are noisy evidence, not truth.
- Repeatability is real but noisy: meta-analysis mean 0.37 (~35% of variation among individuals) across
  759 estimates (Bell et al. 2009, [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC3972767/)). Individual
  specialization is widespread but needs repeated per-individual measures (Bolnick et al. 2003,
  [DOI](https://doi.org/10.1086/343878)).
- Change-point methods assume a segment model/penalty; null calibration is mandatory because
  autocorrelation, bursts and missing time create false alarms (Killick 2012; Adams & MacKay 2007;
  Gurarie 2009). The Turing benchmark uses five human annotators and still measures annotation
  disagreement ([van den Burg & Williams 2020](https://arxiv.org/abs/2003.06222)).

## Labelled synthetic traces and real traces

Synthetic traces are generated deterministically with standard library only. Evaluator labels live in a
separate file keyed by trace and tick; the detector sees only event/tick/agent/action/outcome records.

| Family | Evaluator-only label | Why it discriminates |
|---|---|---|
| Stationary null | no change point | false-alert baseline; vary entropy, autocorrelation, bursts, alphabet, periodic schedule |
| Stochastic novelty | rare event time range, not a shift | distinguishes low-rate novelty from a persistent change |
| Persistent shift | change point tick and changed statistic | graded effect sizes, abrupt and gradual; held-out strategies/seeds |
| Skill acquisition | success-onset tick / learning segment | success curve changes with experience; action-only and shuffled-order controls |
| Specialization | agent IDs with different repeated profiles | same population mean; shuffle within-agent control |
| Noise and gaps | missing ticks/fields, noise level | robustness; detector must abstain or widen uncertainty, not invent alarms |
| Interactions (later) | pair/timing pattern against permutation null | requires multi-agent traces; not in OBS-005 |

Held-out splits must hold out agents/strategies and trace lengths, not only seeds. Tune on synthetic `val`
only; freeze code/parameters before the held-out test. E3a/E3b have no labelled behaviour-change/onset
events and only scripted agents, so E3 is used only for the fixed robustness/alert-rate check below; never
use the lab `test` split without a registered experiment. I0 traces depend on the OBS-001 contract/fixture
(#83); this tree has no I0 fixture yet, so the required I0 check and any I0 claim are blocked until that
fixture exists and must be recorded as a limitation. Human review: two reviewers independently mark sampled
windows (change/no change/ambiguous, evidence event IDs, time range), record disagreement/agreement and
time; adjudicate disagreements; labels stay evaluator-only. Do not require real agents to exhibit
preselected behaviors; report negative and ambiguous cases.

## Metrics, uncertainty and cost

- **Precision/recall** against labels with a stated tolerance window `W` (match if detection falls within
  `W` ticks of the labelled change/onset); report counts and per-family/per-strategy results.
- **False alerts per simulated time**: false detections divided by total simulated ticks (report per
  10,000 ticks) on stationary and unchanged segments, plus time to first false alarm.
- **Detection delay**: median and 90th percentile from change/onset to first correct alert; report missed
  events and timeouts, not only successful detections.
- **Robustness and uncertainty**: curves over effect size, noise, missing fraction, trace length, alphabet
  and sampling rate; bootstrap intervals over seeds/traces; human-label uncertainty; abstention/score
  calibration. Report per-seed/per-agent rows, not only a median.
- **Cost**: CPU ms/tick and peak RSS, disk bytes/event and per simulated hour, scale at 1 and 20 agents;
  keep raw traces outside Git (fixtures small, manifests committed). Measure in Docker; label budgets as
  budgets, never as measured capacity.

## Decision and smallest next pilot

**Decision:** keep only standard-library cheap baselines as candidates for OBS-005: sliding-window action
and transition distributions with G-test/log-likelihood change scores, rare n-gram counts against a
stationary null, and a simple CUSUM on task success. Defer PELT/BOCPD, HMMs, pattern mining, clustering and
all pose/network methods; reject learned representations, MotionMapper (no license), Keypoint-MoSeq
(academic-only), and novelty search/MAP-Elites as detectors. Reasons are in the table: no evidence learned
representations are needed for discrete lab traces, and several candidates carry dependency, licence,
compute or domain mismatch.

**Pilot for OBS-005 (#88), smallest discriminating scope:** implement the kept stdlib baselines on the
OBS-001 (#83) event contract, labelled synthetic traces above, the fixed E3 robustness/alert-rate check,
and the required I0 actual trace with human evidence review. Preregister the pilot entry before runs:
families (6 × 10 seeds × 5,000 ticks), thresholds, metrics and splits; tune only on synthetic training/`val`,
then freeze and run held-out synthetic strategies. Primary detector: parametric sliding-window multinomial
G-test/log-likelihood change score on action/transition histograms (plus CUSUM on success for skill events).
Strong independent control: stdlib permutation-calibrated two-sample chi-square/KS sliding-window histogram
detector on the same events and window lengths, calibrated to the same alert budget; it differs from the
primary in statistic and calibration. Calibration checks: zero detector and random matched-rate alerts; weak
reference: fixed-window count threshold. The preregistered bar applies only to labelled synthetic held-out
traces: primary recall ≥ 0.80 at ≤ 1 false alert per 10,000 simulated ticks, median delay ≤ 500 ticks, and
no false-alert excess over the stationary null. E3 is a fixed robustness/alert-rate check, not a labelled
change test: E3a size 5 and 9 with `memory`/`memoryless`, E3b size 5 and 9 with `planner`/`greedy`, `val`
episodes 0, 1, 2 (24 traces, one run per deterministic agent). Score E3 by alerts per 10,000 ticks,
human-reviewed evidence, CPU/RSS and missing-field robustness; do not score recall/delay or apply the bar
because E3 lacks behaviour-change labels and has only scripted agents. Required by #88: at least one actual
I0 trace with human evidence review, blocked on #83; until it exists the pilot is incomplete and E3 is not a
substitute. Every real alert (E3 or I0) carries evidence IDs, time range, alternative explanations (noise,
opportunity, sampling, task phase), confidence and limitations; report negative cases. Cost budget: ≤ 5 min
CPU on Ryzen 3700X in Docker, ≤ 128 MiB RSS, ≤ 10 MB artifacts, no new dependency; record actual cost. What
it would change: if kept baselines meet the bar, they become the default OBS-007 detector and learned
methods stay deferred; if they fail, the failure locates whether PELT/BOCPD or better features are worth
testing. If real I0 evidence cannot establish meaningful novelty, record that limitation and defer richer
tests to M2, as #88 allows, but the pilot remains incomplete without the required I0 trace and review.

## Research validity (before) [#34](../experiments/research-validity.md)

0. **Information value:** shows whether cheap, calibrated baseline alerts are sufficient for known synthetic
   changes and real E3/I0 evidence; avoids spending compute on learned/pose methods with no evidence.
1. **Claim and limits:** supports detection of statistical change/novelty on these traces; does not prove
   intent, general intelligence, unseen behavior categories, or architecture ranking.
2. **Shortcuts and leakage:** labels are evaluator-only files; detector gets no hidden rules/agent state;
   E3 observations only; test that removing label/path fields leaves detector output unchanged.
3. **Controls:** zero and random matched-rate alerts as calibration checks; weak fixed-window count
   threshold; independent permutation-calibrated sliding-window chi-square/KS histogram detector at the same
   alert budget/calibration, distinct from the parametric G-test primary; CUSUM on success for skill events.
   Strong simple baselines, not only random.
4. **Discriminating difficulty:** graded effect sizes plus stationary/rare controls; report ceilings,
   floors and inconclusive cells; escalate only where detection fails.
5. **Fair comparison:** same traces, observations and alert budget; report parameters, CPU, RSS and disk
   separately.
6. **Generalization:** held-out agents/strategies, trace lengths, noise/missing patterns and disjoint real
   episodes, not only new seeds.
7. **Outcomes:** per-seed/agent rows, failures, misses, timeouts, uncertainty and human disagreement.
8. **Lifelong residents and cost:** no residents/episode resets yet; streaming cost per simulated tick and
   disk growth are measured, lifelong integration is deferred to the resident/world stage.
9. **Next experiment:** the frozen OBS-005 pilot above; it is incomplete without the required I0 actual
   trace and human evidence review (#83), and E3 is only a robustness check. A reviewer other than the
   implementer must challenge this design before acceptance.

## Sources (all opened/verified)

- [OBS-004 #84](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/84), [OBS-005 #88](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/88), [parent #82](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/82), [OBS-001 #83](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/83), [research-validity.md](../experiments/research-validity.md).
- [Berman et al. 2014](https://doi.org/10.1098/rsif.2014.0672); [MotionMapper repo](https://github.com/gordonberman/MotionMapper) (no license file). [Wiltschko et al. 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4708087/). [Hsu & Yttri 2021](https://www.nature.com/articles/s41467-021-25420-x); [B-SOiD repo](https://github.com/YttriLab/B-SOID). [Luxem et al. 2022](https://www.nature.com/articles/s42003-022-04080-7); [VAME repo](https://github.com/LINCellularNeuroscience/VAME). [Weinreb et al. 2024](https://doi.org/10.1038/s41592-024-02318-2); [Keypoint-MoSeq license](https://github.com/dattalab/keypoint-moseq/blob/main/LICENSE.md).
- [Mlost et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12142628/); [Todd et al. 2017](https://doi.org/10.1088/1478-3975/14/1/015002); [Bell et al. 2009](https://pmc.ncbi.nlm.nih.gov/articles/PMC3972767/); [Bolnick et al. 2003](https://doi.org/10.1086/343878); [Bar et al. 2024](https://arxiv.org/abs/2412.03452).
- [Killick et al. 2012](https://arxiv.org/abs/1101.1438); [Truong et al. 2020](https://arxiv.org/abs/1801.00718); [ruptures](https://github.com/deepcharles/ruptures); [CRAN changepoint](https://cran.r-project.org/web/packages/changepoint/index.html); [Adams & MacKay 2007](https://arxiv.org/abs/0710.3742); [hildensia BOCPD](https://github.com/hildensia/bayesian_changepoint_detection); [Gurarie et al. 2009](https://doi.org/10.1111/j.1461-0248.2009.01293.x); [CRAN bcpa](https://cran.r-project.org/web/packages/bcpa/index.html); [van den Burg & Williams 2020](https://arxiv.org/abs/2003.06222); [TCPDBench](https://github.com/alan-turing-institute/TCPDBench).
- [Gabadinho et al. 2011](https://www.jstatsoft.org/article/view/v040i04); [Pei et al. 2001](https://doi.org/10.1109/ICDE.2001.914830); [PrefixSpan-py](https://github.com/chuanconggao/PrefixSpan-py); [hmmlearn](https://github.com/hmmlearn/hmmlearn); [scikit-learn](https://github.com/scikit-learn/scikit-learn); [Michelot et al. 2016 moveHMM](https://cran.r-project.org/web/packages/moveHMM/index.html).
- [Bejder et al. 1998](https://doi.org/10.1006/anbe.1998.0802); [Farine 2013](https://cran.r-project.org/web/packages/asnipe/index.html); [Farine 2017](https://doi.org/10.1111/2041-210X.12772); [Traag et al. 2019](https://www.nature.com/articles/s41598-019-41695-z); [leidenalg](https://github.com/vtraag/leidenalg).
- [Lehman & Stanley 2011](https://doi.org/10.1162/EVCO_a_00025); [Mouret & Clune 2015](https://arxiv.org/abs/1504.04909).
- Local traces: [lab/grid.py](../../lab/grid.py), [lab-007 results](../results/lab-007-grid-controls.md).
