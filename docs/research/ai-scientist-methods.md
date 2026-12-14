# AI-scientist methods: research and smallest pilot

Issue [#85](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/85), research and design only.
No services, model integration, autonomous experiments or new dependencies. Sources below were opened
on 2026-12-14; claims are limited to what those pages report.

## Question and scope

Can a separate analyst infer useful hypotheses from records of a non-human agent, cite evidence, state
uncertainty, propose discriminating experiments and avoid confabulation? An LLM is not assumed to be
necessary. The analyst is always outside the resident: it never sees hidden rules or ground truth.

## Verified primary sources and tools

| Source | What it demonstrates / does not establish | License, access, compute, cost |
|---|---|---|
| [The AI Scientist](https://arxiv.org/abs/2408.06292), [code](https://github.com/SakanaAI/AI-Scientist) | Generates ML ideas, runs code, writes papers and reviews them in three ML templates. Author-reported automated review agreement, not independent human validation of new science. Runs LLM-written code. | Custom Responsible-AI-derived source license with disclosure duty. Linux/NVIDIA GPU stack, frontier model API keys, LaTeX; paper reports <$15 per paper. CPU-only is not practical per README. Executes generated code, so needs isolation. |
| [Coscientist](https://www.nature.com/articles/s41586-023-06792-0) | GPT-4 plus web/docs search, isolated Python container and lab/cloud APIs; six chemistry demonstrations including real reactions. Proof of concept, not a general validated discovery method; one integrated setup still needed manual plate moves. | Article open access; standalone code license not verified here. GPT-4 API, internet and robotic/cloud-lab hardware; cost not reported. |
| [Co-Scientist](https://arxiv.org/abs/2502.18864) | Gemini multi-agent hypothesis generation with tournament refinement and test-time compute scaling; biomedical case reports include in-vitro checks. Demonstrates usefulness on selected cases, not broad reliability or non-confabulation. | Paper CC BY 4.0. Built on Gemini; labelled cost and full local/offline artifact not verified. High test-time compute by design. |
| [Robin](https://arxiv.org/abs/2505.13400), [code](https://github.com/Future-House/robin) | Literature search plus data-analysis agents propose hypotheses and follow-up experiments; one dAMD candidate validated in a lab-in-the-loop workflow. Single case is not a benchmark of calibrated inference. | Code Apache-2.0. Requires LLM API key and Edison API credits; data analysis needs Edison. Not fully local; cost not reported. |
| [MLE-bench](https://arxiv.org/abs/2410.07095), [code](https://github.com/openai/mle-bench), [license](https://raw.githubusercontent.com/openai/mle-bench/main/LICENSE) | 75 Kaggle ML-engineering tasks with executable grading. Paper's best setup reached at least Kaggle bronze in 16.9%; a benchmark of engineering, not causal/hypothesis analysis. | Code MIT (datasets excluded); Kaggle credentials and competition rules. README defaults: 24 h, 36 vCPU, 440 GB RAM, one 24 GB GPU; lite data 158 GB, full 3.3 TB. |
| [SciFact](https://arxiv.org/abs/2004.14974), [code](https://github.com/allenai/scifact), [license](https://raw.githubusercontent.com/allenai/scifact/master/LICENSE.md) | 1.4K expert-written claims with evidence labels and rationales. Useful pattern for evidence-reference scoring, not an analyst. | Claims CC BY 4.0, corpus ODC-By 1.0, code Apache 2.0; public download. Compute not intrinsic. |
| [DoWhy](https://github.com/py-why/dowhy) | Explicit causal assumptions, effect estimation, refutation/falsification checks and interventions/counterfactuals. A tool for structured causal analysis, not automated discovery. | MIT. Python with non-stdlib dependencies; cannot be added under current project rule without owner approval. |
| [CausalImpact](https://github.com/google/CausalImpact) | Bayesian structural time series for intervention effects. Authors stress strong assumptions: control series unaffected and stable relation; observational limits remain without real interventions. | Apache-2.0 R package; Python path needs TensorFlow Probability. Not stdlib; not used now. |

Distinction: these sources show task demonstrations, benchmark scores or selected validated cases. None
establishes that an autonomous analyst reliably cites evidence, calibrates uncertainty, abstains and
avoids confabulation on messy non-human-agent records. That needs a hidden-key benchmark and strong
simple controls.

## Analyst candidates (outside residents)

| Candidate | Strengths | Weaknesses / cost |
|---|---|---|
| Non-AI summaries | Deterministic counts, per-episode tables, missingness and change summaries; zero model cost and easy audit. | Weak at mixed evidence, alternative explanations and experiment design. |
| Rule/statistical baseline | Pre-registered contingency/permutation/bootstrap checks, lag tests, explicit rules, mandatory "confounded/unknown" abstention; standard library only on Ryzen. | Detects associations, not causal mechanisms; limited phrasing and hypothesis generation. Cheapest credible baseline. |
| Small/local model | Small CPU model with schema-constrained output, evidence ids and abstention; offline, no live-world dependency. Fits H5 direction. | Needs training/validation data and measured inference cost; risks fluent confabulation; not built and no new dependency approved. |
| Optional larger model | Offline batch proposals, stronger language and alternative generation; can be compared under the same schema. | API/staff cost and data egress, variance, non-reproducibility; only after baseline shows a gap. Never for residents or live world. |

All candidates emit the same structured record: claim, supporting/refuting record ids, alternatives,
confidence or abstention reason, falsifiable criterion, proposed single intervention, expected
information gain and estimated cost. The evaluator checks ids against the frozen record set.

## Offline benchmark design

- **Frozen input**: JSONL records with stable ids (observation, action, reward, event, sensor-status,
  timestamps) plus an allowed-tools manifest. No seeds, scenario names, rule ids or generator code.
- **Phenomenon families (hidden keys)**: (1) known effects seen under repeated actions; (2) ambiguous or
  partially observable phenomena with several consistent explanations; (3) false-positive traps:
  noise, drift, selection or repeated testing; (4) missing observations/sensor blind spots; (5)
  correlated-but-not-causal events with common causes or lags; (6) negative findings with no effect.
- **Construction**: 20 small scenarios (at least 3 per family), each with an answer key kept outside the
  analyst workspace. Add intervention/natural-experiment pairs where possible. Ground truth comes from
  recorded generator facts/interventions, not from a model's opinion.
- **Scoring**: evidence precision/recall of cited record ids against the key; calibration (Brier/log
  loss or reliability) and abstention-when-unidentifiable; testability (checkable falsification
  criterion); proposed-experiment information value (expected reduction among candidate hypotheses per
  cost in records/steps) and resource cost; false-positive rate on traps/negative cases; unsupported
  claim rate (confabulation).
- **Controls**: non-AI summary and rule/statistical baseline are mandatory; a copy of the key must fail
  the analyst interface; random-order and id-remapping tests check leakage. Human review is a control,
  not automatic truth: blinded rubric, two reviewers, report agreement and unresolved disagreements.
- **Splits**: small visible dev key for building the harness, hidden holdout for conclusions; no tuning
  on holdout or on reserved `test` seeds.

## Small read-only protocol for OBS-007 (#89)

1. Freeze 20 scenarios from existing recorded data/I0 where possible; record which families cannot yet
   be built honestly without richer world/intervention logs.
2. Run only read-only analysts on a copy of the fixed record files, in `--network none` Docker with CPU
   time, memory and output-size limits; no model integration in this step.
3. Score the rule/statistical baseline first, then optionally one small/local model only if the
   baseline leaves a discriminating gap; freeze rubric and thresholds before the holdout run.
4. Archive predictions, evidence ids, abstentions, scorer output, hashes and commands; never edit the
   key after seeing outputs. Report per-family results, not only an aggregate.

**From I0 now**: summary correctness, detectable associations, treatment of missing/sparse records,
evidence citation validity, abstention/calibration on unidentifiable cases, and proposal format/
testability. I0 records alone cannot settle causal identification, true information value of
experiments, or performance under interventions; those need a richer world or copy/intervention logs.

**Cheapest credible baseline**: the deterministic rule/statistical analyst above. Cost: standard
library Python in Docker, no GPU/API, no data download, seconds per 20-scenario suite once records are
frozen; one small implementation task. Cost estimate is design-level, not a measured benchmark run.

## Boundaries for future experiment-on-copy

- **Read-only live world**: analyst reads an immutable snapshot/export only; no write/action channel to
  the running world.
- **Isolated sandbox**: experiments run on a disposable copy in a separate container/process with
  `--network none`, CPU/memory/time/output quotas, no host mounts, secrets or credentials; deterministic
  seed and cleanup after the run.
- **No original intervention**: copied-state results are labelled simulations; original snapshot hash
  must stay identical; any proposed live change is only a proposal.
- **Provenance and approval**: manifest with code/version hash, snapshot id, commands, resource use,
  outputs and model/provider if any; owner approval of proposal and budget before execution; audit log
  and stop limits. No autonomous experiments now.

## Research validity (#34)

- **0 Information value**: this report identifies which analyst components are needed and whether a
  cheap non-LLM baseline suffices before spending on models. Compute now is reading/writing only.
- **1 Claim/limits**: benchmark tests evidence-grounded analysis on synthetic/frozen records, not
  general intelligence or resident ability; synthetic keys may overstate clarity.
- **2 Shortcuts/leakage**: ids, filenames, ordering, answer-key presence and repeated-text leakage are
  tested by remapping/permutation; hidden holdout blocks tuning to it.
- **3 Controls**: summaries and deterministic statistical rules are strong simple controls; random
  guessing and human review are not the only comparison.
- **4 Discriminating difficulty**: include ambiguous, confounded and negative cases; if baseline
  saturates, report ceiling and add harder qualitative families rather than claim model necessity.
- **5 Fair comparison**: same records, tool budget, wall/CPU budget and output schema for every analyst;
  report model, training, interventions and cost separately.
- **6 Generalization**: hold out scenarios/families, not only record seeds; I0 real records differ from
  synthetic traps and must be reported apart.
- **7 Uncertainty**: report per-scenario outcomes, calibration, abstentions and failures/timeouts with
  confidence intervals; scenario keys are not model seeds.
- **8 Lifelong residents/cost**: analyst is offline and separate; it adds no runtime cost to residents.
  Experiment-on-copy cost is bounded by quotas and owner approval.
- **9 Next experiment**: build the 20-scenario harness with frozen keys and baseline; decide whether a
  local model is justified only from the baseline's per-family failures. Stop if data cannot support
  hidden keys honestly.

## Decision: smallest next pilot

Build the 20-scenario frozen offline benchmark plus deterministic rule/statistical baseline in
OBS-007, using only I0-record-compatible cases and marking richer/interventional families as blocked
until available. Cost: one small stdlib task, no new dependency/API/GPU, seconds of CPU per suite once
records exist. It would change our next move: if the baseline passes evidence/abstention/testability
well, adding an LLM is not justified yet; if it fails specifically on ambiguity/confounded cases, that
measured gap justifies evaluating the smallest local model under the same protocol. No autonomous
experiments or model integration in this scope.
