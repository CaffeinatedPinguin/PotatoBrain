# Docs index

| File | Owns |
|---|---|
| [specs/vision.md](specs/vision.md) | the owner's text, verbatim |
| [specs/requirements.md](specs/requirements.md) | requirements, hypotheses, facts, hardware assumptions |
| [specs/risks-and-open-questions.md](specs/risks-and-open-questions.md) | tensions, risks, owner decisions |
| [specs/intelligence-lab.md](specs/intelligence-lab.md) | the M1 laboratory design |
| [specs/acceptance.md](specs/acceptance.md) | M1 acceptance criteria and thresholds |
| [specs/backlog-m1.md](specs/backlog-m1.md) | M1 tasks |
| [specs/m1-closure-proposal.md](specs/m1-closure-proposal.md) | M1 closure proposal: ladder cells, N/A reasons, M1.5 scope and measurable completion criteria |
| [specs/limit-experiments.md](specs/limit-experiments.md) | proposed capability-limit experiments (M1 and M1.5) |
| [results/few-shot-pilot.md](results/few-shot-pilot.md) | one-shot / few-shot screening results (not citable) |
| [specs/practical-limits.md](specs/practical-limits.md) | practical usefulness: targets, budgets and verdicts per ability |
| [specs/skill-acquisition.md](specs/skill-acquisition.md) | faster acquisition of complex skills before the world |
| [specs/research-priorities.md](specs/research-priorities.md) | proposed priorities by information value (M1.5 measurable completion criteria, independent acquisition and composition proofs, observation value conditions, M2-0 proposal) |
| [specs/few-shot-pilot.md](specs/few-shot-pilot.md) | proposed one-shot / few-shot learning pilot |
| [tasks/lab-001.md](tasks/lab-001.md) | the first implementation task |
| [architecture/overview.md](architecture/overview.md) | target boundaries and invariants |
| [architecture/observation-contract.md](architecture/observation-contract.md) | versioned read-only observation trace contract (OBS-001) |
| [architecture/recorder-gaps-and-resume.md](architecture/recorder-gaps-and-resume.md) | OBS-002 gap structures and long-history resume cost, pilot and proposed limit |
| [decisions/README.md](decisions/README.md) | decision records |
| [decisions/0009-after-m1.md](decisions/0009-after-m1.md) | proposed ADR: after M1, keep/reject/defer, M1.5 scope and completion criteria |
| [experiments/README.md](experiments/README.md) | experiment registry |
| [experiments/research-validity.md](experiments/research-validity.md) | mandatory methodology review of experiments |
| [experiments/screening-w1-context.md](experiments/screening-w1-context.md) | W1 screening: context after a change, A -> B -> A (not citable) |
| [results/skill/w1-context-val-manifest.txt](results/skill/w1-context-val-manifest.txt) | W1 context `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-w2-noise.md](experiments/screening-w2-noise.md) | W2 screening: noisy observations and rule change, belief update rules (not citable) |
| [results/skill/w2-noise-val-manifest.txt](results/skill/w2-noise-val-manifest.txt) | W2 noise `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-w12-evidence.md](experiments/screening-w12-evidence.md) | W12 screening: evidence accumulation for context memory under noise, A -> B -> A and new pairs (not citable) |
| [results/skill/w12-evidence-val-manifest.txt](results/skill/w12-evidence-val-manifest.txt) | W12 evidence `val` run: commit, image, command, seeds (no archive) |
| [runbooks/lab-002-gru-benchmark.md](runbooks/lab-002-gru-benchmark.md) | how to run the GRU inference benchmark |
| [results/lab-002-ryzen.md](results/lab-002-ryzen.md) | measured GRU inference on the development machine |
| [runbooks/lab-003-training.md](runbooks/lab-003-training.md) | how to run the training measurements |
| [results/lab-003-training.md](results/lab-003-training.md) | measured training cost and checkpoint parity |
| [results/lab-004-supervised-memory.md](results/lab-004-supervised-memory.md) | EXP-001: supervised GRU 64 on E1 |
| [experiments/screening-s0-s1.md](experiments/screening-s0-s1.md) | S0/S1 screening on composed skills (not citable) |
| [results/lab-006-diagnosis.md](results/lab-006-diagnosis.md) | exploratory diagnosis of the 5b seed 100 export difference; when memory is read |
| [results/lab-006-export-check.md](results/lab-006-export-check.md) | seed 100 pre-export flag, export-check status and limits |
| [results/lab-006-trace.md](results/lab-006-trace.md) | NumPy vs PyTorch per-tick trace and one-ulp sensitivity on `val` |
| [experiments/screening-s2-detour.md](experiments/screening-s2-detour.md) | S2 screening on forced detour chains (not citable) |
| [results/skill/s2-detour-val-manifest.txt](results/skill/s2-detour-val-manifest.txt) | S2 detour `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-s3-composition.md](experiments/screening-s3-composition.md) | S3 screening on two-chain composition (not citable) |
| [experiments/screening-s4-planning.md](experiments/screening-s4-planning.md) | S4 screening: planning against one-step selection on the same model (not citable) |
| [results/skill/s4-planning-val-manifest.txt](results/skill/s4-planning-val-manifest.txt) | S4 planning `val` runs: commit, image, commands, seeds (no archive) |
| [experiments/screening-p2-backward.md](experiments/screening-p2-backward.md) | P2 screening: backward planning from a partial goal against forward planning (not citable) |
| [results/skill/p2-backward-val-manifest.txt](results/skill/p2-backward-val-manifest.txt) | P2 backward planning `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-p3-hierarchy.md](experiments/screening-p3-hierarchy.md) | P3 screening: subgoals discovered from simpler tasks on a long horizon (not citable) |
| [results/skill/p3-hierarchy-val-manifest.txt](results/skill/p3-hierarchy-val-manifest.txt) | P3 hierarchy `val` run: commit, image, command, seeds (no archive) |
| [results/skill/p2b-backward-val-manifest.txt](results/skill/p2b-backward-val-manifest.txt) | P2b backward planning `val` run: goal size, generator invariance, commands, seeds (no archive) |
| [experiments/screening-p1-thinking.md](experiments/screening-p1-thinking.md) | p1 screening: resumable thinking vs per-decision limits in a changing world (not citable) |
| [results/skill/p1-thinking-val-manifest.txt](results/skill/p1-thinking-val-manifest.txt) | p1 thinking `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-s7-reuse.md](experiments/screening-s7-reuse.md) | S7 screening: reused plans and a node budget (not citable) |
| [results/skill/s7-reuse-val-manifest.txt](results/skill/s7-reuse-val-manifest.txt) | S7 reused-plan `val` runs: commit, image, commands, seeds (no archive) |
| [experiments/screening-s8-analogy.md](experiments/screening-s8-analogy.md) | S8 screening: analogy across a renamed world, four agents and a damage world (not citable) |
| [results/skill/s8-analogy-val-manifest.txt](results/skill/s8-analogy-val-manifest.txt) | S8 analogy `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-u2a-analogy.md](experiments/screening-u2a-analogy.md) | U2a screening: A practice size and partial analogy across a renamed world (not citable) |
| [results/skill/u2a-analogy-val-manifest.txt](results/skill/u2a-analogy-val-manifest.txt) | U2a analogy `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-u3-metalearning.md](experiments/screening-u3-metalearning.md) | U3 mechanics screen: generic pre-life prior, controls, frozen tasks and spread (not citable) |
| [results/skill/u3-val-manifest.txt](results/skill/u3-val-manifest.txt) | U3 mechanics screen `val` run: commit, image, command, seed (no archive) |
| [experiments/screening-s6-transfer.md](experiments/screening-s6-transfer.md) | S6 screening on transfer between partially shared worlds (not citable) |
| [results/skill/s6-transfer-val-manifest.txt](results/skill/s6-transfer-val-manifest.txt) | S6 transfer `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-s5-dependencies.md](experiments/screening-s5-dependencies.md) | S5 screening: a shared resource, skill order and planning (not citable) |
| [results/skill/s5-dependencies-val-manifest.txt](results/skill/s5-dependencies-val-manifest.txt) | S5 dependency `val` runs: commit, image, commands, seeds (no archive) |
| [experiments/screening-n1-needs.md](experiments/screening-n1-needs.md) | N1 screening: two decaying needs, goal choice and plan length (not citable) |
| [results/skill/n1-needs-val-manifest.txt](results/skill/n1-needs-val-manifest.txt) | N1 needs `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-abstraction.md](experiments/screening-abstraction.md) | ab1/ab2/ab3 screening: behavioural material abstraction, controls and refusal; ab2 simpler noisy/partial reactions, unknown objects, transfer application and new-experience threshold; ab3 new complement/avoidance application with paid/unavailable tests and VOI (not citable) |
| [results/skill/abstraction2-val-manifest.txt](results/skill/abstraction2-val-manifest.txt) | ab2 `val` run: commit/image/command, noise/dropout, seeds, arms and summary (no archive) |
| [results/skill/abstraction3-val-manifest.txt](results/skill/abstraction3-val-manifest.txt) | ab3 `val` run: commit/image/command, complement application, costs/availability, arms and summary (no archive) |
| [experiments/screening-i0.md](experiments/screening-i0.md) | I0 screening: one resident stream, plan invalidation with causes, shared tick budget incl. needs deferral and bounded prediction verification (Thinker/needs/I0), unfinished item-search restart, first bottleneck (not citable) |
| [experiments/screening-obs002.md](experiments/screening-obs002.md) | OBS-002 Event Recorder pilot: bounded buffer, storage/replay, loss policy and cadence (not citable) |
| [results/obs002-manifest.txt](results/obs002-manifest.txt) | OBS-002 Event Recorder pilot command and settings (no archive) |
| [results/obs002-gaps-manifest.txt](results/obs002-gaps-manifest.txt) | OBS-002 gap structures and resume pilot one-run values and limits (no archive) |
| [experiments/screening-save1.md](experiments/screening-save1.md) | SAVE-1 screening: mid-plan save/resume, atomic fallback and sensor schema migration (not citable) |
| [results/skill/i0-val-manifest.txt](results/skill/i0-val-manifest.txt) | I0 `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-i0r.md](experiments/screening-i0r.md) | I0-R screening: what exactly is lost in I0, confounds, cross, paired copies (not citable) |
| [experiments/i1-protocol.md](experiments/i1-protocol.md) | I1 integrated-life protocol: stages 1-6 registered, stages 1-3 `val` pilot, I1b self-acquisition, C-conjunction/interaction and ablation interface with before/after validity (not citable) |
| [results/i1-val-manifest.txt](results/i1-val-manifest.txt) | I1 stages 1-3 `val` pilot run: commit, image, command, seeds, variants, measures (no archive) |
| [results/i1b-val-manifest.txt](results/i1b-val-manifest.txt) | I1b r2 self-acquired experiences, disjoint C-conjunction/interaction and ablation interface `val` run: commit, image, command, seeds, measures (no archive) |
| [experiments/i1-continuation.md](experiments/i1-continuation.md) | I1c continuation: self-acquired stages 4-6 (partial change, new detour vs fresh, retention), stepwise component ladder (base/VOI/latent-cause/consequence), full-life CPU/state/continuity and cumulative marginal table with before/after validity; R2 adds delivered-rule integration marking, self-discovered C mapping, fresh-learning controls, gap-VOI vs self/explore acquisition, shared transition memory and stages 5-6 (not citable) |
| [results/i1c-val-manifest.txt](results/i1c-val-manifest.txt) | I1c continuation `val` run: commit, image, command, seeds, variants/components, measures (no archive) |
| [experiments/i1-integration.md](experiments/i1-integration.md) | I1d integration and failure diagnosis: shared latent-cause/SF/VOI/options memory, SF-driven shared-life decisions and fallback counts, selective skill invalidation and shared node budget, component ablations (`no_sf`, `no_skills`, `no_gap_voi`), per-attempt diagnostic failure labels, hypothesis->plan->execution table, marked diagnostic correct-model limited-planner variant, fresh-learning control, stages 1-6 on `val` with before/after validity; I1e section: same-architecture fresh vs experienced, budgeted SF with separate fallback counters, public reachable `selective_update` with counted verification experiences, knowledge/planning/feedback wrong-hypothesis split and simplest-architecture ablation; r2 follow-up: before/after verification checkpoints, verification actions/ticks accounting, matched no-skills extra-experience control and observation-stream hash checks |
| [results/i1d-val-manifest.txt](results/i1d-val-manifest.txt) | I1d integration `val` run: commit/dirty, image, command, worlds/seeds/variants, stages 5-6 and diagnosis measures (no archive) |
| [results/i1e-val-manifest.txt](results/i1e-val-manifest.txt) | I1e `val` pilot run: commit/dirty, image, command, 3 worlds x seeds 0,1,2 x 7 variants, fresh controls, budgeted SF/selective-update measures (no archive) |
| [experiments/i1-calibration.md](experiments/i1-calibration.md) | CAL6 difficulty calibration for stage-6 I1 detour tasks: train-selected harder levels with exact `control4` regression, marked oracle reachability, scratch floor, frozen val screening and before/after validity (not citable timings) |
| [results/i1-calibration-manifest.txt](results/i1-calibration-manifest.txt) | CAL6 train calibration + val verification run: commit/dirty, image, command, levels, criterion, selected `detour6`, per-seed/world results and counters (no archive) |
| [experiments/i1-transfer-diagnosis.md](experiments/i1-transfer-diagnosis.md) | NT1 negative-transfer diagnosis: minimal resident stage-6 0.25-vs-fresh-1.0 copy ablations (`remove_old_conflicting`, `zero_context`, `full_budget`, marked `diagnostic_model`), wrong model vs planning/budget, before/after state, first divergence and per-world cause ranking on `val` |
| [results/i1-transfer-diag-manifest.txt](results/i1-transfer-diag-manifest.txt) | NT1 transfer diagnosis `val` run: commit/dirty, image, command, worlds/seeds/conditions, settings and measures (no archive) |
| [results/skill/i0r-val-manifest.txt](results/skill/i0r-val-manifest.txt) | I0-R `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-belief-currency.md](experiments/screening-belief-currency.md) | Belief-currency screening: confidence update and selective decay of stale beliefs vs overwrite/context/evidence/window; p20b ablation, unseen items, rare/noisy change and A -> B -> A return (not citable) |
| [results/skill/belief-currency-val-manifest.txt](results/skill/belief-currency-val-manifest.txt) | Belief-currency `val` run: commit, image, command, seed (no archive) |
| [results/skill/belief-currency2-val-manifest.txt](results/skill/belief-currency2-val-manifest.txt) | Belief-currency 2 (p20b) `val` run: ablations, rare/noisy change, unseen probes, return: commit, image, command, seed (no archive) |
| [experiments/screening-latent-cause.md](experiments/screening-latent-cause.md) | Latent-cause memory screening (p20c, p129b integrated I1 life/SF section, lc2 persistent-id/SF-cache/eviction/continuity/long problem-solving section, lcsf resumable budget job/bounded cache/revalue/switch task family/local-memory section): bounded CRP agent, old-rule recovery without replay vs controls and marked ceiling; before/after validity, per-seed results (not citable) |
| [results/skill/latent-cause-val-manifest.txt](results/skill/latent-cause-val-manifest.txt) | Latent-cause memory (p20c) `val` run: commit, image, command, settings, seeds, results summary (no archive) |
| [results/skill/latent-cause2-val-manifest.txt](results/skill/latent-cause2-val-manifest.txt) | Latent-cause integration/life/SF-context (p129b) `val` run: commit, image, command, worlds/seeds, variants, settings, results summary (no archive) |
| [results/skill/latent-cause3-val-manifest.txt](results/skill/latent-cause3-val-manifest.txt) | Latent-cause SF cache/ids/version/eviction/continuity (lc2) `val` run: commit, image, command, 8 worlds/seed 0, streams, arms, per-world rows, settings, results summary (no archive) |
| [experiments/screening-p5-uncertainty.md](experiments/screening-p5-uncertainty.md) | P5 screening: a hidden rule variant, prior vs probe under two error costs (not citable) |
| [results/skill/p5-uncertainty-val-manifest.txt](results/skill/p5-uncertainty-val-manifest.txt) | P5 uncertainty `val` runs: commit, image, commands, seeds (no archive) |
| [experiments/screening-p4-failure.md](experiments/screening-p4-failure.md) | P4 screening: a memory of failed plans against observe-and-replan (not citable) |
| [results/skill/p4-failure-val-manifest.txt](results/skill/p4-failure-val-manifest.txt) | P4 failure `val` run: commit, image, command, seeds (no archive) |
| [results/skill/p1b-thinking-val-manifest.txt](results/skill/p1b-thinking-val-manifest.txt) | p1b thinking `val` grid: commit, image, command, seeds (no archive) |
| [results/skill/p1c-thinking-val-manifest.txt](results/skill/p1c-thinking-val-manifest.txt) | p1c thinking `val` reuse vs restart: commit, image, commands, seeds (no archive) |
| [experiments/screening-u1-fragments.md](experiments/screening-u1-fragments.md) | P3/U1 screening: plan fragments from own successful practice plans used as search steps, planned vs experienced counters and separate memory (not citable) |
| [results/skill/u1-fragments-val-manifest.txt](results/skill/u1-fragments-val-manifest.txt) | P3/U1 fragments `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-skill-discovery.md](experiments/screening-skill-discovery.md) | SK1 skill discovery screening: options learned from own trajectories, initiation/effect, composition, ungated length-4 control and unseen context; plus SK2 section: harness-marked counterexamples for necessary vs accidental initiation literals, real CPU cost, invalidation after a real rule change; plus SK3 section: reachable real-action counterexamples, causal/VOI test choice, negative-consequence hazard tasks, selective invalidation vs reset-all; plus SK3 v1: 5-rule-change life selective invalidation, shared full-cost VOI and ab4 cross-goal transfer without handed rule; plus SK3 r2: shared selective_update API for I1/i1d, separate property vs usefulness knowledge and test/measurement of rejectable prior hypotheses in ab5 (not citable) |
| [results/skill/skill-discovery-val-manifest.txt](results/skill/skill-discovery-val-manifest.txt) | SK1 skill discovery `val` run: commit, image, command, seeds, controls, counters (no archive) |
| [results/skill/skill-discovery2-val-manifest.txt](results/skill/skill-discovery2-val-manifest.txt) | SK2 skill discovery `val` run: condition discrimination, CPU cost, rule-change invalidation, seeds, controls (no archive) |
| [results/skill/skill-discovery3-val-manifest.txt](results/skill/skill-discovery3-val-manifest.txt) | SK3 skill discovery `val` run: reachable counterexamples, VOI/fixed controls, hazard misuse, selective/reset invalidation, seeds, costs (no archive) |
| [experiments/screening-n1-optimum.md](experiments/screening-n1-optimum.md) | N1 optimum: exact need-choice ceiling, order/model decomposition (not citable) |
| [results/skill/n1-optimum-val-manifest.txt](results/skill/n1-optimum-val-manifest.txt) | N1 optimum `val` run: commit, image, command, seeds (no archive) |
| [experiments/screening-successor-features.md](experiments/screening-successor-features.md) | Successor-feature pilot and SF2 screening on N1 needs: transfer weights, changed dynamics/structure, controls and cost (not citable) |
| [results/skill/sf-val-manifest.txt](results/skill/sf-val-manifest.txt) | Successor-feature pilot `val` run 2026-12-15: image, command, rollout seeds, weights, Q baseline (no archive) |
| [results/skill/sf2-val-manifest.txt](results/skill/sf2-val-manifest.txt) | Successor-feature SF2 `val` run 2026-12-15: real changed structure, changed weights, commands, seeds, Q baseline (no archive) |
| [experiments/screening-sf-extend.md](experiments/screening-sf-extend.md) | Successor-feature extensibility screening: append-only feature columns/weights, retention, reset/separate/Q controls, costs and save/resume (not citable) |
| [results/skill/sf-extend-val-manifest.txt](results/skill/sf-extend-val-manifest.txt) | Successor-feature extensibility `val` run 2026-12-15: image, command, rollout seeds, features/weights, controls, per-arm RSS (no archive) |
| [experiments/screening-sf-transfer.md](experiments/screening-sf-transfer.md) | SF transfer to new goals on N1: train/held-out convex-hull split, GPI library vs one policy, controls, costs and validity (not citable) |
| [results/skill/sf-transfer-val-manifest.txt](results/skill/sf-transfer-val-manifest.txt) | SF transfer `val` run 2026-12-15: image, command, goals, strategies, cost fields, RSS note (no archive) |
| [experiments/screening-sf-integration.md](experiments/screening-sf-integration.md) | SF integration ablations on N1 needs: model truth vs SF, memory, belief confidence/age, shared planning budget (not citable) |
| [results/skill/sf-integration-val-manifest.txt](results/skill/sf-integration-val-manifest.txt) | SF integration ablations `val` run 2026-12-15: arms, commands, extraction script, JSON hash, seeds, settings (no archive) |
| [experiments/screening-sf-i0.md](experiments/screening-sf-i0.md) | SF integrated into I0 needs: changing weights, controls, prep/update/storage/CPU costs, resumable solve, computable vs new-experience features, save/resume (not citable) |
| [results/skill/sf-i0-val-manifest.txt](results/skill/sf-i0-val-manifest.txt) | SF-I0 `val` run 2026-12-15: image, command, extraction script, hash, settings (no archive) |
| [results/skill/sf-i0-2-val-manifest.txt](results/skill/sf-i0-2-val-manifest.txt) | SF-I0 follow-up (`--experiment sf2`) `val` run 2026-12-15: hard coupled/fallback, one-budget job, consistency and scaling command, settings and results (no archive) |
| [experiments/screening-sf-dynamic.md](experiments/screening-sf-dynamic.md) | SF dynamic priorities: hidden mid-episode need-priority change, revaluation without retraining, controls and cost (not citable) |
| [results/skill/sf-dynamic-val-manifest.txt](results/skill/sf-dynamic-val-manifest.txt) | SF dynamic priorities `val` run 2026-12-15: image, command, rollout seeds, change window, arms (no archive) |
| [experiments/screening-sf-features.md](experiments/screening-sf-features.md) | Learned-feature SF pilot on N1 needs: literature review, predictive feature learner, provided/random/learned/table/current/oracle controls, costs and negative `val` result (not citable) |
| [results/skill/sf-features-val-manifest.txt](results/skill/sf-features-val-manifest.txt) | Learned-feature SF pilot `val` run 2026-12-15: image, command, feature budgets, arms, readout and results summary (no archive) |
| [results/skill/sf-features2-val-manifest.txt](results/skill/sf-features2-val-manifest.txt) | Learned-feature SF pilot 2 `val` run 2026-12-15 (`--experiment representations`): nonlinear and SR features with limited 64-state reward readout, same budgets, controls and results summary (no archive) |
| [experiments/screening-sf-diagnostics.md](experiments/screening-sf-diagnostics.md) | SF learned-feature diagnostics on N1 needs `val`: width-only capacity, optimization, state coverage, `f(s)` vs `f(s,a)`, supervised known-feature probe, representation vs 64/full reward readout, literature and before/after validity (not citable) |
| [experiments/screening-sf-compare.md](experiments/screening-sf-compare.md) | SF compare on `val`: one decisive full SF vs local SF vs strong simple planner comparison on the non-saturated hidden-switch lcsf family; real SF/fallback usage, success/optimum, memory bytes, CPU mean/p95/max and budget, per-world spread/bootstrap CI, before/after validity and keep-experimental decision; r2 follow-up fixes per-arm budget accounting, labels unbounded/unmeasured work and separates planner/SF-update/policy-rebuild costs (not citable) |
| [results/skill/sf-compare-val-manifest.txt](results/skill/sf-compare-val-manifest.txt) | SF compare `val` run 2026-12-16: command, settings, base commit/dirty flag, per-seed and per-world rows, calibration, mechanism, uncertainty and summary (no archive) |
| [results/skill/sf-diagnostics-val-manifest.txt](results/skill/sf-diagnostics-val-manifest.txt) | SF diagnostics `val` run 2026-12-15: widths, readout samples, objective/optimization probes, arms, per-world/seed results and command (no archive) |
| [results/skill/sf-diagnostics2-val-manifest.txt](results/skill/sf-diagnostics2-val-manifest.txt) | SF diagnostics 2 `val` run 2026-12-16: readout ridge grid, state/state-action coverage, interaction encoding probe, controls, per-world/seed results and command (no archive) |
| [results/lab-007-grid-controls.md](results/lab-007-grid-controls.md) | grid environments, controls, EXP-004 and EXP-005 |
| [experiments/e4-environment.md](experiments/e4-environment.md) | E4 environment and `val` controls (not citable) |
| [experiments/screening-lab008.md](experiments/screening-lab008.md) | LAB-008 protocol screening on val: E4 adaptation, new skill, W3 retention (not citable) |
| [results/lab-008/protocols-val-manifest.txt](results/lab-008/protocols-val-manifest.txt) | LAB-008 protocol val run: commands, seeds, results (no archive) |
| [experiments/screening-consolidation.md](experiments/screening-consolidation.md) | p23 selective consolidation pilot and p23b repeat on val: capacities, shared pool, needed facts, replay order, controls and results (not citable) |
| [results/skill/consolidation-val-manifest.txt](results/skill/consolidation-val-manifest.txt) | p23 selective consolidation val run: command, fixed settings, results summary (no archive) |
| [results/skill/consolidation2-val-manifest.txt](results/skill/consolidation2-val-manifest.txt) | p23b consolidation repeat val run: capacities 160/256, shared pool, needed facts, order axis, command and results (no archive) |
| [results/lab-005-rl-pilot.md](results/lab-005-rl-pilot.md) | RL training cost pilot |
| [results/lab-005-rl-exp002.md](results/lab-005-rl-exp002.md) | EXP-002: RL from random weights on E1 |
| [results/lab-005-e2b-pilot.md](results/lab-005-e2b-pilot.md) | E2b pilot: many decisions against one delayed decision |
| [experiments/screening-obs003.md](experiments/screening-obs003.md) | OBS-003 minimal read-only Live Viewer: design, owner E3a run, measurements and limits (instrumentation, not citable) |
| [results/obs003-manifest.txt](results/obs003-manifest.txt) | OBS-003 viewer payload/render measurement manifest |
| [results/lab-009-planning.md](results/lab-009-planning.md) | LAB-009 rung 6 on E3 and A10 planning cost (tables rendered from manifest) |
| [results/lab-009/a10-val-manifest.txt](results/lab-009/a10-val-manifest.txt) | LAB-009 A10 val run: commands, maps, settings (no archive) |
| [experiments/screening-e5a.md](experiments/screening-e5a.md) | E5a screening: hidden material property, delivered history and later use (not citable) |
| [results/e5a-val-manifest.txt](results/e5a-val-manifest.txt) | E5a `val` run: commit, image, command, seeds, variants (no archive) |
| [experiments/screening-e5a2.md](experiments/screening-e5a2.md) | E5a2 screening: free acquisition across episodes, learning rule, causal control and transfer (not citable) |
| [results/e5a2-val-manifest.txt](results/e5a2-val-manifest.txt) | E5a2 `val` run: commit, image, command, seeds, variants, lives check (no archive) |
| [experiments/screening-e5a3.md](experiments/screening-e5a3.md) | E5a3 screening: uncertainty-driven information actions and persistent life memory with existing controls; `val` results and after-review (not citable) |
| [results/e5a3-val-manifest.txt](results/e5a3-val-manifest.txt) | E5a3 `val` run: commit, image, commands, seeds, variants, results status (no archive) |
| [experiments/screening-e5a4.md](experiments/screening-e5a4.md) | E5a4 screening: value-of-information choice, differing utility/cost, learned vs controls and new properties; `val` results and before/after review (not citable) |
| [results/e5a4-val-manifest.txt](results/e5a4-val-manifest.txt) | E5a4 `val` run: commit, image, commands, seeds, variants, measures (no archive) |
| [experiments/screening-voi-causal.md](experiments/screening-voi-causal.md) | VOI + causality follow-up: cost/reliability change split, stale-belief verification, causal partial-structure memory and combined VOI+cost+memory rule; plus SK3 v1 shared full-cost VOI interface (not citable) |
| [results/skill/voi-causal-val-manifest.txt](results/skill/voi-causal-val-manifest.txt) | VOI + causality follow-up `val` run: commit/base, image, commands, seeds, variants, measures, extraction note (no archive) |
| [research/observatory-methods.md](research/observatory-methods.md) | OBS-004: behavior discovery methods, synthetic/real trace protocol and OBS-005 decision |
| [research/ai-scientist-methods.md](research/ai-scientist-methods.md) | AI-scientist methods review, analyst baseline, offline benchmark and read-only OBS-007 protocol (#85) |
| [architecture/observation-contract.md](architecture/observation-contract.md) | versioned read-only observation trace contract (OBS-001) |
| [architecture/recorder-gaps-and-resume.md](architecture/recorder-gaps-and-resume.md) | OBS-002 gap structures and long-history resume cost, pilot and proposed limit |
| [experiments/screening-i0.md](experiments/screening-i0.md) | I0 screening: one resident stream, plan invalidation, shared Thinker budget, per-path CPU incl. needs, first bottleneck (not citable) |
| [experiments/screening-i0r.md](experiments/screening-i0r.md) | I0-R screening: what exactly is lost in I0, confounds, cross, paired copies (not citable) |
| [experiments/screening-save1.md](experiments/screening-save1.md) | SAVE-1 screening: mid-plan save/resume, atomic fallback and sensor schema migration (not citable) |
| [experiments/screening-u1-fragments.md](experiments/screening-u1-fragments.md) | P3/U1 screening: plan fragments from own successful practice plans used as search steps, planned vs experienced counters and separate memory (not citable) |
| [experiments/screening-successor-features.md](experiments/screening-successor-features.md) | Successor-feature pilot on N1 needs: transfer weights, changed dynamics, controls and cost (not citable) |
| [experiments/screening-consolidation.md](experiments/screening-consolidation.md) | p23 selective consolidation pilot on val: equal-budget replay strategies, controls and results (not citable) |
| [experiments/screening-belief-currency.md](experiments/screening-belief-currency.md) | Belief-currency screening: confidence update and selective decay of stale beliefs vs overwrite/context/evidence/window (not citable) |
| [experiments/screening-e5a3.md](experiments/screening-e5a3.md) | E5a3 screening: uncertainty-driven information actions and persistent life memory with existing controls; `val` results and after-review (not citable) |
| [experiments/screening-stream-x.md](experiments/screening-stream-x.md) | Stream-X screening: per-transition online RL vs batch RL on held-out E2 delay 15 (not citable) |
| [experiments/screening-obs005.md](experiments/screening-obs005.md) | OBS-005 screening: simple non-AI behavior-change analyst and alerts (not citable) |
| [results/lab-009-planning.md](results/lab-009-planning.md) | LAB-009 rung 6 on E3 and A10 planning cost (tables rendered from manifest) |
| [experiments/screening-stream-x.md](experiments/screening-stream-x.md) | Stream-X screening: per-transition online RL vs batch RL on held-out E2 delay 15 (not citable) |
| [results/stream-x-val-manifest.txt](results/stream-x-val-manifest.txt) | Stream-X `val` run: commit, image, command, seeds, results summary (no archive) |
| [results/stream-x2-val-manifest.txt](results/stream-x2-val-manifest.txt) | p18b Stream-X follow-up `val` run: reference conformance, lambda/delay and 2x2 arms, command, results summary (no archive) |
| [experiments/screening-obs005.md](experiments/screening-obs005.md) | OBS-005 screening: simple non-AI behavior-change analyst and alerts (not citable) |
| [experiments/screening-obs005.md](experiments/screening-obs005.md) | OBS-005 screening: simple non-AI behavior-change analyst and alerts; long real traces, pairing and score calibration; CUSUM/G-test, aggregation and change-free detector comparison (not citable) |
| [results/obs005-manifest.txt](results/obs005-manifest.txt) | OBS-005 pilot `val`/synthetic run: results, commit, image, command, seeds (no archive) |
| [results/obs005-long-manifest.txt](results/obs005-long-manifest.txt) | OBS-005 long real `val` traces, pairing and score calibration run: results, command, seeds (no archive) |
| [results/obs005-detectors-manifest.txt](results/obs005-detectors-manifest.txt) | OBS-005 detector comparison (p126b): CUSUM, G-test, aggregation, natural variability, change-free train/val thresholds and changed val rows (no archive) |
| [results/obs-merge-manifest.txt](results/obs-merge-manifest.txt) | OBS #139 + #140 merge rerun (m140): package and detector `val` commands, per-seed rows, discrepancies vs old manifests (no archive) |
| [experiments/obs-export.md](experiments/obs-export.md) | OBS export package (#89): deterministic trace/alerts/results export for human or external AI (not citable) |
| [results/obs-export-manifest.txt](results/obs-export-manifest.txt) | OBS export pilot `val`/synthetic run: command, limits, per-seed results (no archive) |
| [experiments/obs-package.md](experiments/obs-package.md) | OBS long real-trace package (p89b): real I0 `val` trace, owner ChatGPT instructions, limits/index, validity before/after and results (not citable) |
| [results/obs-package-manifest.txt](results/obs-package-manifest.txt) | OBS package `val` run: command, trace/package hashes, limits, per-seed rows and short sample (no archive) |
| [experiments/screening-long-life.md](experiments/screening-long-life.md) | LL1/LL2 screening: 10k-tick long life, further learning/retention/interference/memory/CPU, idle/continuity; LL2 r1 loss/access/interference and 100k; r2 1.0->0.0 context explanation, planning/verification/context/distribution ablations, persistent-vs-planning memory, harder budget-32 task, 12 worlds parallel 10k; LL3 r1 floor transfer/yoked/probes/selective update; r2 train calibration (mean criterion B=48), self-acquired main vs identical-budget delivered controls (yoked/diverse/repeat/coverage/fresh-zero), number/diversity/relevant-coverage contrasts (diverse 1.0 vs repeat/coverage 0.0; main/yoked floor) (not citable) |
| [results/skill/long-life-val-manifest.txt](results/skill/long-life-val-manifest.txt) | LL1 long-life `val` run: command, settings, results summary, seeds and continuity (no archive) |
| [results/skill/long-life2-val-manifest.txt](results/skill/long-life2-val-manifest.txt) | LL2 r1+r2 long-life `val` runs: commit, settings, commands, per-world rows, diagnostics, ablations, 12-world parallel 10k and 100k latent summary (no archive) |
| [results/skill/long-life3-val-manifest.txt](results/skill/long-life3-val-manifest.txt) | LL3 transfer/yoked/selective-update `val` pilot: commit/dirty, settings, command, per-world/seed rows, probes, selective update and ceilings (no archive) |
| [experiments/perf-life.md](experiments/perf-life.md) | Performance/cost of a resident life (pf1-pf4): Wyse 5070 protocol, proposed thresholds registered before run, CPU/RSS/disk state/throughput/scaling, reference runs not representative of Wyse (not citable); pf4 I1d shared-tick populations N=1/4/16, organism/world/diagnostics/save/restore CPU split, load peaks and 1x/2x/4x life growth |
| [results/perf-life-ref-manifest.txt](results/perf-life-ref-manifest.txt) | pf1 reference quiet-host cost run: hardware, loadavg before/after, command, seeds, settings, JSON hash and summary (reference, quiet host; not representative of Wyse; no archive) |
| [experiments/obs-package.md](experiments/obs-package.md) | OBS long real-trace package (p89b, p128b): real I0 `val` trace, independent per-run analysis with table/summary, owner ChatGPT instructions, limits/index, validity before/after and results; ob3 I1 stage-6 failed-attempt package with selected evidence and unchanged limits; r2 real sample path and I1d generator/instruction; ob4 I1d failed-attempt package, tick-range selection, owner/ChatGPT README and before/after validity; r2 one complete failed task attempt with attempt_id/continuity/no sampling and separate knowledge_update/context_change event types; r3 independent attempt bounds/count completeness, missing first/last/middle, duplicate/order and derived-vs-source checks (not citable) |
| [experiments/obs-signals.md](experiments/obs-signals.md) | OBS semantic signal verification (ob4): `prediction_error` and `unmet_predicted_consequence` definitions, known-case audit, discrepancies and pause of CUSUM/PELT tuning (not citable) |
| [results/perf-life-ref2-manifest.txt](results/perf-life-ref2-manifest.txt) | pf2 full SF (BudgetSFJob/context cache), all I1 stages, world-cost/resident-fit reference run: hardware, loadavg/uptime before/after, commands, seeds, JSON hash and summary (reference, loaded host; not representative of Wyse; no archive) |
<<<<<<< ours
| [results/perf-life-i1d-manifest.txt](results/perf-life-i1d-manifest.txt) | pf3 actual integrated I1d, SF model updates in life, real ticks/samples/ops, process/resident-only (incl. resident SF manager)/sample CPU, save/RSS/peak, shared-tick population (I1d multi-resident not extrapolated) and lower-bound real-tick world cost with 30-40/50% limits; r1/r2 historical + r3 SF-included i1d rerun (reference, loaded host; not representative of Wyse; no archive) |
=======
| [results/perf-life-i1d-manifest.txt](results/perf-life-i1d-manifest.txt) | pf3 actual integrated I1d, SF model updates in life, real ticks/samples/ops, process/resident-only/sample CPU, save/RSS/peak, shared-tick population (I1d multi-resident not extrapolated) and lower-bound real-tick world cost with 30-40/50% limits; r1 historical + r2 follow-up results (reference, loaded host; not representative of Wyse; no archive) |
| [results/perf-life-population-manifest.txt](results/perf-life-population-manifest.txt) | pf4 I1d population in shared world ticks N=1/4/16, separated organism/world/diagnostics/save/restore CPU, RSS/load peaks, save+restore cost, 1x/2x/4x life-growth checkpoints and Wyse command; r2 gates NEEDS ticks and splits real whole-process vs shared-loop CPU, r1 kept historical; per-seed manifest (reference, loaded host, dirty tree; not representative of Wyse; no archive) |
>>>>>>> theirs
| [experiments/obs-package.md](experiments/obs-package.md) | OBS long real-trace package (p89b, p128b): real I0 `val` trace, independent per-run analysis with table/summary, owner ChatGPT instructions, limits/index, validity before/after and results (not citable) |
| [results/obs-package-manifest.txt](results/obs-package-manifest.txt) | OBS package `val` runs (p89b, p128b): command, trace/package hashes, limits, per-seed rows and short samples (no archive) |
| [results/obs-package-sample/manifest.json](results/obs-package-sample/manifest.json) | ob3 r2 real bounded I1 stage-6 sample package (`report`, `questions`, `manifest`, `metrics`, `evidence`, `selected_evidence`) with hashes and unchanged global limits |
| [experiments/screening-obs-calibration.md](experiments/screening-obs-calibration.md) | OBS ob2 stable-baseline CUSUM calibration on 20 independent change-free and 10 changed `val` worlds, per-world rows, PELT trigger/offline PELT tool; ob3 offline PELT on real traces, online/offline split, sensitivity/delay/false alarms and decisions; r2 semantic signal correspondence check on changed vs control worlds (not citable) |
| [results/obs-calibration-manifest.txt](results/obs-calibration-manifest.txt) | OBS ob2 calibration `train`/`val` run: command, config, per-world/seed raw rows, PELT decision (no archive) |
| [results/obs-pelt-manifest.txt](results/obs-pelt-manifest.txt) | OBS ob3 PELT real-trace pilot and I1 stage-6 failed-attempt package: commands, JSON/trace/package hashes, config, per-world/seed rows, selection and limitations (no archive) |
| [experiments/screening-meta-future.md](experiments/screening-meta-future.md) | M1.5 meta-future `val` pilot: future preparation staging and learned method transfer with strong controls and marked ceilings (not citable) |
| [results/skill/meta-future-val-manifest.txt](results/skill/meta-future-val-manifest.txt) | Meta-future preparation/method `val` run: commands, settings, seeds, hashes and results summary (no archive) |
| [experiments/screening-acquisition.md](experiments/screening-acquisition.md) | Acquisition screening EXP1: train-calibrated graded tasks, why true-path coverage vs diverse experiences differ (rule/path/unique-transition/planner probes), equal-budget random/SelfAcquirer/GapVOI/diversity/disagreement acquisition, delivered diverse/repeat/coverage controls, transfer to new families, before/after validity (not citable) |
| [results/skill/acquisition-val-manifest.txt](results/skill/acquisition-val-manifest.txt) | Acquisition EXP1 `val` run: commands, calibration, settings, commit/dirty, per-world/seed rows, summary and ceilings (no archive) |
