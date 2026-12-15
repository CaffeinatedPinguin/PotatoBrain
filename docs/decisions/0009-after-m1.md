# 0009 — After M1: M1.5 integrated intelligence in the laboratory

- Status: proposed
- Date: 2026-12-15
- Evidence: [M1 closure proposal](../specs/m1-closure-proposal.md),
  [EXP-001](../experiments/EXP-001-supervised-cue-memory.md),
  [EXP-002](../experiments/EXP-002-rl-from-scratch.md),
  [EXP-003](../experiments/EXP-003-explicit-memory.md),
  [EXP-005](../experiments/EXP-005-grid-controls-corner-view.md),
  [E4 screening](../experiments/screening-lab008.md),
  [E5a screening](../experiments/screening-e5a.md),
  [E5a2 screening](../experiments/screening-e5a2.md),
  [E5a3 screening](../experiments/screening-e5a3.md),
  [U3 screening](../experiments/screening-u3-metalearning.md),
  [I0 screening](../experiments/screening-i0.md),
  [I0-R screening](../experiments/screening-i0r.md),
  [SAVE-1 screening](../experiments/screening-save1.md),
  [LAB-009 planning](../results/lab-009-planning.md),
  [SF screening](../experiments/screening-successor-features.md),
  [consolidation screening](../experiments/screening-consolidation.md),
  [belief screening](../experiments/screening-belief-currency.md),
  [Stream-X screening](../experiments/screening-stream-x.md),
  [OBS-005 screening](../experiments/screening-obs005.md),
  [trace contract](../architecture/observation-contract.md),
  [research priorities](../specs/research-priorities.md),
  [research validity](../experiments/research-validity.md),
  [practical limits](../specs/practical-limits.md).

## Context

M1 tested capabilities separately in small environments on the Ryzen 3700X. It produced both
confirmations and useful limits: H1 is confirmed and E1 is saturated at 1.000 for the supervised
GRU and RL (EXP-001, EXP-002); H3 is not applicable at the E1 ceiling and the 5b export check
failed for one seed (EXP-003, LAB-006 closed); E3a/E3b controls pass under the corrected view rule
(EXP-005); E4 controls and protocols are valid on `val`, but simple adaptive/from-scratch arms are
near 0.99, so the present E4 cannot rank architectures (screening-lab008). E5a shows delivered
history improves trial-free use (feature planner 0.970 vs retry 0.870 is an inconclusive success
difference below 0.2; the out-of-view gap 0.970 vs 0.460 is 0.510), but not free acquisition.
The E5a2 screening ([entry](../experiments/screening-e5a2.md),
[manifest](../results/e5a2-val-manifest.txt); `val`, not citable) found learner 0.550 vs
learner_reset 0.480 (difference below 0.2, inconclusive) and scripted reference 0.650: no
demonstrated benefit from self-acquired experience. U3
([entry](../experiments/screening-u3-metalearning.md)) found no material meta-learning effect.
Merged #102 LAB-009 ([planning result](../results/lab-009-planning.md)) gives rung 6 parity 1.000
on E3a/E3b sizes 5/9/15 and measures A10 planning cost, confirming E3 saturation without an
architecture claim; merged #99 I0-R ([screening](../experiments/screening-i0r.md)) finds narrow real
loss only for overwrite and access/context loss, with further learning unresolved under ceiling.
Merged pilots #107–#112 are `val` screens: Successor Features reaches the oracle but is +0.139 over
`plan` on held-out `mix` (<0.2, inconclusive); selective consolidation has no recovery and capacity
96 evicted the conflict facts; beliefs tie a simple W2 window with no >=0.2 win; E5a3 has no >=0.2
gain and no carry benefit; feedforward Stream-X reaches 0.264 vs our GRU 1.000 on E2 delay 15;
OBS-005 analyst matches a count/window control on synthetic traces and real fixtures are too short.
Merged #77, #81, #94, #98, #103 and #105 provide the integrated I0 agent, save/restore, versioned
and bounded traces; further learning remains unresolved under their ceilings. Owner directions for
M1.5 include #20 confidence/age, unknown-item generalization, rarer contradictions and return of
earlier rules, and #25 general information-action selection with information utility and cost
instead of repeating simple probing-policy variants. Issue #34 requires a
disposition for the open risks; issue #41 and ADR 0005 keep M1 on Ryzen with `val` screenings
rather than new `test` blocks, and forbid selecting an architecture from saturated toy tasks.

Owner decision of 2026-12-15: M2-0 is not yet approved to start; M1 can formally close once the
acceptance criteria are met and real N/A and deferrals are documented, and that closure does not
end laboratory research. The next stage is M1.5: integrated intelligence in the laboratory, aiming
at a resident whose observation has real research value, without repeating saturated experiments
and without building the proper world yet. Its research lines, observation exports and its
deferred items are in Defer below; existing scientific criteria stay unchanged.

## Decision

Formally close M1 with the cell table in `docs/specs/m1-closure-proposal.md` once the acceptance
criteria are met and real N/A and deferrals are documented: four E1 cells are done, the remaining
21 open cells (20 on E2, E3a, E3b, E4 plus level 6 on E1) are N/A or deferred except two `val`
screens on E3a (level 3, then level 4) that the owner may approve. Do not repeat saturated cells
and do not open new `test` blocks for N/A cells. Closure of M1 does not end laboratory research.

M2-0 is not approved to start and is not the next step. The next stage is M1.5 as scoped below and
in the proposal; it needs owner acceptance, does not repeat saturated experiments, and does not
build the proper world yet. Formal closure of M1 alone does not admit M2: M1.5 ends only when the
measurable completion criteria in `research-priorities.md` (M1.5 and lasting-resident sections) are
met with registered results and repo evidence or explicit "to obtain", and the resident observation
meets the value conditions in the proposal (observable behaviors/traces, pre-registered evidence,
strong simple baselines; no value from saturated toys). Research value requires the clarified proof
of self-acquiring and composing knowledge in `research-priorities.md`, not only learning on
delivered pairs. M2-0 remains a later minimal persistent-world
trial requiring its own acceptance after M1.5; it is not a requirement for perfect intelligence, and
AI Scientist, Gateway, social mechanisms, culture and large models do not block it.

## Keep

- The observation-only agent contract (ADR 0002), disjoint seed splits and pre-registered thresholds
  (ADR 0004), M1 measurements on Ryzen (ADR 0005), pinned NumPy/PyTorch CPU (ADR 0006), offline
  PyTorch training and NumPy inference (ADR 0007), and export judged by decisions (ADR 0008).
- Strong simple controls (random, scripted memory/planner, wall follower, frozen/adaptive controls),
  per-seed results and uncertainty, the 0.2 inconclusive rule, separate counters for lived
  experiences, replays, weight updates and CPU/memory cost, and explicit N/A instead of a forced run.
- GRU 64, explicit memory (5a/5b), and memory plus resumable bounded planning (level 6) as
  **candidates**, together with the practical limits: 0.4 ms average CPU per tick per resident on
  Ryzen, 32 replays per experience, retention loss of current knowledge at most 0.1, and separate
  pre-life training, memorizing and skill learning.
- The E3 scripted references and the E2/E4 controls as a ruler, and the existing lab environments
  as regression tests, not as a reason to rerun saturated cells.
- During M1.5, literature-derived mechanisms (original publications and reference code, not whole
  frameworks) compared against our current solutions, keeping every scientific criterion above.

## Reject

- A full ladder matrix on `test` for all remaining cells, rerunning saturated E1/E2/E3 cells, and
  using saturated toy scores to select or reject an architecture.
- Starting M2-0 now: the owner decision of 2026-12-15 does not approve M2-0 to start; M1.5 comes
  first and M2-0 needs separate acceptance. Building the proper world now is rejected for the same
  reason.
- Treating the easy E2/E2b pilots as evidence about general delayed credit assignment, or treating
  a difference below 0.2 (including E5a retry 0.870 vs feature planner 0.970) as a win.
- Selecting a large decision model or Laya now, starting distillation without evidence that it is
  needed, or making an LLM / AI Scientist / Gateway / social mechanism a runtime dependency or a
  blocker for M1.5 or M2-0. Also rejected: an own AI Scientist in #89 instead of report/metrics/
  evidence/history export for human or external AI analysis, and local LLM/API integration or
  autonomous experiment execution in #91.
- Treating meta-learning (#22) or replay consolidation as already demonstrated priorities: U3
  found no material gain, and the LAB-008 W3 screening showed loss but no consistent restoration
  from 32 replays. M1.5 instead tests Successor Features/transfer between needs (#22) and selective
  consolidation rather than simple repetition (#23), compared with current solutions.
- Claiming a free self-acquisition benefit from E5a2 (learner 0.550 vs reset 0.480 is below 0.2;
  see [the E5a2 screening](../experiments/screening-e5a2.md)), or treating the present E4 as an
  adaptation benchmark for architecture selection.

## Defer

- **M1.5 research lines (proposed scope, awaiting owner acceptance):** integrated intelligence in
  the laboratory: #18 Stream-X (first a small online learning pilot), #20 belief reliability and
  currency: separate confidence and age, generalization to unknown items, rarer contradictions and
  return of earlier rules; hidden-cause inference from the literature still to be tested, #23
  selective consolidation instead of simple repetition, #22 Successor Features as a candidate with
  a changed-consequence-structure test, #25 E5a: general information-action selection, information
  utility and cost of acquiring information; do not repeat variants of the same simple probing
  policy, and #21 plasticity-preservation mechanisms only if measurements justify them. Compare
  adapted literature methods with current solutions; repeat no saturated experiment. Line
  definitions, criteria and thresholds are in `research-priorities.md` (M1.5 and lasting-resident
  sections); observation-value conditions are in the proposal. Merged pilots #107–#112 (see
  Evidence) are `val` screens, not registered results; #23's next test needs capacity >= 160, #22
  needs a changed-consequence-structure test with a pre-registered >0.2 gap over `plan`, #20 needs
  separate confidence/age, unknown-item generalization, rarer contradictions and return of rules,
  #18 needs a delay-0/5 sanity and online recurrent check, and #25 needs general information-action
  selection with varying utility and cost, not another simple probing-policy variant. Thresholds
  for these are to be registered before launch by the experiment author and approved by the owner.
- **M1.5 observation:** continue #88; in #89 export research reports, metrics, evidence and history
  fragments for human or external AI analysis instead of an own AI Scientist; #91 remains deferred
  (no local LLM, API integration or autonomous experiment execution).
- **Memory and hidden causes:** G-1 capacity, retention (large jumps 60, 500, 2000) and
  overwrite/interference ladders with explicit memory and stateful controls (#19) and #20
  separate confidence and age, unknown-item generalization, rarer contradictions, return of earlier
  rules and hidden-cause inference from the literature still to test before adding a second task
  family.
- **Skill acquisition and transfer:** S0–S6 in `docs/specs/skill-acquisition.md` only where a
  frozen rung has a measured reason, with #25 general information-action selection, information
  utility and cost, #22 Successor Features with a changed-consequence-structure test and #23
  selective consolidation; the screening did not show earlier practice shortening unrelated
  learning (LAB-008 new-skill cell).
- **Planning:** P1–P5 in `docs/specs/research-priorities.md` (resumable thinking, backward planning,
  hierarchy, failure memory, uncertainty; #24, #30) on a range where flat small-map BFS is not
  saturated; merged LAB-009 (#102, [planning result](../results/lab-009-planning.md)) shows rung 6
  parity 1.000 on E3a/E3b and A10 cost, E3 saturated, no architecture claim.
- **Online learning and plasticity:** #18 small online-learning pilot first and #21 only if
  measurements justify it; #26, #27, #31 only after a measured reason; a real time/decay retention
  process and the numerical-stability proposal remain open.
- **Adaptation:** levels 4 and 5b on E4 after the owner resolves the deferred choices in
  `docs/experiments/e4-environment.md` (context-dependent rules, unreliable reward; current simple
  E4 is saturated by scripted controls).
- **After M1.5:** environment E5 for creative use of unknown objects, including a richer
  free-acquisition/credit-assignment test if E5a2 stays inconclusive; M2-0 minimal persistent-world
  trial only after separate owner acceptance; Wyse validation and H4 as a separate later stage;
  Gateway, islands and social mechanisms much later.

## Risk disposition (#34)

| Risk / open question | Disposition | Basis |
|---|---|---|
| Saturated toy task selects architecture | supported | E1/E2 at ceiling in EXP-001/002, E3/E4 scripted controls near ceiling; closure table uses N/A. |
| Shortcuts in E1 (fixed positions, zero initial state) | unresolved | Reviews of EXP-001/002 name the shortcuts; no intervention was run and no architecture decision rests on it. |
| Explicit memory benefit over GRU (H3) | unresolved | H3 N/A at E1 ceiling; 5b seed 100 export failure; defer to G-1 discriminating rung. |
| Capacity, retention and interference beyond 2 bits | deferred | E1 tests one cue; G-1 wave 1 (issues #19/#20). |
| Credit assignment with real consequences | deferred | E2/E2b are easy and do not separate assignment from delay; needs separate owner scope. |
| Hidden causes and belief reliability/currency | deferred to M1.5 | #20 merged pilot #110 (`screening-belief-currency.md`) ties simple W2 window, no >=0.2 win; next separate confidence/age, unknown-item generalization, rarer contradictions and return of earlier rules; hidden-cause inference from literature still to test. |
| Planning effectiveness and cost at scale | unresolved / partial | E3 saturated for rung 6 and reference (EXP-005, merged #102 `results/lab-009-planning.md` gives parity 1.000 and A10 cost); P1–P5 and larger-map tests deferred. |
| Richer adaptation (context, unreliable reward) | unresolved / deferred | Present E4 saturated by scripted arms; trained GRU missing; owner decisions in `e4-environment.md`. |
| Lifelong retention and forgetting | unresolved | W3 loss without replay restoration; merged #109 `screening-consolidation.md` no recovery (capacity 96 evicted conflict facts); merged #99 `screening-i0r.md` narrow overwrite loss and further learning unresolved. |
| Faster skill acquisition / transfer / meta-learning | unresolved / negative | LAB-008 no speed benefit; U3 no material effect; #77 `screening-u1-fragments.md` no transfer; #107 `screening-successor-features.md` +0.139 over `plan` <0.2; S0–S6 deferred. |
| Online learning (#18) | unresolved / negative pilot | Merged #112 `screening-stream-x.md`: 0.264 vs our GRU 1.000 on E2 delay 15, negative only for this feedforward adaptation; delay 0/5 sanity and online recurrent check next. |
| Export numerical differences | unresolved | 5b seed 100 failed export check; ADR 0008 unchanged; stability test is a proposal. |
| Wyse CPU budget (H4) | deferred | M1 only on Ryzen (ADR 0005); separate validation stage. |
| Free self-acquisition and E5a | unresolved | Delivered-outcome use supported on `val` (`screening-e5a.md`); E5a2 learner 0.550 vs reset 0.480 is below 0.2 (`screening-e5a2.md`); merged #111 `screening-e5a3.md` shows no >=0.2 gain and no cross-episode carry; #25 E5a is proposed for M1.5 as general information-action selection with information utility and cost, not another simple probing-policy variant. |
| AI Scientist / Gateway / social mechanisms | deferred, not blocking | Architecture overview lists them as later; #89 is report/metrics/evidence/history export, #91 is deferred, and M1.5 does not depend on them. |

## M1.5 scope (proposal; M2-0 not approved)

M1.5 is integrated intelligence in the laboratory, not the proper world and not a start of M2-0. Its
goal is a resident whose observation has real research value, without repeating saturated
experiments. In scope for owner acceptance: research lines #18 Stream-X (first a small online
learning pilot), #20 beliefs: separate confidence and age, generalization to unknown items, rarer
contradictions and return of earlier rules, with hidden-cause inference from the literature still
to be tested, #23 selective consolidation instead of simple repetition, #22 Successor Features as
a candidate with a changed-consequence-structure test, #25 E5a: general information-action
selection, information utility and cost of acquiring information; do not repeat variants of the
same simple probing policy, and #21 plasticity-preservation mechanisms only if measurements justify
them. Adapted literature methods use original publications and reference code without implementing
whole frameworks, and are compared with current solutions. Line definitions, ordering, measurable
completion criteria and thresholds are solely in `research-priorities.md` (M1.5 and
lasting-resident sections, including the clarified proof of self-acquiring and composing
knowledge); observation-value conditions are in
`docs/specs/m1-closure-proposal.md`. Formal M1 closure does not admit M2; M2-0 stays not approved
until M1.5 completion and separate owner acceptance. Observation: continue #88 (merged #108 pilot
`screening-obs005.md`; longer real traces and calibration to obtain); in #89 export
research reports, metrics, evidence and history fragments for human or external AI analysis instead
of an own AI Scientist; #91 remains deferred (no local LLM, API integration or autonomous
experiment execution). Existing scientific criteria, strong controls, the 0.2 rule, separate
counters for lived experiences/replays/weight updates and the Ryzen budget (0.4 ms average CPU per
tick per resident, 32 replays per experience) remain in force; `test` seeds are not tuned on. Out
of scope and not blocking: building the proper world or M2-0, reproduction, evolution, eras,
multiple islands, Gateway, AI Scientist, social mechanisms/culture, and Laya/distillation.

## Alternatives

- **Run the full remaining ladder on `test`** — rejected: repeats known ceilings at large compute
  cost and still cannot select an architecture (the 0.2 rule and issue #41).
- **Keep adding/rerunning toy ladder matrices without integration** — rejected: M1 has already
  shown saturated ceilings and floor effects; repeating them adds no knowledge.
- **Start M2-0 now** — rejected: the owner decision of 2026-12-15 does not approve M2-0 to start;
  M1.5 integrated laboratory work comes first and needs acceptance.
- **Build the full world/archipelago now** — rejected: too large before integrated intelligence
  and its cost are measured in the laboratory.
- **Commit to GRU + explicit memory now** — rejected: E1 is saturated and E5a shows a memory/planner
  contrast only on `val`; keep the candidates and compare them in M1.5.

## Consequences

- M1 can formally close once the acceptance criteria are met and real N/A and deferrals are
  documented; closure does not end laboratory research. The two E3a `val` screens are optional and
  small, and no new `test` block is created for N/A cells.
- The next stage is M1.5, whose scope awaits owner acceptance; formal closure of M1 is not enough
  for M2. M2-0 is not approved to start and needs separate acceptance after M1.5 meets the completion
  criteria in `research-priorities.md` and the observation-value conditions.
- E5a2 is a `val` screening committed in this tree (`docs/experiments/screening-e5a2.md`), not a
  registered result; merged #102 LAB-009, #99 I0-R and pilots #107–#112 are `val` screens in this
  tree, not registered results, and do not block this decision.
- M1.5 adds no new dependency and keeps the Ryzen/Wyse boundary; Wyse/H4 remains a later validated
  stage.
- Future experiments must still answer the research-validity review before and after, and an
  accepted ADR is superseded by a new record rather than rewritten.
