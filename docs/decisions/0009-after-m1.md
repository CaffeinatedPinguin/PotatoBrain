# 0009 — After M1: close the laboratory and start a minimal world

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
  [U3 screening](../experiments/screening-u3-metalearning.md),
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
Two further observations are **unmerged PR #102 (LAB-009), not yet repository results** and
**unmerged PR #99 (I0-R), not yet repository results**: they report planning cost/E3 saturation
and narrow real loss on overwritten changed pairs respectively, but they are not settled evidence
here. Issue #34 requires a disposition for the open risks; issue #41 and ADR 0005 keep M1 on
Ryzen with `val` screenings rather than new `test` blocks, and forbid selecting an architecture
from saturated toy tasks.

## Decision

Close M1 with the cell table in `docs/specs/m1-closure-proposal.md`: four E1 cells are done, the
remaining 21 open cells (20 on E2, E3a, E3b, E4 plus level 6 on E1) are N/A or deferred except
two `val` screens on E3a (level 3, then level 4) that the owner may approve. Do not repeat
saturated cells, do not open new `test` blocks for N/A cells, and start a minimal M2-0 trial only
after the owner accepts this record and the closure table. M2-0 is not a requirement for perfect
intelligence; AI Scientist, Gateway, social mechanisms, culture and large models do not block it.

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

## Reject

- A full ladder matrix on `test` for all remaining cells, rerunning saturated E1/E2/E3 cells, and
  using saturated toy scores to select or reject an architecture.
- Treating the easy E2/E2b pilots as evidence about general delayed credit assignment, or treating
  a difference below 0.2 (including E5a retry 0.870 vs feature planner 0.970) as a win.
- Selecting a large decision model or Laya now, starting distillation without evidence that it is
  needed, or making an LLM / AI Scientist / Gateway / social mechanism a runtime dependency or a
  blocker for M2-0.
- Meta-learning (#22) or replay consolidation as demonstrated priorities: U3 found no material
  gain, and the LAB-008 W3 screening showed loss but no consistent restoration from 32 replays.
- Claiming a free self-acquisition benefit from E5a2 (learner 0.550 vs reset 0.480 is below 0.2;
  see [the E5a2 screening](../experiments/screening-e5a2.md)), or treating the present E4 as an
  adaptation benchmark for architecture selection.

## Defer

- **Memory first:** G-1 capacity, retention (large jumps 60, 500, 2000) and overwrite/interference
  ladders with explicit memory and stateful controls (#19, #20) before adding a second task family.
- **Skill acquisition:** the S0–S6 order in `docs/specs/skill-acquisition.md` (#25, #22, #24, #30,
  #23) only where a frozen rung has a measured reason; the screening did not show earlier practice
  shortening unrelated learning (LAB-008 new-skill cell).
- **Planning:** P1–P5 in `docs/specs/research-priorities.md` (resumable thinking, backward planning,
  hierarchy, failure memory, uncertainty; #24, #30) on a range where flat small-map BFS is not
  saturated; LAB-009 is unmerged PR #102, not yet repository results, and needs merging into
  `main` before being cited as a result.
- **Online learning and plasticity:** #18 and #21 closest to a resident without resets; #26, #27,
  #31 only after a measured reason; a real time/decay retention process and the numerical-stability
  proposal remain open.
- **Adaptation:** levels 4 and 5b on E4 after the owner resolves the deferred choices in
  `docs/experiments/e4-environment.md` (context-dependent rules, unreliable reward; current simple
  E4 is saturated by scripted controls).
- **After M1:** environment E5 for creative use of unknown objects, including a richer
  free-acquisition/credit-assignment test if E5a2 stays inconclusive; Wyse validation and H4 as a
  separate later stage; AI Scientist, Gateway, islands and social mechanisms much later.

## Risk disposition (#34)

| Risk / open question | Disposition | Basis |
|---|---|---|
| Saturated toy task selects architecture | supported | E1/E2 at ceiling in EXP-001/002, E3/E4 scripted controls near ceiling; closure table uses N/A. |
| Shortcuts in E1 (fixed positions, zero initial state) | unresolved | Reviews of EXP-001/002 name the shortcuts; no intervention was run and no architecture decision rests on it. |
| Explicit memory benefit over GRU (H3) | unresolved | H3 N/A at E1 ceiling; 5b seed 100 export failure; defer to G-1 discriminating rung. |
| Capacity, retention and interference beyond 2 bits | deferred | E1 tests one cue; G-1 wave 1 (issues #19/#20). |
| Credit assignment with real consequences | deferred | E2/E2b are easy and do not separate assignment from delay; needs separate owner scope. |
| Planning effectiveness and cost at scale | unresolved / partial | E3 saturated for the scripted reference (EXP-005); LAB-009 cost is unmerged PR #102, not yet repository results; P1–P5 and larger-map tests deferred. |
| Richer adaptation (context, unreliable reward) | unresolved / deferred | Present E4 saturated by scripted arms; trained GRU missing; owner decisions in `e4-environment.md`. |
| Lifelong retention and forgetting | unresolved | W3 screening shows loss without consistent replay restoration; I0-R narrow-loss claim is unmerged PR #99, not yet repository results. |
| Faster skill acquisition / transfer / meta-learning | unresolved / negative | LAB-008 screening shows no speed benefit; U3 no material effect; S0–S6 deferred. |
| Export numerical differences | unresolved | 5b seed 100 failed export check; ADR 0008 unchanged; stability test is a proposal. |
| Wyse CPU budget (H4) | deferred | M1 only on Ryzen (ADR 0005); separate validation stage. |
| Free self-acquisition and E5a | unresolved | Delivered-outcome use supported on `val` (`screening-e5a.md`); E5a2 learner 0.550 vs reset 0.480 is below 0.2 (`screening-e5a2.md`); E5 after M1. |
| AI Scientist / Gateway / social mechanisms | deferred, not blocking | Architecture overview lists them as later; M2-0 does not depend on them. |

## Minimal scope of M2-0 (proposal)

M2-0 is one small persistent single-world trial on Ryzen, not the full archipelago and not a test of
general intelligence. In scope: a small 2D grid world with local directional observation, occlusion
and the empty/unknown/remembered distinction; objects with properties and no fixed purposes; one
basic need or goal; continuous ticks without episode resets; minimal event/save-restore and schema
versioning; one resident loop (or a very small number) combining observation-only interface, a
small policy (GRU 64 baseline), the needed explicit memories, a resumable bounded planner and
consequence learning, with components switchable on/off for controls. It must respect the initial
budget (0.4 ms average CPU per tick per resident on Ryzen, 32 replays per experience), count lived
experiences, replays and weight updates separately, and keep input observations local. Exit from
M2-0 is one registered experiment in which earlier actions change later observations/opportunities,
with below-ceiling difficulty, controls, per-resident costs and retention reported, deciding which
components stay. Out of scope and not blocking: reproduction, evolution, eras, multiple islands,
Gateway, AI Scientist, social mechanisms/culture, and Laya/distillation.

## Alternatives

- **Run the full remaining ladder on `test`** — rejected: repeats known ceilings at large compute
  cost and still cannot select an architecture (the 0.2 rule and issue #41).
- **Stay in the laboratory and add more toy tasks** — rejected: M1 has already shown ceiling and
  floor effects; the next question needs a persistent world loop.
- **Build the full world/archipelago now** — rejected: too large before one integrated resident
  loop and its cost are measured; M2-0 is the smallest step that answers that question.
- **Commit to GRU + explicit memory now** — rejected: E1 is saturated and E5a shows a memory/planner
  contrast only on `val`; keep the candidates and test them in the minimal world.

## Consequences

- M1 can close after the owner accepts the table; the two E3a `val` screens are optional and small,
  and no new `test` block is created for N/A cells.
- E5a2 is a `val` screening committed in this tree (`docs/experiments/screening-e5a2.md`), not a
  registered result; LAB-009 and I0-R are unmerged PR #102/#99, not yet repository results, and
  do not block this decision.
- M2-0 adds no new dependency and keeps the Ryzen/Wyse boundary; Wyse/H4 remains a later validated
  stage.
- Future experiments must still answer the research-validity review before and after, and an
  accepted ADR is superseded by a new record rather than rewritten.
