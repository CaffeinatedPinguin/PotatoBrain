# Research validity review

Mandatory for every experiment, pilot and research task, from M1 on. It comes from
[#34](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/34). Passing tests, green CI or a score of
100 % do not answer it.

## When and where

| When | Where it is written |
|---|---|
| before registration or before a pilot starts | the experiment entry or task, "Research validity (before)" |
| before a result or its pull request is accepted | the entry or report, "Research validity (after)" |

## Checklist

Answer every point. "Not applicable" or "deferred" needs one sentence of reason.

0. **Information value.** What will we know afterwards that we do not know now, and is it worth the compute?
   A run whose outcome is already clear from `val` is low value: shrink it, replace it or justify it.
1. **Claim and limits.** What exactly would the result support, and what would it not?
2. **Shortcuts and leakage.** Can the task be solved without the capability (fixed positions, lengths,
   privileged fields, the zero initial state)? Which intervention would expose it?
3. **Controls.** Are there strong simple baselines (state automaton, explicit memory, reactive policy,
   wall follower, bounded search), not only a random agent?
4. **Discriminating difficulty.** Is there a ceiling or floor effect? A saturated task cannot compare
   architectures; "not applicable because the baseline is saturated" is inconclusive, not negative.
5. **Fair comparison.** Same information, experience, action set and tuning effort? Report supervision,
   interactions, updates, parameters, memory and compute separately.
6. **Generalization.** What is held out: only new seeds, new parameter values, or new task families?
7. **Outcomes and uncertainty.** Per-model-seed results, learning curves, failures and timeouts, not only
   a median. Model seeds are not episode seeds.
8. **Lifelong residents and cost.** What does this say about an agent that learns continually without
   episode resets, and what does it cost together with the other components?
9. **Next experiment.** The smallest test that would discriminate the open question, or a recorded
   reason to stop.

## Responsibilities

- **Planner:** states the claim, task-specific risks, controls, difficulty range and limits in the task's
  definition of done, before implementation.
- **Implementer:** answers the checklist in the entry or report and records what stayed unresolved.
- **Reviewer:** challenges the design, not only the code; checks that the conclusions follow from the
  recorded runs. A reviewer other than the implementer.

## Boundaries

- The review is required; running every follow-up it suggests is not. A new experiment needs a scope the
  owner approved.
- Do not change a registered hypothesis, threshold or test block, and do not interrupt a running
  evaluation to retrofit the review: apply it at the next report or pull request.
- Unresolved risks go into the report and into #34 or a linked issue, never only into a conversation.
- No architecture is selected or rejected on a saturated toy task. LAB-010 and M1.5 decide each open
  major risk: supported, unresolved or deferred with an issue and a reason.
