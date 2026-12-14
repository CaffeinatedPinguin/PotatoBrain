# W1 screening: context after a change, A -> B -> A

`val` screening, not citable. Run 2026-12-14, branch `task/w1aba`, commit `local`, `dirty: yes`, image
`python:3.13.18-slim` (Python 3.13.18), 329 s in the gate container. Raw JSON stays in the git-ignored
`lab/runs/`; command and seeds are in the [manifest](../results/skill/w1-context-val-manifest.txt).
## Design
A is `world("val", i)`; B is `target_world("val", i, k)` with `k = 2` or `4` (same target bits,
condition/value replaced). One stream uses the same 64 `(item, operation)` practice pairs, shuffled
independently in A1, B and A2 (seed per phase) and replayed in that order (192 experiences); a changed
rule meets the same item and contradicts the stored result, so no random noise is involved (W2) and
no change label is given. `overwrite` is `ModelAgent` (a new result replaces the stored pair);
`history` is `HistoryAgent` (candidate elimination, nothing forgotten); `context` is `ContextAgent`
(one `ModelAgent` per context): a contradiction selects an old context that stores the new result, or
opens a new one; the observations since the current context was selected that the old context also
explains are moved to it and the current model is rebuilt without them, so A results do not stay in
B. `reset` is a `ModelAgent` rebuilt at each phase boundary (the control with a change signal, not a
no-label agent); `ideal` uses the true rules (ceiling, no learning). After 8/16/32/48/64 experiences of
each phase the agent is deep-copied and checked without learning on current-world tasks and on A tasks:
30 worlds, seeds 0-2, 4 tasks per world, depth 4, at most 8 applications, starts outside A and B
practice. A cell has 120 tasks; 0.8 is the median of the three per-seed rates.
## Research validity (before)
| # | Answer |
|---|---|
| 0-1 | Value: what a change without a label costs a resident, and whether rule sets must be contextual. Supports experience, CPU and memory costs on this family, not a mechanism, general intelligence or `test`. |
| 2-3 | No `k`, phase or label reaches the learning agents; reset is marked; starts are outside practice; ideal is a ceiling. Controls: overwrite (same model, no context), history (no forgetting), reset (signal), ideal (true rules); S0/S1 screens cover random and greedy. |
| 4-7 | 0.8 and chunks 8-64; ideal at 1.0 is a correctness ceiling, history a floor. Same pairs set, tasks, seeds and planner budget; only memory/context rules differ, reset is privileged. Held out: 30 worlds and starts outside practice; one family, `val` only. Per-seed rates are in the JSON. |
| 8-9 | No episode resets; cost is experiences plus learn/eval CPU and memory. Next: a B stream without exact contradictions, and a context that replays the pre-contradiction observations. |
## Results on `val` (medians of 3 seeds)
| k | agent | B 8/32/64 | A kept in B 8/32/64 | A2 8/32/64 | ret worst/end | exp to 0.8 B / A2 |
|---|---|---|---|---|---|---|
| 2 | overwrite | .600/.692/.942 | .908/.708/.575 | .592/.692/.967 | .575/.575 | 64 / 48 |
| 2 | history | .450/.300/.250 | .775/.258/.183 | .183/.183/.183 | .183/.183 | >64 / >64 |
| 2 | context | .217/.167/.858 | .442/.125/.525 | .858/.967/.967 | .108/.525 | 64 / 8 |
| 2 | reset | .017/.283/.942 | .042/.200/.575 | .017/.333/.967 | .042/.575 | 64 / 64 |
| 4 | overwrite | .367/.400/.975 | .758/.467/.317 | .333/.483/.967 | .317/.317 | 64 / 64 |
| 4 | history | .167/.025/.017 | .450/.067/.033 | .033/.033/.033 | .033/.033 | >64 / >64 |
| 4 | context | .092/.300/.933 | .133/.092/.275 | .967/.967/.967 | .042/.275 | 64 / 8 |
| 4 | reset | .042/.375/.975 | .033/.142/.317 | .017/.333/.967 | .033/.317 | 48 / 64 |
| any | ideal (ceiling) | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 1.000/1.000 | 0 / 0 |

Contexts: the current model at every check (only `context` has more than one):

| k | A2=8 | A2=32 | A2=64 |
|---|---|---|---|
| 2 | A 63 / B 27 | A 90 / B 0 | A 90 / B 0 |
| 4 | A 90 / B 0 | A 90 / B 0 | A 90 / B 0 |

| stream | runs | max contexts |
|---|---|---|
| A -> A -> A | 90 | 1 |
| A -> B -> A | 90 per k | 2 |

Memory at the end (median; 30 worlds, three seeds) and CPU (median of 3 seeds, 30 worlds per seed; k=2 - k=4):

| agent | contexts | exact results | rules | log | learn ms | eval B=32 / A2 end ms |
|---|---|---|---|---|---|---|
| overwrite | 1 | 64 | 0 | 0 | 18.6-18.8 | 1274/323 - 2089/326 |
| history | 1 | 0 | 6 / 4 | 0 | 92.8-99.0 | 348/182 - 208/98 |
| context | 2 (max 2) | 72 / 82 (64 + 8/18 B) | 0 | 192 | 28.8-28.9 | 2246/610 - 2753/620 |
| reset | 1 | 64 | 0 | 0 | 18.4-18.6 | 1722/320 - 2008/327 |
`learn` is cumulative over the stream up to the check; `eval` is only `_run_tasks` in that check
(the deep copy and `prepare` are outside the timer). `ideal` is 1.000 in every B and A cell.
## What it shows and what it does not
- A -> A -> A: 90 runs keep one context (max 1); the agent has no phase input. A contradiction is required: an exact pair must be seen again with another result.
- Context does not speed B: it reaches 0.8 at 64 B experiences in both k, reset at 64/48, overwrite at 64/64. At B=32 context is behind (.167/.300 against .692/.400 for overwrite and .283/.375 for reset): the pairs seen before the first contradiction are not carried into the new context.
- Return to A: context reaches 0.8 after 8 experiences (.858/.967); overwrite needs 48/64, reset 64/64, history never. At A2=8 a B context is still current in 27/90 checks at k=2 (63/90 A); at k=4 all 90 use A, as do all checks from A2=32. The repair at the switch leaves B with only its own exact results (8/18); the A->B->A->B test asserts every stored B result equals the B world and that the checked runs keep two contexts.
- Retention while in B is not preserved: context ends at .525/.275 (worst .108/.042), overwrite and reset at .575/.317 (worst .575/.317 and .042/.033). A knowledge is stored but is used only when A evidence selects it.
- Full history collapses: .250/.017 in B, .183/.033 in A2. It keeps 6/4 candidate rules, so the failure is the monotone hypothesis set, not only memory size.
- Cost: context keeps two models and a 192-entry log, learns in 29 ms against 18-19 ms, and its eval at B=32 is 2.2-2.8 s against 1.3-2.1 s; at A2 end 0.61-0.62 s against 0.31-0.33 s. `ideal` marks the ceiling, so these cells cannot rank above it.
- Not shown: one family, one depth, one A size, one pair schedule, `val` only, three seeds. `history` is a different model class, so its collapse mixes forgetting with the model. No noise (W2), no fresh-item stream, no architecture ranking.
## Research validity (after)
0-1 hold: no label reaches the agents and the frozen copy separates learning from the check. 2-3: overwrite and context share the model, history is another learner, reset has the signal. 4-8: the ceiling is marked, per-seed rates are in the JSON, the costs are separated; no resident. 9: next below.
## Next
The smallest discriminating test: a B stream made of pairs never seen in A, so only generalization errors can signal the change; if context then fails to open B, exact contradiction is the limit. Then replay the pre-contradiction observations into the new context to test the B=32 cost.
