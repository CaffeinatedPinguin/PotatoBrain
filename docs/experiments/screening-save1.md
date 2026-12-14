# SAVE-1 screening: mid-plan save/resume and a sensor feature

`val` screening, not citable. Unit evidence only: no registered experiment and no `test` split.
Run `python -m unittest lab.tests.test_skill_save` in `python:3.13.18-slim`; `skill_i0.py` is
untouched and wrapped from outside by `lab/skill_save.py`.

## Format and inventory

Standard-library JSON (`format: "potato-skill-resident-save"`, `version: 1`, schema name/version,
SHA-256 checksum); explicit whitelisted tags rebuild objects, never pickled. Saved inventory:
- **Models**: `FeatureModelAgent`/`ModelAgent` (`confidence`, `_schema`, `_width`, `_results`,
  `_flips`, `_trees`, `_dirty`, `_seen`, `nodes`; `PlanningAgent` `rng`, `tried`, `budget`, `reuse`,
  `plan_memory`, `_plan`, `_plan_goal`, `_expected`), `ContextAgent` (`_seed`, `models`, `log`,
  `histories`, `starts`, `current`), `TrueRules` (environment, `tried`), `RandomI0` RNG.
- **Memory/contexts**: all `_results` pairs and context log/indices/current.
- **Search/plan**: `Thinker` (`model`, `budget`, `mode`, `rng`, `plan`, `expected`, `last_nodes`,
  `restarts`, `reused`, `mismatches`), `Searcher` (`root`, `goal`, `paths`, `queue`, `plan`,
  `expanded`, `last_nodes`, `rerooted`); shared model/RNG identity preserved.
- **Plan cache**: `PlanningAgent.plan_memory` and `NeedsState.cache` (`PlanCache` `bits`, entries,
  `nodes`; bound `predict` rebuilt from the restored agent).
- **Needs**: `start`, `bits`, `item`, `turn`, `rng`, `levels`, `failed`, `satisfied`, `alive`,
  `failures`, `refills`, `unknown`, `ticks`.
- **RNG/counters/environment**: all RNG states; `Thinker`/`Searcher`/`ModelAgent` counters and
  `TaskState` index/tasks/actions; `World` rules `(condition, value, target)`; item, goal, age;
  observation schema version.

Writes use a temporary file, `fsync` and `os.replace`; the previous complete file stays as `.prev`.
Loading validates format, version/schema and checksum, then falls back to `.prev` when the latest
is corrupt or truncated (`load_exact` refuses damaged files).

## Sensor feature and migration

`skill_model.py` versions schemas by meaning, not only size: schema 1 is eight legacy world bits `{0, 1}`;
schema 2 keeps those meanings and appends a `sensor` feature with `{0, 1, UNAVAILABLE=-1}` (`UNAVAILABLE`
differs from `0`). `item_schema` validates meaning and `with_sensor` adds the field; operations preserve the
suffix. The known widening bug (clearing `_trees`/`_flips`) still occurs for an unknown 10-field width (shown
in the test); schema 1 -> 2 calls `migrate_sensor`, keeps results/change examples/built trees, learns only the
first eight world bits and carries the sensor unchanged. **Architecture note:** no learning/tree change was
needed; using the sensor as a predictive rule input would be a separate decision.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Value: deterministic evidence that a mid-plan resident round-trips and a sensor field does not erase old ability. Supports save/restore equivalence and schema migration only, not learning performance or `test`. |
| 2-3 | Controls: uninterrupted twin and fresh-process restore compare actions and per-tick state hashes for 10000 ticks; rule change at tick 5000 is after save; checksum/truncation fallback and `load_exact` refusal; old tasks before/after migration and generic widening drop. No hidden rules are inputs; `val` only. |
| 4-7 | No ceiling claim: the test asserts exact equality, not a score. Same agent, env, ticks and RNG states; full-state hashes include models, memory, queues, caches, counters and environment. Held out: `val` worlds, new process. |
| 8-9 | No resident/world decision; cost is JSON inventory and hash cost per tick. Next: adopt the format at the resident loop and decide whether a sensor should be predictive. |

## Results and limits

10000/10000 next ticks match the uninterrupted run in action and full-state SHA-256, including the
rule change; context/needs/plan-cache inventory round-trips with shared RNG/model identity;
corrupt/truncated latest saves are refused by `load_exact` and fall back to `.prev` (no temp files);
migration with an active plan keeps old predictions/actions and old/sensorized tasks solve with `0`
vs `UNAVAILABLE` distinct. Limits: deterministic, no `test`, no long-lived cost or predictive-sensor
claim; architecture choice remains open.

## Research validity (after)
Before points hold on these recorded unit assertions; no `test`, no statistical claim (deterministic).
