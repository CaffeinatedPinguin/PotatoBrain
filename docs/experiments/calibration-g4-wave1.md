# G-4 calibration, wave 1: capacity (plan written before the run)

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

`val` screening, not an experiment entry; its numbers are never cited as results. Rules:
[limit experiments](../specs/limit-experiments.md).

- **New knowledge:** how many key-value pairs a GRU 64 holds within the standard budget, where it fails, and whether
  explicit memory changes that boundary, the learning speed or the cost. Nothing measured so far has shown any failure.
- **Worth the cost:** a few dozen short trainings; stops early if the cost pilot says otherwise.

## Fixed before the run
- Axis: pairs. First pass 1, 4, 16, 32 (the key alphabet is 32); then 2, 8 around the drop. Delay 5 (+0..8), no
  overwrites, jitter 8.
- Architectures: GRU 64; GRU 64 + slots written by a given rule; GRU 64 + slots with a learned write gate.
- Budget: 4000 updates, batch 64, lr 0.01, 3 model seeds, `val` 1000 episodes. ×4 budget only on the first rung
  past D80 and on D50.
- Threshold: normalized `(accuracy - 0.25) / 0.75`; D80 and D50 as in the plan.
- Cost limit: the whole first pass at most 3 hours of wall time with up to 6 runs in parallel. A pilot (GRU 64 and
  gated slots at 1 and 32 pairs, 200 updates, one process) comes first.

## Research validity (before)
- Claim: where each architecture drops on this axis within this budget. Not a limit of the architecture in principle.
- Shortcuts: one kept pair already gives about `1/pairs`; the shortcut table is stored with every run.
- Controls: random, reactive, latch, 4-slot memory, full store.
- Built-in advantage: slots with a given rule and lookup by key solve the task almost by construction, so they bound
  cost and learning speed, not ability. Only the learned gate says something about learning what to store.
- Fairness: same episodes and updates; one learning rate for all, no tuning yet, so a gap may be a tuning gap.
- Difficulty: if GRU 64 is still at the ceiling at 32 pairs, extend qualitatively (overwrites, more keys), do not
  repeat the same range.
- Residents: episodes with a state reset and offline BPTT; nothing about lifelong learning.

## Outcome (val screening, 3 seeds, normalized medians; not citable results)

| pairs | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| GRU 64, 4000 updates | 1.00 | 0.92 | 0.63 | 0.29 | 0.27 | 0.10 |
| GRU 64, 16000 updates | - | - | 0.98 | 0.94 | 0.62 (0.50-0.87) | 0.26 (0.17-0.39) |
| slot memories (rule and learned gate), 4000 | 1.00 | - | 1.00 | - | 1.00 | 1.00 |

16 and 32 pairs at 16000 were added after seeing wave 2. The 32-pair follow-up was chosen after those results
(lowest rung with all seeds below 0.8). That choice is exploratory and post hoc, not a pre-registration: the
pre-run record did not contain the rule, and it uses "all seeds" rather than the median-based D80/D50 in
[limit experiments](../specs/limit-experiments.md). Curves were still rising, so this is not a capacity limit.
About 19-20 minutes per seed at 32 pairs in the wave-1 record; that record does not say whether this is CPU or
wall time and has no manifest here, so it is not compared with the wave-3 `cpu_s` values. No checkpoints were saved.

## Follow-up at 32 pairs (exploratory; approved by the owner; run 2026-12-13)

Same 3 seeds and `val` episodes; save weights.
1. GRU 128, 16000 updates: size.
2. GRU 64 with a curriculum 4 -> 8 -> 16 -> 32 pairs, same total updates: training method.
3. GRU 64 with a 16-slot content-addressed memory: bounded memory that must evict.
A larger budget was not run: it would exceed the limit named in the plan, and the three variants at 16000 do not
answer whether GRU 64 learns 32 pairs with more updates. That remains an open question about the budget axis, not
a capacity result.
The plan also named a 30-minute CPU stop and a cost pilot first. No recorded owner decision defines that stop, and
no pilot result or cost estimate is recorded; no acceptance of this deviation is recorded either. The follow-up is
therefore a screening outside the protocol, not a compliant matrix.

### Outcome (val screening, seeds 0 / 1 / 2, normalized; not citable)

| variant, 16000 updates | seed 0 | seed 1 | seed 2 | state per resident |
|---|---|---|---|---|
| GRU 128 | 0.18 | 0.02 | 0.12 | 512 B |
| GRU 64, curriculum 4-8-16-32 | 0.63 | 0.65 | 0.31 | 256 B |
| GRU 64 + 16 slots | 0.54 | 0.55 | 0.60 | 576 B |

Raw accuracies in the same seed order: GRU 128 0.384/0.265/0.338, curriculum 0.725/0.737/0.484,
16 slots 0.655/0.665/0.698.

- In the 1000 `val` episodes the 16-slot read was non-zero in 53% (0.527 in the archived slot manifests).
  With 32 distinct writes and 16 rows the expected share is 0.5 (16 of 32), so this is a sample frequency,
  not a structural constant; the measure is observation-only and does not depend on the trained weights.
- The curriculum was above GRU 128 in all three seeds (0.63/0.65/0.31 against 0.18/0.02/0.12), but one
  curriculum seed (0.31) lies inside the wave-1 GRU 64 range (0.17-0.39). This is a 3-seed `val` screening at
  one rung; it does not show that the method matters more than size. GRU 128 was below the wave-1 GRU 64
  median (0.26), which is a budget observation, not a size boundary.
- The archived manifests contain the usual shortcut controls but not the 16-slot `slot_store` control, which
  was added after the run. The report therefore does not claim that "two seeds score above what slots alone
  explain": no per-seed control or interval exists for that comparison.
- Manifest `cpu_s` (process CPU, 16000 updates) for seeds 0/1/2: GRU 128 986.57/991.11/954.13 s, curriculum
  491.25/489.93/509.78 s, 16 slots 868.57/863.91/803.54 s. They came from six parallel runs and are observations,
  not a benchmark. The run script starts 200-update smoke runs of the three variants (seed 0, one process),
  but this is not the performance pilot required by [limit experiments](../specs/limit-experiments.md): no
  pilot result or cost estimate is recorded, and the runner enforces no CPU limit (only `--updates`).
- Reproducibility: the manifests name commit `9e3999e` (full `9e3999ebf57a2d319e7dd1600cdc9104b8ab2004`,
  `wip g4c r1`, clean tree), which is not an ancestor of this branch, and image
  `sha256:7456fccabe0c43e7effcb0d7ed6f3c19a6673848711a60145fb4389fde597b09`. Common config: 32 pairs, delay 5,
  overwrites 0, 16000 updates, batch 64, lr 0.01, eval every 500, 1000 `val` episodes, 1 thread, `val` only;
  hidden 128 for GRU 128, curriculum 4,8,16,32 for GRU 64, 16 slots for the bounded variant; data start
  0/10000000/20000000 for seeds 0/1/2. The manifest does not record the task's jitter and spread (code
  defaults), a remaining reproducibility gap. The archive's `g4w3.sh` ran, for each seed:
  `python -m training.ladder_run --pairs 32 --delay 5 --eval-every 500 --commit 9e3999e --dirty no
  --image <image> --updates 16000 --seed N --out training/runs/g4-wave3/<name> --arch ...`,
  where `...` is `gru --hidden 128`, `gru --curriculum 4,8,16,32` or `slots-bounded --slots 16`.
- `state_bytes` in the archived manifests is 576 B for the slot variant (the older code counted a 4-byte key
  plus 4 values and no write age). Current code counts the int64 age and reports 768 B; the table keeps the
  archived 576 B. A global clock is not part of the state: a row's age is stored and a new age is max+1.
- CLI: for `slots-rule` and `slots-gate`, `--slots` is unused and must now be omitted or 32; manifests record
  `"slots": null`, and older commands with another value exit with an error.
- [Manifests, weights and the run script](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/g4/wave3-20261213.tar.xz). The training path is unchanged
  between the archived commit and this branch; the later changes are `state_bytes`, the added control, CLI
  validation and write recovery.
- Known limits of the tooling: some save-failure tests are weak.
- G-3 and G-4 stay open: their other criteria are not met.

## Research validity (after): follow-up at 32 pairs

0. **Information value.** One screening of size, training method and bounded memory at one rung was worth its
   cost; no official matrix follows, because this range does not separate the variants. It does not locate
   a capacity limit, and the slot variant's high score follows from its construction (cost and learning speed).
1. **Claim and limits.** With 16000 updates at 32 pairs the curriculum reached 0.63/0.65/0.31 normalized per
   seed, GRU 128 0.18/0.02/0.12 and 16 slots 0.54/0.55/0.60. This supports only a 3-seed `val` screening on
   this task and budget. It is not a test result and says nothing about other rungs, budgets or task families.
   The 0.31 curriculum seed lies inside the wave-1 GRU 64 range (0.17-0.39), so the spread does not separate
   the method from seed noise.
2. **Shortcuts and leakage.** The query key is uniform over all 32 shown keys, never only the overwritten ones;
   agents receive observations only; the runner refuses `test` and the script passes `val` only. The slot
   architectures still solve lookup almost by construction, so their score bounds cost and learning speed,
   not the ability to learn what to store.
3. **Controls.** Every archived manifest records the shortcut controls: random 0.256, reactive 0.273, latch
   0.303, 4-slot 0.373 and full store 1.0 raw accuracy. The 16-slot `slot_store` control was added after the
   archive and is absent from it; current code gives 0.656 raw on the same `val` batch, and the regression test
   in `training/tests/test_ladder.py` rebuilds and checks that value.
4. **Discriminating difficulty.** 32 pairs is above the wave-1 GRU 64 drop, but no variant is at the ceiling
   or the floor: the per-seed spread is 0.02-0.65. The rung therefore separates the variants only weakly.
5. **Fair comparison.** All variants use the same task, seeds, updates, batch, learning rate and `val` episodes,
   with no per-architecture tuning. Parameters and state differ: GRU 128 65028 parameters and 512 B,
   curriculum GRU 64 20228 and 256 B, 16 slots 576 B archived (768 B in current code).
6. **Generalization.** Only new model seeds are held out. The task family, parameters and 32-pair rung are the
   same; nothing here tests new task families or other overwrite and delay settings.
7. **Outcomes and uncertainty.** The table gives per-seed points and the manifests hold curves every 500
   updates; no confidence intervals, failures or timeouts are recorded. Three model seeds are not episode
   seeds, and the per-seed spread (0.31 to 0.65 for the curriculum) is the only uncertainty shown.
8. **Lifelong residents and cost.** Episodes reset state and train offline with BPTT; this says nothing about
   continual learning. CPU times came from six parallel runs; the manifest `cpu_s` values are listed above and
   are not a benchmark. No performance pilot or cost estimate was written.
9. **Next experiment.** The smallest discriminating test is a fresh recorded `val` run with at least 10 seeds
   and the 16-slot control in the manifest; stop without a registered `test` if the range still does not
   separate the variants.
