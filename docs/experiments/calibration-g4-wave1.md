# G-4 calibration, wave 1: capacity (plan written before the run)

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

16 and 32 pairs at 16000 were added after seeing wave 2. Chosen rung for a follow-up, by the rule written before the
numbers were seen (lowest rung with all seeds below 0.8 at 16000): **32 pairs**. Curves were still rising, so this is
not a capacity limit. About 19-20 CPU-minutes per seed at 32 pairs. No checkpoints were saved.

## Follow-up at 32 pairs (approved by the owner; run 2026-12-13)

Same 3 seeds and `val` episodes, within the 30 CPU-minute default; cost pilot first; save weights.
1. GRU 128, 16000 updates (stop at 30 CPU-minutes): size.
2. GRU 64 with a curriculum 4 -> 8 -> 16 -> 32 pairs, same total updates: training method.
3. GRU 64 with a 16-slot content-addressed memory: bounded memory that must evict.
A larger budget is not proposed: it exceeds the default and answers no question that these three do not.

### Outcome (val screening, seeds 0 / 1 / 2, normalized; not citable)

| variant, 16000 updates | seed 0 | seed 1 | seed 2 | state per resident |
|---|---|---|---|---|
| GRU 128 | 0.18 | 0.02 | 0.12 | 512 B |
| GRU 64, curriculum 4-8-16-32 | 0.63 | 0.65 | 0.31 | 256 B |
| GRU 64 + 16 slots | 0.54 | 0.55 | 0.60 | 768 B |

- The curriculum beats the bigger GRU in all three seeds; one curriculum seed lags. Training method matters more here
  than size. GRU 128 is below GRU 64 from wave 1 (0.26 median), so more size did not help within this budget.
- The 16-slot variant keeps the key in memory for 53% of questions; two seeds score above what slots alone explain,
  so the GRU state also carries something. How much each part gives is not measured.
- CPU times were measured with 6 runs in parallel and are not compared. GRU 128 used about 16.5 CPU-minutes per seed.
- [Manifests, weights and the run script](../results/g4/wave3-20261213.tar.xz). They were produced by the code before
  the last save and `state_bytes` fixes; training is unchanged, but the manifests report 576 B for the slot variant.
- Known limits of the tooling: `state_bytes` omits the slot clock; some save-failure tests are weak.
- G-3 and G-4 stay open: their other criteria are not met.
