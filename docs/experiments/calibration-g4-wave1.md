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
