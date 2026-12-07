# 0007 — Train offline in CPU PyTorch, infer in NumPy

- Status: accepted
- Date: 2026-12-07
- Evidence: [LAB-002](../results/lab-002-ryzen.md), [LAB-003](../results/lab-003-training.md)

## Context
The GRU needs offline training and a lightweight inference path. LAB-002: NumPy inference is faster
than PyTorch for 1–20 agents and uses far less memory. LAB-003: the hand-written NumPy trainer also does
about 1.5 times more updates per second than PyTorch and uses about 5 times less memory. PyTorch still
reaches the E1 target at delay 20 in 4–8 s of update time.

## Decision
- Offline training: CPU PyTorch, one thread by default, in `training/` and the `train` image.
- Inference: NumPy FP32, one thread, in `runtime/`; it never imports PyTorch.
- The only artifact crossing the boundary is the `ala-gru` v1 checkpoint. Every trained checkpoint
  passes `training.parity` (outputs and hidden state, tolerance 1e-4) before use.
- The NumPy trainer stays as a frozen test reference for gradients. It gets no new losses or layers.
- No GPU for now. Revisit when a registered experiment is limited by training time.

Speed does not justify this choice: on this task it favours NumPy. The reason is maintenance, which is
a judgement and was not measured: LAB-004 and later add a probe head, RL losses and learned memory
writes, and each would need hand-derived gradients in NumPy.

## Alternatives
- NumPy for training and inference: faster and lighter here, one dependency less; every new loss or
  layer is hand-written and checked by us.
- PyTorch for both: one implementation; slower inference at the expected agent counts and about 230 MiB
  more memory.
- GPU training: nothing measured calls for it.

## Consequences
- Two implementations of the forward pass, guarded by parity tests; the largest difference seen on
  trained weights was 7.8e-5, close to the 1e-4 tolerance.
- `runtime/` reuses the GRU step in `bench/gru.py`; move it into `runtime/` when an engine appears.
- Provisional: shared or individual weights, optimizer-state checkpoints, GPU, Wyse.
- Not covered: learning inside the simulation. If agents must learn online in the engine, that needs its
  own decision, because this one keeps PyTorch out of the runtime.
