# Laboratory

`lab` is a small, deterministic harness for the M1 laboratory. Standard library only.

## Run

```sh
python -m lab.run --agent scripted_memory --delay 5 --split val --episodes 100 --out lab/runs/run.json
```

`--agent` is `random`, `reactive` or `scripted_memory`; `--delay` is the number of distractor ticks
(`>= 0`); `--split` is `train`, `val` or `test`; `--episodes` is `>= 1`. Optional flags are
`--agent-seed`, `--experiment EXP-NNN`, `--commit`, `--dirty yes|no` and `--image`.

`--env` selects `e1` (default cue recall), `e2` (a visible symbol, only the tick-0 action counts)
or `e2b` (a fresh symbol every tick and a hidden credited tick). E2 and E2b allow only `random`
and `reactive`; their `config.env` is `e2` or `e2b`, while E1 keeps `cue_recall`. `--decisions N`
(E2b only, `1..delay+1`) limits the hidden credited tick to `N` ticks that can be rewarded, and
`--first F` (E2b only, `0..delay`) moves that window to start at tick `F`; neither changes the
symbols or observations. They are recorded in `config.decisions` and `config.first` when given.

A `test` run is accepted only with `--experiment EXP-NNN` (exactly this form), a matching
`docs/experiments/EXP-NNN-*.md` entry, known `--commit` and `--image`, and `--dirty no`. A refused
run exits non-zero and writes no output file.

## Environment and agents

`cue_recall(delay, k=4)` builds an episode from `(split, index)`. Its observation is an immutable
tuple of `k + 2` numbers: a `k`-value one-hot symbol, `is_cue` and `is_query`. The cue tick carries
the cue; the next `delay` ticks carry random distractors from a separate stream; the last tick has
an all-zero symbol and `is_query=1`. Only the query action counts, reward 1 when it names the cue.
Cue and distractor streams are derived with SHA-256 from the split and index, never from `hash()`.

An agent implements `reset()`, `act(observation) -> int` and `observe(reward, done)`. It sees only
observations and rewards, never the episode, its seed or the split. The controls are `random` (its
own seeded stream), `reactive` (the current observation only) and `scripted_memory` (stores the
symbol seen with `is_cue`).

`e2b(delay, k=4)` has `delay + 1` ticks, each with a new random symbol from its own stream; the
observation is the one-hot symbol plus `(0, 0)`. A separate seeded stream picks the significant tick
`tau` uniformly from the window `first..first+decisions-1` (or `first..delay` when `decisions` is
`None`), so overriding `tau` changes nothing else. Only the action from tick `tau` counts: reward 1
on the last tick when it names `symbols[tau]`.

## Manifest

The output JSON has exactly these fields: `commit`, `dirty`, `image`, `experiment`, `python`,
`platform`, `cpu_model`, `config` (`env`, `agent`, `delay`, `k`), `split`, `episodes` (`[0, N]`),
`agent_seed`, `accuracy`, `trace_sha256`, `cpu_us_per_act`, `peak_rss_kib`. `trace_sha256` covers
the episode indices, every observation, action and reward; timings and RSS are not hashed.

Notes on the numbers and the boundaries:

- `cpu_us_per_act` includes the cost of the two timer calls around every `act`, so for the trivial
  control agents it is mostly timer overhead, not agent work.
- `peak_rss_kib` is the high-water mark of the whole process, so it is meaningful only for one run
  per process; two in-process runs report the same peak.
- Episodes of different delays share the cue and the distractor prefix by design: the delay only
  adds distractor ticks, it does not re-seed the episode.
- The observation-only boundary is a convention for in-process code, not a sandbox. Nothing stops
  agent code from importing the environment module.

## Tests

```sh
python -m unittest discover -s lab/tests -t .
```
