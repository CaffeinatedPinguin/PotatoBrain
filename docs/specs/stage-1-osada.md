# Stage 1 — Osada

This file owns the rules of stage 1: the world, the villager brain, how a tick runs, what is
recorded and what goes to the chronicle. Every number named here lives in `sim/config.py`.

## Goal

The smallest world where the owner can watch the first "touched fire, so a weight changed"
moment. Anything not needed for that waits for a later stage (`docs/specs/roadmap.md`).

## World

- `N_CITIZENS` villagers in one settlement with three places: the field, the house, the granary.
- One tick is one simulated hour.
- Weather is sun or storm. A storm starts with chance `STORM_START_CHANCE` per sunny hour and
  lasts `STORM_MIN_HOURS` to `STORM_MAX_HOURS`.
- The granary starts with `INITIAL_GRANARY` food, holds at most `GRANARY_CAPACITY` and is shared
  by everyone.

## Villager state

Each value is between 0 and 1.

- `glod` (hunger) grows by `HUNGER_PER_HOUR` every hour.
- `zmeczenie` (fatigue) grows with work and drops with rest.
- `strach` (fear) jumps after a lightning strike and fades every hour by `FEAR_DECAY`, faster at
  home (`REST_FEAR_DECAY`).
- `zadowolenie` (satisfaction) is computed, not stored:
  `1 − (SAT_HUNGER·glod + SAT_FATIGUE·zmeczenie + SAT_FEAR·strach)`.

## Brain

- No hidden layer: 4 inputs → 3 action neurons → softmax.
- Inputs, in order: `glod`, `zmeczenie`, `strach`, `burza` (1 during a storm, else 0).
- Actions, in order: `PRACUJ`, `ODPOCZYWAJ`, `JEDZ`.
- Parameters: `weights[action][input]` (3 × 4) and `biases[action]` (3): 15 numbers.
- Start values are random in `±INITIAL_WEIGHT_RANGE`; biases start at 0.
- The owner writes `forward`, `softmax` and `learn` in `sim/brain.py`; `tests/test_brain.py`
  fixes their contract.

## Actions

| Action | Effect |
|---|---|
| PRACUJ | granary gains `WORK_FOOD_PER_HOUR·(1 − zmeczenie)`, times `STORM_WORK_FACTOR` in a storm; fatigue grows by `WORK_FATIGUE`; in a storm, lightning strikes with chance `LIGHTNING_CHANCE` and adds `LIGHTNING_FEAR` to fear |
| ODPOCZYWAJ | fatigue drops by `REST_FATIGUE_RELIEF`; fear fades with `REST_FEAR_DECAY` |
| JEDZ | if the granary has `FOOD_PER_MEAL`, hunger drops by `EAT_HUNGER_RELIEF` and the food is taken; otherwise nothing happens |

## Tick, per villager

1. Read the inputs and the satisfaction before acting.
2. `probs = softmax(forward(weights, biases, inputs))`; draw the action from `probs`.
3. Apply the action, then the hourly drift (hunger grows, fear fades).
4. Reward = satisfaction after − satisfaction before, plus a wage of `WAGE·(1 − zmeczenie before)`
   when the villager worked. The wage stands for the pay-off of work that the myopic reward would
   otherwise never see.
5. `learn(weights, biases, inputs, probs, action, reward, LEARNING_RATE)`.
6. Record the decision (below).

The world draws weather first, then villagers act in a fixed order. A tick's random generator is
seeded from the run seed and the tick number, so a tick replays the same way.

## Decision record

For every villager and tick: inputs, scores, probabilities, chosen action, reward and its parts
(hunger, fatigue, fear, wage), weights before and after, and the chosen action's probability for
the same inputs before and after learning.

## Chronicle

Events are short Polish sentences that say cause → weight → effect:

- a storm starts or ends;
- lightning strikes a working villager;
- the granary runs empty, or fills again above `GRANARY_REFILLED` (the gap keeps it from flickering);
- a reward or punishment of at least `CHRONICLE_REWARD_THRESHOLD`.

A balance run with a reference brain (40 simulated days) gives about four or five sentences a day.

Each event names the villager and the weight that changed most, so the UI can draw a small brain
next to it.

## Learning curve

Every tick the server stores the mean, over villagers, of the chance to choose `PRACUJ` with the
villager's current state but `burza = 1`. It should fall as villagers learn that work in a storm
hurts: in the balance run it fell from about 35% to 10–15% over 40 simulated days.

## Runtime

- `SIM_HOURS_PER_REAL_HOUR` sets the pace (1 = a real day, 2 = half a day, 3600 = an hour per
  second). The UI can pause, step and change it while running; a restart goes back to the setting.
- The server reloads `sim/brain.py` when the file changes. Until the owner's functions pass a
  quick check, or after they raise during a tick, the world waits and the API reports the error.
- Every tick is stored in `data/potatobrain.sqlite3`, and a restart continues from the last tick.
