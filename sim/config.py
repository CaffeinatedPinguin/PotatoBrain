"""Every number of the stage 1 world. Rules: docs/specs/stage-1-osada.md."""

N_CITIZENS = 12

# (name, is_female) — gender only picks the Polish verb forms in the chronicle.
NAMES = [
    ("Ania", True), ("Bartek", False), ("Celina", True), ("Darek", False),
    ("Ewa", True), ("Franek", False), ("Gosia", True), ("Henryk", False),
    ("Iza", True), ("Janek", False), ("Kasia", True), ("Leon", False),
]

# Brain
LEARNING_RATE = 1.0
INITIAL_WEIGHT_RANGE = 0.3

# Granary and food
INITIAL_GRANARY = 20.0
GRANARY_CAPACITY = 100.0
GRANARY_REFILLED = 5.0  # the chronicle says "food again" only above this, so it does not flicker
FOOD_PER_MEAL = 0.5
EAT_HUNGER_RELIEF = 0.5
WORK_FOOD_PER_HOUR = 1.0
STORM_WORK_FACTOR = 0.5

# Hourly drift and action effects
HUNGER_PER_HOUR = 0.04
WORK_FATIGUE = 0.12
REST_FATIGUE_RELIEF = 0.25
FEAR_DECAY = 0.8
REST_FEAR_DECAY = 0.5

# Weather
STORM_START_CHANCE = 1 / 60
STORM_MIN_HOURS = 3
STORM_MAX_HOURS = 6
LIGHTNING_CHANCE = 0.35
LIGHTNING_FEAR = 0.7

# Satisfaction = 1 - (SAT_HUNGER*hunger + SAT_FATIGUE*fatigue + SAT_FEAR*fear)
SAT_HUNGER = 0.35
SAT_FATIGUE = 0.25
SAT_FEAR = 0.4
WAGE = 0.08

# Chronicle
CHRONICLE_REWARD_THRESHOLD = 0.15

# Exam, in fixed order: (key, label, inputs, action, avoid).
# Inputs are [glod, zmeczenie, strach, burza]; actions are 0 = PRACUJ, 1 = ODPOCZYWAJ, 2 = JEDZ.
# The task scores the chance of `action`, or 1 - that chance when `avoid` is true.
EXAM_TASKS = [
    ("glodny_jedz", "głodny → je", [0.9, 0.1, 0.0, 0.0], 2, False),
    ("zmeczony_odpoczywa", "zmęczony → odpoczywa", [0.1, 0.9, 0.0, 0.0], 1, False),
    ("przestraszony_odpoczywa", "przestraszony w burzy → odpoczywa", [0.2, 0.2, 0.8, 1.0], 1, False),
    ("burza_nie_pracuje", "burza → nie idzie w pole", [0.2, 0.2, 0.0, 1.0], 0, True),
    ("spokojny_pracuje", "nic nie dolega → pracuje", [0.1, 0.1, 0.0, 0.0], 0, False),
]
