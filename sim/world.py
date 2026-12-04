"""Stage 1 world: villagers, weather, granary, one tick per simulated hour.

Rules: docs/specs/stage-1-osada.md. Portable core: only plain classes and lists, and the random
generator is passed in (it only needs `random()`), so the module can move to MicroPython.
The network itself is the owner's code in sim/brain.py; this module only calls it.
"""

from sim import brain, config

GLOD, ZMECZENIE, STRACH, BURZA = 0, 1, 2, 3
PRACUJ, ODPOCZYWAJ, JEDZ = 0, 1, 2

INPUT_LABELS = ["głód", "zmęczenie", "strach", "burza"]
ACTION_LABELS = ["PRACUJ", "ODPOCZYWAJ", "JEDZ"]


def clamp(x):
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def satisfaction(glod, zmeczenie, strach):
    return 1.0 - (config.SAT_HUNGER * glod + config.SAT_FATIGUE * zmeczenie + config.SAT_FEAR * strach)


def sample(probs, rng):
    """Draw an action index according to probs."""
    r = rng.random()
    total = 0.0
    for i in range(len(probs)):
        total += probs[i]
        if r < total:
            return i
    return len(probs) - 1


def copy_matrix(rows):
    return [list(row) for row in rows]


def percent(p):
    return str(int(round(p * 100))) + "%"


class Citizen:
    def __init__(self, cid, name, female, weights, biases, glod, zmeczenie, strach):
        self.id = cid
        self.name = name
        self.female = female
        self.weights = weights
        self.biases = biases
        self.glod = glod
        self.zmeczenie = zmeczenie
        self.strach = strach

    def inputs(self, storm):
        return [self.glod, self.zmeczenie, self.strach, 1.0 if storm else 0.0]

    def satisfaction(self):
        return satisfaction(self.glod, self.zmeczenie, self.strach)

    def verb(self, male_form, female_form):
        return female_form if self.female else male_form

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "female": self.female,
            "weights": copy_matrix(self.weights), "biases": list(self.biases),
            "glod": self.glod, "zmeczenie": self.zmeczenie, "strach": self.strach,
        }

    @staticmethod
    def from_dict(d):
        return Citizen(d["id"], d["name"], d["female"], copy_matrix(d["weights"]), list(d["biases"]),
                       d["glod"], d["zmeczenie"], d["strach"])


class World:
    def __init__(self, tick, granary, storm_hours_left, citizens, last_decisions=None, granary_empty=False):
        self.tick = tick
        self.granary = granary
        self.storm_hours_left = storm_hours_left
        self.citizens = citizens
        self.last_decisions = last_decisions or []
        self.granary_empty = granary_empty

    @staticmethod
    def new(rng):
        r = config.INITIAL_WEIGHT_RANGE
        citizens = []
        for cid in range(config.N_CITIZENS):
            name, female = config.NAMES[cid % len(config.NAMES)]
            weights = [[(rng.random() * 2 - 1) * r for _ in INPUT_LABELS] for _ in ACTION_LABELS]
            biases = [0.0 for _ in ACTION_LABELS]
            citizens.append(Citizen(cid, name, female, weights, biases,
                                    0.2 + rng.random() * 0.3, rng.random() * 0.3, 0.0))
        return World(0, config.INITIAL_GRANARY, 0, citizens)

    def storm(self):
        return self.storm_hours_left > 0

    def to_dict(self):
        return {
            "tick": self.tick, "granary": self.granary, "storm_hours_left": self.storm_hours_left,
            "granary_empty": self.granary_empty,
            "citizens": [c.to_dict() for c in self.citizens],
            "last_decisions": self.last_decisions,
        }

    @staticmethod
    def from_dict(d):
        return World(d["tick"], d["granary"], d["storm_hours_left"],
                     [Citizen.from_dict(c) for c in d["citizens"]], d.get("last_decisions", []),
                     d.get("granary_empty", False))

    def step(self, rng):
        """Advance one simulated hour. Returns {"events": [...], "metrics": {...}}."""
        self.tick += 1
        events = []

        if self.storm_hours_left == 0 and rng.random() < config.STORM_START_CHANCE:
            span = config.STORM_MAX_HOURS - config.STORM_MIN_HOURS + 1
            self.storm_hours_left = config.STORM_MIN_HOURS + int(rng.random() * span)
            events.append(self.event("burza_start", None,
                                     "⛈️ Nadciąga burza. Potrwa " + str(self.storm_hours_left) + " h."))
        storm = self.storm()

        decisions = []
        for c in self.citizens:
            decision, event = self.live_hour(c, storm, rng)
            decisions.append(decision)
            if event is not None:
                events.append(event)
        self.last_decisions = decisions

        if not self.granary_empty and self.granary < config.FOOD_PER_MEAL:
            self.granary_empty = True
            events.append(self.event("spichlerz_pusty", None, "🍞 Spichlerz jest pusty. Kto zechce jeść, nic nie dostanie."))
        elif self.granary_empty and self.granary >= config.GRANARY_REFILLED:
            self.granary_empty = False
            events.append(self.event("spichlerz_pelny", None, "🌾 W spichlerzu znów jest zboże."))

        if storm:
            self.storm_hours_left -= 1
            if self.storm_hours_left == 0:
                events.append(self.event("burza_koniec", None, "☀️ Burza minęła."))

        return {"events": events, "metrics": self.metrics(decisions)}

    def live_hour(self, c, storm, rng):
        inputs = c.inputs(storm)
        before = (c.glod, c.zmeczenie, c.strach)
        sat_before = c.satisfaction()

        scores = brain.forward(c.weights, c.biases, inputs)
        probs = brain.softmax(scores)
        action = sample(probs, rng)

        wage, outcome = self.act(c, action, storm, rng)
        self.drift(c, action)

        parts = {
            "glod": -config.SAT_HUNGER * (c.glod - before[GLOD]),
            "zmeczenie": -config.SAT_FATIGUE * (c.zmeczenie - before[ZMECZENIE]),
            "strach": -config.SAT_FEAR * (c.strach - before[STRACH]),
            "zaplata": wage,
        }
        reward = c.satisfaction() - sat_before + wage

        weights_before, biases_before = copy_matrix(c.weights), list(c.biases)
        brain.learn(c.weights, c.biases, inputs, probs, action, reward, config.LEARNING_RATE)
        p_after = brain.softmax(brain.forward(c.weights, c.biases, inputs))[action]

        decision = {
            "citizen": c.id, "inputs": inputs, "scores": list(scores), "probs": list(probs),
            "action": action, "outcome": outcome, "reward": reward, "parts": parts,
            "weights_before": weights_before, "biases_before": biases_before,
            "weights_after": copy_matrix(c.weights), "biases_after": list(c.biases),
            "p_before": probs[action], "p_after": p_after,
            "top_change": biggest_change(weights_before, c.weights),
        }
        return decision, self.chronicle(c, decision)

    def act(self, c, action, storm, rng):
        """Apply the action's effect. Returns (wage, outcome)."""
        if action == PRACUJ:
            tiredness = c.zmeczenie
            factor = config.STORM_WORK_FACTOR if storm else 1.0
            produced = config.WORK_FOOD_PER_HOUR * (1.0 - tiredness) * factor
            self.granary = min(config.GRANARY_CAPACITY, self.granary + produced)
            c.zmeczenie = clamp(c.zmeczenie + config.WORK_FATIGUE)
            outcome = "praca"
            if storm and rng.random() < config.LIGHTNING_CHANCE:
                c.strach = clamp(c.strach + config.LIGHTNING_FEAR)
                outcome = "piorun"
            return config.WAGE * (1.0 - tiredness), outcome
        if action == ODPOCZYWAJ:
            c.zmeczenie = clamp(c.zmeczenie - config.REST_FATIGUE_RELIEF)
            return 0.0, "odpoczynek"
        if self.granary >= config.FOOD_PER_MEAL:
            self.granary -= config.FOOD_PER_MEAL
            c.glod = clamp(c.glod - config.EAT_HUNGER_RELIEF)
            return 0.0, "posilek"
        return 0.0, "pusty_spichlerz"

    def drift(self, c, action):
        c.glod = clamp(c.glod + config.HUNGER_PER_HOUR)
        decay = config.REST_FEAR_DECAY if action == ODPOCZYWAJ else config.FEAR_DECAY
        c.strach = clamp(c.strach * decay)

    def metrics(self, decisions):
        n = len(self.citizens)
        p_work_storm = 0.0
        for c in self.citizens:
            p_work_storm += brain.softmax(brain.forward(c.weights, c.biases, c.inputs(True)))[PRACUJ]
        actions = [0, 0, 0]
        reward_sum = 0.0
        for d in decisions:
            actions[d["action"]] += 1
            reward_sum += d["reward"]
        return {
            "tick": self.tick,
            "p_work_storm": p_work_storm / n,
            "avg_satisfaction": sum(c.satisfaction() for c in self.citizens) / n,
            "avg_reward": reward_sum / n,
            "granary": self.granary,
            "storm": self.storm(),
            "actions": actions,
        }

    def event(self, kind, citizen, text, decision=None):
        return {
            "tick": self.tick, "kind": kind, "citizen": citizen, "text": text,
            "reward": decision["reward"] if decision else None,
            "change": decision["top_change"] if decision else None,
        }

    def chronicle(self, c, d):
        """One Polish sentence, cause -> weight -> effect, for notable decisions only."""
        r = d["reward"]
        effect = weight_sentence(d) + " " + chance_sentence(d)
        if d["outcome"] == "piorun":
            text = (c.name + " " + c.verb("pracował", "pracowała") + " w burzy i "
                    + c.verb("trafił go", "trafił ją") + " piorun ⚡. Kara " + signed(r) + " → " + effect)
            return self.event("piorun", c.id, text, d)
        if abs(r) >= config.CHRONICLE_REWARD_THRESHOLD:
            text = (c.name + " " + action_verb(c, d["action"]) + ", " + cause_sentence(c, d["parts"]) + ". "
                    + reward_word(r) + " " + signed(r) + " → " + effect)
            return self.event("nagroda" if r > 0 else "kara", c.id, text, d)
        return None


def biggest_change(before, after):
    """[action, input, before, after] of the weight that moved most, or None."""
    best = None
    best_delta = 0.0
    for a in range(len(before)):
        for i in range(len(before[a])):
            delta = abs(after[a][i] - before[a][i])
            if delta > best_delta:
                best_delta = delta
                best = [a, i, before[a][i], after[a][i]]
    return best


def signed(x):
    return "{:+.2f}".format(x)


def reward_word(r):
    return "Nagroda" if r > 0 else "Kara"


def action_verb(c, action):
    if action == PRACUJ:
        return c.verb("pracował", "pracowała")
    if action == ODPOCZYWAJ:
        return c.verb("odpoczywał", "odpoczywała")
    return c.verb("zjadł", "zjadła")


def cause_sentence(c, parts):
    name = "glod"
    for key in parts:
        if abs(parts[key]) > abs(parts[name]):
            name = key
    up = parts[name] > 0
    if name == "zaplata":
        return c.verb("dostał", "dostała") + " zapłatę za pracę"
    if name == "glod":
        return "głód spadł" if up else "głód wzrósł"
    if name == "zmeczenie":
        return "zmęczenie spadło" if up else "zmęczenie wzrosło"
    return "strach opadł" if up else "strach wzrósł"


def weight_sentence(d):
    change = d["top_change"]
    if change is None:
        return "wagi bez zmian."
    a, i, before, after = change
    return ("waga " + INPUT_LABELS[i] + "→" + ACTION_LABELS[a] + " "
            + "{:.2f}".format(before) + " → " + "{:.2f}".format(after) + ".")


def chance_sentence(d):
    return ("Szansa na " + ACTION_LABELS[d["action"]] + " w tej sytuacji: "
            + percent(d["p_before"]) + " → " + percent(d["p_after"]) + ".")
