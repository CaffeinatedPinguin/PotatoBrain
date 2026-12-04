"""Stage 1 intelligence exam: it only measures a brain, never trains it.

Rules: docs/specs/stage-1-osada.md. Portable core: only sim modules, plain lists and numbers.
Every task returns a percentage (0..100): the chance of the wanted action, or 1 - that chance
when the task says "avoid". No random generator is used and nothing is written back.
"""

from sim import brain, config


def tasks():
    """The five tasks as they go to the API: key, Polish label, inputs, action, avoid."""
    return [{"key": key, "label": label, "inputs": list(inputs), "action": action, "avoid": avoid}
            for key, label, inputs, action, avoid in config.EXAM_TASKS]


def chance(probs, action, avoid):
    p = probs[action]
    return (1.0 - p if avoid else p) * 100.0


def task_scores(weights, biases):
    """One brain, five task scores in EXAM_TASKS order."""
    scores = []
    for _, _, inputs, action, avoid in config.EXAM_TASKS:
        probs = brain.softmax(brain.forward(weights, biases, inputs))
        scores.append(chance(probs, action, avoid))
    return scores


def mean(values):
    return sum(values) / len(values) if values else 0.0


def baseline():
    """The same exam for a random brain: equal chances 1/3 (40.0, but computed, not written)."""
    probs = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    return mean([chance(probs, action, avoid) for _, _, _, action, avoid in config.EXAM_TASKS])


def citizen(c):
    scores = task_scores(c.weights, c.biases)
    return {"id": c.id, "score": mean(scores), "tasks": scores}


def sample(tick, citizens):
    """One exam sample for the whole settlement at `tick`."""
    people = [citizen(c) for c in citizens]
    tasks_mean = [mean([p["tasks"][i] for p in people]) for i in range(len(config.EXAM_TASKS))]
    return {"tick": tick, "score": mean([p["score"] for p in people]),
            "tasks": tasks_mean, "citizens": people}
