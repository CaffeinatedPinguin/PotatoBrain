"""Thin read-only trace adapters around existing I0 and E3a/grid lab code.

Proxies forward every call and write to an external ``TraceWriter``; environments and agents are
never edited. Evaluator truth is only a ``view='evaluator'`` snapshot.
"""
from __future__ import annotations
from . import grid

def _record_prediction(trace, item, op, prediction):
    data = {"item": list(item), "op": op}
    if prediction is None:
        trace.writer.event("unavailable", trace.tick, dict(data, what="prediction"))
    else:
        trace.writer.event("prediction", trace.tick, dict(data, prediction=list(prediction)))

class TracedModel:
    """Read-only model proxy; records predictions made inside I0 planning."""
    def __init__(self, model, trace): self.model, self._trace = model, trace
    def predict(self, item, op):
        prediction = self.model.predict(item, op)
        _record_prediction(self._trace, item, op, prediction)
        return prediction
    def __getattr__(self, name): return getattr(self.model, name)

class I0Trace:
    """Shared writer/tick for wrapping an I0 model and agent without editing skill_i0."""
    def __init__(self, writer): self.writer, self.tick = writer, 0
    def wrap_model(self, model): return TracedModel(model, self)
    def wrap_agent(self, agent): return TracedI0(agent, self)

class TracedI0:
    """Read-only proxy for an I0 agent (``skill_i0.I0Agent`` or ``RandomI0``)."""
    def __init__(self, agent, trace):
        self.agent, self._trace = agent, trace
        self._decided, self._awaiting = False, None
    def start_task(self): return self.agent.start_task()
    def decide(self, item, goal):
        if self._decided: self._trace.tick += 1
        self._decided = True
        op = self.agent.decide(item, goal)
        data, tick = {"item": list(item), "goal": list(goal)}, self._trace.tick
        if op is None:
            self._awaiting = None
            self._trace.writer.event("unavailable", tick, dict(data, what="action"))
        else:
            self._awaiting = (item, op)
            self._trace.writer.event("action", tick,
                dict(data, action=int(op), proposed=int(op), forced=False))
        return op
    def observe(self, item, op, result):
        kind = "outcome" if self._awaiting == (item, op) else "observed"
        self._trace.writer.event(kind, self._trace.tick,
                                 {"item": list(item), "op": op, "result": list(result)})
        self._awaiting, self._decided = None, False
        self._trace.tick += 1
        return self.agent.observe(item, op, result)
    def predict(self, item, op):
        prediction = self.agent.predict(item, op)
        if not isinstance(getattr(self.agent, "model", None), TracedModel):
            _record_prediction(self._trace, item, op, prediction)
        return prediction
    def __getattr__(self, name): return getattr(self.agent, name)

class GridTrace:
    """Shared writer/tick for wrapping an E3 environment, agent and session."""
    def __init__(self, writer): self.writer, self.tick, self.observation_ref = writer, 0, None
    def wrap_environment(self, environment): return TracedEnvironment(environment, self)
    def wrap_agent(self, agent): return TracedGridAgent(agent, self)

class TracedEnvironment:
    def __init__(self, environment, trace): self.environment, self._trace = environment, trace
    def episode(self, split, index):
        episode = self.environment.episode(split, index)
        trace_e3_episode(episode, self._trace.writer, index, tick=self._trace.tick)
        return TracedEpisode(episode, self._trace)
    def __getattr__(self, name): return getattr(self.environment, name)

class TracedEpisode:
    def __init__(self, episode, trace): self.episode, self._trace = episode, trace
    def begin(self): return TracedSession(self.episode.begin(), self.episode, self._trace)
    def __getattr__(self, name): return getattr(self.episode, name)

class TracedSession:
    """Records the action actually executed by the session (forced tour included)."""
    def __init__(self, session, episode, trace):
        self.session, self.episode, self._trace = session, episode, trace
    def observation(self): return self.session.observation()
    @property
    def forced(self): return self.session.forced
    def step(self, action):
        trace, forced = self._trace, self.session.forced
        executed = self.episode.tour[self.session._index] if forced else action
        seq = trace.writer.event("action", trace.tick,
            {"action": int(executed), "proposed": int(action), "forced": bool(forced)},
            ref=trace.observation_ref)
        reward, done = self.session.step(action)
        trace.writer.event("outcome", trace.tick, {"reward": int(reward), "done": bool(done)}, ref=seq)
        trace.tick += 1
        return reward, done
    def __getattr__(self, name): return getattr(self.session, name)

class TracedGridAgent:
    """Read-only proxy for an E3 agent implementing reset/act/observe."""
    def __init__(self, agent, trace): self.agent, self._trace = agent, trace
    def reset(self): return self.agent.reset()
    def act(self, observation):
        trace, writer = self._trace, self._trace.writer
        seq = writer.event("observed", trace.tick, {"observation": list(observation)})
        trace.observation_ref = seq
        shaped = len(observation) == grid.VIEW_SIZE + 3
        bumped = shaped and observation[grid.BUMPED]
        before = [] if bumped else list(getattr(self.agent, "_plan", None) or [])
        action = self.agent.act(observation)
        after = list(getattr(self.agent, "_plan", None) or [])
        query = shaped and observation[grid.QUERY]
        if before: plan = before
        elif after: plan = [action] + after
        elif query and getattr(self.agent, "_target", None) is not None: plan = [action]
        else: plan = ()
        if plan: writer.event("hypothesis", trace.tick, {"plan": [int(x) for x in plan]}, ref=seq)
        return action
    def observe(self, reward, done): return self.agent.observe(reward, done)
    def __getattr__(self, name): return getattr(self.agent, name)

def wrap_grid(environment, agent, writer):
    trace = GridTrace(writer)
    return trace.wrap_environment(environment), trace.wrap_agent(agent)

class E5aTrace:
    """Shared writer/tick for wrapping an E5a environment and agent (resident events only)."""
    def __init__(self, writer): self.writer, self.tick, self.observation_ref = writer, 0, None
    def wrap_environment(self, environment): return TracedE5aEnvironment(environment, self)
    def wrap_agent(self, agent): return TracedGridAgent(agent, self)

class TracedE5aEnvironment:
    def __init__(self, environment, trace): self.environment, self._trace = environment, trace
    def episode(self, split, index):
        return TracedE5aEpisode(self.environment.episode(split, index), self._trace)
    def __getattr__(self, name): return getattr(self.environment, name)

class TracedE5aEpisode:
    def __init__(self, episode, trace): self.episode, self._trace = episode, trace
    def begin(self): return TracedE5aSession(self.episode.begin(), self._trace)
    def __getattr__(self, name): return getattr(self.episode, name)

class TracedE5aSession:
    """Records the action executed by the E5a session (forced prologue override included)."""
    def __init__(self, session, trace): self.session, self._trace = session, trace
    def observation(self): return self.session.observation()
    @property
    def forced(self): return self.session.forced
    def step(self, action):
        trace, forced = self._trace, self.session.forced
        executed = (self.session._episode.prologue[self.session._index]
                    if forced else action)
        seq = trace.writer.event("action", trace.tick,
            {"action": int(executed), "proposed": int(action), "forced": bool(forced)},
            ref=trace.observation_ref)
        reward, done = self.session.step(action)
        trace.writer.event("outcome", trace.tick,
                           {"reward": int(reward), "done": bool(done)}, ref=seq)
        trace.tick += 1
        return reward, done
    def __getattr__(self, name): return getattr(self.session, name)

def write_e5a_trace(path, *, size=9, split="val", index=0, episodes=1,
                    agent="feature_planner", seed=0):
    """Run real E5a episodes through E5aTrace and write their resident trace JSONL."""
    from pathlib import Path
    from . import e5a, e5a_eval, trace
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    if agent not in e5a_eval.AGENT_FACTORIES:
        raise ValueError(f"unknown E5a agent: {agent!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        writer = trace.TraceWriter(stream, f"e5a-{agent}-{seed}", f"e5a:{size}:{split}",
                                   f"{agent}-{seed}", clock=None, model=f"{agent}-v1")
        tracer = E5aTrace(writer)
        environment = tracer.wrap_environment(e5a.E5a(size))
        wrapped = tracer.wrap_agent(e5a_eval.AGENT_FACTORIES[agent](seed))
        return e5a_eval.evaluate(environment, wrapped, split, episodes)

def write_i0_long_trace(path, *, split="val", index=0, seed=0, learn=32,
                        task_counts=(120, 120, 160)):
    """Run one real I0 resident across learn/tasks, rule change B and return A2."""
    from pathlib import Path
    from . import skill, skill_context, skill_i0, skill_tasks, skill_transfer, trace
    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")
    a_count, b_count, a2_count = task_counts
    env_a = skill.world(split, index)
    env_b = skill_transfer.target_world(split, index, skill_i0.CHANGED)
    streams = skill_context._streams(split, index, learn, 3)
    all_a = skill_tasks.tasks(split, index, skill_i0.DEPTH, a_count + a2_count, env=env_a)
    a_tasks, a2_tasks = all_a[:a_count], all_a[a_count:a_count + a2_count]
    b_tasks = skill_tasks.tasks(split, index, skill_i0.DEPTH, b_count, env=env_b)
    rev_a, rev_b = skill_i0._reverse(env_a), skill_i0._reverse(env_b)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        writer = trace.TraceWriter(stream, f"i0-long-{seed}", f"{split}:{index}",
                                   "i0-context", clock=None, model="i0-context")
        trace_i0_world(env_a, writer, tick=0)
        tracer = I0Trace(writer)
        raw = skill_i0.I0Agent(tracer.wrap_model(skill_context.ContextAgent(seed)),
                               seed=seed, budget=skill_i0.BUDGET)
        agent, meter, change_ticks = tracer.wrap_agent(raw), [], []
        solved = {}
        def tasks_phase(name, task_list, env, reverse):
            solved[name] = 0
            for task in task_list:
                solved[name] += int(skill_i0._play_task(
                    agent, env, task, reverse, True, meter)["solved"])
        skill_i0._observe_stream(agent, env_a, streams[0], meter)
        tasks_phase("A", a_tasks, env_a, rev_a)
        change_ticks.append(tracer.tick)
        trace_i0_world(env_b, writer, tick=tracer.tick)
        skill_i0._observe_stream(agent, env_b, streams[1], meter)
        tasks_phase("B", b_tasks, env_b, rev_b)
        change_ticks.append(tracer.tick)
        trace_i0_world(env_a, writer, tick=tracer.tick)
        skill_i0._observe_stream(agent, env_a, streams[2], meter)
        tasks_phase("A2", a2_tasks, env_a, rev_a)
    return {"split": split, "world": index, "seed": seed, "ticks": tracer.tick,
            "change_ticks": change_ticks,
            "affected_signals": ["prediction_quality", "skill_success"],
            "artifact_signals": ["environment"],
            "stats": dict(raw.stats),
            "task_counts": {"A": len(a_tasks), "B": len(b_tasks), "A2": len(a2_tasks)},
            "solved": solved, "memory": skill_context.memory(raw.model.model)}

def trace_i0_world(env, writer, tick=0):
    """Evaluator-only snapshot of hidden skill rules (never fed to the resident)."""
    rules = [{"condition": r.condition, "value": r.value, "target": r.target} for r in env.rules]
    return writer.snapshot(tick, {"rules": rules}, view="evaluator")

def trace_e3_episode(episode, writer, index, tick=0):
    """Evaluator-only durable episode truth event (replayable per episode)."""
    return writer.event("episode", tick, {
        "index": index, "size": episode.size, "walls": [list(c) for c in sorted(episode.walls)],
        "start": list(episode.start), "heading": episode.heading, "target": list(episode.target),
        "query_pos": list(episode.query_pos), "query_heading": episode.query_heading,
        "tour": list(episode.tour), "optimal": episode.optimal, "budget": episode.budget,
        "seed": episode.seed}, view="evaluator")


def write_e3a_trace(path, *, size=5, split="val", index=0, agent="memory", model=None):
    """Run one real E3a episode through GridTrace and write its trace JSONL."""
    from pathlib import Path
    from . import e3a, grid_agents, grid_eval, trace
    factories = {"memory": grid_agents.MapMemoryAgent,
                 "memoryless": grid_agents.MemorylessViewAgent,
                 "random": lambda: grid_agents.RandomGridAgent(0)}
    if agent not in factories: raise ValueError(f"unknown E3a agent: {agent!r}")
    if split not in ("train", "val"): raise ValueError("split must be 'train' or 'val'")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        writer = trace.TraceWriter(stream, f"e3a-{agent}", f"e3a:{size}:{split}", agent,
                                   clock=None, model=model or f"{agent}-v1")
        environment, wrapped = wrap_grid(e3a.E3a(size), factories[agent](), writer)
        return grid_eval.evaluate(environment, wrapped, split, 1, start=index)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m lab.trace_adapters",
        description="Write a real observation trace from the lab adapters.")
    parser.add_argument("--e3a-out", required=True, help="output trace JSONL path")
    parser.add_argument("--agent", default="memory", help="memory, memoryless or random")
    parser.add_argument("--size", type=int, default=5)
    parser.add_argument("--split", default="val")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args(argv)
    result = write_e3a_trace(args.e3a_out, size=args.size, split=args.split,
                             index=args.index, agent=args.agent)
    print(f"wrote {args.e3a_out}: success={result.success} spl={result.spl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
