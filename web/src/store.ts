// Application state and subscription, independent of the DOM. The views read one AppState and the
// network layer only replaces it through these reducers, so the same logic runs under node --test.
// Imports here are type-only: tests import this file without d3, CSS or DOM.

import type {
  BrainStatus,
  Citizen,
  Clock,
  Decision,
  ExamSample,
  GameEvent,
  Labels,
  Metric,
  State,
  StatusPayload,
  TickPayload,
  World,
} from "./api.ts";
import { downsampleMetrics } from "./series.ts";

export interface AppState {
  world: World | null;
  clock: Clock | null;
  brain: BrainStatus;
  labels: Labels | null;
  learningRate: number;
  /** id of the citizen whose sheet and brain are shown; survives ticks. */
  selectedId: number | null;
  /** Chronicle rows, newest first, as the server sends them. */
  events: GameEvent[];
  /** Learning-curve samples, oldest first. */
  metrics: Metric[];
  /** The current intelligence exam, or null while the owner's brain is not ready. */
  exam: ExamSample | null;
  /** A stream or HTTP failure, already turned into a readable sentence. */
  streamError: string | null;
}

const MAX_EVENTS = 200;
export const MAX_METRICS = 5000;

export function initialState(): AppState {
  return {
    world: null,
    clock: null,
    brain: { ready: false, error: null },
    labels: null,
    learningRate: 1,
    selectedId: null,
    events: [],
    metrics: [],
    exam: null,
    streamError: null,
  };
}

/** Keep the clicked villager; before the first click choose the first one so the sheet is useful. */
function keepSelection(current: number | null, world: World): number | null {
  if (current !== null) return current;
  return world.citizens[0]?.id ?? null;
}

/** Merge event lists by server id, newest first; the same event can arrive by HTTP and SSE. */
export function mergeEvents(...lists: ReadonlyArray<ReadonlyArray<GameEvent>>): GameEvent[] {
  const byId = new Map<number, GameEvent>();
  for (const list of lists) for (const event of list) byId.set(event.id, event);
  return Array.from(byId.values())
    .sort((left, right) => right.id - left.id)
    .slice(0, MAX_EVENTS);
}

/**
 * Merge metric samples by tick, oldest first. The curve covers the whole run, so the store never
 * throws the oldest ticks away: above MAX_METRICS it keeps a bucket-averaged series in which the
 * first and the newest tick survive (see series.ts).
 */
export function mergeMetrics(...lists: ReadonlyArray<ReadonlyArray<Metric>>): Metric[] {
  const byTick = new Map<number, Metric>();
  for (const list of lists) for (const metric of list) byTick.set(metric.tick, metric);
  const sorted = Array.from(byTick.values()).sort((left, right) => left.tick - right.tick);
  return downsampleMetrics(sorted, MAX_METRICS);
}

export function reduceState(state: AppState, next: State): AppState {
  return {
    ...state,
    world: next.world,
    clock: next.clock,
    brain: next.brain,
    labels: next.labels,
    learningRate: next.learning_rate,
    selectedId: keepSelection(state.selectedId, next.world),
    exam: next.exam ?? null,
    streamError: null,
  };
}

export function reduceTick(state: AppState, payload: TickPayload): AppState {
  // The tick carries only this tick's events; the store keeps a short newest-first history.
  const events = mergeEvents(payload.events, state.events);
  const metrics = mergeMetrics(state.metrics, [payload.metrics]);
  return {
    ...state,
    world: payload.world,
    clock: payload.clock,
    selectedId: keepSelection(state.selectedId, payload.world),
    events,
    metrics,
    exam: payload.exam ?? null,
    streamError: null,
  };
}

export function reduceClock(state: AppState, clock: Clock): AppState {
  return { ...state, clock, streamError: null };
}

/** Seed the chronicle from GET /api/events; SSE ticks merge into the same list. */
export function reduceEvents(state: AppState, events: ReadonlyArray<GameEvent>): AppState {
  return { ...state, events: mergeEvents(events, state.events) };
}

/** Seed the learning curve from GET /api/metrics; SSE ticks merge into the same list. */
export function reduceMetrics(state: AppState, metrics: ReadonlyArray<Metric>): AppState {
  return { ...state, metrics: mergeMetrics(state.metrics, metrics) };
}

export function reduceStatus(state: AppState, payload: StatusPayload): AppState {
  return { ...state, brain: payload.brain, clock: payload.clock, streamError: null };
}

export function withSelection(state: AppState, id: number | null): AppState {
  return { ...state, selectedId: id };
}

export function withStreamError(state: AppState, message: string | null): AppState {
  return { ...state, streamError: message };
}

export function selectedCitizen(state: AppState): Citizen | null {
  if (state.world === null || state.selectedId === null) return null;
  return state.world.citizens.find((citizen) => citizen.id === state.selectedId) ?? null;
}

export function decisionFor(state: AppState, id: number | null): Decision | null {
  if (state.world === null || id === null) return null;
  return state.world.last_decisions.find((decision) => decision.citizen === id) ?? null;
}

/** The decision the brain panel replays; null before the first tick or without a chosen villager. */
export function selectedDecision(state: AppState): Decision | null {
  return decisionFor(state, state.selectedId);
}

export type Listener = (state: AppState) => void;

export interface Store {
  getState(): AppState;
  subscribe(listener: Listener): () => void;
  applyState(next: State): void;
  applyTick(payload: TickPayload): void;
  applyClock(clock: Clock): void;
  applyStatus(payload: StatusPayload): void;
  applyEvents(events: ReadonlyArray<GameEvent>): void;
  applyMetrics(metrics: ReadonlyArray<Metric>): void;
  select(id: number | null): void;
  setStreamError(message: string | null): void;
}

export function createStore(seed: AppState = initialState()): Store {
  let state = seed;
  const listeners = new Set<Listener>();

  const commit = (next: AppState): void => {
    state = next;
    for (const listener of Array.from(listeners)) listener(state);
  };

  return {
    getState: () => state,
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    applyState: (next) => commit(reduceState(state, next)),
    applyTick: (payload) => commit(reduceTick(state, payload)),
    applyClock: (clock) => commit(reduceClock(state, clock)),
    applyStatus: (payload) => commit(reduceStatus(state, payload)),
    applyEvents: (events) => commit(reduceEvents(state, events)),
    applyMetrics: (metrics) => commit(reduceMetrics(state, metrics)),
    select: (id) => commit(withSelection(state, id)),
    setStreamError: (message) => commit(withStreamError(state, message)),
  };
}
