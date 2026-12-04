// Typed client for the PotatoBrain HTTP API. Every payload that crosses the network boundary is
// checked here, so a broken or changed server answer fails with a readable Error instead of
// leaking an invalid object into the UI. Types mirror .task/context.md and app/server.py.

import type { Outcome } from "./labels.ts";

export type ActionIndex = 0 | 1 | 2;

export type TopChange = [ActionIndex, number, number, number];

export interface Citizen {
  id: number;
  name: string;
  female: boolean;
  weights: number[][];
  biases: number[];
  glod: number;
  zmeczenie: number;
  strach: number;
}

export interface DecisionParts {
  glod: number;
  zmeczenie: number;
  strach: number;
  zaplata: number;
}

export interface Decision {
  citizen: number;
  inputs: number[];
  scores: number[];
  probs: number[];
  action: ActionIndex;
  outcome: Outcome;
  reward: number;
  parts: DecisionParts;
  weights_before: number[][];
  biases_before: number[];
  weights_after: number[][];
  biases_after: number[];
  p_before: number;
  p_after: number;
  top_change: TopChange | null;
}

export interface World {
  tick: number;
  granary: number;
  storm_hours_left: number;
  granary_empty: boolean;
  citizens: Citizen[];
  last_decisions: Decision[];
}

export interface Clock {
  paused: boolean;
  speed: number;
  tick: number;
  seconds_per_tick: number;
  next_tick_in: number;
}

export interface BrainStatus {
  ready: boolean;
  error: string | null;
}

export interface Labels {
  inputs: string[];
  actions: string[];
}

export interface ExamTask { key: string; label: string; inputs: number[]; action: ActionIndex; avoid: boolean; }
export interface ExamMeta { baseline: number; tasks: ExamTask[]; }
export interface Meta { world_version: string; exam: ExamMeta; }
export interface ExamCitizen { id: number; score: number; tasks: number[]; }
export interface ExamSample { tick: number; score: number; tasks: number[]; citizens: ExamCitizen[]; }

export interface State {
  world: World;
  clock: Clock;
  brain: BrainStatus;
  labels: Labels;
  learning_rate: number;
  exam: ExamSample | null;
}

export type EventKind =
  | "burza_start"
  | "burza_koniec"
  | "spichlerz_pusty"
  | "spichlerz_pelny"
  | "piorun"
  | "nagroda"
  | "kara";

export interface GameEvent {
  id: number;
  tick: number;
  kind: EventKind;
  citizen: number | null;
  text: string;
  reward: number | null;
  change: TopChange | null;
}

export interface Metric {
  tick: number;
  p_work_storm: number;
  avg_satisfaction: number;
  avg_reward: number;
  granary: number;
  storm: boolean;
  actions: number[];
}

export interface TickPayload {
  world: World;
  events: GameEvent[];
  metrics: Metric;
  clock: Clock;
  exam: ExamSample | null;
}

export interface StatusPayload {
  brain: BrainStatus;
  clock: Clock;
}

export interface LabRequest {
  weights: number[][];
  biases: number[];
  inputs: number[];
  action?: number;
  reward?: number;
  lr?: number;
}

export interface LabAfter {
  weights: number[][];
  biases: number[];
  scores: number[];
  probs: number[];
}

export interface LabResult {
  scores: number[];
  probs: number[];
  terms: number[][];
  after?: LabAfter;
}

export type ControlAction = "pause" | "resume" | "step" | "speed";

// --- shape checks ---------------------------------------------------------------------------

type JsonObject = { [key: string]: unknown };

const EXAM_TASK_COUNT = 5;
const OUTCOMES: Outcome[] = ["praca", "piorun", "odpoczynek", "posilek", "pusty_spichlerz"];
const EVENT_KINDS: EventKind[] = [
  "burza_start",
  "burza_koniec",
  "spichlerz_pusty",
  "spichlerz_pelny",
  "piorun",
  "nagroda",
  "kara",
];

function kindOf(value: unknown): string {
  if (value === null) return "null";
  if (Array.isArray(value)) return "array";
  return typeof value;
}

function shapeError(path: string, expected: string, value: unknown): Error {
  return new Error(path + ": expected " + expected + ", got " + kindOf(value));
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function expectObject(value: unknown, path: string): JsonObject {
  if (!isObject(value)) throw shapeError(path, "an object", value);
  return value;
}

function expectArray(value: unknown, path: string, length?: number): unknown[] {
  if (!Array.isArray(value)) throw shapeError(path, "an array", value);
  if (length !== undefined && value.length !== length) {
    throw new Error(path + ": expected an array of length " + length + ", got " + value.length);
  }
  return value;
}

function expectNumber(value: unknown, path: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) throw shapeError(path, "a finite number", value);
  return value;
}

function expectInteger(value: unknown, path: string): number {
  const n = expectNumber(value, path);
  if (!Number.isInteger(n)) throw new Error(path + ": expected an integer, got " + n);
  return n;
}

function expectBoolean(value: unknown, path: string): boolean {
  if (typeof value !== "boolean") throw shapeError(path, "a boolean", value);
  return value;
}

function expectString(value: unknown, path: string): string {
  if (typeof value !== "string") throw shapeError(path, "a string", value);
  return value;
}

function expectNullableString(value: unknown, path: string): string | null {
  if (value === null) return null;
  return expectString(value, path);
}

function expectNullableNumber(value: unknown, path: string): number | null {
  if (value === null) return null;
  return expectNumber(value, path);
}

function expectVector(value: unknown, path: string, length: number): number[] {
  return expectArray(value, path, length).map((item, index) => expectNumber(item, path + "[" + index + "]"));
}

function expectStringVector(value: unknown, path: string, length: number): string[] {
  return expectArray(value, path, length).map((item, index) => expectString(item, path + "[" + index + "]"));
}

function expectMatrix(value: unknown, path: string, rows: number, cols: number): number[][] {
  const outer = expectArray(value, path, rows);
  return outer.map((row, index) => expectVector(row, path + "[" + index + "]", cols));
}

function expectAction(value: unknown, path: string): ActionIndex {
  const n = expectInteger(value, path);
  if (n < 0 || n > 2) throw new Error(path + ": expected an action 0..2, got " + n);
  return n as ActionIndex;
}

function expectIndex(value: unknown, path: string, length: number): number {
  const n = expectInteger(value, path);
  if (n < 0 || n >= length) throw new Error(path + ": expected an index 0.." + (length - 1) + ", got " + n);
  return n;
}

function expectOutcome(value: unknown, path: string): Outcome {
  const text = expectString(value, path);
  if (OUTCOMES.indexOf(text as Outcome) < 0) throw new Error(path + ": unknown outcome " + JSON.stringify(text));
  return text as Outcome;
}

function expectEventKind(value: unknown, path: string): EventKind {
  const text = expectString(value, path);
  if (EVENT_KINDS.indexOf(text as EventKind) < 0) throw new Error(path + ": unknown event kind " + JSON.stringify(text));
  return text as EventKind;
}

export function parseTopChange(value: unknown, path = "top_change"): TopChange | null {
  if (value === null) return null;
  const items = expectArray(value, path, 4);
  return [
    expectAction(items[0], path + "[0]"),
    expectIndex(items[1], path + "[1]", 4),
    expectNumber(items[2], path + "[2]"),
    expectNumber(items[3], path + "[3]"),
  ];
}

export function parseCitizen(value: unknown, path = "citizen"): Citizen {
  const obj = expectObject(value, path);
  return {
    id: expectInteger(obj.id, path + ".id"),
    name: expectString(obj.name, path + ".name"),
    female: expectBoolean(obj.female, path + ".female"),
    weights: expectMatrix(obj.weights, path + ".weights", 3, 4),
    biases: expectVector(obj.biases, path + ".biases", 3),
    glod: expectNumber(obj.glod, path + ".glod"),
    zmeczenie: expectNumber(obj.zmeczenie, path + ".zmeczenie"),
    strach: expectNumber(obj.strach, path + ".strach"),
  };
}

export function parseDecision(value: unknown, path = "decision"): Decision {
  const obj = expectObject(value, path);
  const parts = expectObject(obj.parts, path + ".parts");
  return {
    citizen: expectInteger(obj.citizen, path + ".citizen"),
    inputs: expectVector(obj.inputs, path + ".inputs", 4),
    scores: expectVector(obj.scores, path + ".scores", 3),
    probs: expectVector(obj.probs, path + ".probs", 3),
    action: expectAction(obj.action, path + ".action"),
    outcome: expectOutcome(obj.outcome, path + ".outcome"),
    reward: expectNumber(obj.reward, path + ".reward"),
    parts: {
      glod: expectNumber(parts.glod, path + ".parts.glod"),
      zmeczenie: expectNumber(parts.zmeczenie, path + ".parts.zmeczenie"),
      strach: expectNumber(parts.strach, path + ".parts.strach"),
      zaplata: expectNumber(parts.zaplata, path + ".parts.zaplata"),
    },
    weights_before: expectMatrix(obj.weights_before, path + ".weights_before", 3, 4),
    biases_before: expectVector(obj.biases_before, path + ".biases_before", 3),
    weights_after: expectMatrix(obj.weights_after, path + ".weights_after", 3, 4),
    biases_after: expectVector(obj.biases_after, path + ".biases_after", 3),
    p_before: expectNumber(obj.p_before, path + ".p_before"),
    p_after: expectNumber(obj.p_after, path + ".p_after"),
    top_change: parseTopChange(obj.top_change, path + ".top_change"),
  };
}

export function parseWorld(value: unknown, path = "world"): World {
  const obj = expectObject(value, path);
  return {
    tick: expectInteger(obj.tick, path + ".tick"),
    granary: expectNumber(obj.granary, path + ".granary"),
    storm_hours_left: expectInteger(obj.storm_hours_left, path + ".storm_hours_left"),
    granary_empty: expectBoolean(obj.granary_empty, path + ".granary_empty"),
    citizens: expectArray(obj.citizens, path + ".citizens").map((item, index) =>
      parseCitizen(item, path + ".citizens[" + index + "]"),
    ),
    last_decisions: expectArray(obj.last_decisions, path + ".last_decisions").map((item, index) =>
      parseDecision(item, path + ".last_decisions[" + index + "]"),
    ),
  };
}

export function parseClock(value: unknown, path = "clock"): Clock {
  const obj = expectObject(value, path);
  return {
    paused: expectBoolean(obj.paused, path + ".paused"),
    speed: expectNumber(obj.speed, path + ".speed"),
    tick: expectInteger(obj.tick, path + ".tick"),
    seconds_per_tick: expectNumber(obj.seconds_per_tick, path + ".seconds_per_tick"),
    next_tick_in: expectNumber(obj.next_tick_in, path + ".next_tick_in"),
  };
}

export function parseBrainStatus(value: unknown, path = "brain"): BrainStatus {
  const obj = expectObject(value, path);
  return {
    ready: expectBoolean(obj.ready, path + ".ready"),
    error: expectNullableString(obj.error, path + ".error"),
  };
}

export function parseLabels(value: unknown, path = "labels"): Labels {
  const obj = expectObject(value, path);
  return {
    inputs: expectStringVector(obj.inputs, path + ".inputs", 4),
    actions: expectStringVector(obj.actions, path + ".actions", 3),
  };
}

export function parseExamTask(value: unknown, path = "exam.task"): ExamTask {
  const obj = expectObject(value, path);
  return { key: expectString(obj.key, path + ".key"), label: expectString(obj.label, path + ".label"),
    inputs: expectVector(obj.inputs, path + ".inputs", 4), action: expectAction(obj.action, path + ".action"),
    avoid: expectBoolean(obj.avoid, path + ".avoid") };
}

export function parseExamMeta(value: unknown, path = "exam"): ExamMeta {
  const obj = expectObject(value, path);
  return { baseline: expectNumber(obj.baseline, path + ".baseline"),
    tasks: expectArray(obj.tasks, path + ".tasks", EXAM_TASK_COUNT).map((item, index) =>
      parseExamTask(item, path + ".tasks[" + index + "]")) };
}

export function parseMeta(value: unknown, path = "meta"): Meta {
  const obj = expectObject(value, path);
  return { world_version: expectString(obj.world_version, path + ".world_version"),
    exam: parseExamMeta(obj.exam, path + ".exam") };
}

export function parseExamCitizen(value: unknown, path = "exam.citizen"): ExamCitizen {
  const obj = expectObject(value, path);
  return { id: expectInteger(obj.id, path + ".id"), score: expectNumber(obj.score, path + ".score"),
    tasks: expectVector(obj.tasks, path + ".tasks", EXAM_TASK_COUNT) };
}

/** `null` is the real answer while the owner's brain is not ready; a missing field also means null. */
export function parseExam(value: unknown, path = "exam"): ExamSample | null {
  if (value === null || value === undefined) return null;
  const obj = expectObject(value, path);
  return { tick: expectInteger(obj.tick, path + ".tick"), score: expectNumber(obj.score, path + ".score"),
    tasks: expectVector(obj.tasks, path + ".tasks", EXAM_TASK_COUNT),
    citizens: expectArray(obj.citizens, path + ".citizens").map((item, index) =>
      parseExamCitizen(item, path + ".citizens[" + index + "]")) };
}

export function parseMetric(value: unknown, path = "metric"): Metric {
  const obj = expectObject(value, path);
  return {
    tick: expectInteger(obj.tick, path + ".tick"),
    p_work_storm: expectNumber(obj.p_work_storm, path + ".p_work_storm"),
    avg_satisfaction: expectNumber(obj.avg_satisfaction, path + ".avg_satisfaction"),
    avg_reward: expectNumber(obj.avg_reward, path + ".avg_reward"),
    granary: expectNumber(obj.granary, path + ".granary"),
    storm: expectBoolean(obj.storm, path + ".storm"),
    actions: expectVector(obj.actions, path + ".actions", 3),
  };
}

export function parseEvent(value: unknown, path = "event"): GameEvent {
  const obj = expectObject(value, path);
  return {
    id: expectInteger(obj.id, path + ".id"),
    tick: expectInteger(obj.tick, path + ".tick"),
    kind: expectEventKind(obj.kind, path + ".kind"),
    citizen: obj.citizen === null ? null : expectInteger(obj.citizen, path + ".citizen"),
    text: expectString(obj.text, path + ".text"),
    reward: expectNullableNumber(obj.reward, path + ".reward"),
    change: parseTopChange(obj.change, path + ".change"),
  };
}

export function parseState(value: unknown, path = "state"): State {
  const obj = expectObject(value, path);
  return {
    world: parseWorld(obj.world, path + ".world"),
    clock: parseClock(obj.clock, path + ".clock"),
    brain: parseBrainStatus(obj.brain, path + ".brain"),
    labels: parseLabels(obj.labels, path + ".labels"),
    learning_rate: expectNumber(obj.learning_rate, path + ".learning_rate"),
    exam: parseExam(obj.exam, path + ".exam"),
  };
}

export function parseEvents(value: unknown, path = "events"): GameEvent[] {
  return expectArray(value, path).map((item, index) => parseEvent(item, path + "[" + index + "]"));
}

export function parseMetrics(value: unknown, path = "metrics"): Metric[] {
  return expectArray(value, path).map((item, index) => parseMetric(item, path + "[" + index + "]"));
}

export function parseTick(value: unknown, path = "tick"): TickPayload {
  const obj = expectObject(value, path);
  return {
    world: parseWorld(obj.world, path + ".world"),
    events: parseEvents(obj.events, path + ".events"),
    metrics: parseMetric(obj.metrics, path + ".metrics"),
    clock: parseClock(obj.clock, path + ".clock"),
    exam: parseExam(obj.exam, path + ".exam"),
  };
}

export function parseStatus(value: unknown, path = "status"): StatusPayload {
  const obj = expectObject(value, path);
  return {
    brain: parseBrainStatus(obj.brain, path + ".brain"),
    clock: parseClock(obj.clock, path + ".clock"),
  };
}

export function parseLabAfter(value: unknown, path = "lab.after"): LabAfter {
  const obj = expectObject(value, path);
  return {
    weights: expectMatrix(obj.weights, path + ".weights", 3, 4),
    biases: expectVector(obj.biases, path + ".biases", 3),
    scores: expectVector(obj.scores, path + ".scores", 3),
    probs: expectVector(obj.probs, path + ".probs", 3),
  };
}

export function parseLabResult(value: unknown, path = "lab"): LabResult {
  const obj = expectObject(value, path);
  const result: LabResult = {
    scores: expectVector(obj.scores, path + ".scores", 3),
    probs: expectVector(obj.probs, path + ".probs", 3),
    terms: expectMatrix(obj.terms, path + ".terms", 3, 4),
  };
  if (obj.after !== undefined) result.after = parseLabAfter(obj.after, path + ".after");
  return result;
}

// --- HTTP and server-sent events --------------------------------------------------------------

/** A non-2xx answer; the lab shows 409 (brain not ready) and 422 (bug in the brain) differently. */
export class HttpError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "HttpError";
    this.status = status;
  }
}

async function httpError(response: Response, path: string): Promise<HttpError> {
  let detail = "";
  try {
    detail = await response.text();
  } catch {
    detail = "";
  }
  if (detail) {
    try {
      const parsed: unknown = JSON.parse(detail);
      if (isObject(parsed) && typeof parsed.error === "string") detail = parsed.error;
    } catch {
      // Keep the raw body when the server did not answer with JSON.
    }
  }
  return new HttpError(response.status, "HTTP " + response.status + " for " + path + (detail ? ": " + detail : ""));
}

async function getJson(path: string): Promise<unknown> {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) throw await httpError(response, path);
  return (await response.json()) as unknown;
}

async function postJson(path: string, body: unknown): Promise<unknown> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw await httpError(response, path);
  return (await response.json()) as unknown;
}

export async function fetchState(): Promise<State> {
  return parseState(await getJson("/api/state"));
}

export async function fetchMeta(): Promise<Meta> {
  return parseMeta(await getJson("/api/meta"));
}

export async function fetchFirstExam(): Promise<ExamSample | null> {
  return parseExam(await getJson("/api/exams/first"));
}

export async function fetchEvents(limit = 50, before?: number): Promise<GameEvent[]> {
  const query = new URLSearchParams({ limit: String(limit) });
  if (before !== undefined) query.set("before", String(before));
  return parseEvents(await getJson("/api/events?" + query.toString()));
}

export async function fetchMetrics(since = 0, limit = 5000): Promise<Metric[]> {
  const query = new URLSearchParams({ since: String(since), limit: String(limit) });
  return parseMetrics(await getJson("/api/metrics?" + query.toString()));
}

export async function sendControl(action: ControlAction, value?: number): Promise<Clock> {
  const body: { action: ControlAction; value?: number } = { action };
  if (value !== undefined) body.value = value;
  return parseClock(await postJson("/api/control", body));
}

export async function runLab(request: LabRequest): Promise<LabResult> {
  return parseLabResult(await postJson("/api/lab", request));
}

export type StreamError = Error | Event;

export interface StreamHandlers {
  onState?: (state: State) => void;
  onTick?: (payload: TickPayload) => void;
  onClock?: (clock: Clock) => void;
  onStatus?: (payload: StatusPayload) => void;
  onError?: (error: StreamError) => void;
}

/** Read one SSE message's JSON payload. Exported so the stream parser can be tested directly. */
export function parseMessageData(event: Event): unknown {
  const message = event as MessageEvent<unknown>;
  if (typeof message.data !== "string") throw new Error("SSE message: expected string data");
  return JSON.parse(message.data) as unknown;
}

/**
 * Subscribe to /api/stream. The returned EventSource is owned by the caller, who closes it when
 * the view is torn down. Shapes are validated with the same guards as the HTTP calls.
 */
export function openStream(handlers: StreamHandlers): EventSource {
  const source = new EventSource("/api/stream");
  const report = (error: unknown): void => {
    handlers.onError?.(error instanceof Error ? error : new Error(String(error)));
  };
  const bind = <T>(name: string, parse: (value: unknown) => T, handle?: (value: T) => void): void => {
    if (!handle) return;
    source.addEventListener(name, (event) => {
      try {
        handle(parse(parseMessageData(event)));
      } catch (error) {
        report(error);
      }
    });
  };
  bind("state", parseState, handlers.onState);
  bind("tick", parseTick, handlers.onTick);
  bind("clock", parseClock, handlers.onClock);
  bind("status", parseStatus, handlers.onStatus);
  if (handlers.onError) {
    source.addEventListener("error", (event) => handlers.onError?.(event));
  }
  return source;
}
