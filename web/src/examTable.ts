// Pure model of the exam journal: no DOM and no network, so node --test can check the colours, the
// change since the first sample and the "no brain yet" state. Colours compare each task score with
// the random brain of that same task, computed from /api/meta: 1/3, or 1 - 1/3 for "avoid" tasks.

import type { ExamMeta, ExamSample, ExamTask } from "./api.ts";

export type ExamTone = "good" | "bad" | "mid";

export interface ExamCell { value: number; tone: ExamTone; }
export interface ExamRow { id: number; name: string; cells: ExamCell[]; score: number; delta: number | null; }
export interface ExamVillage { cells: ExamCell[]; score: number; delta: number | null; }
export interface ExamRandom { cells: number[]; score: number; }

export interface ExamTableModel {
  tasks: ExamTask[];
  rows: ExamRow[];
  village: ExamVillage | null;
  random: ExamRandom;
  empty: boolean;
  emptyText: string;
}

export const EXAM_EMPTY = "Egzamin ruszy, gdy napiszesz mózg (lekcja 1)";
export const EXAM_NO_META = "Opis egzaminu się nie wczytał.";

const EVEN_CHANCE = 1 / 3;

/**
 * Identity of the table skeleton: the columns (tasks) and the citizen rows. While it does not
 * change, the view updates the existing cells, so focus and a click in progress survive a tick.
 * Scores, deltas, names and selection are not structural and never appear here.
 */
export function examStructureKey(model: ExamTableModel): string {
  if (model.empty) return "empty:" + model.emptyText;
  return [
    model.tasks.map((task) => task.key).join(","),
    model.rows.map((row) => row.id).join(","),
    model.village === null ? "no-village" : "village",
    model.random.cells.length,
  ].join("|");
}

/** The random brain's score for one task, before it has learned anything. */
export function taskBaseline(task: Pick<ExamTask, "avoid">): number {
  return (task.avoid ? 1 - EVEN_CHANCE : EVEN_CHANCE) * 100;
}

/** Green at least 20 points above the random brain, red at least 10 below, yellow in between. */
export function toneFor(value: number, baseline: number): ExamTone {
  if (value >= baseline + 20) return "good";
  if (value <= baseline - 10) return "bad";
  return "mid";
}

function cellsOf(values: ReadonlyArray<number>, baselines: ReadonlyArray<number>): ExamCell[] {
  return values.map((value, index) => ({ value, tone: toneFor(value, baselines[index] ?? 0) }));
}

function scoreOf(sample: ExamSample, id: number): number | null {
  return sample.citizens.find((citizen) => citizen.id === id)?.score ?? null;
}

export function examTableModel(
  exam: ExamSample | null,
  meta: ExamMeta | null,
  first: ExamSample | null,
  people: ReadonlyArray<{ id: number; name: string }>,
): ExamTableModel {
  if (meta === null) {
    return { tasks: [], rows: [], village: null, random: { cells: [], score: 0 }, empty: true,
      emptyText: exam === null ? EXAM_EMPTY : EXAM_NO_META };
  }
  const baselines = meta.tasks.map(taskBaseline);
  const random = { cells: baselines, score: meta.baseline };
  if (exam === null) {
    return { tasks: meta.tasks, rows: [], village: null, random, empty: true, emptyText: EXAM_EMPTY };
  }
  const nameOf = new Map(people.map((person) => [person.id, person.name]));
  const rows = exam.citizens.map((citizen) => {
    const before = first === null ? null : scoreOf(first, citizen.id);
    return { id: citizen.id, name: nameOf.get(citizen.id) ?? "#" + citizen.id,
      cells: cellsOf(citizen.tasks, baselines), score: citizen.score,
      delta: before === null ? null : citizen.score - before };
  });
  const village: ExamVillage = { cells: cellsOf(exam.tasks, baselines), score: exam.score,
    delta: first === null ? null : exam.score - first.score };
  return { tasks: meta.tasks, rows, village, random, empty: false, emptyText: "" };
}
