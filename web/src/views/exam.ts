// Exam journal panel: tasks are columns, citizens are rows. Numbers, colours and changes come from
// the pure model in examTable.ts; this file only builds DOM nodes with textContent.

import { fetchFirstExam, fetchMeta } from "../api.ts";
import type { ExamMeta, ExamSample, ExamTask } from "../api.ts";
import { formatSigned } from "../domain.ts";
import { examStructureKey, examTableModel } from "../examTable.ts";
import type { ExamCell, ExamRow, ExamTableModel, ExamTone } from "../examTable.ts";
import { ACTIONS, INPUTS } from "../labels.ts";
import type { AppState } from "../store.ts";
export interface ExamOptions { onSelect(id: number): void; onError(message: string): void; }
export interface ExamView { render(state: AppState): void; load(): void; }
const TASK_ICONS: Record<string, string> = {
  glodny_jedz: "🥣", zmeczony_odpoczywa: "🏠", przestraszony_odpoczywa: "😨",
  burza_nie_pracuje: "⛈️", spokojny_pracuje: "🌾",
};
const TASK_NAMES: Record<string, string> = {
  glodny_jedz: "głód", zmeczony_odpoczywa: "zmęcz.", przestraszony_odpoczywa: "strach",
  burza_nie_pracuje: "burza", spokojny_pracuje: "praca",
};
const TONE_MARK: Record<ExamTone, string> = { good: "▲", bad: "▼", mid: "•" };
const TONE_WORD: Record<ExamTone, string> = {
  good: "powyżej losowego mózgu", bad: "poniżej losowego mózgu", mid: "blisko losowego mózgu",
};
function node<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}
function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}
interface ScoreParts { td: HTMLTableCellElement; value: HTMLElement; delta: HTMLElement; }
interface RowParts { tr: HTMLTableRowElement; name: HTMLTableCellElement; cells: HTMLTableCellElement[]; score: ScoreParts; }
interface TableParts {
  table: HTMLTableElement;
  headers: HTMLButtonElement[];
  rows: RowParts[];
  village: RowParts | null;
  randomCells: HTMLTableCellElement[];
  randomScore: ScoreParts;
}
function updateCell(td: HTMLTableCellElement, answer: ExamCell): void {
  td.className = "exam-cell " + answer.tone;
  td.title = Math.round(answer.value) + "%, " + TONE_WORD[answer.tone];
  const mark = td.firstElementChild;
  const value = td.lastElementChild;
  if (mark !== null) mark.textContent = TONE_MARK[answer.tone];
  if (value !== null) value.textContent = String(Math.round(answer.value));
}
function cell(answer: ExamCell): HTMLTableCellElement {
  const td = node("td");
  td.append(node("span", "exam-mark"), node("span"));
  updateCell(td, answer);
  return td;
}
function updateScore(parts: ScoreParts, score: number, delta: number | null): void {
  parts.td.className = "exam-score";
  parts.value.textContent = String(Math.round(score));
  parts.delta.hidden = delta === null;
  parts.delta.textContent = delta === null ? "" : formatSigned(delta, 0);
  parts.delta.className = "exam-delta" + (delta === null ? "" : delta > 0 ? " pos" : delta < 0 ? " neg" : "");
}
function scoreCell(score: number, delta: number | null): ScoreParts {
  const td = node("td", "exam-score");
  const value = node("b");
  const deltaSpan = node("span", "exam-delta");
  td.append(value, deltaSpan);
  const parts = { td, value, delta: deltaSpan };
  updateScore(parts, score, delta);
  return parts;
}
function inputBar(index: number, value: number): HTMLElement {
  const meta = INPUTS[index] ?? INPUTS[0];
  const row = node("div", "exam-input");
  const track = node("span", "exam-track");
  const fill = node("i");
  fill.style.width = Math.max(0, Math.min(1, value)) * 100 + "%";
  track.append(fill);
  row.append(node("span", "exam-input-name", meta.icon + " " + meta.label), track, node("b", "", value.toFixed(1)));
  return row;
}
export function createExamView(root: HTMLElement, options: ExamOptions): ExamView {
  root.classList.add("frame", "exam-frame");
  const heading = node("h3");
  heading.append("DZIENNIK OCEN", node("small", "", "kto jak zdaje egzamin i czy mądrzeje"));
  const tableHolder = node("div", "exam-table-wrap");
  const details = node("div", "exam-detail");
  const legend = node("div", "exam-legend");
  const key = (tone: ExamTone, text: string): HTMLElement => node("span", "exam-key " + tone, text);
  legend.append(key("good", "▲ ≥ los + 20"), key("bad", "▼ ≤ los − 10"), key("mid", "• między"));
  legend.append(node("span", "exam-key-note", "los = losowy mózg tego zadania (33% lub 67%); kolor nie jest jedynym oznaczeniem"));
  root.append(heading, tableHolder, details, legend);
  let metaData: ExamMeta | null = null;
  let firstData: ExamSample | null = null;
  let lastState: AppState | null = null;
  let selectedTask = 0;
  let firstAsked = false;
  /** The drawn skeleton; while its key holds, rows and headers are updated, never replaced. */
  let parts: TableParts | null = null;
  let tableKey: string | null = null;
  let emptyKey: string | null = null;
  const refresh = (): void => { if (lastState !== null) render(lastState); };
  function loadFirst(): void {
    if (firstAsked) return;
    firstAsked = true;
    fetchFirstExam()
      .then((first) => { firstData = first; if (first !== null) refresh(); else firstAsked = false; })
      .catch((error: unknown) => options.onError("Nie udało się wczytać pierwszej próbki egzaminu: " + messageOf(error)));
  }
  function highlightHeader(): void {
    for (const button of parts?.headers ?? []) {
      button.classList.toggle("on", Number(button.dataset.index) === selectedTask);
    }
  }
  function renderDetails(): void {
    details.replaceChildren();
    details.hidden = metaData === null || metaData.tasks.length === 0;
    if (details.hidden || metaData === null) return;
    const task = metaData.tasks[Math.min(selectedTask, metaData.tasks.length - 1)];
    const bars = node("div", "exam-inputs");
    task.inputs.forEach((value, index) => bars.append(inputBar(index, value)));
    const action = ACTIONS[task.action] ?? ACTIONS[0];
    const wanted = (task.avoid ? "liczy się, że NIE wybierze " : "liczy się szansa ") + action.icon + " " + action.label;
    details.append(node("b", "exam-task-name", task.label), bars, node("p", "exam-wanted", wanted));
  }
  function pickTask(index: number): void {
    selectedTask = index;
    highlightHeader();
    renderDetails();
  }
  function updateHeader(button: HTMLButtonElement, task: ExamTask, index: number): void {
    button.textContent = (TASK_ICONS[task.key] ?? "") + " " + (TASK_NAMES[task.key] ?? task.label);
    button.dataset.index = String(index);
    button.title = task.label;
    button.setAttribute("aria-label", task.label + " — pokaż opis zadania");
  }
  function taskHeader(task: ExamTask, index: number): HTMLButtonElement {
    const button = node("button", "exam-head");
    button.type = "button";
    updateHeader(button, task, index);
    button.addEventListener("click", () => pickTask(index));
    button.addEventListener("focus", () => pickTask(index));
    return button;
  }
  function updateRow(parts: RowParts, row: ExamRow, selectedId: number | null): void {
    parts.tr.className = "exam-row" + (row.id === selectedId ? " on" : "");
    parts.name.textContent = row.name;
    row.cells.forEach((answer, index) => updateCell(parts.cells[index], answer));
    updateScore(parts.score, row.score, row.delta);
  }
  function citizenRow(row: ExamRow, selectedId: number | null): RowParts {
    const tr = node("tr");
    const name = node("th");
    name.scope = "row";
    tr.append(name);
    const cells = row.cells.map(cell);
    tr.append(...cells);
    const score = scoreCell(row.score, row.delta);
    tr.append(score.td);
    tr.tabIndex = 0;
    tr.setAttribute("role", "button");
    tr.title = "klik wybiera mieszkańca";
    tr.addEventListener("click", () => options.onSelect(row.id));
    tr.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        options.onSelect(row.id);
      }
    });
    const parts = { tr, name, cells, score };
    updateRow(parts, row, selectedId);
    return parts;
  }
  function summaryRow(className: string, name: string, cells: ExamCell[], score: number, delta: number | null): RowParts {
    const tr = node("tr", className);
    const head = node("th", "", name);
    head.scope = "row";
    tr.append(head);
    const answerCells = cells.map(cell);
    tr.append(...answerCells);
    const scoreParts = scoreCell(score, delta);
    tr.append(scoreParts.td);
    return { tr, name: head, cells: answerCells, score: scoreParts };
  }
  function updateSummary(parts: RowParts, className: string, name: string, cells: ExamCell[], score: number, delta: number | null): void {
    parts.tr.className = className;
    parts.name.textContent = name;
    cells.forEach((answer, index) => updateCell(parts.cells[index], answer));
    updateScore(parts.score, score, delta);
  }
  function buildTable(model: ExamTableModel, selectedId: number | null): TableParts {
    const table = node("table", "exam-table");
    const head = node("thead");
    const headRow = node("tr");
    const corner = node("th", "exam-corner", "kto");
    corner.scope = "col";
    headRow.append(corner);
    const headers = model.tasks.map((task, index) => {
      const th = node("th");
      th.scope = "col";
      const button = taskHeader(task, index);
      th.append(button);
      headRow.append(th);
      return button;
    });
    const scoreHead = node("th", "exam-score-head", "📊 wynik");
    scoreHead.scope = "col";
    headRow.append(scoreHead);
    head.append(headRow);

    const body = node("tbody");
    const rows = model.rows.map((row) => {
      const rowParts = citizenRow(row, selectedId);
      body.append(rowParts.tr);
      return rowParts;
    });
    const villageModel = model.village;
    const village = villageModel === null
      ? null
      : summaryRow("exam-village", "cała osada", villageModel.cells, villageModel.score, villageModel.delta);
    if (village !== null) body.append(village.tr);
    const random = node("tr", "exam-random");
    const randomName = node("th", "", "losowy mózg");
    randomName.scope = "row";
    random.append(randomName);
    const randomCells = model.random.cells.map((value) => {
      const td = node("td", "exam-cell random", String(Math.round(value)));
      random.append(td);
      return td;
    });
    const randomScore = scoreCell(model.random.score, null);
    random.append(randomScore.td);
    body.append(random);
    table.append(head, body);
    return { table, headers, rows, village, randomCells, randomScore };
  }
  function drawTable(model: ExamTableModel, selectedId: number | null): void {
    const key = examStructureKey(model);
    if (model.empty) {
      parts = null;
      tableKey = null;
      if (emptyKey !== key) {
        tableHolder.replaceChildren(node("p", "exam-empty", model.emptyText));
        emptyKey = key;
      }
      return;
    }
    emptyKey = null;
    if (parts === null || tableKey !== key) {
      parts = buildTable(model, selectedId);
      tableHolder.replaceChildren(parts.table);
      tableKey = key;
    }
    const current = parts;
    current.headers.forEach((button, index) => updateHeader(button, model.tasks[index], index));
    highlightHeader();
    model.rows.forEach((row, index) => updateRow(current.rows[index], row, selectedId));
    if (model.village !== null && current.village !== null) {
      updateSummary(current.village, "exam-village", "cała osada", model.village.cells, model.village.score, model.village.delta);
    }
    model.random.cells.forEach((value, index) => {
      const td = current.randomCells[index];
      td.className = "exam-cell random";
      td.textContent = String(Math.round(value));
    });
    updateScore(current.randomScore, model.random.score, null);
  }
  function render(state: AppState): void {
    lastState = state;
    if (firstData === null) loadFirst();
    drawTable(examTableModel(state.exam, metaData, firstData, state.world?.citizens ?? []), state.selectedId);
    renderDetails();
  }
  return {
    render,
    load(): void {
      fetchMeta()
        .then((meta) => { metaData = meta.exam; refresh(); })
        .catch((error: unknown) => options.onError("Nie udało się wczytać opisu egzaminu: " + messageOf(error)));
    },
  };
}
