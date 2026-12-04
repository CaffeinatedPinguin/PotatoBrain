// Exam journal panel: tasks are columns, citizens are rows. Numbers, colours and changes come from
// the pure model in examTable.ts; this file only builds DOM nodes with textContent.

import { fetchFirstExam, fetchMeta } from "../api.ts";
import type { ExamMeta, ExamSample, ExamTask } from "../api.ts";
import { formatSigned } from "../domain.ts";
import { examTableModel } from "../examTable.ts";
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
  glodny_jedz: "głod", zmeczony_odpoczywa: "zmęcz.", przestraszony_odpoczywa: "strach",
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
function cell(answer: ExamCell): HTMLTableCellElement {
  const td = node("td", "exam-cell " + answer.tone);
  td.title = Math.round(answer.value) + "%, " + TONE_WORD[answer.tone];
  td.append(node("span", "exam-mark", TONE_MARK[answer.tone]), node("span", "", String(Math.round(answer.value))));
  return td;
}
function scoreCell(score: number, delta: number | null): HTMLTableCellElement {
  const td = node("td", "exam-score");
  td.append(node("b", "", String(Math.round(score))));
  if (delta !== null) td.append(node("span", "exam-delta " + (delta > 0 ? "pos" : delta < 0 ? "neg" : ""), formatSigned(delta, 0)));
  return td;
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
  const refresh = (): void => { if (lastState !== null) render(lastState); };
  function loadFirst(): void {
    if (firstAsked) return;
    firstAsked = true;
    fetchFirstExam()
      .then((first) => { firstData = first; if (first !== null) refresh(); else firstAsked = false; })
      .catch((error: unknown) => options.onError("Nie udało się wczytać pierwszej próbki egzaminu: " + messageOf(error)));
  }
  function highlightHeader(): void {
    for (const button of tableHolder.querySelectorAll<HTMLButtonElement>(".exam-head")) {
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
  function taskHeader(task: ExamTask, index: number): HTMLTableCellElement {
    const th = node("th");
    th.scope = "col";
    const button = node("button", "exam-head", (TASK_ICONS[task.key] ?? "") + " " + (TASK_NAMES[task.key] ?? task.label));
    button.type = "button";
    button.dataset.index = String(index);
    button.title = task.label;
    button.setAttribute("aria-label", task.label + " — pokaż opis zadania");
    button.addEventListener("click", () => pickTask(index));
    button.addEventListener("focus", () => pickTask(index));
    th.append(button);
    return th;
  }
  function citizenRow(row: ExamRow, selectedId: number | null): HTMLTableRowElement {
    const tr = node("tr", "exam-row" + (row.id === selectedId ? " on" : ""));
    const name = node("th", "", row.name);
    name.scope = "row";
    tr.append(name);
    for (const answer of row.cells) tr.append(cell(answer));
    tr.append(scoreCell(row.score, row.delta));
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
    return tr;
  }
  function summaryRow(className: string, name: string, cells: ExamCell[], score: number, delta: number | null): HTMLTableRowElement {
    const tr = node("tr", className);
    const head = node("th", "", name);
    head.scope = "row";
    tr.append(head);
    for (const answer of cells) tr.append(cell(answer));
    tr.append(scoreCell(score, delta));
    return tr;
  }
  function drawTable(model: ExamTableModel, selectedId: number | null): void {
    tableHolder.replaceChildren();
    if (model.empty) {
      tableHolder.append(node("p", "exam-empty", model.emptyText));
      return;
    }
    const table = node("table", "exam-table");
    const head = node("thead");
    const headRow = node("tr");
    const corner = node("th", "exam-corner", "kto");
    corner.scope = "col";
    headRow.append(corner);
    model.tasks.forEach((task, index) => headRow.append(taskHeader(task, index)));
    const scoreHead = node("th", "exam-score-head", "📊 wynik");
    scoreHead.scope = "col";
    headRow.append(scoreHead);
    head.append(headRow);

    const body = node("tbody");
    for (const row of model.rows) body.append(citizenRow(row, selectedId));
    const village = model.village;
    if (village !== null) body.append(summaryRow("exam-village", "cała osada", village.cells, village.score, village.delta));
    const random = node("tr", "exam-random");
    const randomName = node("th", "", "losowy mózg");
    randomName.scope = "row";
    random.append(randomName);
    for (const value of model.random.cells) random.append(node("td", "exam-cell random", String(Math.round(value))));
    random.append(scoreCell(model.random.score, null));
    body.append(random);
    table.append(head, body);
    tableHolder.append(table);
    highlightHeader();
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
