// KSIĘGA: the glossary from docs/learn/slownik.md, imported as raw markdown and parsed by the pure
// parser. A "⏳ N" entry is locked and shows only "zobaczysz w etapie N"; a "✔" entry shows its
// definition and example, plus a small brain diagram for network concepts.

import slownik from "../../../docs/learn/slownik.md?raw";
import { renderBrain } from "../brain.ts";
import { brainWidthFor } from "../brainLayout.ts";
import { parseGlossary } from "../glossary.ts";
import type { GlossaryEntry } from "../glossary.ts";
import { selectedCitizen, selectedDecision } from "../store.ts";
import type { AppState } from "../store.ts";

export interface CodexView {
  render(state: AppState): void;
}

const NETWORK_CONCEPTS = new Set([
  "Wejście",
  "Wyjście",
  "Neuron",
  "Waga",
  "Bias",
  "Warstwa",
  "Warstwa ukryta",
  "Wagi ukryte",
  "Aktywacja",
  "Parametry",
  "Forward",
  "Softmax",
  "Prawdopodobieństwo (szansa)",
  "Eksploracja",
  "Temperatura",
  "Nagroda / kara",
  "Uczenie",
  "Learning rate (lr)",
  "Uczenie ze wzmocnieniem",
  "Przypisanie zasługi",
  "Gradient",
  "Backpropagation",
  "Przeuczenie",
  "Neuroewolucja",
  "Sieć rekurencyjna",
]);

const DEMO_INPUTS = [0.6, 0.2, 0.56, 1];
const DEMO_WEIGHTS = [
  [0.1, -0.3, -0.2, -0.8],
  [-0.1, 0.5, 0.3, 0.2],
  [0.9, 0, -0.1, 0],
];
const DEMO_BIASES = [0.4, 0, -0.2];

function element<K extends keyof HTMLElementTagNameMap>(
  name: K,
  className = "",
  text = "",
): HTMLElementTagNameMap[K] {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function frame(title: string, hint: string): { root: HTMLElement; heading: HTMLElement; body: HTMLElement } {
  const root = element("div", "frame");
  const heading = element("h3");
  heading.append(title);
  const small = element("small", "", hint);
  heading.append(small);
  const body = element("div");
  root.append(heading, body);
  return { root, heading, body };
}

function isNetworkConcept(entry: GlossaryEntry): boolean {
  return NETWORK_CONCEPTS.has(entry.name);
}

export function createCodexView(root: HTMLElement): CodexView {
  const entries = parseGlossary(slownik);
  root.classList.add("codex");

  const openCount = entries.filter((entry) => !entry.locked).length;
  const listFrame = frame("KSIĘGA WIEDZY", openCount + "/" + entries.length);
  const list = element("ul");
  const detailFrame = frame("WPIS", "wybierz pojęcie");
  const body = element("div", "entry");

  const title = element("h2");
  const definition = element("p");
  const example = element("p", "example");
  const lockedMessage = element("p", "locked-message");
  const brainHolder = element("div", "codex-brain");
  const brainSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  brainHolder.append(brainSvg);
  body.append(title, definition, example, lockedMessage, brainHolder);

  listFrame.body.append(list);
  detailFrame.body.append(body);
  root.append(listFrame.root, detailFrame.root);

  let state: AppState | null = null;
  let selected = entries.findIndex((entry) => !entry.locked);
  if (selected < 0) selected = 0;

  const rows: HTMLLIElement[] = entries.map((entry, index) => {
    const row = element("li");
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    const label = element("span", "codex-name", (entry.icon ? entry.icon + " " : "") + entry.name);
    const mark = element("small", "", entry.locked ? "⏳ " + (entry.stageNumber ?? "?") : "✔");
    row.append(label, mark);
    row.classList.toggle("locked", entry.locked);
    const choose = (): void => {
      selected = index;
      draw();
    };
    row.addEventListener("click", choose);
    row.addEventListener("keydown", (keyboard: KeyboardEvent) => {
      if (keyboard.key === "Enter" || keyboard.key === " ") {
        keyboard.preventDefault();
        choose();
      }
    });
    list.append(row);
    return row;
  });

  function draw(): void {
    rows.forEach((row, index) => {
      row.classList.toggle("on", index === selected);
      row.setAttribute("aria-pressed", index === selected ? "true" : "false");
    });
    const entry = entries[selected];
    if (entry === undefined) {
      title.textContent = "Brak wpisów";
      definition.textContent = "Nie udało się odczytać słownika.";
      example.hidden = true;
      lockedMessage.hidden = true;
      brainHolder.hidden = true;
      return;
    }

    title.textContent = (entry.icon ? entry.icon + " " : "") + entry.name;
    const small = detailFrame.heading.querySelector("small");
    if (small) small.textContent = entry.group;
    const locked = entry.locked;
    definition.hidden = locked;
    example.hidden = locked;
    lockedMessage.hidden = !locked;
    if (locked) {
      definition.textContent = "";
      example.textContent = "";
      lockedMessage.textContent = "🔒 " + entry.stageLabel + ".";
      brainHolder.hidden = true;
      return;
    }

    definition.textContent = entry.definition;
    example.textContent = "Przykład z ludkiem: " + entry.example;
    const showBrain = isNetworkConcept(entry);
    brainHolder.hidden = !showBrain;
    if (!showBrain || state === null) return;

    const citizen = selectedCitizen(state);
    const decision = selectedDecision(state);
    const storm = (state.world?.storm_hours_left ?? 0) > 0 ? 1 : 0;
    const inputs = citizen ? [citizen.glod, citizen.zmeczenie, citizen.strach, storm] : DEMO_INPUTS;
    const change = decision?.top_change;
    // A phone swaps the 620-unit codex diagram for the narrow 348-unit layout, so it never scrolls.
    const narrow = window.matchMedia("(max-width: 420px)").matches;
    renderBrain(brainSvg, {
      inputs,
      weights: citizen?.weights ?? DEMO_WEIGHTS,
      biases: citizen?.biases ?? DEMO_BIASES,
      probs: decision?.probs,
      probsUnknown: decision === null,
      products: true,
      focus: 0,
      highlight: change ? [change[0], change[1]] : undefined,
      width: brainWidthFor(620, narrow),
      height: 260,
    });
  }

  draw();

  return {
    render(next: AppState): void {
      state = next;
      draw();
    },
  };
}
