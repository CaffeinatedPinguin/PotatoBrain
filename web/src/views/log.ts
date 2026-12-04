// Chronicle: the newest 40 events, newest first. GET /api/events seeds the list and every SSE tick
// merges into the same state; an event with a changed weight gets a mini brain and a click selects
// its villager. Every server sentence is written with textContent.

import { fetchEvents } from "../api.ts";
import type { EventKind, GameEvent } from "../api.ts";
import { renderBrain } from "../brain.ts";
import { formatDayHour } from "../domain.ts";
import type { AppState } from "../store.ts";

export interface LogOptions {
  onSelect(id: number): void;
  onEvents(events: GameEvent[]): void;
  onError(message: string): void;
}

export interface LogView {
  render(state: AppState): void;
  load(): void;
}

const LIMIT = 40;

const KIND_ICON: Record<EventKind, string> = {
  burza_start: "⛈️",
  burza_koniec: "🌤️",
  spichlerz_pusty: "🍞",
  spichlerz_pelny: "🥣",
  piorun: "⚡",
  nagroda: "✅",
  kara: "❌",
};

const KIND_CLASS: Record<EventKind, string> = {
  burza_start: "",
  burza_koniec: "",
  spichlerz_pusty: "neg",
  spichlerz_pelny: "pos",
  piorun: "neg",
  nagroda: "pos",
  kara: "neg",
};

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function zeroWeights(): number[][] {
  return [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
}

function textSpan(className: string, text: string): HTMLSpanElement {
  const element = document.createElement("span");
  element.className = className;
  element.textContent = text;
  return element;
}

function miniBrain(state: AppState, event: GameEvent): SVGSVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "log-brain");
  const citizen =
    event.citizen === null ? undefined : state.world?.citizens.find((item) => item.id === event.citizen);
  const change = event.change;
  renderBrain(svg, {
    mini: true,
    inputs: citizen ? [citizen.glod, citizen.zmeczenie, citizen.strach, 0] : [0, 0, 0, 0],
    weights: citizen?.weights ?? zeroWeights(),
    highlight: change ? [change[0], change[1]] : undefined,
    width: 58,
    height: 34,
  });
  return svg;
}

export function createLogView(root: HTMLElement, options: LogOptions): LogView {
  root.classList.add("log-wrap");
  const list = document.createElement("ul");
  list.className = "log";
  const empty = document.createElement("p");
  empty.className = "note";
  empty.textContent = "Kronika czeka na pierwszy tick — zdarzenia pojawią się tutaj.";
  root.append(list, empty);

  let key = "";

  function render(state: AppState): void {
    const events = state.events.slice(0, LIMIT);
    const nextKey = events.map((event) => event.id).join(",");
    if (nextKey === key) return;
    key = nextKey;
    empty.hidden = events.length > 0;
    list.replaceChildren();

    for (const event of events) {
      const row = document.createElement("li");
      row.className = KIND_CLASS[event.kind];
      row.dataset.id = String(event.id);

      const time = textSpan("t", formatDayHour(event.tick));
      const icon = textSpan("i", KIND_ICON[event.kind]);
      const text = textSpan("x", event.text);
      const brain = document.createElement("span");
      brain.className = "m";
      if (event.change !== null) brain.append(miniBrain(state, event));

      row.append(time, icon, text, brain);

      if (event.citizen !== null) {
        const id = event.citizen;
        row.classList.add("clickable");
        row.tabIndex = 0;
        row.setAttribute("role", "button");
        row.title = "klik wybiera ludka";
        row.addEventListener("click", () => options.onSelect(id));
        row.addEventListener("keydown", (keyboard: KeyboardEvent) => {
          if (keyboard.key === "Enter" || keyboard.key === " ") {
            keyboard.preventDefault();
            options.onSelect(id);
          }
        });
      }
      list.append(row);
    }
  }

  return {
    render,
    load(): void {
      fetchEvents(LIMIT)
        .then((events) => options.onEvents(events))
        .catch((error: unknown) => options.onError("Nie udało się wczytać dziennika: " + messageOf(error)));
    },
  };
}
