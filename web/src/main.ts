// Entry point: build the views once, then push every store change into them. The server is the
// only source of truth; controls post to /api/control and the SSE stream brings new worlds.

import { fetchState, openStream, sendControl } from "./api.ts";
import type { ControlAction } from "./api.ts";
import type { AppState } from "./store.ts";
import { createStore } from "./store.ts";
import { createBanner, createHud } from "./views/hud.ts";
import type { TabName } from "./views/hud.ts";
import { createMapView } from "./views/map.ts";
import { createSheetView } from "./views/sheet.ts";
import { createExamView } from "./views/exam.ts";
import { createBrainPanel } from "./views/brainPanel.ts";
import { createLogView } from "./views/log.ts";
import { createCurveView } from "./views/curve.ts";
import { createLabView } from "./views/lab.ts";
import { createCodexView } from "./views/codex.ts";

function required<T extends Element>(selector: string): T {
  const element = document.querySelector<T>(selector);
  if (element === null) throw new Error("Brak elementu " + selector + " w index.html");
  return element;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

const store = createStore();
const sections = Array.from(document.querySelectorAll<HTMLElement>("section[data-view]"));
const banner = createBanner();
const streamError = required<HTMLParagraphElement>("#stream-error");

function showTab(tab: TabName): void {
  for (const section of sections) section.hidden = section.dataset.view !== tab;
}

const hud = createHud(required<HTMLElement>("#hud"), {
  onTab: showTab,
  onControl: (action: ControlAction, value?: number) => {
    void sendControl(action, value)
      .then((clock) => store.applyClock(clock))
      .catch((error: unknown) => store.setStreamError(messageOf(error)));
  },
});

const map = createMapView(required<SVGSVGElement>("#map"), (id) => store.select(id));
const sheet = createSheetView(required<HTMLElement>("#sheet"));
const exam = createExamView(required<HTMLElement>("#exam"), {
  onSelect: (id) => store.select(id),
  onError: (message) => store.setStreamError(message),
});
const brainPanel = createBrainPanel(required<HTMLElement>("#brain-panel"));
const log = createLogView(required<HTMLElement>("#log"), {
  onSelect: (id) => store.select(id),
  onEvents: (events) => store.applyEvents(events),
  onError: (message) => store.setStreamError(message),
});
const curve = createCurveView(required<HTMLElement>("#curve"), {
  onMetrics: (metrics) => store.applyMetrics(metrics),
  onError: (message) => store.setStreamError(message),
});
const lab = createLabView(required<HTMLElement>("#lab"));
const codex = createCodexView(required<HTMLElement>("#codex"));

required<HTMLElement>("#banner").append(banner.element);

const views: Array<[string, { render(state: AppState): void }]> = [
  ["HUD", hud],
  ["baner", banner],
  ["mapa", map],
  ["karta", sheet],
  ["dziennik ocen", exam],
  ["mózg", brainPanel],
  ["kronika", log],
  ["krzywa", curve],
  ["lab", lab],
  ["księga", codex],
];

function render(state: AppState): void {
  const failures: string[] = [];
  for (const [name, view] of views) {
    try {
      view.render(state);
    } catch (error) {
      const reason = "Błąd widoku " + name + ": " + messageOf(error);
      console.error(reason, error);
      failures.push(reason);
    }
  }
  const visibleError = state.streamError ?? failures[0] ?? null;
  streamError.hidden = visibleError === null;
  streamError.textContent = visibleError ?? "";
  // Report once through the store so the existing Polish error bar keeps the message; the
  // equality guard stops a permanently broken view from re-rendering in a loop.
  if (failures.length > 0 && state.streamError !== visibleError) store.setStreamError(visibleError);
}

store.subscribe(render);
render(store.getState());

function connect(): void {
  openStream({
    onState: (state) => store.applyState(state),
    onTick: (payload) => store.applyTick(payload),
    onClock: (clock) => store.applyClock(clock),
    onStatus: (payload) => store.applyStatus(payload),
    onError: (error) => store.setStreamError(error instanceof Error ? error.message : "Połączenie z serwerem zostało przerwane."),
  });
}

void fetchState()
  .then((state) => store.applyState(state))
  .catch((error: unknown) => store.setStreamError(messageOf(error)))
  .finally(() => {
    connect();
    log.load();
    curve.load();
    exam.load();
  });
