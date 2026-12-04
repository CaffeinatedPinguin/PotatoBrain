// The top HUD from mockup A: day and hour, storm, granary meter, tabs and the playback controls.
// It only writes text and classes; every number comes from AppState.

import type { ControlAction } from "../api.ts";
import { dayHour, formatGranary, hudControls, needsLessonHint } from "../domain.ts";
import type { AppState } from "../store.ts";

export type TabName = "osada" | "lab" | "ksiega";

export interface HudOptions {
  onControl(action: ControlAction, value?: number): void;
  onTab(tab: TabName): void;
}

export interface HudView {
  render(state: AppState): void;
}

function span(className: string, text = ""): HTMLSpanElement {
  const element = document.createElement("span");
  element.className = className;
  element.textContent = text;
  return element;
}

function button(className: string, text: string, onPress: () => void): HTMLButtonElement {
  const element = document.createElement("button");
  element.type = "button";
  element.className = className;
  element.textContent = text;
  element.addEventListener("click", onPress);
  return element;
}

export function createHud(root: HTMLElement, options: HudOptions): HudView {
  root.classList.add("hud");

  const logo = span("logo", "POTATOBRAIN");
  const day = span("pill day");
  const storm = span("pill storm");
  const granary = span("pill granary");
  const grainText = span("granary-text");
  const meter = span("meter");
  const meterFill = document.createElement("i");
  meter.append(meterFill);
  granary.append(span("granary-icon", "🥣 "), grainText, meter);

  const tabs = document.createElement("div");
  tabs.className = "tabs";
  const tabButtons: Array<[TabName, HTMLButtonElement]> = [];

  const controls = document.createElement("div");
  controls.className = "controls";

  let pausedNow = false;
  const pause = button("btn", "⏸", () => options.onControl(pausedNow ? "resume" : "pause"));
  pause.title = "pauza / wznow";
  const step = button("btn", "⏭", () => options.onControl("step"));
  step.title = "jeden krok";
  const speedButtons: Array<[number, HTMLButtonElement]> = [
    [1, button("btn", "×1", () => options.onControl("speed", 1))],
    [2, button("btn", "×2", () => options.onControl("speed", 2))],
    [3600, button("btn", "⏩ 1h/s", () => options.onControl("speed", 3600))],
  ];
  controls.append(pause, step, ...speedButtons.map(([, element]) => element));

  const setTab = (tab: TabName): void => {
    for (const [name, element] of tabButtons) element.classList.toggle("on", name === tab);
    options.onTab(tab);
  };
  for (const [name, label] of [
    ["osada", "🗺️ OSADA"],
    ["lab", "🧪 LAB"],
    ["ksiega", "📖 KSIĘGA"],
  ] as Array<[TabName, string]>) {
    const element = button("btn", label, () => setTab(name));
    tabButtons.push([name, element]);
    tabs.append(element);
  }
  tabButtons[0][1].classList.add("on");

  root.append(
    logo,
    day,
    storm,
    granary,
    span("grow"),
    tabs,
    span("grow"),
    controls,
  );

  return {
    render(state: AppState): void {
      const { world, clock } = state;
      if (world === null) {
        day.textContent = "DZIEŃ — · —:—";
      } else {
        const { day: dayNumber, hour } = dayHour(world.tick);
        day.textContent = "DZIEŃ " + dayNumber + " · " + String(hour).padStart(2, "0") + ":00";
      }

      const inStorm = world !== null && world.storm_hours_left > 0;
      storm.hidden = !inStorm;
      if (world !== null) storm.textContent = "⛈️ BURZA " + world.storm_hours_left + "h";

      if (world === null) {
        grainText.textContent = "—/100";
        meterFill.style.width = "0%";
      } else {
        grainText.textContent = formatGranary(world.granary);
        meterFill.style.width = Math.max(0, Math.min(100, world.granary)) + "%";
      }

      const paused = clock !== null && clock.paused;
      const speed = clock?.speed ?? 1;
      // Without a ready brain the clock is frozen: every control is disabled and none is lit.
      const controlsState = hudControls(state.brain.ready, paused, speed);
      pausedNow = paused;
      pause.textContent = paused ? "▶" : "⏸";
      pause.disabled = controlsState.disabled;
      pause.classList.toggle("on", controlsState.pauseOn);
      pause.setAttribute("aria-label", paused ? "wznów" : "pauza");
      step.disabled = controlsState.disabled;
      for (const [value, element] of speedButtons) {
        element.disabled = controlsState.disabled;
        element.classList.toggle("on", controlsState.speedOn === value);
      }
    },
  };
}

export interface BannerView {
  element: HTMLElement;
  render(state: AppState): void;
}

/** Shown while the owner's brain is not ready; the world keeps rendering behind it. */
export function createBanner(): BannerView {
  const element = document.createElement("div");
  element.className = "banner";
  element.setAttribute("role", "alert");
  element.hidden = true;

  const title = document.createElement("strong");
  title.textContent = "Mózg niegotowy.";
  const error = document.createElement("span");
  error.className = "banner-error";
  const lesson = document.createElement("p");
  lesson.className = "banner-lesson";
  lesson.textContent = "Napisz sim/brain.py — lekcja: docs/learn/01-neuron.md";
  element.append(title, error, lesson);

  return {
    element,
    render(state: AppState): void {
      const show = state.world !== null && !state.brain.ready;
      element.hidden = !show;
      if (!show) return;
      error.textContent = state.brain.error ?? "brak gotowej funkcji w sim/brain.py";
      // The server error often already names the lesson; add our path only when it does not.
      lesson.hidden = !needsLessonHint(state.brain.error);
    },
  };
}
