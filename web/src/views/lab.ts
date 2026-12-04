// LAB: four input sliders seeded from the selected villager, an action choice, a reward slider and
// the server learning rate. Every change posts to /api/lab after a short debounce; the answer is
// drawn as a waterfall, the expanded formula, before->after probability bars and the brain after
// learning with a ghost of the old weights. A 409/422 answer is shown in plain Polish.

import { HttpError, runLab } from "../api.ts";
import type { LabRequest, LabResult } from "../api.ts";
import { renderBrain } from "../brain.ts";
import { formatPercent, formatSigned } from "../domain.ts";
import { ACTIONS, COLORS, INPUTS, actionColor, actionMeta } from "../labels.ts";
import { selectedCitizen, selectedDecision } from "../store.ts";
import type { AppState } from "../store.ts";

export interface LabView {
  render(state: AppState): void;
}

interface Slider {
  input: HTMLInputElement;
  value: HTMLSpanElement;
}

const SVG_NS = "http://www.w3.org/2000/svg";
const DEBOUNCE_MS = 180;

function svgElement<K extends keyof SVGElementTagNameMap>(name: K): SVGElementTagNameMap[K] {
  return document.createElementNS(SVG_NS, name);
}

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

function frame(title: string, hint: string): { root: HTMLElement; body: HTMLElement } {
  const root = element("div", "frame");
  const heading = element("h3");
  heading.append(title);
  const small = element("small", "", hint);
  heading.append(small);
  const body = element("div");
  root.append(heading, body);
  return { root, body };
}

function messageOf(error: unknown): string {
  if (error instanceof HttpError) {
    if (error.status === 409) return "🔒 Mózg niegotowy (409): poczekaj, aż sim/brain.py przejdzie sprawdzenie.";
    if (error.status === 422) return "⚠️ Błąd w sim/brain.py (422): " + error.message;
    return "Błąd serwera (" + error.status + "): " + error.message;
  }
  return error instanceof Error ? error.message : String(error);
}

function colorFor(value: number): string {
  if (Math.abs(value) < 1e-9) return COLORS.zero;
  return value > 0 ? COLORS.positive : COLORS.negative;
}

function signedTerm(value: number): string {
  return value < 0 ? "(" + formatSigned(value) + ")" : formatSigned(value);
}

function topDelta(before: number[][], after: number[][]): [number, number] | undefined {
  let best: [number, number] | undefined;
  let bestValue = 1e-9;
  for (let action = 0; action < 3; action += 1) {
    for (let input = 0; input < 4; input += 1) {
      const delta = Math.abs((after[action]?.[input] ?? 0) - (before[action]?.[input] ?? 0));
      if (delta > bestValue) {
        bestValue = delta;
        best = [action, input];
      }
    }
  }
  return best;
}

/** Terms of one action, cumulative to its score, as the mockup's waterfall. */
function drawWaterfall(
  holder: HTMLElement,
  inputs: number[],
  weights: number[],
  terms: number[],
  bias: number,
  score: number,
  action: number,
): void {
  holder.replaceChildren();
  const rows = inputs.map((value, index) => ({
    label: INPUTS[index].icon + " " + INPUTS[index].label,
    term: terms[index] ?? value * (weights[index] ?? 0),
  }));
  rows.push({ label: "bias", term: bias });

  const width = 340;
  const rowHeight = 22;
  const top = 8;
  const height = top + (rows.length + 1) * rowHeight + 8;
  const zero = width * 0.58;
  const maxAbs = Math.max(0.1, ...rows.map((row) => Math.abs(row.term)), Math.abs(score));
  const scale = (width * 0.34) / maxAbs;

  const svg = svgElement("svg");
  svg.setAttribute("class", "wf");
  svg.setAttribute("viewBox", "0 0 " + width + " " + height);
  svg.setAttribute("width", "100%");
  svg.setAttribute("shape-rendering", "crispEdges");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "waterfall akcji " + actionMeta(action).label);

  const axis = svgElement("line");
  axis.setAttribute("x1", String(zero));
  axis.setAttribute("x2", String(zero));
  axis.setAttribute("y1", "4");
  axis.setAttribute("y2", String(height - 4));
  axis.setAttribute("stroke", "#475569");
  svg.append(axis);

  let from = 0;
  rows.forEach((row, index) => {
    const y = top + index * rowHeight;
    const to = from + row.term;
    const bar = svgElement("rect");
    bar.setAttribute("x", String(Math.min(zero + from * scale, zero + to * scale)));
    bar.setAttribute("y", String(y));
    bar.setAttribute("width", String(Math.max(2, Math.abs(row.term * scale))));
    bar.setAttribute("height", "15");
    bar.setAttribute("fill", colorFor(row.term));
    svg.append(bar);

    const label = svgElement("text");
    label.setAttribute("class", "wf-l");
    label.setAttribute("x", "4");
    label.setAttribute("y", String(y + 12));
    label.textContent = row.label;
    svg.append(label);

    const value = svgElement("text");
    value.setAttribute("class", "wf-v");
    value.setAttribute("x", String(width - 4));
    value.setAttribute("y", String(y + 12));
    value.setAttribute("fill", colorFor(row.term));
    value.textContent = formatSigned(row.term);
    svg.append(value);
    from = to;
  });

  const totalY = top + rows.length * rowHeight + 2;
  const total = svgElement("rect");
  total.setAttribute("x", String(Math.min(zero, zero + score * scale)));
  total.setAttribute("y", String(totalY));
  total.setAttribute("width", String(Math.max(2, Math.abs(score * scale))));
  total.setAttribute("height", "17");
  total.setAttribute("fill", actionColor(action));
  svg.append(total);

  const totalLabel = svgElement("text");
  totalLabel.setAttribute("class", "wf-l");
  totalLabel.setAttribute("x", "4");
  totalLabel.setAttribute("y", String(totalY + 14));
  totalLabel.setAttribute("font-weight", "700");
  totalLabel.textContent = "= " + actionMeta(action).label;
  svg.append(totalLabel);

  const totalValue = svgElement("text");
  totalValue.setAttribute("class", "wf-v");
  totalValue.setAttribute("x", String(width - 4));
  totalValue.setAttribute("y", String(totalY + 14));
  totalValue.setAttribute("font-weight", "700");
  totalValue.textContent = formatSigned(score);
  svg.append(totalValue);

  holder.append(svg);
}

function drawProbabilityBars(holder: HTMLElement, before: number[], after: number[] | undefined): void {
  holder.replaceChildren();
  ACTIONS.forEach((meta, action) => {
    const row = element("div", "pbar");
    const name = element("span", "", meta.icon + " " + meta.label);
    name.style.color = actionColor(action);
    const track = element("span", "stat-track");
    if (after) {
      const ghost = element("span", "ghost");
      ghost.style.width = Math.max(0, Math.min(1, before[action] ?? 0)) * 100 + "%";
      ghost.style.background = actionColor(action);
      track.append(ghost);
    }
    const live = element("span");
    const liveValue = after ? after[action] ?? 0 : before[action] ?? 0;
    live.style.width = Math.max(0, Math.min(1, liveValue)) * 100 + "%";
    live.style.background = actionColor(action);
    track.append(live);
    const number = element("b");
    number.textContent = after
      ? formatPercent(before[action] ?? 0) + "→" + formatPercent(liveValue)
      : formatPercent(liveValue);
    row.append(name, track, number);
    holder.append(row);
  });
}

export function createLabView(root: HTMLElement): LabView {
  root.classList.add("lab");

  const inputsFrame = frame("WEJŚCIA", "start z wybranego ludka");
  const sliders: Slider[] = INPUTS.map((meta, index) => {
    const wrapper = element("div", "slider");
    const label = element("label");
    const name = element("span", "", meta.icon + " " + meta.label);
    const value = element("span", "", "0.00");
    label.append(name, value);
    const input = document.createElement("input");
    input.type = "range";
    input.min = "0";
    input.max = "1";
    input.step = "0.01";
    input.value = "0";
    input.dataset.input = String(index);
    wrapper.append(label, input);
    inputsFrame.body.append(wrapper);
    return { input, value };
  });

  const actionHeading = element("h3", "lab-heading", "AKCJA");
  const actionRow = element("div", "actions");
  const actionButtons: HTMLButtonElement[] = ACTIONS.map((meta, index) => {
    const button = element("button", "btn", meta.icon + " " + meta.label);
    button.type = "button";
    button.dataset.action = String(index);
    actionRow.append(button);
    return button;
  });
  inputsFrame.body.append(actionHeading, actionRow);

  const rewardBlock = element("div", "slider");
  const rewardLabel = element("label");
  const rewardName = element("span", "", "test nagrody");
  const rewardValue = element("span", "", "0.00");
  rewardLabel.append(rewardName, rewardValue);
  const rewardInput = document.createElement("input");
  rewardInput.type = "range";
  rewardInput.min = "-1";
  rewardInput.max = "1";
  rewardInput.step = "0.01";
  rewardInput.value = "0";
  rewardBlock.append(rewardLabel, rewardInput);
  inputsFrame.body.append(rewardBlock);

  const lrLine = element("div", "sub lr", "lr = —");
  const lockNote = element("p", "lab-note");
  const errorNote = element("p", "lab-error");
  errorNote.hidden = true;
  errorNote.setAttribute("role", "alert");
  inputsFrame.body.append(lrLine, lockNote, errorNote);

  const forwardFrame = frame("FORWARD", "—");
  const waterfallHolder = element("div", "wf-holder");
  const formula = element("div", "code", "—");
  forwardFrame.body.append(waterfallHolder, formula);

  const learnFrame = frame("SOFTMAX → LEARN", "przed → po");
  const probHolder = element("div", "pbars");
  const brainHolder = element("div", "brain-holder");
  const brainSvg = svgElement("svg");
  brainHolder.append(brainSvg);
  learnFrame.body.append(probHolder, brainHolder);

  root.append(inputsFrame.root, forwardFrame.root, learnFrame.root);

  let state: AppState | null = null;
  let seededCitizen: number | null = null;
  let inputs: number[] = [0, 0, 0, 0];
  let action = 0;
  let reward = 0;
  let result: LabResult | null = null;
  let error: string | null = null;
  let timer: number | null = null;
  /** The exact request the visible result answers, so a tick cannot mix old weights with new ones. */
  let sent: { weights: number[][]; biases: number[]; inputs: number[]; action: number } | null = null;
  let requestSeq = 0;
  let wasReady = false;

  const forwardHint = forwardFrame.root.querySelector<HTMLElement>("h3 small");

  function canRun(): boolean {
    return state !== null && state.brain.ready && selectedCitizen(state) !== null;
  }

  function cancelTimer(): void {
    if (timer !== null) {
      window.clearTimeout(timer);
      timer = null;
    }
  }

  function syncControls(): void {
    if (state === null) return;
    sliders.forEach((slider, index) => {
      const value = inputs[index] ?? 0;
      slider.input.value = String(value);
      slider.value.textContent = value.toFixed(2);
    });
    rewardInput.value = String(reward);
    rewardValue.textContent = formatSigned(reward);
    actionButtons.forEach((button, index) => button.classList.toggle("on", index === action));
    lrLine.textContent = "lr = " + state.learningRate.toFixed(2) + " (z serwera)";
    if (forwardHint) forwardHint.textContent = actionMeta(action).icon + " " + actionMeta(action).label;
  }

  function describe(errorValue: unknown): string {
    return messageOf(errorValue);
  }

  async function post(): Promise<void> {
    const current = state;
    if (current === null) return;
    const citizen = selectedCitizen(current);
    if (citizen === null || !current.brain.ready) return;
    const snapshot = {
      weights: citizen.weights.map((row) => row.slice()),
      biases: citizen.biases.slice(),
      inputs: inputs.slice(),
      action,
    };
    const request: LabRequest = {
      weights: snapshot.weights,
      biases: snapshot.biases,
      inputs: snapshot.inputs,
      action: snapshot.action,
      reward,
      lr: current.learningRate,
    };
    const seq = ++requestSeq;
    try {
      const next = await runLab(request);
      if (seq !== requestSeq || state === null || !state.brain.ready) return;
      if (selectedCitizen(state)?.id !== citizen.id) return;
      result = next;
      sent = snapshot;
      error = null;
    } catch (failure: unknown) {
      if (seq !== requestSeq || state === null || !state.brain.ready) return;
      if (selectedCitizen(state)?.id !== citizen.id) return;
      result = null;
      sent = null;
      error = describe(failure);
    }
    draw();
  }

  function schedule(delay = DEBOUNCE_MS): void {
    cancelTimer();
    // Any answer still in flight describes the old controls, so ignore it from now on.
    requestSeq += 1;
    if (!canRun()) return;
    timer = window.setTimeout(() => {
      timer = null;
      void post();
    }, delay);
  }

  function seed(next: AppState, citizenId: number): void {
    const citizen = selectedCitizen(next);
    if (citizen === null) return;
    const decision = selectedDecision(next);
    const storm = (next.world?.storm_hours_left ?? 0) > 0 ? 1 : 0;
    inputs = [citizen.glod, citizen.zmeczenie, citizen.strach, storm];
    action = decision?.action ?? 0;
    reward = decision?.reward ?? 0;
    seededCitizen = citizenId;
    result = null;
    sent = null;
    error = null;
    syncControls();
    schedule(0);
  }

  function draw(): void {
    if (state === null) return;
    const citizen = selectedCitizen(state);
    const ready = state.brain.ready;
    const usable = ready && citizen !== null;
    lrLine.textContent = "lr = " + state.learningRate.toFixed(2) + " (z serwera)";

    for (const slider of sliders) slider.input.disabled = !usable;
    for (const button of actionButtons) button.disabled = !usable;
    rewardInput.disabled = !usable;
    root.classList.toggle("lab-locked", !usable);

    if (!ready) {
      lockNote.textContent =
        "🔒 LAB wstrzymany: mózg niegotowy. " + (state.brain.error ?? "Napisz sim/brain.py, aby zacząć eksperymenty.");
    } else if (citizen === null) {
      lockNote.textContent = "Wybierz ludka na mapie — LAB startuje z jego wejść i wag.";
    } else {
      lockNote.textContent = "Suwaki i nagroda wysyłają POST /api/lab po krótkiej pauzie.";
    }
    errorNote.hidden = error === null;
    errorNote.textContent = error ?? "";

    if (!ready || citizen === null) {
      result = null;
      sent = null;
      waterfallHolder.replaceChildren(element("p", "note", "—"));
      formula.textContent = "—";
      probHolder.replaceChildren();
      renderBrain(brainSvg, {
        inputs: citizen ? [citizen.glod, citizen.zmeczenie, citizen.strach, 0] : [0, 0, 0, 0],
        weights: citizen?.weights ?? [
          [0, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
        ],
        biases: citizen?.biases,
        probsUnknown: true,
        width: 400,
        height: 230,
      });
      return;
    }

    if (result === null) {
      waterfallHolder.replaceChildren(element("p", "note", "Liczę forward…"));
      formula.textContent = "—";
      probHolder.replaceChildren();
      renderBrain(brainSvg, {
        inputs,
        weights: citizen.weights,
        biases: citizen.biases,
        probsUnknown: true,
        width: 400,
        height: 230,
      });
      return;
    }

    const base = sent ?? { weights: citizen.weights, biases: citizen.biases, inputs, action };
    const resultAction = base.action;
    const weightsBefore = base.weights[resultAction] ?? [];
    const bias = base.biases[resultAction] ?? 0;
    const score = result.scores[resultAction] ?? 0;
    const terms = result.terms[resultAction] ?? [];
    drawWaterfall(waterfallHolder, base.inputs, weightsBefore, terms, bias, score, resultAction);

    const parts = base.inputs.map(
      (value, index) => value.toFixed(2) + "×" + signedTerm(weightsBefore[index] ?? 0),
    );
    formula.textContent = parts.join(" + ") + " + " + formatSigned(bias) + " = " + formatSigned(score);

    const after = result.after;
    drawProbabilityBars(probHolder, result.probs, after?.probs);
    renderBrain(brainSvg, {
      inputs: base.inputs,
      weights: after?.weights ?? base.weights,
      biases: after?.biases ?? base.biases,
      ghost: after ? base.weights : undefined,
      probs: after?.probs ?? result.probs,
      highlight: after ? topDelta(base.weights, after.weights) : undefined,
      width: 400,
      height: 230,
    });
  }

  sliders.forEach((slider, index) => {
    slider.input.addEventListener("input", () => {
      inputs[index] = Number(slider.input.value);
      slider.value.textContent = inputs[index].toFixed(2);
      schedule();
    });
  });
  actionButtons.forEach((button, index) => {
    button.addEventListener("click", () => {
      action = index;
      actionButtons.forEach((other, otherIndex) => other.classList.toggle("on", otherIndex === action));
      if (forwardHint) forwardHint.textContent = actionMeta(action).icon + " " + actionMeta(action).label;
      schedule(0);
    });
  });
  rewardInput.addEventListener("input", () => {
    reward = Number(rewardInput.value);
    rewardValue.textContent = formatSigned(reward);
    schedule();
  });

  return {
    render(next: AppState): void {
      state = next;
      const citizen = selectedCitizen(next);
      const becameReady = next.brain.ready && !wasReady;
      wasReady = next.brain.ready;
      if (citizen === null) {
        cancelTimer();
        seededCitizen = null;
        result = null;
        error = null;
      } else if (seededCitizen !== citizen.id) {
        seed(next, citizen.id);
      } else if (!next.brain.ready) {
        cancelTimer();
        result = null;
      } else if (becameReady) {
        // The owner finished sim/brain.py while a villager was already chosen: run once now.
        schedule(0);
      }
      draw();
    },
  };
}
