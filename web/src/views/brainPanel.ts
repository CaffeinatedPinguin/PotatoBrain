// Brain panel: ghost of the weights before learning, one pulsing changed edge and the six replay
// steps. It replays the selected villager's decision from world.last_decisions; without a decision
// it still draws the brain but every chance is "?".

import { renderBrain } from "../brain.ts";
import {
  LIVE_STEP,
  liveReplay,
  pickReplayStep,
  replayDecision,
  replayModel,
  replaySteps,
  syncReplay,
  zeroWeights,
} from "../domain.ts";
import type { ReplaySelection } from "../domain.ts";
import { selectedCitizen, selectedDecision } from "../store.ts";
import type { AppState } from "../store.ts";

export interface BrainPanelView {
  render(state: AppState): void;
}

export function createBrainPanel(root: HTMLElement): BrainPanelView {
  root.classList.add("frame");

  const heading = document.createElement("h3");
  const hint = document.createElement("small");
  hint.textContent = "4 wejścia → 3 akcje · 15 liczb";
  heading.append("MÓZG", hint);

  const holder = document.createElement("div");
  holder.className = "brain-holder";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  holder.append(svg);

  const replayRow = document.createElement("div");
  replayRow.className = "replay";
  const label = document.createElement("span");
  label.className = "sub";
  label.textContent = "REPLAY:";
  replayRow.append(label);
  const buttons: HTMLButtonElement[] = [];
  for (let n = 1; n <= 6; n += 1) {
    const element = document.createElement("button");
    element.type = "button";
    element.className = "btn";
    element.textContent = n === LIVE_STEP ? "na żywo" : String(n);
    element.title = n === LIVE_STEP ? "krok 6 · na żywo (najnowsza decyzja)" : "krok " + n + " (zamraża decyzję)";
    element.addEventListener("click", () => {
      replay = pickReplayStep(replay, state === null ? null : selectedDecision(state), n);
      draw();
    });
    buttons.push(element);
    replayRow.append(element);
  }

  const text = document.createElement("div");
  text.className = "replay-text";
  root.append(heading, holder, replayRow, text);

  let state: AppState | null = null;
  let replay: ReplaySelection = liveReplay();

  function draw(): void {
    if (state === null) return;
    const live = selectedDecision(state);
    const decision = replayDecision(replay, live);
    const citizen = selectedCitizen(state);
    const enabled = decision !== null;
    for (const [index, element] of buttons.entries()) {
      element.disabled = !enabled;
      element.classList.toggle("on", enabled && index + 1 === replay.step);
    }

    if (decision === null) {
      const storm = (state.world?.storm_hours_left ?? 0) > 0 ? 1 : 0;
      const inputs = citizen === null ? [0, 0, 0, 0] : [citizen.glod, citizen.zmeczenie, citizen.strach, storm];
      renderBrain(svg, {
        inputs,
        weights: citizen?.weights ?? zeroWeights(),
        biases: citizen?.biases,
        probsUnknown: true,
      });
      text.textContent =
        citizen === null ? "Wybierz ludka na mapie — szanse: ?" : "Brak decyzji w tej turze — szanse: ?";
      return;
    }

    renderBrain(svg, replayModel(decision, replay.step));
    const info = replaySteps(decision, { learningRate: state.learningRate })[replay.step - 1];
    text.textContent = info.title + ": " + info.text;
  }

  return {
    render(next: AppState): void {
      replay = syncReplay(replay, next.selectedId, selectedDecision(next));
      state = next;
      draw();
    },
  };
}
