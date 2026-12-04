// Character sheet: portrait, stat bars, lesson count and the last decision in plain words.
// Every value is read from the selected citizen and that citizen's decision (if there is one).

import { formatPercent, formatSigned, satisfactionOf } from "../domain.ts";
import { actionMeta, outcomeMeta } from "../labels.ts";
import { hairFor, renderPortrait } from "../pixel.ts";
import { selectedCitizen, selectedDecision } from "../store.ts";
import type { AppState } from "../store.ts";

export interface SheetView {
  render(state: AppState): void;
}

function statBar(icon: string, label: string, value: number, color: string): HTMLElement {
  const row = document.createElement("div");
  row.className = "stat";
  const name = document.createElement("span");
  name.textContent = icon + " " + label;
  const track = document.createElement("span");
  track.className = "stat-track";
  const fill = document.createElement("span");
  fill.style.width = Math.max(0, Math.min(1, value)) * 100 + "%";
  fill.style.background = color;
  track.append(fill);
  const number = document.createElement("b");
  number.textContent = value.toFixed(2);
  row.append(name, track, number);
  return row;
}

export function createSheetView(root: HTMLElement): SheetView {
  root.classList.add("frame");

  const heading = document.createElement("h3");
  const hint = document.createElement("small");
  hint.textContent = "klik na mapie";
  heading.append("KARTA POSTACI", hint);

  const sheet = document.createElement("div");
  sheet.className = "sheet";
  const portrait = document.createElement("div");
  portrait.className = "portrait";
  const portraitSvg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  portrait.append(portraitSvg);

  const details = document.createElement("div");
  const name = document.createElement("div");
  name.className = "name";
  const sub = document.createElement("div");
  sub.className = "sub";
  const stats = document.createElement("div");
  details.append(name, sub, stats);
  sheet.append(portrait, details);

  const doing = document.createElement("div");
  doing.className = "doing";

  root.append(heading, sheet, doing);

  return {
    render(state: AppState): void {
      const citizen = selectedCitizen(state);
      const decision = selectedDecision(state);

      if (citizen === null) {
        name.textContent = "—";
        sub.textContent = "wybierz ludka na mapie";
        stats.replaceChildren();
        portraitSvg.replaceChildren();
        doing.textContent = "⚡ Ostatnia tura: brak danych — szanse: ?";
        return;
      }

      name.textContent = citizen.name;
      sub.textContent = (state.world?.tick ?? 0) + " lekcji (nauk po nagrodzie)";
      renderPortrait(portraitSvg, hairFor(citizen.id), decision?.action ?? 0);

      stats.replaceChildren(
        statBar("❤️", "zadowolenie", satisfactionOf(citizen), "#4ade80"),
        statBar("🍞", "głód", citizen.glod, "#f59e0b"),
        statBar("💤", "zmęczenie", citizen.zmeczenie, "#a78bfa"),
        statBar("😨", "strach", citizen.strach, "#60a5fa"),
      );

      doing.replaceChildren();
      const prefix = document.createElement("span");
      prefix.textContent = "⚡ Ostatnia tura: ";
      doing.append(prefix);

      if (decision === null) {
        const empty = document.createElement("span");
        empty.textContent = "brak decyzji — szanse: ?";
        doing.append(empty);
        return;
      }

      const action = actionMeta(decision.action);
      const outcome = outcomeMeta(decision.outcome);
      const storm = (decision.inputs[3] ?? 0) > 0;
      const text = document.createElement("span");
      text.textContent =
        action.icon +
        " " +
        action.label +
        " (" +
        formatPercent(decision.p_before) +
        ")" +
        (storm ? " w burzy" : "") +
        " → " +
        outcome.icon +
        " " +
        outcome.label +
        " → ";
      const reward = document.createElement("span");
      reward.className = decision.reward < 0 ? "neg" : decision.reward > 0 ? "pos" : "";
      reward.textContent = formatSigned(decision.reward);
      doing.append(text, reward);
    },
  };
}
