// Labels, icons and dark-theme colors for everything the UI draws.
// Colors come from docs/specs/visual-language.md (dark column).
// Satisfaction weights and the granary capacity live here so the UI has one source of truth.

export interface InputMeta {
  icon: string;
  label: string;
}

export interface ActionMeta {
  icon: string;
  label: string;
}

export interface OutcomeMeta {
  icon: string;
  label: string;
}

export interface StatColors {
  satisfaction: string;
  hunger: string;
  fatigue: string;
  fear: string;
}

export interface Palette {
  input: string;
  positive: string;
  negative: string;
  zero: string;
  bias: string;
  reward: string;
  punishment: string;
  actions: [string, string, string];
  stats: StatColors;
  background: string;
  panel: string;
  edge: string;
  highlight: string;
  ink: string;
  muted: string;
  gold: string;
}

export const COLORS: Palette = {
  input: "#60a5fa",
  positive: "#4ade80",
  negative: "#f87171",
  zero: "#64748b",
  bias: "#9ca3af",
  reward: "#4ade80",
  punishment: "#f87171",
  actions: ["#fbbf24", "#a78bfa", "#2dd4bf"],
  stats: {
    satisfaction: "#4ade80",
    hunger: "#f59e0b",
    fatigue: "#a78bfa",
    fear: "#60a5fa",
  },
  background: "#0b0d12",
  panel: "#151922",
  edge: "#2b3240",
  highlight: "#3a4356",
  ink: "#e5e7eb",
  muted: "#94a3b8",
  gold: "#fbbf24",
};

export const INPUTS: InputMeta[] = [
  { icon: "🍞", label: "głód" },
  { icon: "💤", label: "zmęczenie" },
  { icon: "😨", label: "strach" },
  { icon: "⛈️", label: "burza" },
];

export const ACTIONS: ActionMeta[] = [
  { icon: "🌾", label: "PRACUJ" },
  { icon: "🏠", label: "ODPOCZYWAJ" },
  { icon: "🥣", label: "JEDZ" },
];

export type Outcome = "praca" | "piorun" | "odpoczynek" | "posilek" | "pusty_spichlerz";

export const OUTCOMES: Record<Outcome, OutcomeMeta> = {
  praca: { icon: "🌾", label: "praca" },
  piorun: { icon: "⚡", label: "piorun" },
  odpoczynek: { icon: "🏠", label: "odpoczynek" },
  posilek: { icon: "🥣", label: "posiłek" },
  pusty_spichlerz: { icon: "🍞", label: "pusty spichlerz" },
};

export interface SatisfactionWeights {
  hunger: number;
  fatigue: number;
  fear: number;
}

// Satisfaction = 1 - (hunger*glod + fatigue*zmeczenie + fear*strach).
export const SATISFACTION_WEIGHTS: SatisfactionWeights = {
  hunger: 0.35,
  fatigue: 0.25,
  fear: 0.4,
};

export const GRANARY_CAPACITY = 100;

export function actionMeta(action: number): ActionMeta {
  return ACTIONS[action] ?? ACTIONS[0];
}

export function inputMeta(input: number): InputMeta {
  return INPUTS[input] ?? INPUTS[0];
}

export function outcomeMeta(outcome: Outcome): OutcomeMeta {
  return OUTCOMES[outcome];
}

export function actionColor(action: number): string {
  return COLORS.actions[action] ?? COLORS.actions[0];
}
