// Brain drawing, ported from docs/specs/screens/rpg-common.js. D3 data joins key edges by
// (action, input), so a weight change moves the same line: the old value stays as a faint ghost
// and the changed edge pulses once.
//
// Layout (same left-to-right order as the lessons):
// inputs -> weighted edges -> action neurons with probability bars and biases.

import * as d3 from "d3";
import {
  BRAIN_HEIGHT,
  BRAIN_WIDTH_WIDE,
  brainLayout,
  brainWidthFor,
  placeProductLabels,
} from "./brainLayout.ts";
import type { BrainEdgeLabel, PlacedProduct } from "./brainLayout.ts";
import { ACTIONS, COLORS, INPUTS } from "./labels.ts";
import { formatPercent, formatSigned } from "./domain.ts";

export interface BrainModel {
  inputs: number[];
  weights: number[][];
  biases?: number[];
  ghost?: number[][];
  probs?: number[];
  /** Brain not ready: draw the action neurons but write "?" instead of a made-up chance. */
  probsUnknown?: boolean;
  chosen?: number;
  highlight?: [number, number];
  products?: boolean;
  focus?: number;
  /** Step 5: keep the drawn action bright and fade the other action neurons. */
  dimmed?: boolean;
  /** Optional marker drawn next to the chosen action, e.g. "🎲". */
  marker?: string;
  mini?: boolean;
  width?: number;
  height?: number;
}

interface EdgeDatum {
  a: number;
  i: number;
  w: number;
}

const BRAIN_CSS = `
.brain text { font-family: ui-monospace, Consolas, monospace }
.bn-val { font-size:12px; font-weight:700; fill:#fff; text-anchor:middle }
.bn-in { font-size:12px; fill:#93c5fd; text-anchor:end }
.bn-icon { font-size:15px; text-anchor:middle }
.bn-act { font-size:11px; font-weight:700; letter-spacing:.5px }
.bn-pct { font-size:11px; font-weight:700; fill:#e5e7eb }
.bn-bias { font-size:10px; fill:#9ca3af }
.bn-prod { font-size:11px; text-anchor:middle; paint-order:stroke; stroke:#0b0f17; stroke-width:4px; font-weight:700 }
.bn-dice { font-size:14px; text-anchor:end; paint-order:stroke; stroke:#0b0f17; stroke-width:3px }
@media (max-width: 420px) {
  /* 11 px in the 348-unit phone viewBox stays above 10 px even with a scrollbar. */
  .bn-bias, .bn-in { font-size:11px }
}
.pulse { animation: pb-brain-pulse 1s ease-in-out 2 }
@keyframes pb-brain-pulse { 50% { opacity:.25 } }
`;

function wColor(weight: number): string {
  if (Math.abs(weight) < 1e-9) return COLORS.zero;
  return weight > 0 ? COLORS.positive : COLORS.negative;
}

function wWidth(weight: number): number {
  return 1 + 4 * Math.min(1.2, Math.abs(weight));
}

function flatten(matrix: number[][]): EdgeDatum[] {
  const edges: EdgeDatum[] = [];
  matrix.forEach((row, a) => {
    row.forEach((w, i) => {
      edges.push({ a, i, w });
    });
  });
  return edges;
}

function ensureStyle(root: d3.Selection<SVGSVGElement, unknown, null, undefined>): void {
  root
    .selectAll<SVGStyleElement, null>("style.pb-brain-style")
    .data([null])
    .join("style")
    .attr("class", "pb-brain-style")
    .text(BRAIN_CSS);
}

/** Draw or update a brain. Safe to call on every tick; weights animate. */
export function renderBrain(svg: SVGSVGElement, model: BrainModel): void {
  const mini = model.mini === true;
  // A phone forces the narrow viewBox even when a view asks for a wider desktop one (codex 620).
  const narrow = typeof window !== "undefined" && window.matchMedia("(max-width: 420px)").matches;
  const W = brainWidthFor(model.width ?? BRAIN_WIDTH_WIDE, narrow && !mini);
  const H = model.height ?? BRAIN_HEIGHT;
  const layout = brainLayout(W, H, mini);
  const x0 = layout.x0;
  const x1 = layout.x1;
  const iy = layout.iy;
  const ay = layout.ay;
  const inputIndexes = [0, 1, 2, 3];
  const actionIndexes = [0, 1, 2];
  const inputs = model.inputs;
  const probs = model.probs ?? [1 / 3, 1 / 3, 1 / 3];
  const hot = (edge: EdgeDatum): boolean =>
    model.highlight !== undefined && model.highlight[0] === edge.a && model.highlight[1] === edge.i;
  const faded = (index: number): number => (model.dimmed === true && model.chosen !== index ? 0.28 : 1);

  const root: d3.Selection<SVGSVGElement, unknown, null, undefined> = d3.select(svg);
  root
    .attr("class", "brain")
    .attr("viewBox", "0 0 " + W + " " + H)
    .attr("width", "100%")
    .attr("role", "img")
    .attr("aria-label", "mózg ludka");
  ensureStyle(root);

  // Ghost edges: the weights from before learning.
  const ghostData = model.ghost ? flatten(model.ghost) : [];
  root
    .selectAll<SVGLineElement, EdgeDatum>("line.edge-ghost")
    .data(ghostData, (edge) => edge.a + "-" + edge.i)
    .join("line")
    .attr("class", "edge-ghost")
    .attr("x1", layout.edge.x1)
    .attr("y1", (edge) => iy(edge.i))
    .attr("x2", layout.edge.x2)
    .attr("y2", (edge) => ay(edge.a))
    .attr("stroke", (edge) => wColor(edge.w))
    .attr("stroke-width", (edge) => wWidth(edge.w))
    .attr("opacity", 0.18);

  // Live edges, keyed so the same DOM line animates from the old weight to the new one.
  const edges = root
    .selectAll<SVGLineElement, EdgeDatum>("line.edge")
    .data(flatten(model.weights), (edge) => edge.a + "-" + edge.i)
    .join("line")
    .attr("class", "edge");
  // d3 7's bundle is side-effect free; calling d3.interrupt keeps the d3-transition module
  // (and its selection.prototype.interrupt/transition patch) in the build.
  edges.each(function () {
    d3.interrupt(this);
  });
  edges
    .transition()
    .duration(400)
    .attr("x1", layout.edge.x1)
    .attr("y1", (edge) => iy(edge.i))
    .attr("x2", layout.edge.x2)
    .attr("y2", (edge) => ay(edge.a))
    .attr("stroke", (edge) => wColor(edge.w))
    .attr("stroke-width", (edge) => wWidth(edge.w) * (hot(edge) ? 1.7 : 1))
    .attr("opacity", (edge) => (model.focus !== undefined && model.focus !== edge.a ? 0.15 : 1));
  edges.classed("pulse", hot);
  edges.attr("stroke-dasharray", (edge) => (Math.abs(edge.w) < 1e-9 ? "3 3" : null));

  // Products: input x weight, written only in the strip between the two columns.
  const productLabels: Array<BrainEdgeLabel & { fill: string }> = [];
  if (model.products && !mini) {
    flatten(model.weights).forEach((edge) => {
      if (model.focus !== undefined && model.focus !== edge.a) return;
      const value = inputs[edge.i] ?? 0;
      const product = value * edge.w;
      productLabels.push({
        a: edge.a,
        i: edge.i,
        text: value.toFixed(1) + "×" + formatSigned(edge.w) + "=" + formatSigned(product),
        fill: wColor(product),
      });
    });
  }
  const productFills = new Map(productLabels.map((label) => [label.a + "-" + label.i, label.fill]));
  root
    .selectAll<SVGTextElement, PlacedProduct>("text.bn-prod")
    .data(placeProductLabels(layout, productLabels), (product) => product.a + "-" + product.i)
    .join("text")
    .attr("class", "bn-prod")
    .attr("x", (product) => product.x)
    .attr("y", (product) => product.y + product.h / 2)
    .attr("fill", (product) => productFills.get(product.a + "-" + product.i) ?? COLORS.zero)
    .text((product) => product.text);

  // Input neurons.
  const inputNodes = root
    .selectAll<SVGRectElement, number>("rect.node-input")
    .data(inputIndexes, (index) => String(index))
    .join("rect")
    .attr("class", "node-input");
  inputNodes
    .each(function () {
      d3.interrupt(this);
    })
    .transition()
    .duration(300)
    .attr("x", x0 - (mini ? 3 : 16))
    .attr("y", (index) => iy(index) - (mini ? 3 : 14))
    .attr("width", mini ? 6 : 32)
    .attr("height", mini ? 6 : 28)
    .attr("fill", COLORS.input)
    .attr("fill-opacity", (index) => 0.12 + 0.7 * (inputs[index] ?? 0.5))
    .attr("stroke", COLORS.input)
    .attr("stroke-width", mini ? 1 : 2);

  root
    .selectAll<SVGTextElement, number>("text.bn-val")
    .data(mini ? [] : inputIndexes, (index) => String(index))
    .join("text")
    .attr("class", "bn-val")
    .attr("x", x0)
    .attr("y", (index) => iy(index) + 5)
    .text((index) => (inputs[index] ?? 0.5).toFixed(1));
  root
    .selectAll<SVGTextElement, number>("text.bn-in")
    .data(mini ? [] : inputIndexes, (index) => String(index))
    .join("text")
    .attr("class", "bn-in")
    .attr("x", x0 - 24)
    .attr("y", (index) => iy(index) + 5)
    .text((index) => INPUTS[index].icon + " " + INPUTS[index].label);

  // Action neurons.
  const actionNodes = root
    .selectAll<SVGRectElement, number>("rect.node-action")
    .data(actionIndexes, (index) => String(index))
    .join("rect")
    .attr("class", "node-action");
  actionNodes
    .each(function () {
      d3.interrupt(this);
    })
    .transition()
    .duration(300)
    .attr("x", x1 - (mini ? 4 : 17))
    .attr("y", (index) => ay(index) - (mini ? 4 : 17))
    .attr("width", mini ? 8 : 34)
    .attr("height", mini ? 8 : 34)
    .attr("fill", (index) => COLORS.actions[index])
    .attr("fill-opacity", (index) => (model.probsUnknown ? 0.15 : 0.15 + 0.8 * (probs[index] ?? 0)))
    .attr("stroke", (index) => (model.chosen === index ? "#fff" : COLORS.actions[index]))
    .attr("stroke-width", (index) => (model.chosen === index ? 3 : mini ? 1 : 2))
    .attr("opacity", (index) => faded(index));

  root
    .selectAll<SVGTextElement, number>("text.bn-icon")
    .data(mini ? [] : actionIndexes, (index) => String(index))
    .join("text")
    .attr("class", "bn-icon")
    .attr("x", x1)
    .attr("y", (index) => ay(index) + 6)
    .attr("opacity", (index) => faded(index))
    .text((index) => ACTIONS[index].icon);
  root
    .selectAll<SVGTextElement, number>("text.bn-act")
    .data(mini ? [] : actionIndexes, (index) => String(index))
    .join("text")
    .attr("class", "bn-act")
    .attr("x", x1 + 24)
    .attr("y", (index) => ay(index) - 5)
    .attr("fill", (index) => COLORS.actions[index])
    .attr("opacity", (index) => faded(index))
    .text((index) => ACTIONS[index].label);
  root
    .selectAll<SVGRectElement, number>("rect.prob-bar")
    .data(model.probsUnknown || mini ? [] : actionIndexes, (index) => String(index))
    .join("rect")
    .attr("class", "prob-bar")
    .attr("x", x1 + 24)
    .attr("y", (index) => ay(index) + 1)
    .attr("width", (index) => layout.barWidth * (probs[index] ?? 0))
    .attr("height", 9)
    .attr("fill", (index) => COLORS.actions[index])
    .attr("opacity", (index) => faded(index));
  root
    .selectAll<SVGTextElement, number>("text.bn-pct")
    .data(mini ? [] : actionIndexes, (index) => String(index))
    .join("text")
    .attr("class", "bn-pct")
    .attr("x", (index) =>
      model.probsUnknown ? x1 + 28 : x1 + 28 + layout.barWidth * (probs[index] ?? 0),
    )
    .attr("y", (index) => ay(index) + 10)
    .attr("opacity", (index) => faded(index))
    .text((index) => (model.probsUnknown ? "?" : formatPercent(probs[index] ?? 0)));

  root
    .selectAll<SVGTextElement, number>("text.bn-dice")
    .data(model.marker !== undefined && model.chosen !== undefined ? [model.chosen] : [], (index) => String(index))
    .join("text")
    .attr("class", "bn-dice")
    .attr("x", x1 - 28)
    .attr("y", (index) => ay(index) + 6)
    .text(() => model.marker ?? "🎲");

  const biases = model.biases ?? [];
  root
    .selectAll<SVGTextElement, number>("text.bn-bias")
    .data(mini || biases.length === 0 ? [] : actionIndexes, (index) => String(index))
    .join("text")
    .attr("class", "bn-bias")
    .attr("x", x1 + 24)
    .attr("y", (index) => ay(index) + 24)
    .text((index) => "bias " + formatSigned(biases[index] ?? 0));
}
