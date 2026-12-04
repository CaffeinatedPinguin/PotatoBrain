// Learning curve: p_work_storm over the whole run. GET /api/metrics seeds the series, SSE ticks add
// one sample each, storms are shaded and anything above 2000 samples is bucket-averaged first.

import * as d3 from "d3";
import { fetchMetrics } from "../api.ts";
import type { Metric } from "../api.ts";
import { dayHour, formatPercent } from "../domain.ts";
import { MAX_CURVE_POINTS, curveExtent, downsampleMetrics, stormRanges } from "../series.ts";
import type { AppState } from "../store.ts";

export interface CurveOptions {
  onMetrics(metrics: Metric[]): void;
  onError(message: string): void;
}

export interface CurveView {
  render(state: AppState): void;
  load(): void;
}

const WIDTH = 520;
/** Phone viewBox: at ~333 CSS px a 11 px label lands above 10 px on screen. */
const NARROW_WIDTH = 330;
const HEIGHT = 190;
const MARGIN = { top: 24, right: 14, bottom: 22, left: 42 };

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function createCurveView(root: HTMLElement, options: CurveOptions): CurveView {
  root.classList.add("curve-wrap");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "curve");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "krzywa uczenia: szansa PRACUJ w burzy");
  root.append(svg);

  let key = "";

  function render(state: AppState): void {
    const all = state.metrics;
    const data = downsampleMetrics(all, MAX_CURVE_POINTS);
    const width = window.matchMedia("(max-width: 420px)").matches ? NARROW_WIDTH : WIDTH;
    const nextKey = data.length + ":" + (data[data.length - 1]?.tick ?? -1) + ":" + width;
    if (nextKey === key) return;
    key = nextKey;

    const chart = d3.select(svg);
    chart.attr("viewBox", "0 0 " + width + " " + HEIGHT).attr("width", "100%");
    chart.selectAll("*").remove();

    if (data.length === 0) {
      chart
        .append("text")
        .attr("class", "curve-note")
        .attr("x", width / 2)
        .attr("y", HEIGHT / 2)
        .attr("text-anchor", "middle")
        .text("Brak danych — krzywa pojawi się po pierwszym ticku.");
      return;
    }

    const innerWidth = width - MARGIN.left - MARGIN.right;
    const innerHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
    const [first, last] = curveExtent(data);
    const x = d3
      .scaleLinear()
      .domain(first === last ? [first - 1, last + 1] : [first, last])
      .range([MARGIN.left, MARGIN.left + innerWidth]);
    const maxP = d3.max(data, (point) => point.p_work_storm) ?? 0;
    const top = Math.min(1, Math.max(0.1, Math.ceil(maxP * 10) / 10));
    const y = d3.scaleLinear().domain([0, top]).range([MARGIN.top + innerHeight, MARGIN.top]);
    const plot = chart.append("g");

    // Storm shading first, so the line sits on top of it.
    plot
      .selectAll<SVGRectElement, { fromTick: number; toTick: number }>("rect.storm-band")
      .data(stormRanges(all))
      .join("rect")
      .attr("class", "storm-band")
      .attr("x", (range) => x(range.fromTick))
      .attr("y", MARGIN.top)
      .attr("width", (range) => Math.max(2, x(range.toTick) - x(range.fromTick)))
      .attr("height", innerHeight);

    for (const value of [0, top / 2, top]) {
      plot
        .append("line")
        .attr("class", "curve-grid")
        .attr("x1", MARGIN.left)
        .attr("x2", MARGIN.left + innerWidth)
        .attr("y1", y(value))
        .attr("y2", y(value));
      plot
        .append("text")
        .attr("class", "curve-axis")
        .attr("x", MARGIN.left - 6)
        .attr("y", y(value) + 4)
        .attr("text-anchor", "end")
        .text(formatPercent(value));
    }

    const line = d3
      .line<Metric>()
      .x((point) => x(point.tick))
      .y((point) => y(point.p_work_storm));
    plot
      .append("path")
      .datum(data)
      .attr("class", "curve-line")
      .attr("fill", "none")
      .attr("d", line);

    const labels = [data[0], data[Math.floor(data.length / 2)], data[data.length - 1]];
    const anchors = ["start", "middle", "end"];
    labels.forEach((point, index) => {
      plot
        .append("text")
        .attr("class", "curve-axis")
        .attr("x", x(point.tick))
        .attr("y", HEIGHT - 6)
        .attr("text-anchor", anchors[index])
        .text("D" + dayHour(point.tick).day);
    });

    chart
      .append("text")
      .attr("class", "curve-title")
      .attr("x", MARGIN.left)
      .attr("y", 14)
      .text("szansa 🌾 w ⛈️");
    chart
      .append("text")
      .attr("class", "curve-axis")
      .attr("x", width - MARGIN.right)
      .attr("y", 14)
      .attr("text-anchor", "end")
      .text("cieniowanie = burza");
  }

  return {
    render,
    load(): void {
      // Read the whole run page by page: the server returns oldest-first pages after `since`.
      const all: Metric[] = [];
      const page = (since: number): void => {
        fetchMetrics(since, 5000)
          .then((metrics) => {
            if (metrics.length === 0) {
              options.onMetrics(all);
              return;
            }
            all.push(...metrics);
            const nextSince = metrics[metrics.length - 1].tick;
            if (metrics.length < 5000 || nextSince <= since) {
              options.onMetrics(all);
              return;
            }
            page(nextSince);
          })
          .catch((error: unknown) => options.onError("Nie udało się wczytać krzywej: " + messageOf(error)));
      };
      page(0);
    },
  };
}
