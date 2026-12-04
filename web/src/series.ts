// Pure operations on the learning-curve series. No DOM and no d3, so the downsampling budget can be
// checked with node --test. Buckets keep every storm and the first/last tick.

import type { Metric } from "./api.ts";

export const MAX_CURVE_POINTS = 2000;

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let sum = 0;
  for (const value of values) sum += value;
  return sum / values.length;
}

/**
 * Reduce a metric series to at most `maxPoints` samples by averaging fixed-size buckets. The first
 * bucket keeps the first tick and the last bucket keeps the newest tick, so the line still spans
 * the whole run. A bucket is a storm if any sample in it had a storm, which keeps short storms
 * visible in the shading.
 */
export function downsampleMetrics(metrics: readonly Metric[], maxPoints = MAX_CURVE_POINTS): Metric[] {
  const source = metrics.filter((metric) => Number.isFinite(metric.tick));
  if (maxPoints < 2 || source.length <= maxPoints) return source.slice();

  const bucketSize = Math.ceil(source.length / maxPoints);
  const result: Metric[] = [];
  for (let start = 0; start < source.length; start += bucketSize) {
    const bucket = source.slice(start, start + bucketSize);
    result.push({
      tick: start === 0 ? bucket[0].tick : bucket[bucket.length - 1].tick,
      p_work_storm: mean(bucket.map((metric) => metric.p_work_storm)),
      avg_satisfaction: mean(bucket.map((metric) => metric.avg_satisfaction)),
      avg_reward: mean(bucket.map((metric) => metric.avg_reward)),
      granary: mean(bucket.map((metric) => metric.granary)),
      storm: bucket.some((metric) => metric.storm),
      actions: [0, 1, 2].map((action) => mean(bucket.map((metric) => metric.actions[action] ?? 0))),
    });
  }
  return result;
}

export interface StormRange {
  fromTick: number;
  toTick: number;
}

/** Axis extent of the learning curve: from the first tick of the run to the newest one. */
export function curveExtent(metrics: readonly Metric[]): [number, number] {
  if (metrics.length === 0) return [0, 0];
  return [metrics[0].tick, metrics[metrics.length - 1].tick];
}

/** Consecutive storm samples become one shaded range; a one-sample storm is still a range. */
export function stormRanges(metrics: readonly Metric[]): StormRange[] {
  const ranges: StormRange[] = [];
  let open: StormRange | null = null;
  for (const metric of metrics) {
    if (metric.storm) {
      if (open === null) open = { fromTick: metric.tick, toTick: metric.tick };
      else open.toTick = metric.tick;
    } else if (open !== null) {
      ranges.push(open);
      open = null;
    }
  }
  if (open !== null) ranges.push(open);
  return ranges;
}
