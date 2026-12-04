import { test } from "node:test";
import assert from "node:assert/strict";

import type { Metric } from "../src/api.ts";
import { MAX_CURVE_POINTS, curveExtent, downsampleMetrics } from "../src/series.ts";
import { MAX_METRICS, mergeMetrics } from "../src/store.ts";

function metric(tick: number): Metric {
  return {
    tick,
    p_work_storm: (tick % 100) / 100,
    avg_satisfaction: 0.7,
    avg_reward: 0.03,
    granary: 64,
    storm: tick % 97 === 0,
    actions: [4, 4, 4],
  };
}

test("the whole learning run survives sampling, from the first to the last tick", () => {
  const run = Array.from({ length: 8000 }, (_, tick) => metric(tick));

  const display = downsampleMetrics(run, MAX_CURVE_POINTS);
  assert.ok(display.length <= MAX_CURVE_POINTS, "the line is sampled for drawing");
  assert.deepEqual(curveExtent(display), [0, 7999], "the axis still spans the whole run");

  const kept = mergeMetrics([], run);
  assert.ok(kept.length <= MAX_METRICS, "the store is bounded");
  assert.deepEqual(curveExtent(kept), [0, 7999], "the store keeps the oldest and the newest tick");
  for (let index = 1; index < kept.length; index += 1) {
    assert.ok(kept[index].tick > kept[index - 1].tick, "ticks stay ordered");
  }
});

test("a later page of metrics extends the series without dropping the beginning", () => {
  const first = Array.from({ length: 100 }, (_, tick) => metric(tick));
  const later = Array.from({ length: 100 }, (_, index) => metric(100 + index));
  const merged = mergeMetrics(first, later);
  assert.deepEqual(curveExtent(merged), [0, 199]);
  assert.equal(merged.length, 200);
});
