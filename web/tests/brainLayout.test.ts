import { test } from "node:test";
import assert from "node:assert/strict";

import {
  BRAIN_HEIGHT,
  BRAIN_WIDTH_NARROW,
  BRAIN_WIDTH_WIDE,
  brainLayout,
  brainWidthFor,
  placeProductLabels,
} from "../src/brainLayout.ts";
import type { BrainEdgeLabel } from "../src/brainLayout.ts";

function edges(): BrainEdgeLabel[] {
  const items: BrainEdgeLabel[] = [];
  for (let action = 0; action < 3; action += 1) {
    for (let input = 0; input < 4; input += 1) {
      items.push({ a: action, i: input, text: "0.6×−0.80=−0.48" });
    }
  }
  return items;
}

test("the 4x3 product labels stay in the strip between the columns at both widths", () => {
  for (const width of [BRAIN_WIDTH_NARROW, BRAIN_WIDTH_WIDE, 620]) {
    const layout = brainLayout(width, BRAIN_HEIGHT, false);
    const labels = placeProductLabels(layout, edges());
    assert.equal(labels.length, 12);
    for (const label of labels) {
      assert.ok(label.w <= layout.band.width + 1e-9, "a label is wider than the strip");
      assert.ok(label.x - label.w / 2 >= layout.band.left - 1e-9, "label spills into the input column");
      assert.ok(label.x + label.w / 2 <= layout.band.right + 1e-9, "label spills into the action column");
      assert.ok(label.y - label.h / 2 >= 8 - 1e-9, "label leaves the top of the panel");
      assert.ok(label.y + label.h / 2 <= BRAIN_HEIGHT - 8 + 1e-9, "label leaves the bottom of the panel");
    }
    for (let left = 0; left < labels.length; left += 1) {
      for (let right = left + 1; right < labels.length; right += 1) {
        assert.ok(
          Math.abs(labels[left].y - labels[right].y) >= labelHeight(layout) + 1,
          "two labels overlap vertically",
        );
      }
    }
  }
});

function labelHeight(layout: ReturnType<typeof brainLayout>): number {
  return layout.productFont;
}

test("on a phone the 11 px labels stay above 10 px with a scrollbar", () => {
  const layout = brainLayout(BRAIN_WIDTH_NARROW, BRAIN_HEIGHT, false);
  // 375 px viewport, scrollbar 15, main padding 8+8, frame border+padding 4+16, holder 2+4.
  const available = 375 - 15 - 16 - 20 - 6;
  assert.ok(layout.width <= 349, "the narrow viewBox must fit the measured panel width");
  assert.ok((layout.productFont * available) / layout.width >= 10, "labels fall below 10 px on screen");
});

test("every brain width the phone draws keeps 11 px labels above 10 px in a 334 px panel", () => {
  const panel = 334;
  const widths = [400, BRAIN_WIDTH_WIDE, 620].map((desktop) => brainWidthFor(desktop, true));
  for (const width of widths) {
    assert.equal(width, BRAIN_WIDTH_NARROW, "a phone must use the narrow viewBox");
    assert.ok((11 * panel) / width >= 10, "labels fall below 10 px on the phone");
  }
  assert.equal(brainWidthFor(620, false), 620, "a wide screen keeps the requested codex width");
});

test("edges start at the input box border and stop at the action box border", () => {
  for (const width of [BRAIN_WIDTH_NARROW, BRAIN_WIDTH_WIDE, 620]) {
    const layout = brainLayout(width, BRAIN_HEIGHT, false);
    assert.equal(layout.edge.x1, layout.x0 + layout.inputHalf, "edges must not cross the input value");
    assert.equal(layout.edge.x2, layout.x1 - layout.actionHalf, "edges must not cross the action icon");
    assert.ok(layout.edge.x1 < layout.edge.x2);
  }
});

test("the codex keeps its wide viewBox instead of the phone one", () => {
  const narrow = brainLayout(BRAIN_WIDTH_NARROW, BRAIN_HEIGHT, false);
  const codex = brainLayout(620, 260, false);
  assert.ok(narrow.width < codex.width);
  assert.ok(codex.band.width > narrow.band.width);
  assert.equal(codex.edge.x1, codex.x0 + 16);
  assert.equal(codex.edge.x2, codex.x1 - 17);
});
