import { test } from "node:test";
import assert from "node:assert/strict";

import {
  MAP_FONT_NARROW,
  MAP_FONT_WIDE,
  MAP_COLUMNS,
  MAP_ROWS,
  MAP_TILE,
  TREE_COORDS,
  buildTiles,
  granaryParts,
  houseParts,
  labelBox,
  mapLabels,
  nameFrame,
  tileParts,
  treeParts,
} from "../src/terrain.ts";
import type { Box, RectPart } from "../src/pixel.ts";
import { assignSlots } from "../src/domain.ts";

const MAP_WIDTH = MAP_COLUMNS * MAP_TILE;
const MAP_HEIGHT_PX = MAP_ROWS * MAP_TILE;

function settlementParts(): RectPart[] {
  const parts: RectPart[] = [];
  for (const tile of buildTiles()) parts.push(...tileParts(tile));
  for (const [i, j] of TREE_COORDS) parts.push(...treeParts(i, j));
  parts.push(...houseParts(), ...granaryParts(0.5));
  return parts;
}

function overlaps(left: Box, right: Box): boolean {
  return (
    left.x < right.x + right.w &&
    right.x < left.x + left.w &&
    left.y < right.y + right.h &&
    right.y < left.y + left.h
  );
}

test("the terrain is drawn once, inside the 384x224 viewBox", () => {
  const parts = settlementParts(0.5);
  assert.ok(parts.length > 300, "the whole settlement is present");
  for (const part of parts) {
    assert.ok(part.x >= 0 && part.y >= 0, part.key + " starts outside the map: " + part.x + "," + part.y);
    assert.ok(part.x + part.w <= MAP_WIDTH, part.key + " overflows the right edge");
    assert.ok(part.y + part.h <= MAP_HEIGHT_PX, part.key + " overflows the bottom edge");
  }
});

test("POLE is anchored on the field block, not on shifted terrain", () => {
  const pole = mapLabels().find((label) => label.text === "POLE");
  assert.ok(pole !== undefined);
  const field = buildTiles().filter((tile) => tile.kind === "field");
  assert.ok(field.length > 0);
  const left = Math.min(...field.map((tile) => tile.i)) * MAP_TILE;
  const right = (Math.max(...field.map((tile) => tile.i)) + 1) * MAP_TILE;
  const top = Math.min(...field.map((tile) => tile.j)) * MAP_TILE;
  assert.ok(pole.x >= left && pole.x <= right, "the label is over the field columns");
  assert.ok(pole.y <= top && pole.y >= top - MAP_TILE, "the label hugs the field's top edge");
});

test("place names never touch a villager's satisfaction bar or selected name", () => {
  const citizens = Array.from({ length: 12 }, (_, id) => ({ id }));
  const variants = [
    Array.from({ length: 12 }, () => 0),
    Array.from({ length: 12 }, () => 1),
    Array.from({ length: 12 }, () => 2),
    Array.from({ length: 12 }, (_, id) => id % 3),
  ];
  for (const actions of variants) {
    const decisions = citizens.map((citizen, index) => ({ citizen: citizen.id, action: actions[index] }));
    const slots = assignSlots(citizens, decisions);
    for (const fontSize of [MAP_FONT_WIDE, MAP_FONT_NARROW]) {
      const labels = mapLabels().map((label) => labelBox(label, fontSize));
      for (const slot of slots) {
        const x = slot.x * MAP_TILE;
        const y = slot.y * MAP_TILE;
        const bar: Box = { x, y: y - 7, w: MAP_TILE, h: 9 };
        const cursor: Box = { x: x + 5, y: y - 17, w: 6, h: 4 };
        const frame = nameFrame("Henryk", fontSize);
        const name: Box = { x: x + frame.x, y: y + frame.y, w: frame.w, h: frame.h };
        for (const label of labels) {
          assert.ok(!overlaps(label, bar), "place name over a satisfaction bar at " + x + "," + y);
          assert.ok(!overlaps(label, cursor), "place name over the selection cursor at " + x + "," + y);
          assert.ok(!overlaps(label, name), "place name over a selected name at " + x + "," + y);
        }
      }
    }
  }
});

test("the selected name frame grows with the text at both font sizes", () => {
  for (const fontSize of [MAP_FONT_WIDE, MAP_FONT_NARROW]) {
    const short = nameFrame("Ania", fontSize);
    const long = nameFrame("Henryk", fontSize);
    assert.ok(long.w > short.w, "a longer name needs a wider frame");
    for (const frame of [short, long]) {
      assert.ok(frame.textX > frame.x && frame.textX < frame.x + frame.w);
      assert.ok(frame.textY > frame.y && frame.textY <= frame.y + frame.h);
    }
  }
});
