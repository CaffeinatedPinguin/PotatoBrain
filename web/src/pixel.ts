// Pixel map and sprite drawing, ported from docs/specs/screens/rpg-common.js.
// D3 data joins keep units alive between renders, so a unit that changes area glides to its new
// slot instead of being rebuilt. No framework and no innerHTML of dynamic state.
//
// The geometry helpers below are pure and use absolute viewBox coordinates: the DOM groups carry
// no second translate, so a tile is drawn exactly where its (i, j) says.

import * as d3 from "d3";
import { COLORS, GRANARY_CAPACITY, actionColor } from "./labels.ts";
import { textWidth } from "./text.ts";

export const MAP_TILE = 16;
export const MAP_COLUMNS = 24;
export const MAP_ROWS = 14;

/** CSS font sizes of the map text; pixel.ts picks one with the same media query as MAP_CSS. */
export const MAP_FONT_WIDE = 6;
export const MAP_FONT_NARROW = 12;

export interface MapUnit {
  id: number;
  name: string;
  action: number;
  satisfaction: number;
  x: number;
  y: number;
  selected?: boolean;
  hair?: string;
}

export interface MapModel {
  units: MapUnit[];
  granary: number;
  storm: boolean;
  /** Called when a villager is clicked; the parent stores the new selection. */
  onSelect?: (id: number) => void;
  /** Move time, already capped to 80% of the tick interval (max 1.5 s). */
  moveMs?: number;
}

export interface RectPart {
  key: string;
  x: number;
  y: number;
  w: number;
  h: number;
  fill: string;
}

export interface Tile {
  i: number;
  j: number;
  kind: "grass" | "field" | "path";
}

export interface MapLabel {
  x: number;
  y: number;
  text: string;
}

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface NameFrame extends Box {
  textX: number;
  textY: number;
}

const HAIR = ["#3b2412", "#d6a243", "#1f1f1f", "#8b2c1c", "#9ca3af"];
export const TREE_COORDS: Array<[number, number]> = [
  [0, 0],
  [1, 2],
  [0, 6],
  [1, 11],
  [0, 13],
  [22, 0],
  [23, 3],
  [22, 9],
  [23, 12],
  [20, 13],
  [9, 0],
  [12, 1],
];

// 8 x 10 sprite: H hair, S skin, E eye, T tunic, L legs, B boots.
const SPRITE = [
  "..HHHH..",
  ".HHHHHH.",
  ".HSSSSH.",
  ".SESSES.",
  "..SSSS..",
  ".TTTTTT.",
  "STTTTTTS",
  ".TTTTTT.",
  ".LL..LL.",
  ".BB..BB.",
];

const MAP_CSS = `
.pixel-map { image-rendering: pixelated; display:block; width:100%; height:auto }
.map-tag { font:700 7px monospace; fill:#fff; text-anchor:middle; paint-order:stroke; stroke:#000; stroke-width:2px; letter-spacing:1px }
.map-name { font:700 6px monospace; fill:#fbbf24; text-anchor:middle }
@media (max-width: 420px) {
  /* 12px in a 384-unit viewBox is above 10 px on a 375 px screen (see report). */
  .map-tag, .map-name { font-size:12px }
}
.cursor { animation: pb-bob .6s steps(2) infinite }
@keyframes pb-bob { 50% { transform: translateY(2px) } }
.bolt { animation: pb-flash 2.4s steps(1) infinite }
@keyframes pb-flash { 0%,6% { opacity:1 } 7%,100% { opacity:0 } }
`;

function px(x: number, y: number, w: number, h: number, fill: string, key: string): RectPart {
  return { key, x, y, w, h, fill };
}

function noise(i: number, j: number): number {
  return ((i * 73856093) ^ (j * 19349663)) & 7;
}

function grassParts(i: number, j: number): RectPart[] {
  const x = i * MAP_TILE;
  const y = j * MAP_TILE;
  const n = noise(i, j);
  return [
    px(x, y, MAP_TILE, MAP_TILE, (i + j) % 2 ? "#3d7a35" : "#417f38", "base"),
    px(x + 2 + n, y + 3, 2, 2, "#56a046", "light"),
    px(x + 10 - n, y + 11, 2, 2, "#2f6329", "dark"),
  ];
}

function fieldParts(i: number, j: number): RectPart[] {
  const x = i * MAP_TILE;
  const y = j * MAP_TILE;
  const parts = [px(x, y, MAP_TILE, MAP_TILE, "#c99a2e", "base")];
  for (let k = 0; k < 4; k += 1) {
    parts.push(px(x + 1 + k * 4, y + 2 + (k % 2) * 2, 2, 10, "#e0b545", "crop-" + k));
    parts.push(px(x + 1 + k * 4, y + 12, 2, 2, "#8a6a1c", "stub-" + k));
  }
  return parts;
}

function pathParts(i: number, j: number): RectPart[] {
  const x = i * MAP_TILE;
  const y = j * MAP_TILE;
  return [
    px(x, y, MAP_TILE, MAP_TILE, "#9a7b4f", "base"),
    px(x + 4 + noise(i, j), y + 6, 2, 2, "#7d6240", "stone"),
  ];
}

/** Absolute rectangles of one tile; callers must not add a tile translate. */
export function tileParts(tile: Tile): RectPart[] {
  if (tile.kind === "field") return fieldParts(tile.i, tile.j);
  if (tile.kind === "path") return pathParts(tile.i, tile.j);
  return grassParts(tile.i, tile.j);
}

/** Absolute rectangles of one tree, planted on tile (i, j). */
export function treeParts(i: number, j: number): RectPart[] {
  const x = i * MAP_TILE;
  const y = j * MAP_TILE;
  return [
    px(x + 6, y + 10, 4, 6, "#5b3a1e", "trunk"),
    px(x + 2, y + 2, 12, 9, "#1f5a2a", "crown"),
    px(x + 4, y, 8, 3, "#27703a", "top"),
    px(x + 4, y + 3, 3, 3, "#3c8f4f", "shine"),
  ];
}

export function houseParts(): RectPart[] {
  const x = 14 * MAP_TILE;
  const y = 2 * MAP_TILE;
  const W = 5 * MAP_TILE;
  const parts: RectPart[] = [];
  for (let row = 0; row < 4; row += 1) {
    parts.push(
      px(x - 4 + row * 4, y + row * 6, W + 8 - row * 8, 6, row % 2 ? "#9b2f25" : "#b23a2e", "roof-" + row),
    );
  }
  parts.push(px(x, y + 24, W, 30, "#8b5a2b", "wall"));
  parts.push(px(x, y + 24, W, 2, "#6b4320", "wall-top"));
  for (let k = 0; k < 5; k += 1) {
    parts.push(px(x + k * 16, y + 26, 1, 28, "#6b4320", "beam-" + k));
  }
  parts.push(px(x + 34, y + 36, 12, 18, "#3d2412", "door"));
  parts.push(px(x + 8, y + 32, 12, 10, "#fde68a", "window-a"));
  parts.push(px(x + 60, y + 32, 12, 10, "#fde68a", "window-b"));
  parts.push(px(x + 13, y + 32, 2, 10, "#6b4320", "frame-a"));
  parts.push(px(x + 65, y + 32, 2, 10, "#6b4320", "frame-b"));
  return parts;
}

export function granaryParts(fill: number): RectPart[] {
  const x = 10 * MAP_TILE;
  const y = 10 * MAP_TILE;
  const W = 4 * MAP_TILE;
  const parts = [
    px(x - 4, y, W + 8, 11, "#5b3415", "roof"),
    px(x, y + 11, W, 34, "#7c4a1e", "wall"),
  ];
  for (let k = 0; k < 8; k += 1) {
    parts.push(px(x + k * 8, y + 11, 1, 34, "#5b3415", "beam-" + k));
  }
  parts.push(px(x + 4, y + 14, W - 8, 5, "#111", "gauge-bg"));
  parts.push(px(x + 4, y + 14, (W - 8) * Math.max(0, Math.min(1, fill)), 5, "#fbbf24", "gauge-fill"));
  parts.push(px(x + 22, y + 26, 20, 19, "#3d2412", "door"));
  return parts;
}

function spritePixels(hair: string, tunic: string): RectPart[] {
  const scale = 2;
  const colors: Record<string, string> = {
    H: hair,
    S: "#f2c39b",
    E: "#1f1f1f",
    T: tunic,
    L: "#3f3f46",
    B: "#1c1917",
  };
  const parts: RectPart[] = [];
  SPRITE.forEach((row, r) => {
    for (let c = 0; c < row.length; c += 1) {
      const fill = colors[row[c]];
      if (fill) parts.push(px(c * scale, r * scale, scale, scale, fill, "px-" + r + "-" + c));
    }
  });
  return parts;
}

export function hairFor(id: number): string {
  return HAIR[id % HAIR.length];
}

// --- pure map geometry ------------------------------------------------------------------------

export function buildTiles(): Tile[] {
  const tiles: Tile[] = [];
  for (let j = 0; j < MAP_ROWS; j += 1) {
    for (let i = 0; i < MAP_COLUMNS; i += 1) {
      const field = i >= 2 && i <= 8 && j >= 3 && j <= 8;
      const path = (j === 9 && i >= 8 && i <= 15) || (i === 15 && j >= 6 && j <= 9);
      tiles.push({ i, j, kind: field ? "field" : path ? "path" : "grass" });
    }
  }
  return tiles;
}

/** Place names in clear bands: above the field and house, below the granary wall. */
export function mapLabels(): MapLabel[] {
  return [
    { x: 5.5 * MAP_TILE, y: 2.2 * MAP_TILE, text: "POLE" },
    { x: 16.5 * MAP_TILE, y: 1.6 * MAP_TILE, text: "DOM" },
    { x: 12 * MAP_TILE, y: 13.9 * MAP_TILE, text: "SPICHLERZ" },
  ];
}

export function labelBox(label: MapLabel, fontSize: number): Box {
  const w = textWidth(label.text, fontSize);
  return { x: label.x - w / 2, y: label.y - fontSize, w, h: fontSize };
}

/**
 * Frame around the selected villager's name. The sprite is 16 units wide, the name is centred
 * under it, and the frame grows with the text so it never clips a long name.
 */
export function nameFrame(name: string, fontSize: number): NameFrame {
  const w = textWidth(name, fontSize) + 6;
  return { x: 8 - w / 2, y: 20, w, h: fontSize + 4, textX: 8, textY: 20 + fontSize + 1 };
}

// --- D3 helpers -------------------------------------------------------------------------------

type SvgRoot = d3.Selection<SVGSVGElement, unknown, null, undefined>;

function ensureStyle(root: SvgRoot, className: string, css: string): void {
  root
    .selectAll<SVGStyleElement, null>("style." + className)
    .data([null])
    .join("style")
    .attr("class", className)
    .text(css);
}

function layer(root: SvgRoot, name: string): d3.Selection<SVGGElement, null, SVGSVGElement, unknown> {
  return root
    .selectAll<SVGGElement, null>("g.layer-" + name)
    .data([null])
    .join("g")
    .attr("class", "layer-" + name);
}

function drawRects<GElement extends d3.BaseType, D, PElement extends d3.BaseType, PDatum>(
  parent: d3.Selection<GElement, D, PElement, PDatum>,
  parts: RectPart[],
  className: string,
): void {
  parent
    .selectAll<SVGRectElement, RectPart>("rect." + className)
    .data(parts, (part) => part.key)
    .join("rect")
    .attr("class", className)
    .attr("x", (part) => part.x)
    .attr("y", (part) => part.y)
    .attr("width", (part) => part.w)
    .attr("height", (part) => part.h)
    .attr("fill", (part) => part.fill);
}

function drawMapLabels(parent: d3.Selection<SVGGElement, null, SVGSVGElement, unknown>): void {
  parent
    .selectAll<SVGTextElement, MapLabel>("text.map-tag")
    .data(mapLabels(), (label) => label.text)
    .join("text")
    .attr("class", "map-tag")
    .attr("x", (label) => label.x)
    .attr("y", (label) => label.y)
    .text((label) => label.text);
}

/** Draw or update the whole settlement. Safe to call on every tick. */
export function renderMap(svg: SVGSVGElement, model: MapModel): void {
  const root: SvgRoot = d3.select(svg);
  const narrow = typeof window !== "undefined" && window.matchMedia("(max-width: 420px)").matches;
  const nameFont = narrow ? MAP_FONT_NARROW : MAP_FONT_WIDE;
  root
    .attr("class", "pixel-map")
    .attr("viewBox", "0 0 " + MAP_COLUMNS * MAP_TILE + " " + MAP_ROWS * MAP_TILE)
    .attr("width", "100%")
    .attr("shape-rendering", "crispEdges")
    .attr("role", "img")
    .attr("aria-label", "mapa osady");
  ensureStyle(root, "pb-map-style", MAP_CSS);

  // Tile parts are already absolute; a translate here would shift the terrain twice.
  const terrainLayer = layer(root, "terrain");
  terrainLayer
    .selectAll<SVGGElement, Tile>("g.tile")
    .data(buildTiles(), (tile) => tile.i + "," + tile.j)
    .join("g")
    .attr("class", "tile")
    .each((tile, index, nodes) => {
      drawRects(d3.select(nodes[index]), tileParts(tile), "part");
    });

  const treeLayer = layer(root, "trees");
  treeLayer
    .selectAll<SVGGElement, [number, number]>("g.tree")
    .data(TREE_COORDS, (coords) => coords[0] + "," + coords[1])
    .join("g")
    .attr("class", "tree")
    .each((coords, index, nodes) => {
      drawRects(d3.select(nodes[index]), treeParts(coords[0], coords[1]), "part");
    });

  const buildingLayer = layer(root, "buildings");
  const house = buildingLayer
    .selectAll<SVGGElement, string>("g.house")
    .data(["house"])
    .join("g")
    .attr("class", "house");
  drawRects(house, houseParts(), "part");

  const granary = buildingLayer
    .selectAll<SVGGElement, number>("g.granary")
    .data([model.granary])
    .join("g")
    .attr("class", "granary");
  drawRects(granary, granaryParts(model.granary / GRANARY_CAPACITY), "part");

  const weather = layer(root, "weather");
  weather.attr("pointer-events", "none");
  weather.attr("opacity", model.storm ? 1 : 0);
  weather
    .selectAll<SVGRectElement, null>("rect.storm-overlay")
    .data([null])
    .join("rect")
    .attr("class", "storm-overlay")
    .attr("width", MAP_COLUMNS * MAP_TILE)
    .attr("height", MAP_ROWS * MAP_TILE)
    .attr("fill", "#0b1220")
    .attr("opacity", 0.42);
  const rain = Array.from({ length: 70 }, (_, index) => index);
  weather
    .selectAll<SVGRectElement, number>("rect.rain")
    .data(rain)
    .join("rect")
    .attr("class", "rain")
    .attr("x", (index) => (index * 61) % (MAP_COLUMNS * MAP_TILE))
    .attr("y", (index) => (index * 37) % (MAP_ROWS * MAP_TILE))
    .attr("width", 1)
    .attr("height", 5)
    .attr("fill", "#cbd5e1");
  const bolt = weather
    .selectAll<SVGGElement, null>("g.bolt")
    .data([null])
    .join("g")
    .attr("class", "bolt");
  drawRects(
    bolt,
    [
      px(5.6 * MAP_TILE, 0, 3, 20, "#fde047", "a"),
      px(5.6 * MAP_TILE - 4, 20, 7, 3, "#fde047", "b"),
      px(5.6 * MAP_TILE - 4, 23, 3, 22, "#fde047", "c"),
      px(5.6 * MAP_TILE - 8, 45, 7, 3, "#fde047", "d"),
      px(5.6 * MAP_TILE - 8, 48, 3, 30, "#fde047", "e"),
    ],
    "part",
  );

  // Place names sit above the terrain but below the villagers, so a name never covers a person.
  const labels = layer(root, "labels");
  drawMapLabels(labels);

  const unitLayer = layer(root, "units");
  const units = unitLayer
    .selectAll<SVGGElement, MapUnit>("g.unit")
    .data(model.units, (unit) => String(unit.id))
    .join("g")
    .attr("class", "unit")
    .style("cursor", "pointer")
    .on("click", (event: MouseEvent, unit: MapUnit) => {
      event.stopPropagation();
      model.onSelect?.(unit.id);
    });
  units
    .each(function () {
      d3.interrupt(this);
    })
    .transition()
    .duration(model.moveMs ?? 1500)
    .attr("transform", (unit) => "translate(" + unit.x * MAP_TILE + "," + unit.y * MAP_TILE + ")");

  units.each((unit, index, nodes) => {
    const group = d3.select<SVGGElement, MapUnit>(nodes[index]);
    const saturation = Math.max(0, Math.min(1, unit.satisfaction));
    const barColor = saturation > 0.8 ? COLORS.positive : saturation > 0.6 ? "#facc15" : COLORS.negative;
    drawRects(group, spritePixels(unit.hair ?? hairFor(unit.id), actionColor(unit.action)), "pixel");

    const cursor = group
      .selectAll<SVGGElement, MapUnit>("g.cursor")
      .data((item) => (item.selected ? [item] : []))
      .join("g")
      .attr("class", "cursor");
    drawRects(
      cursor,
      [px(5, -17, 6, 2, "#fff", "a"), px(6, -15, 4, 2, "#fff", "b"), px(7, -13, 2, 2, "#fff", "c")],
      "cursor-part",
    );

    group
      .selectAll<SVGRectElement, MapUnit>("rect.shadow")
      .data([unit])
      .join("rect")
      .attr("class", "shadow")
      .attr("x", -1)
      .attr("y", -7)
      .attr("width", 18)
      .attr("height", 4)
      .attr("fill", "#0b0b0b");
    group
      .selectAll<SVGRectElement, MapUnit>("rect.sat-bg")
      .data([unit])
      .join("rect")
      .attr("class", "sat-bg")
      .attr("x", 0)
      .attr("y", -6)
      .attr("width", 16)
      .attr("height", 2)
      .attr("fill", "#0b0b0b");
    group
      .selectAll<SVGRectElement, MapUnit>("rect.sat-fill")
      .data([unit])
      .join("rect")
      .attr("class", "sat-fill")
      .attr("x", 0)
      .attr("y", -6)
      .attr("width", 16 * saturation)
      .attr("height", 2)
      .attr("fill", barColor);

    // The frame follows the name length, so a long name cannot spill out of its background.
    const frame = nameFrame(unit.name, nameFont);
    group
      .selectAll<SVGRectElement, MapUnit>("rect.name-bg")
      .data((item) => (item.selected ? [item] : []))
      .join("rect")
      .attr("class", "name-bg")
      .attr("x", frame.x)
      .attr("y", frame.y)
      .attr("width", frame.w)
      .attr("height", frame.h)
      .attr("fill", "#0b0b0b")
      .attr("stroke", "#fbbf24");
    group
      .selectAll<SVGTextElement, MapUnit>("text.unit-name")
      .data((item) => (item.selected ? [item] : []), (item) => String(item.id))
      .join("text")
      .attr("class", "unit-name map-name")
      .attr("x", frame.textX)
      .attr("y", frame.textY)
      .text((item) => item.name);
  });

  // The selected villager is drawn last, so neighbours can never cover their name.
  units.filter((unit) => unit.selected === true).raise();

  // Storm dims the whole settlement, so the weather layer sits above the villagers.
  weather.raise();
}

/** Draw a single 8x10 villager sprite into a small svg (portrait, log row). */
export function renderPortrait(svg: SVGSVGElement, hair: string, action: number): void {
  const root: SvgRoot = d3.select(svg);
  root
    .attr("viewBox", "0 0 16 20")
    .attr("width", "100%")
    .attr("shape-rendering", "crispEdges")
    .attr("role", "img")
    .attr("aria-label", "portret ludka");
  drawRects(root, spritePixels(hair, actionColor(action)), "portrait-pixel");
}
