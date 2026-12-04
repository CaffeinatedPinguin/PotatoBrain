// Entry point for the pure map geometry used by web/tests/terrain.test.ts. The helpers live next
// to the drawing code in pixel.ts (no DOM inside them) so the map has a single source of truth.

export {
  MAP_COLUMNS,
  MAP_FONT_NARROW,
  MAP_FONT_WIDE,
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
} from "./pixel.ts";
