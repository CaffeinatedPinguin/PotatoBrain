// Guards the import path used by terrain.test.ts: the map drawing module must stay loadable in
// node (d3 is imported, but no DOM is touched until renderMap is called).

import { test } from "node:test";
import assert from "node:assert/strict";
import * as pixel from "../src/pixel.ts";

test("the map module loads without a DOM", () => {
  assert.equal(typeof pixel.renderMap, "function");
  assert.equal(typeof pixel.renderPortrait, "function");
});
