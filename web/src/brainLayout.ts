// Pure layout of the brain diagram, in viewBox units. The drawing code in brain.ts only asks for
// coordinates, so the phone layout (narrow viewBox, labels between the columns) is tested here
// without a DOM.

import { textWidth } from "./text.ts";

export const BRAIN_WIDTH_WIDE = 420;
/** Narrow panel viewBox: 348 units keeps 11 px labels above 10 px on a 375 px phone. */
export const BRAIN_WIDTH_NARROW = 348;
export const BRAIN_HEIGHT = 250;

/**
 * ViewBox width for a panel. A phone always gets the narrow width, so a desktop width passed by
 * the view cannot shrink the 11 px labels below 10 px in a 334 px panel.
 */
export function brainWidthFor(desktopWidth: number, narrow: boolean): number {
  return narrow ? BRAIN_WIDTH_NARROW : desktopWidth;
}

export interface BrainEdgeLabel {
  a: number;
  i: number;
  text: string;
}

export interface PlacedProduct extends BrainEdgeLabel {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface BrainLayout {
  width: number;
  height: number;
  mini: boolean;
  /** Neuron centres. */
  x0: number;
  x1: number;
  inputHalf: number;
  actionHalf: number;
  /** Edges run from the right edge of the input box to the left edge of the action box. */
  edge: { x1: number; x2: number };
  /** Free strip between both columns, where product labels are allowed. */
  band: { left: number; right: number; width: number; center: number };
  barWidth: number;
  productFont: number;
  iy(i: number): number;
  ay(a: number): number;
}

/** Narrow when the panel is at most a phone width; the codex passes 620 explicitly. */
export function brainLayout(width: number, height: number, mini: boolean): BrainLayout {
  const narrow = !mini && width < 420;
  const x0 = mini ? 10 : narrow ? 106 : 118;
  const x1 = mini ? width - 10 : narrow ? width - 102 : width - 132;
  const inputHalf = mini ? 3 : 16;
  const actionHalf = mini ? 4 : 17;
  const inputRight = x0 + inputHalf;
  const actionLeft = x1 - actionHalf;
  const iy = (i: number): number => (mini ? 7 : 24) + i * ((height - (mini ? 14 : 48)) / 3);
  const ay = (a: number): number => (mini ? 12 : 44) + a * ((height - (mini ? 24 : 88)) / 2);
  return {
    width,
    height,
    mini,
    x0,
    x1,
    inputHalf,
    actionHalf,
    edge: { x1: inputRight, x2: actionLeft },
    band: {
      left: inputRight,
      right: actionLeft,
      width: actionLeft - inputRight,
      center: (inputRight + actionLeft) / 2,
    },
    barWidth: mini ? 0 : narrow ? 44 : 70,
    productFont: 11,
    iy,
    ay,
  };
}

/**
 * Place the 12 "input × weight = product" labels inside the strip between the columns.
 * Horizontal: each label is centred in the strip and clamped inside it.
 * Vertical: labels keep `fontSize + 2` units of air, so they never touch even on narrow screens.
 */
export function placeProductLabels(
  layout: BrainLayout,
  items: ReadonlyArray<BrainEdgeLabel>,
  fontSize = layout.productFont,
): PlacedProduct[] {
  const gap = fontSize + 2;
  const minY = 8 + fontSize / 2;
  const maxY = layout.height - 8 - fontSize / 2;
  const ideal = items.map((item) => ({
    ...item,
    y: layout.iy(item.i) + (layout.ay(item.a) - layout.iy(item.i)) * 0.42,
  }));
  const order = ideal.map((item, index) => ({ item, index })).sort((left, right) => left.item.y - right.item.y);

  // Push down, then lift the whole stack back inside the panel; 12 labels always fit in 250 units.
  let previous = -Infinity;
  for (const { item } of order) {
    item.y = Math.max(item.y, previous + gap);
    previous = item.y;
  }
  const overflow = order.length === 0 ? 0 : order[order.length - 1].item.y - maxY;
  if (overflow > 0) for (const { item } of order) item.y -= overflow;
  const underflow = order.length === 0 ? 0 : minY - order[0].item.y;
  if (underflow > 0) {
    previous = -Infinity;
    for (const { item } of order) {
      item.y = Math.max(item.y + underflow, previous + gap);
      previous = item.y;
    }
  }

  return ideal.map((item) => {
    const w = textWidth(item.text, fontSize);
    const half = w / 2;
    const x =
      w >= layout.band.width
        ? layout.band.center
        : Math.max(layout.band.left + half, Math.min(layout.band.right - half, layout.band.center));
    return { a: item.a, i: item.i, text: item.text, x, y: item.y, w, h: fontSize };
  });
}
