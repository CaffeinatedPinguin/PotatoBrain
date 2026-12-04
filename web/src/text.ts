// One place for the width estimate of the monospace pixel UI font. Both the map labels and the
// brain product labels need it, and the same numbers are asserted in node tests.

/** Approximate width of one line of text, in the same units as the drawing viewBox. */
export function textWidth(text: string, fontSize: number): number {
  return text.length * fontSize * 0.62;
}
