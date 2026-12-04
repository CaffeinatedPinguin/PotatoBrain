// Pure parser for the markdown glossary tables in docs/learn/slownik.md. It keeps no DOM and no
// d3 so the parser can be checked with node --test. Markdown links are reduced to their label and
// all emphasis markers are dropped: the codex writes the result with textContent, never innerHTML.

export interface GlossaryEntry {
  /** Section heading the table sits under, e.g. "Budowa sieci". */
  group: string;
  /** Leading emoji of the "Pojęcie" cell, if any. */
  icon: string;
  /** Concept name without markdown or emoji, e.g. "Waga". */
  name: string;
  /** "Co to" column: the definition. */
  definition: string;
  /** "Przykład z ludkiem" column. */
  example: string;
  /** Stage cell with links reduced to labels, e.g. "✔ L1" or "⏳ 2". */
  stage: string;
  /** A "⏳ N" entry waits for a later stage; a "✔" entry is available now. */
  locked: boolean;
  /** The N from "⏳ N", or null for open entries. */
  stageNumber: number | null;
  /** Polish sentence shown instead of the body of a locked entry. */
  stageLabel: string;
}

const HEADING = /^#{1,6}\s+(.+?)\s*$/;
const TABLE_ROW = /^\s*\|/;
const SEPARATOR_CELL = /^:?-{3,}:?$/;

/** Resolve `[label](target)` to `label`, drop emphasis and inline-code markers. */
export function stripMarkdown(text: string): string {
  return text
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\*\*|__/g, "")
    .replace(/`/g, "")
    .replace(/\\([|*_])/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

function splitRow(line: string): string[] {
  let body = line.trim();
  if (body.startsWith("|")) body = body.slice(1);
  if (body.endsWith("|")) body = body.slice(0, -1);
  const cells: string[] = [];
  let current = "";
  for (let index = 0; index < body.length; index += 1) {
    const char = body[index];
    if (char === "\\" && index + 1 < body.length) {
      current += body[index + 1];
      index += 1;
      continue;
    }
    if (char === "|") {
      cells.push(current);
      current = "";
      continue;
    }
    current += char;
  }
  cells.push(current);
  return cells.map((cell) => cell.trim());
}

function isSeparator(line: string): boolean {
  if (!TABLE_ROW.test(line)) return false;
  const cells = splitRow(line);
  return cells.length > 0 && cells.every((cell) => SEPARATOR_CELL.test(cell));
}

function columnOf(headers: string[], ...needles: string[]): number {
  for (const needle of needles) {
    const found = headers.findIndex((header) => header.toLowerCase().includes(needle));
    if (found >= 0) return found;
  }
  return -1;
}

function leadingIcon(cell: string): { icon: string; rest: string } {
  const match = /^([^\p{L}\p{N}]+)/u.exec(cell);
  if (match === null) return { icon: "", rest: cell };
  return { icon: match[1].trim(), rest: cell.slice(match[1].length).trim() };
}

function withoutPictographs(text: string): string {
  return text
    .replace(/[\p{Extended_Pictographic}\uFE0F\u200D]/gu, "")
    .replace(/\s+/g, " ")
    .replace(/\s*\/\s*$/, "")
    .trim();
}

function toEntry(cells: string[], columns: Record<string, number>, group: string): GlossaryEntry | null {
  const pick = (key: string): string => {
    const index = columns[key];
    return index === undefined || index < 0 ? "" : stripMarkdown(cells[index] ?? "");
  };
  const rawName = pick("name");
  if (rawName === "") return null;
  const { icon, rest } = leadingIcon(rawName);
  const stage = pick("stage");
  const locked = stage.includes("⏳");
  const stageMatch = /⏳\s*([0-9]+[a-z]?)/i.exec(stage);
  const stageLabel = locked ? "zobaczysz w etapie " + (stageMatch ? stageMatch[1] : "?") : stage;
  return {
    group,
    icon,
    name: withoutPictographs(rest) || rest,
    definition: pick("definition"),
    example: pick("example"),
    stage,
    locked,
    stageNumber: locked && stageMatch ? Number.parseInt(stageMatch[1], 10) : null,
    stageLabel,
  };
}

/** Read every glossary table row; rows without a "Pojęcie" cell are ignored. */
export function parseGlossary(markdown: string): GlossaryEntry[] {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const entries: GlossaryEntry[] = [];
  let group = "";
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    const heading = HEADING.exec(line.trim());
    if (heading !== null) {
      group = stripMarkdown(heading[1]);
      index += 1;
      continue;
    }
    if (!TABLE_ROW.test(line) || index + 1 >= lines.length || !isSeparator(lines[index + 1])) {
      index += 1;
      continue;
    }

    const headers = splitRow(line).map(stripMarkdown);
    const columns: Record<string, number> = {
      name: columnOf(headers, "pojęcie", "pojecie", "pojęci"),
      definition: columnOf(headers, "co to", "definicja"),
      example: columnOf(headers, "przykład", "przyklad"),
      stage: columnOf(headers, "etap"),
    };

    index += 2;
    while (index < lines.length && TABLE_ROW.test(lines[index])) {
      const entry = toEntry(splitRow(lines[index]), columns, group);
      if (entry !== null) entries.push(entry);
      index += 1;
    }
  }

  return entries;
}
