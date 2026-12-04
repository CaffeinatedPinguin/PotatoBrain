import { test } from "node:test";
import assert from "node:assert/strict";

import { parseExam, parseMeta } from "../src/api.ts";
import type { ExamMeta, ExamSample } from "../src/api.ts";
import { EXAM_EMPTY, examStructureKey, examTableModel, taskBaseline, toneFor } from "../src/examTable.ts";

const TASKS: ExamMeta["tasks"] = [
  { key: "glodny_jedz", label: "głodny → je", inputs: [0.9, 0.1, 0, 0], action: 2, avoid: false },
  { key: "zmeczony_odpoczywa", label: "zmęczony → odpoczywa", inputs: [0.1, 0.9, 0, 0], action: 1, avoid: false },
  { key: "przestraszony_odpoczywa", label: "przestraszony → odpoczywa", inputs: [0.2, 0.2, 0.8, 1], action: 1, avoid: false },
  { key: "burza_nie_pracuje", label: "burza → nie idzie w pole", inputs: [0.2, 0.2, 0, 1], action: 0, avoid: true },
  { key: "spokojny_pracuje", label: "spokojnie → pracuje", inputs: [0.1, 0.1, 0, 0], action: 0, avoid: false },
];
const META: ExamMeta = { baseline: 40, tasks: TASKS };
function sample(tick: number, tasks: number[], citizens: Array<[number, number[]]>): ExamSample {
  const people = citizens.map(([score, scores], id) => ({ id, score, tasks: scores }));
  return { tick, score: people.reduce((sum, person) => sum + person.score, 0) / people.length, tasks, citizens: people };
}
test("the random brain is computed per task from meta, not hardcoded", () => {
  const normal = taskBaseline(TASKS[0]);
  const avoid = taskBaseline(TASKS[3]);
  assert.ok(Math.abs(normal - 100 / 3) < 1e-9);
  assert.ok(Math.abs(avoid - 200 / 3) < 1e-9);
  assert.equal(toneFor(normal + 20, normal), "good");
  assert.equal(toneFor(normal, normal), "mid");
  assert.equal(toneFor(normal - 10, normal), "bad");
  assert.equal(toneFor(avoid + 20, avoid), "good");
  assert.equal(toneFor(avoid - 10, avoid), "bad");
});
test("the table joins names, colours cells and adds the change since the first sample", () => {
  const first = sample(1, [40, 40, 40, 60, 40], [[40, [40, 40, 40, 60, 40]], [50, [50, 50, 50, 50, 50]]]);
  const current = sample(5, [55, 50, 50, 40, 50], [[60, [60, 50, 50, 40, 50]], [36, [36, 36, 36, 36, 36]]]);
  const model = examTableModel(current, META, first, [{ id: 0, name: "Ania" }, { id: 1, name: "Bartek" }]);

  assert.equal(model.empty, false);
  assert.equal(model.rows[0].name, "Ania");
  assert.equal(model.rows[0].delta, 20);
  assert.equal(model.rows[1].delta, -14);
  assert.equal(model.rows[0].cells[0].tone, "good");
  assert.equal(model.rows[0].cells[3].tone, "bad");
  assert.equal(model.village?.delta, model.village.score - first.score);
  assert.equal(Math.round(model.random.cells[3]), 67);
  assert.equal(model.random.score, 40);});
test("the table structure key survives new scores and names but follows a new row", () => {
  const people = [{ id: 0, name: "Ania" }, { id: 1, name: "Bartek" }];
  const tickOne = sample(1, [40, 40, 40, 60, 40], [[40, [40, 40, 40, 60, 40]], [50, [50, 50, 50, 50, 50]]]);
  const tickTwo = sample(2, [55, 50, 50, 40, 50], [[60, [60, 50, 50, 40, 50]], [36, [36, 36, 36, 36, 36]]]);
  const before = examTableModel(tickOne, META, tickOne, people);
  const after = examTableModel(tickTwo, META, tickOne, people);
  const renamed = examTableModel(tickTwo, META, tickOne, [{ id: 0, name: "Ania K." }, people[1]]);
  assert.equal(examStructureKey(before), examStructureKey(after));
  assert.equal(examStructureKey(before), examStructureKey(renamed));
  const extra = examTableModel(
    sample(2, [50, 50, 50, 50, 50], [[50, [50, 50, 50, 50, 50]], [50, [50, 50, 50, 50, 50]], [50, [50, 50, 50, 50, 50]]]),
    META,
    null,
    people,
  );
  assert.notEqual(examStructureKey(before), examStructureKey(extra));
  assert.match(examStructureKey(examTableModel(null, META, null, [])), /^empty:/);
});
test("without a sample the table is empty and tells the owner to write the brain", () => {
  const model = examTableModel(null, META, null, []);
  assert.equal(model.empty, true);
  assert.equal(model.emptyText, EXAM_EMPTY);
  assert.deepEqual(model.rows, []);
});
test("a missing first sample leaves the change unknown and names fall back to the id", () => {
  const current = sample(5, [50, 50, 50, 50, 50], [[50, [50, 50, 50, 50, 50]]]);
  const model = examTableModel(current, META, null, []);
  assert.equal(model.rows[0].delta, null);
  assert.equal(model.village?.delta, null);
  assert.equal(model.rows[0].name, "#0");
});

test("parseMeta and parseExam guard every exam field", () => {
  const meta = parseMeta({ world_version: "osada-2", exam: META });
  assert.equal(meta.exam.tasks[3].avoid, true);
  assert.throws(
    () => parseMeta({ world_version: "osada-2", exam: { ...META, tasks: TASKS.slice(0, 4) } }),
    /meta\.exam\.tasks: expected an array of length 5/,
  );
  assert.throws(
    () => parseMeta({ world_version: "osada-2", exam: { ...META, tasks: [{ ...TASKS[0], action: 7 }, ...TASKS.slice(1)] } }),
    /meta\.exam\.tasks\[0\]\.action: expected an action 0\.\.2/,
  );
  assert.equal(parseExam(null), null);
  assert.equal(parseExam(undefined), null);  const exam = { tick: 3, score: 42, tasks: [50, 50, 50, 50, 50], citizens: [{ id: 0, score: 42, tasks: [50, 50, 50, 50, 50] }] };
  assert.equal(parseExam(exam)?.citizens[0].score, 42);
  assert.throws(
    () => parseExam({ ...exam, citizens: [{ id: 0, score: 42, tasks: [50, 50] }] }),
    /exam\.citizens\[0\]\.tasks: expected an array of length 5/,
  );
});
