# Experiment registry

One experiment is one question with a threshold written before the run.

- Index: [registry.md](registry.md). One file per experiment: `EXP-NNN-short-name.md`, from
  [template.md](template.md). Numbers are never reused.
- Status: `planned` → `running` → `done` or `abandoned`. A `planned` entry is committed before the
  first `test` run; hypothesis, threshold and seeds are not edited afterwards.
- Screening runs (3 model seeds, `val`) need no entry and are never cited as results.
- Before a screening or an entry, write one line each: the new knowledge expected and why it is worth its cost.
- Screen with large difficulty jumps until performance fails, then fill in around the drop. Register and run the
  official matrix only on a range that separates the compared architectures; all at the ceiling or floor on `val`
  means no matrix unless the owner accepts a written reason.
- An official result names a known commit with a clean tree.
- Tuning uses `train` and `val` only. A `test` block that influenced a choice is marked burnt and
  replaced.
- Test blocks: [test-ledger.tsv](test-ledger.tsv) records every `test` block and is independent of the
  result directories. `exp_run.sh` and `mem_exp_run.sh` share `scripts/test_ledger.sh`; the row is written
  after all checks and before the first container, so an interrupted run still consumes its block. They
  refuse a repeated experiment and any partial overlap with a recorded episode range; `utc=unknown` marks
  EXP-001/EXP-002 rows backfilled before the ledger existed. A shared block warns, writes
  `test-block-shared-with.txt` and adds an 8th `shared-with:` ledger field; `TEST_BLOCK_KIND=parity|paired`
  records a re-check as such, not as a fresh test, and needs a prior test row for that experiment/block.
  `decisions`, `e1_eval`, `probe` and `mem_e1_eval` need the `--test-block` token for `test` and check its
  delays, episodes and start; `mem_exp_run.sh` also runs the decision checks at unseen delays.
  Known limits: `exp_summary` does not compare runs with the ledger; the explicit `LEDGER` env override remains a
  trust limit; two clones can run a block before the row is committed, and a hand-edited ledger can add a matching
  row (no cryptography).
- Commit the summary table and the manifests; raw traces stay out of git.
- Negative and abandoned results stay in the registry.
- Every entry answers the [research validity review](research-validity.md) twice: before registration
  or before a pilot starts, and before the result is accepted.
