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
  result directories. `exp_run.sh` writes the row after all checks and before the first container, so an
  interrupted run still consumes its block. It refuses a second `test` run of an experiment already in
  the ledger; `utc=unknown` marks the EXP-001/EXP-002 rows backfilled before the ledger existed. Another
  experiment reusing the same delays and episode count only gets a warning, and its run directory records
  `test-block-shared-with.txt`. Known limits: only `training.decisions` checks the block token, so
  `e1_eval` and `probe` reports do not. `exp_summary` does not compare runs with the ledger, and `LEDGER`
  may be redirected, so the one-block rule is enforced by `exp_run.sh` alone.
- Commit the summary table and the manifests; raw traces stay out of git.
- Negative and abandoned results stay in the registry.
- Every entry answers the [research validity review](research-validity.md) twice: before registration
  or before a pilot starts, and before the result is accepted.
