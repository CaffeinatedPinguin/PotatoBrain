# AGENTS.md — Artificial Life Archipelago

A long-running artificial-life simulation. The current milestone is a small intelligence
laboratory; no world is built yet.

## Read when

| Task | Read |
|---|---|
| Understand the owner's goal | `docs/specs/vision.md`, `docs/specs/requirements.md` |
| Find any document | `docs/index.md` |
| Implement the next task | `docs/specs/backlog-m1.md`, then its file in `docs/tasks/` |
| Change the laboratory | `docs/specs/intelligence-lab.md`, `docs/specs/acceptance.md` |
| Run or record an experiment | `docs/experiments/README.md` |
| Make or change a decision | `docs/decisions/README.md` |

## Local rules

- Written from scratch: do not copy code or decisions from older PotatoBrain branches.
- Build only the current backlog task; no world, eras, reproduction or islands in M1.
- Keep requirements, decisions, hypotheses and facts apart; a number without a recorded run is not a fact.
- No Python on the host; run it in Docker. No new dependency without the owner's OK.
- Agents see observations only; rewards come from the task or from needs, never from behaviour such as exploring.
- Owner-facing specs are Polish; agent docs, decisions, tasks and code are English.

## Information value first (mandatory, every capability)

Set by the owner on 2026-12-07: stop collecting more 100 % results that add no knowledge.

- Before any experiment write: what new knowledge will it give, and is that worth the compute?
- Minimal correctness tests, then raise difficulty aggressively on `val`: large parameter jumps first, denser
  points only where performance drops. Also raise qualitative complexity, not only size.
- Experiments that separate architectures come first.
- An official matrix runs only after `val` has shown a range worth measuring. If every compared model is at the
  ceiling there, do not run it without a written justification that the owner accepted.
- Do not stop a screening at another 100 %. Keep apart limits of capacity, generalization, training budget and
  learning method.
- Spot low-value experiments yourself and propose a smaller or different scope.
- This never edits a registered protocol and never drops a mandatory M1 criterion.

## Practical usefulness (mandatory)

Set by the owner on 2026-12-08; targets, budgets and verdicts: `docs/specs/practical-limits.md`. Experience targets
are comparison criteria, not hard limits on residents.

- Judge architectures by what a resident reaches within experience, CPU and simulation-time limits, not by what
  unlimited training could reach. Do not raise a budget until the score is high without a question written first.
- Report apart: pre-life training of innate abilities, memorizing in life, learning skills in life. In life, count
  real experiences, memory replays and weight updates separately.

## Research validity (mandatory)

Before designing, running, reporting or reviewing any experiment or research task, read and answer
`docs/experiments/research-validity.md`. It applies whether or not anyone mentions it.

- State what the result would and would not show. A 100 % score on a toy task is not general intelligence.
- Look for shortcuts and leakage, and compare with strong simple controls, not only a random agent.
- A ceiling or floor effect makes a comparison inconclusive; say so and propose the discriminating test.
- Reviewers challenge the experimental design, not just the code and CI.
- Never change a registered hypothesis, threshold or test block.

## Keep research code small (mandatory)

Set by the owner on 2026-12-13. KISS, YAGNI and DRY apply to experiment code too. The goal is to grow what the
residents can do, not to keep polishing the laboratory.

- Do not polish one-off experiment code that has answered its research question and will not be reused.
- Fix only errors that affect the credibility of an important conclusion, future experiments, an architecture
  choice or the target runtime. Document the other limitations.
- Before every fix, in review too, ask: will it change our decision, make a result we need more credible or speed
  up further research? If not, skip it.
- Priority: S0/S1, knowledge transfer, skill composition, planning and generalization.

## Verify

- `bash scripts/ci.sh` — what CI runs: diff check and unit tests in Docker; show the command and its output.
- Tests of a task: the command in its file under `docs/tasks/`.

## Never

- Do not push or merge without the owner's OK.
- Do not edit `LICENSE` or the owner's text in `docs/specs/vision.md`.
- Do not tune on `test` seeds.
- Do not commit experiment archives (`.tar.xz` and the like). Commit the summary table, the command and a small
  plain-text manifest; raw data stays out of Git. Keep local user names and private paths out of them. Do not rewrite Git history to remove already published data without the owner's OK.
