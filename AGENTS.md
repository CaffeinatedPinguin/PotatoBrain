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

## Verify

- `bash scripts/ci.sh` — the diff check CI runs (same as `git diff --check`); show the command and its output.
- Tests of a task: the command in its file under `docs/tasks/`.

## Never

- Do not push or merge without the owner's OK.
- Do not edit `LICENSE` or the owner's text in `docs/specs/vision.md`.
- Do not tune on `test` seeds.
