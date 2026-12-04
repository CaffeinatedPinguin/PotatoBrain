# AGENTS.md — PotatoBrain

PotatoBrain is a slow artificial-life simulation built to teach its owner the basics of neural
networks. Villagers with tiny reward-learning brains live in one settlement, and a browser view
shows what they do and why their weights change. It runs in Docker now, and later on a
Raspberry Pi or an ESP32.

Domain: `../../gitlab/ai/domains/frontend/AGENTS.md` for `web/` (generic rules; this file adds only local ones)

## Read when

| Task | Read |
|---|---|
| Any change | `docs/index.md` |
| World rules of the current stage | `docs/specs/stage-1-osada.md` |
| What comes in later stages | `docs/specs/roadmap.md` |
| Colors, icons, anything the owner looks at | `docs/specs/visual-language.md` |
| Why Python core + TypeScript UI | `docs/decisions/0001-python-core-ts-ui.md` |
| Learning material for the owner | `docs/learn/README.md` |

## Local rules

- The owner writes the learning functions themselves: `forward`, `softmax` and `learn` in
  `sim/brain.py` (and the new learning function of each later stage). Never implement, complete
  or fix them. Give a hint, point at the lesson and the failing test, and let the owner write the
  code. `tests/test_brain.py` is the contract.
- `sim/` is the portable core for a later MicroPython port: it imports only `math`, `random` and
  `json`, uses plain classes and lists, and takes its random generator as an argument. Anything
  CPython-only (HTTP, SQLite, threads) lives in `app/`.
- No Python on the host. Run Python through Docker: `docker compose run --rm potato ...`.
- Dependencies: Python uses the standard library only. `web/` may use `vite`, `typescript`, `d3`
  and `@types/d3`. Anything else needs the owner's OK first.
- Language: code, `app/` comments and `docs/` are English. Learning material (`docs/learn/`), UI
  text, chronicle sentences and comments in `sim/brain.py` are Polish, because the owner learns
  from them.
- Visual first: every concept or calculation shown to the owner gets a picture or an animation,
  and text only labels it. Use the legend from `docs/specs/visual-language.md` everywhere.
- World numbers live only in `sim/config.py`. The spec explains the rules and names the settings.
- Build only the current stage. A concept from a later stage appears in the glossary marked
  "zobaczysz w etapie N", not in code.

## Verify

- `docker compose run --rm potato python -m unittest tests.test_world tests.test_store` — world and storage
- `docker compose run --rm potato python -m unittest tests.test_exam tests.test_server` — exam, API and its history
- `docker compose run --rm potato python -m unittest tests.test_brain` — fails until the owner writes the brain
- `cd web && npm run build` — type check and build of the UI

## Never

- Write or fix the owner's brain functions.
- Commit `data/` (simulation history, gitignored).
