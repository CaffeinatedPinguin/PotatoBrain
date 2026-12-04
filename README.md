# PotatoBrain

A slow artificial-life simulation for learning how a neural network works. Twelve villagers live
in one settlement. Each has a tiny brain (4 inputs → 3 actions) that learns from reward: when
lightning strikes someone working in a storm, you can watch the weight "storm → work" drop. An
intelligence exam measures whether the villagers get smarter; it never trains them.

Learning material (Polish) starts at [docs/learn/README.md](docs/learn/README.md). The owner
writes the brain in `sim/brain.py`; the rest of the project calls it.

## How to watch the village learn

Three views tell the story at different time scales:

- **Chronicle** — short sentences: what happened, which weight changed most, and how the chance of
  that action moved. Start here to catch a single "touched fire" moment.
- **Learning curve** — the village's chance to choose work in a storm. It should fall over days as
  the villagers learn that working in a storm hurts.
- **Exam journal** (the panel under the map) — five fixed situations scored 0–100. A random brain
  scores 40; green is at least 20 points above the random brain of that task, red at least 10
  below. The exam only measures: it never changes weights and never enters the reward, so villagers
  must discover on their own how to satisfy their needs. The Polish walkthrough is
  [lesson 4](docs/learn/04-egzamin.md).

## Run

```powershell
docker compose up -d --build
```

Open http://localhost:8080. Until `sim/brain.py` passes its tests the world waits, and
`/api/state` says why. Saving `sim/brain.py` reloads it without a restart.

The pace is `SIM_HOURS_PER_REAL_HOUR` in `docker-compose.yml`: `1` is a real day, `2` half a day,
`3600` one simulated hour per second. History is kept in `data/`; delete that folder to start a new
world.

## UI dev

`web/dist` is built inside the image and served by the same server, so a rebuild is enough for the
UI. For live UI work keep the container running and start Vite in `web/`:

```powershell
cd web
npm ci
npm run dev
```

Open http://localhost:5173; Vite proxies `/api` to the container on port 8080. `npm run build`
type-checks and writes `web/dist`.

## Test

```powershell
docker compose run --rm potato python -m unittest tests.test_brain -v
```

```powershell
docker compose run --rm potato python -m unittest tests.test_world tests.test_store
docker compose run --rm potato python -m unittest tests.test_exam tests.test_server
```

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/meta` | world version, exam tasks and the random-brain baseline |
| GET | `/api/state` | world, clock, brain status, current exam |
| GET | `/api/exams?limit=` | exam samples, newest N, oldest first |
| GET | `/api/events?before=&limit=` | chronicle, newest first |
| GET | `/api/metrics?since=&limit=` | learning curve and village totals per tick |
| GET | `/api/stream` | server-sent events: `state`, `tick`, `clock`, `status` |
| POST | `/api/control` | `{"action": "pause" \| "resume" \| "step" \| "speed", "value": n}` |
| POST | `/api/lab` | the owner's `forward`/`softmax`/`learn` run on any brain and inputs |

The server has no authentication: run it on a trusted network only.

More: [docs/index.md](docs/index.md).
