# PotatoBrain

A slow artificial-life simulation for learning how a neural network works. Twelve villagers live
in one settlement. Each has a tiny brain (4 inputs → 3 actions) that learns from reward: when
lightning strikes someone working in a storm, you can watch the weight "storm → work" drop.

Learning material (Polish) starts at [docs/learn/README.md](docs/learn/README.md). The owner
writes the brain in `sim/brain.py`; the rest of the project calls it.

## Run

```powershell
docker compose up -d --build
```

Open http://localhost:8080. Until `sim/brain.py` passes its tests the world waits, and
`/api/state` says why. Saving `sim/brain.py` reloads it without a restart.

The pace is `SIM_HOURS_PER_REAL_HOUR` in `docker-compose.yml`: `1` is a real day, `2` half a day,
`3600` one simulated hour per second. History is kept in `data/`; delete that folder to start a new
world.

## Test

```powershell
docker compose run --rm potato python -m unittest tests.test_brain -v
```

```powershell
docker compose run --rm potato python -m unittest tests.test_world tests.test_store
```

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/api/state` | world, clock, brain status |
| GET | `/api/events?before=&limit=` | chronicle, newest first |
| GET | `/api/metrics?since=&limit=` | learning curve and village totals per tick |
| GET | `/api/stream` | server-sent events: `state`, `tick`, `clock`, `status` |
| POST | `/api/control` | `{"action": "pause" \| "resume" \| "step" \| "speed", "value": n}` |
| POST | `/api/lab` | the owner's `forward`/`softmax`/`learn` run on any brain and inputs |

The server has no authentication: run it on a trusted network only.

More: [docs/index.md](docs/index.md).
