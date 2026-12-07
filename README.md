# Artificial Life Archipelago

A long-running, autonomous artificial-life simulation in which characters, strategies, tools,
communication and culture should arise without being programmed. It will run on one low-power
CPU-only machine.

The project starts with a small intelligence laboratory and grows only on experimental evidence.

- [Documentation index](docs/index.md)
- [Current backlog](docs/specs/backlog-m1.md)

## Run the laboratory

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim python -m lab.run --agent scripted_memory --delay 5 --split val --episodes 100 --out lab/runs/run.json
```
