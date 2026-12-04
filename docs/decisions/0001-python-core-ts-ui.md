# 0001 — Python core, TypeScript UI, server-sent events

- Status: accepted
- Date: 2026-12-04
- Superseded-by: none

## Context

The project exists so that its owner learns how a neural network works. The simulation must run
for weeks in Docker, later on a Raspberry Pi and maybe an ESP32, and a browser view must show
every step of the calculation. Most learning material about neural networks uses Python.

## Decision

The simulation is Python 3.13 with the standard library only, and no numpy, so that every
multiplication is visible in the code. The portable core (`sim/`) avoids CPython-only modules so
it can move to MicroPython. The browser view is TypeScript with Vite and D3. The server pushes
state with server-sent events and takes commands as JSON `POST`s, so it needs no library.

## Consequences

- The owner reads and writes the network in plain Python, the language of most tutorials.
- Two languages: the UI never re-implements the network; the lab view asks the server, which
  runs the owner's own functions.
- Pure-Python loops are slow, which does not matter for a few dozen 15-weight networks per hour.
- An ESP32 port means MicroPython (or a rewrite of the core), with the UI served elsewhere.

## Links

- `docs/specs/stage-1-osada.md`
- `AGENTS.md`
