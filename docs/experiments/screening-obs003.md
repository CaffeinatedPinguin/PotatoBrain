# OBS-003 screening: minimal read-only Live Viewer

Instrumentation report, not a capability experiment and not citable. 2026-12-14, image
`python:3.13.18-slim` (Python 3.13.18), commit `local`, `dirty: yes`. Manifest:
[obs003-manifest.txt](../results/obs003-manifest.txt). No new dependency, no `test` split, no
contract change.
## Design
`lab/viewer.py` consumes only `lab.trace` and trace fixtures/files, never brain internals. It
validates records (unknown version/order/refs refused) and replays events into self-contained
frames; snapshots are read separately through `trace.latest_snapshot` (events ignored). The plain
HTML/JS/CSS page (`lab/viewer/page.html`, stdlib server) shows state, tick, action/outcome, local
observation, plan, prediction, observed state changes ("Observed change"), learning changes,
unavailable markers and sequence gaps; timeline has pause/prev/next/scrub. "Learning changes" comes
only from an explicit learning payload in a contract-compatible event record (the contract v1 has no
learning event type yet); without one it is always "unavailable" with reason "no explicit learning
events in this trace", even when the observation changes. Observed changes are shown separately and
are not learning evidence. I0 state has a symbolic label; E3 draws a separate evaluator-only canvas
(walls/start/target/query) plus the resident's 17-cell local view. Evaluator truth has its own red
panel and badge and never enters resident frames.
`/api/tail?after_seq=N` returns later frames for reconnect/stale polling; the server is GET/HEAD
only (other methods 405); `--out` writes a standalone offline page.
## Owner run: real E3a trace in the viewer
1. Generate a real E3a trace (existing `GridTrace` + `lab.e3a`, one episode, no network):
```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.trace_adapters --e3a-out lab/runs/e3a-live.jsonl --agent memory --size 5 --split val --index 0
```
2. Serve that file and open `http://127.0.0.1:8000/` in the browser:
```sh
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD:/w:ro" -w /w \
  python:3.13.18-slim python -m lab.viewer --trace lab/runs/e3a-live.jsonl --host 0.0.0.0 --port 8000
```
3. E5 will use the same viewer command once its separately added adapter writes `<e5-trace.jsonl>`: `python -m lab.viewer --trace <e5-trace.jsonl>`.
## Research validity (before)
| # | Answer |
|---|---|
| 0-1 | Value: an observer can inspect existing I0/E3 traces without touching simulations; supports replay/display/escaping/payload claims, not intelligence, browser UX or production streaming. |
| 2-3 | No capability task. Leakage control: resident frames tested to lack rules/walls/target; truth is marked evaluator-only. Controls: raw fixtures parsed directly and untraced parity. |
| 4-5 | No difficulty comparison. Same trace/frames are the only data; viewer never feeds the agent. |
| 6-9 | Covered for I0/E3a fixtures and synthetic sparse maps only; no `test`, no lifelong claim. Next: recorder or adapter for another environment. |

## Measurements
Synthetic contract-valid E3a sparse traces, 4 records each, single run on the gate host (timing
varies). Nominal 128/1024 map sizes use 129/1025 because the contract requires odd size >= 5.
"Load/render" is Python build + JSON encode + JSON parse; page bytes include the fixed HTML/JS/CSS
shell. Walls: 8 / 128 / 1024.

| map | records | payload B | page B | build us | encode us | parse us |
|---|---|---|---|---|---|---|
| small 5 | 4 | 3800 | 16311 | 281.2 | 116.6 | 78.1 |
| sparse 129 | 4 | 4862 | 17373 | 375.0 | 159.5 | 107.8 |
| sparse 1025 | 4 | 13895 | 26406 | 1126.1 | 524.2 | 322.9 |
## What it shows and limits
- Tests execute code on data: escaping feeds script/img strings through `render_page`, checks no
  raw markup and JSON-decodes exact strings; page JS uses `textContent`, never `innerHTML`. Tail
  tests cover reconnect without duplicates, stale cursor, gaps/marker and evaluator separation;
  unknown `v=2` is refused; traced `RandomI0` decisions match with/without viewer reads; server
  tests check GET-only/405 and unchanged files. Learning tests check unavailable-with-reason on
  observation changes, explicit synthetic learning payloads in contract-compatible events, the
  separate "Observed change" label and the real E3a trace CLI.
- Limits: sparse synthetic maps only; canvas work is O(walls), frame payload duplicates state per
  event O(events*state), a dense 1025 maze would be much larger. Browser paint/DOM was not measured.
  Live `--follow` re-reads the whole trace per poll (O(trace)), demo files only. One run/identity per
  file; no multi-run merge; no contract change needed.

## Research validity (after)
0-2 hold: viewer only reads validated traces and keeps evaluator truth visibly separate; escaping,
read-only GET and explicit-learning-only tests pass, so state changes are never shown as learning.
3-5 are controls within tests, not architecture comparisons. 6-8:
measurements are host-dependent Python serialisation proxies on sparse synthetic maps only; dense
maps, browser rendering and long traces remain unmeasured. Unresolved: production streaming and
dense-map rendering stay open; no need to change `lab/trace.py`.
