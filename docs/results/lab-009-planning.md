# LAB-009: rung 6 memory/planner on E3 and A10 planning cost

2026-12-14, Ryzen 3700X WSL2 container `python:3.13.18-slim` only (no Wyse), `val` split. **NOISY PILOT**: shared container, not a quiet window; the orchestrator reruns the one-step clean-tree idle command (with git-status failure abort) in [a10-val-manifest.txt](lab-009/a10-val-manifest.txt), which writes the manifest into `docs/results/lab-009/` with full E3+A10 result tables and checksums. Pilot checksums `2dc9bddb...` (A10), `ea99d84d...` (E3). Deterministic agents, no seed matrix (`random0` fixed seed 0 is only a floor). Not citable until the clean rerun; raw JSON stays outside Git.

## Rung 6 on E3 (50 val episodes per cell)

`Rung6Agent` keeps a private observation-only map and plans with `BoundedPlanner`: resumable A* over `(cell, heading)`, total node budget 4096, `cancel()`/`resume()`; no environment import or hidden state. On E3a a bump discards the current plan and replans; controls are existing E3 agents plus planner-free `WallFollowerAgent` and two-state `SmallAutomatonAgent`.

| env | size | rung6 | existing ref | existing control | wall follower | automaton | random0 |
|---|---|---|---|---|---|---|---|
| E3a | 5 | 1.000/1.000 | memory 1.000/1.000 | memoryless 0.400/0.389 | 0.200/0.183 | 0.020/0.009 | 0/0 |
| E3a | 9 | 1.000/1.000 | memory 1.000/1.000 | memoryless 0.020/0.012 | 0/0 | 0/0 | 0/0 |
| E3a | 15 | 1.000/1.000 | memory 1.000/1.000 | memoryless 0/0 | 0/0 | 0/0 | 0/0 |
| E3b | 5 | 1.000/1.000 | planner 1.000/1.000 | greedy 0.120/0.120 | 0.280/0.247 | 0/0 | 0/0 |
| E3b | 9 | 1.000/1.000 | planner 1.000/1.000 | greedy 0.040/0.040 | 0.040/0.028 | 0/0 | 0/0 |
| E3b | 15 | 1.000/1.000 | planner 1.000/1.000 | greedy 0/0 | 0/0 | 0/0 | 0/0 |

Values are success/SPL. Rung 6 matches both references (1.000) at 16.3/18.8/19.9 µs per query act on E3a and 14.7/15.3/23.3 µs on E3b (existing memory 17.3/17.8/24.0; E3b planner 91.1/240.3/612.3; controls 1.7-33.0; manifest has all rows/traces). E3 is saturated for rung 6/reference while planner-free controls are weak: these rows show implementation parity and cost only. **No capability or architecture comparison is claimed; any architecture implication is explicitly withdrawn.**

## A10 planning cost and node-budget effectiveness (val maps, repeats 20, all cost axes 128-4096)

A* (Manhattan) vs `bounded_bfs` (zero-heuristic A*) get the **same node cap** in every cost cell; `val_map` derives corridors with free degree 2/3/4 from `val`. CPU is `time.process_time_ns` per run (mean/median/p95/max µs, noisy pilot); `peak` is tracemalloc peak Python allocation per call (KiB), not process RSS. Private map is a dense bytearray per resident (`measured` = `sys.getsizeof`).

| metric | 128 | 512 | 1024 | 4096 |
|---|---|---|---|---|
| buffer bytes | 16,384 | 262,144 | 1,048,576 | 16,777,216 |
| measured bytes | 16,441 | 262,201 | 1,048,633 | 16,777,273 |

Node-budget curve: 4 corridor tasks (length 25/50/75/100 %), cells are `success/SPL/exhausted`:

| size | algorithm | 64 | 256 | 1024 | 4096 | 16384 |
|---|---|---|---|---|---|---|
| 128 | astar | 0.50/0.50/2 | 1.00/1.00/0 | 1.00/1.00/0 | 1.00/1.00/0 | 1.00/1.00/0 |
| 128 | bounded_bfs | 0.00/0.00/4 | 0.25/0.25/3 | 0.75/0.75/1 | 1.00/1.00/0 | 1.00/1.00/0 |
| 512 | astar | 0.00/0.00/4 | 0.50/0.50/2 | 1.00/1.00/0 | 1.00/1.00/0 | 1.00/1.00/0 |
| 512 | bounded_bfs | 0.00/0.00/4 | 0.00/0.00/4 | 0.00/0.00/4 | 0.75/0.75/1 | 1.00/1.00/0 |
| 1024 | astar | 0.00/0.00/4 | 0.25/0.25/3 | 1.00/1.00/0 | 1.00/1.00/0 | 1.00/1.00/0 |
| 1024 | bounded_bfs | 0.00/0.00/4 | 0.00/0.00/4 | 0.00/0.00/4 | 0.25/0.25/3 | 1.00/1.00/0 |
| 4096 | astar | 0.00/0.00/4 | 0.00/0.00/4 | 0.25/0.25/3 | 1.00/1.00/0 | 1.00/1.00/0 |
| 4096 | bounded_bfs | 0.00/0.00/4 | 0.00/0.00/4 | 0.00/0.00/4 | 0.00/0.00/4 | 0.25/0.25/3 |

`plan_length` (steps; all found within the shared cap `max(256, 16*length)`):

| size | len | A* nodes | A* mean/med/p95/max µs | A* peak KiB | BFS nodes | BFS mean/med/p95/max µs | BFS peak KiB |
|---|---|---|---|---|---|---|---|
| 128 | 15 | 15 | 50.3/45.1/68.6/82.3 | 7.9 | 56 | 128.8/104.1/300.1/305.2 | 5.7 |
| 128 | 45 | 45 | 146.8/135.0/205.7/242.1 | 17.2 | 176 | 439.0/470.7/514.6/653.6 | 22.9 |
| 128 | 91 | 91 | 327.1/285.9/382.3/840.4 | 34.6 | 360 | 859.1/769.8/1046.3/1660.0 | 52.3 |
| 512 | 63 | 63 | 319.2/320.4/425.9/525.6 | 24.0 | 248 | 566.4/488.7/904.4/1072.3 | 22.9 |
| 512 | 189 | 189 | 766.5/700.9/1032.4/1203.4 | 144.8 | 752 | 2287.3/1839.6/2611.4/8527.3 | 202.4 |
| 512 | 379 | 379 | 3211.2/2524.9/6013.8/7801.3 | 389.8 | 1512 | 4733.1/4137.2/7885.9/10787.3 | 418.8 |
| 1024 | 127 | 127 | 561.4/446.9/857.9/1533.4 | 63.2 | 504 | 1331.1/1034.1/2699.2/3921.6 | 100.0 |
| 1024 | 381 | 381 | 2400.6/2345.1/4925.8/5289.4 | 350.8 | 1520 | 4796.7/4697.2/6771.3/7798.1 | 432.4 |
| 1024 | 763 | 763 | 5811.2/4375.7/6396.5/30040.8 | 861.7 | 3048 | 8320.1/8101.4/9953.6/10971.5 | 905.3 |
| 4096 | 511 | 511 | 6006.3/2816.7/5603.2/59576.6 | 607.2 | 2040 | 6003.4/5980.8/7701.6/8969.8 | 544.0 |
| 4096 | 1533 | 1533 | 10964.1/10043.7/12791.4/34841.4 | 1782.4 | 6128 | 17411.0/15682.7/22796.1/39132.9 | 1854.9 |
| 4096 | 3067 | 3067 | 21606.9/19334.4/42390.2/48176.1 | 3619.8 | 12264 | 39333.1/36934.9/57165.7/61981.8 | 3750.2 |

`branching` (maximum free degree; length 61/253/509/2045; shared cap `max(256, 16*length)`):

| size | branching | A* nodes | A* mean/med/p95/max µs | A* peak KiB | BFS nodes | BFS mean/med/p95/max µs | BFS peak KiB |
|---|---|---|---|---|---|---|---|
| 128 | 2 | 61 | 214.2/199.8/303.3/348.9 | 24.0 | 240 | 559.6/512.3/839.1/919.0 | 22.9 |
| 128 | 3 | 61 | 216.9/198.1/278.7/328.6 | 24.0 | 373 | 961.0/855.1/1238.4/2594.4 | 54.8 |
| 128 | 4 | 61 | 228.4/193.8/368.0/405.6 | 24.0 | 506 | 1238.2/1104.1/1676.3/2683.7 | 97.6 |
| 512 | 2 | 253 | 1280.5/1397.3/1523.9/2307.5 | 215.8 | 1008 | 2690.7/2674.5/3416.5/3959.5 | 242.6 |
| 512 | 3 | 253 | 1130.0/979.2/1575.3/1864.4 | 215.8 | 1604 | 4970.9/4049.7/6044.1/22130.4 | 413.5 |
| 512 | 4 | 253 | 1050.6/854.4/1263.7/3750.1 | 251.4 | 2200 | 6294.7/6305.4/8590.2/9214.8 | 511.4 |
| 1024 | 2 | 509 | 3009.1/2574.3/4506.9/6554.9 | 536.2 | 2032 | 6568.7/5356.4/7587.5/24268.9 | 542.6 |
| 1024 | 3 | 509 | 2686.2/2553.2/3729.8/4394.0 | 605.2 | 3243 | 10262.1/10393.6/14765.9/15009.2 | 918.4 |
| 1024 | 4 | 509 | 4060.5/3474.7/4578.9/20201.8 | 605.3 | 4454 | 14086.2/13593.5/17057.6/17937.3 | 1150.5 |
| 4096 | 2 | 2045 | 12616.1/11148.2/16676.4/29175.6 | 2586.6 | 8176 | 25814.1/23684.0/34959.8/48189.3 | 2296.3 |
| 4096 | 3 | 2045 | 13775.3/11801.4/30266.4/34278.1 | 2586.6 | 13072 | 42481.6/40375.1/59668.3/60353.5 | 3881.9 |
| 4096 | 4 | 2045 | 13715.9/13107.9/17510.1/37269.0 | 2586.6 | 17968 | 59998.2/56315.1/83619.2/85012.5 | 4891.3 |

`pending plans` (interleaved `step(16)` quanta, shared read-only map; planner state only; cells are expanded/calls/total µs; mean/med/p95/max µs; peak KiB):

| pending | 128 | 512 | 1024 | 4096 |
|---|---|---|---|---|
| 1 | 122/8/463.7; 55.7/51.7/72.0/72.0; 63.9 | 506/32/2219.5; 67.7/57.7/141.1/249.1; 406.0 | 1018/64/5779.4; 88.0/72.4/136.0/493.6; 1014.2 | 4090/256/26078.1; 99.6/70.1/144.9/1889.2; 4973.6 |
| 4 | 482/32/2016.0; 61.6/52.9/106.9/198.5; 400.2 | 2018/128/22569.2; 160.9/106.7/435.9/2470.4; 2147.4 | 4066/256/44676.0; 172.2/86.9/276.6/13529.6; 4775.4 | 16354/1024/133890.2; 128.8/82.4/204.3/15193.1; 20542.5 |
| 16 | 1832/123/10017.3; 79.8/66.3/142.6/454.0; 1526.4 | 7976/507/58009.8; 112.6/84.9/217.4/2303.6; 8961.7 | 16168/1019/123621.8; 119.3/91.8/236.1/1672.5; 19723.1 | 65320/4091/576254.2; 139.1/87.7/207.8/37953.3; 82730.9 |
| 64 | 5975/408/40500.7; 97.5/81.7/185.0/1501.4; 5157.7 | 30368/1932/269563.1; 137.7/100.1/241.7/28238.6; 34275.0 | 63136/3980/722046.4; 179.6/108.1/302.3/51266.0; 78088.4 | 259744/16268/4101448.7; 250.0/119.6/284.0/159174.1; 330112.0 |

Node-budget exhaustion is kept in the curve; failed tasks return no plan, `exhausted` count shown. Stale-plan replay (all sizes): old plan reaches the target before the block (lengths 123/507/1019/4091); blocking its midpoint makes old-plan replay bump (`old_plan_bumped=true`, `old_plan_failed=true`); replanning from the bump pose and executing reaches the target via a detour (193/769/1537/6145 actions, `detoured=true`). Search cancel -> `cancelled`, resume -> `found` (122/506/1018/4090 nodes and plan length).

Planning overhead is only planner search/state plus private map (16/256 KiB, 1/16 MiB at 128-4096), separate from a full-world estimate: observations, world updates and other components are not included. 64 pending 4096 plans need ~322 MiB planner state plus their own maps if private; the map is shared in the pending test.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does rung 6 work observation-only on E3, and how do A* cost, memory and node-budget success/SPL scale with map size, length, branching and pending plans? Within 20 min CPU on `val`. |
| 1 | Supports "rung 6 matches E3 references at cost C; A* vs bounded BFS scales and degrades with node budget as measured on these val maps"; not learning, general intelligence, other maps, `test`, or full simulation budget. |
| 2 | Shortcuts/leakage: rung 6 reads observations only and a private map; deterministic val maps, no seed matrix; A10 corridor maps share one template (a limitation, not a capability claim). |
| 3 | Controls: existing E3 agents, planner-free wall follower and two-state automaton, A* vs bounded BFS with the same node cap, node-budget curve, genuine stale replay. |
| 4 | Difficulty: E3 is saturated for rung 6/reference and controls are weak, so E3 is parity/cost only (no architecture implication); A10 budgets 64-16384 on 128/512/1024/4096 include passing and failing rows. |
| 5 | Fairness: same observations, action set and node cap for rung 6/reference and A*/BFS; planning CPU excludes map/world costs; no tuning; timing is noisy pilot, clean idle rerun is the one-step command. |
| 6 | Generalization: val only, deterministic generated maps; no train/test, no new task family. |
| 7 | Outcomes: deterministic success/SPL/exhaustion rows and per-call mean/median/p95/max; failures kept; tail spikes under shared load visible, hence the pilot label. |
| 8 | Lifelong residents/cost: private map 16 KiB-16 MiB per resident, resumable budgeted plans with cancel/resume; 64 pending 4096 plans ~322 MiB state; full-world cost not measured. |
| 9 | Next: clean idle rerun of the one-step command, stronger planner-free/limited-memory control, hierarchical alternative and dynamic-obstacle resident test before LAB-010. |

## Research validity (after)

- Supports only parity/cost and the measured node-budget scaling on `val`: A* reaches full success at lower budget than bounded BFS on 128-4096; budget exhaustion and real stale-plan invalidation/replan were executed on all sizes.
- Limits: E3 is saturated and controls weak (no capability or architecture comparison; implication withdrawn); synthetic corridor maps share one template; timings are a noisy pilot and must be replaced by the clean idle rerun; full-world cost not measured.
- Unresolved risks in #34: stronger limited-memory control, hierarchical planner, dynamic obstacles, process RSS separation; next discriminating test is the clean rerun plus those controls on `val`.
