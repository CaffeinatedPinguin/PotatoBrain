# LAB-009: rung 6 memory/planner on E3 and A10 planning cost

The clean-tree run on an otherwise idle machine is recorded in [the manifest](lab-009/a10-val-manifest.txt): commit, image, platform, command and settings are in that file. The tables and measurement text below are rendered from the manifest; do not edit the generated block by hand.

Regenerate the block between the `generated` markers from the manifest with:

```sh
python -m lab.a10 --render-tables docs/results/lab-009/a10-val-manifest.txt
```

<!-- generated: python -m lab.a10 --render-tables docs/results/lab-009/a10-val-manifest.txt -->
## Rung 6 on E3 (50 val episodes per cell)

`Rung6Agent` keeps a private observation-only map and plans with `BoundedPlanner`: resumable A* over `(cell, heading)`, total node budget, `cancel()`/`resume()`; no environment import or hidden state. On E3a a bump discards the current plan and replans; controls are existing E3 agents plus planner-free `WallFollowerAgent` and two-state `SmallAutomatonAgent`.

| env | size | rung6 | existing ref | existing control | wall follower | automaton | random0 |
|---|---|---|---|---|---|---|---|
| E3a | 5 | 1.000/1.000 | memory 1.000/1.000 | memoryless 0.400/0.389 | 0.200/0.183 | 0.020/0.009 | 0/0 |
| E3a | 9 | 1.000/1.000 | memory 1.000/1.000 | memoryless 0.020/0.012 | 0/0 | 0/0 | 0/0 |
| E3a | 15 | 1.000/1.000 | memory 1.000/1.000 | memoryless 0/0 | 0/0 | 0/0 | 0/0 |
| E3b | 5 | 1.000/1.000 | planner 1.000/1.000 | greedy 0.120/0.120 | 0.280/0.247 | 0/0 | 0/0 |
| E3b | 9 | 1.000/1.000 | planner 1.000/1.000 | greedy 0.040/0.040 | 0.040/0.028 | 0/0 | 0/0 |
| E3b | 15 | 1.000/1.000 | planner 1.000/1.000 | greedy 0/0 | 0/0 | 0/0 | 0/0 |

Values are success/SPL. Rung 6 matches both references at 16.8/17.3/17.9 µs per query act on E3a and 8.5/11.6/14.1 µs on E3b (existing memory 15.4/15.7/18.0; E3b planner 63.5/158.7/447.5; controls 1.2-25.4; manifest has all rows/traces). E3 is saturated for rung 6/reference while planner-free controls are weak: these rows show implementation parity and cost only. **No capability or architecture comparison is claimed; any architecture implication is explicitly withdrawn.**

## A10 planning cost and node-budget effectiveness (val maps, repeats 20, all cost axes 128-4096)

A* (Manhattan) vs `bounded_bfs` (zero-heuristic A*) get the **same node cap** in every cost cell; `val_map` derives corridors with free degree `branching` from `val`. CPU is `time.process_time_ns` per run (mean/median/p95/max µs, clean idle manifest); `peak` is tracemalloc peak Python allocation per call (KiB), not process RSS. Private map is a dense bytearray per resident (`measured` = `sys.getsizeof`).

| metric | 128 | 512 | 1024 | 4096 |
|---|---|---|---|---|
| buffer bytes | 16,384 | 262,144 | 1,048,576 | 16,777,216 |
| measured bytes | 16,441 | 262,201 | 1,048,633 | 16,777,273 |

Node-budget curve: corridor tasks of increasing length, cells are `success/SPL/exhausted`:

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

`plan_length` (steps; shared cap per row in the manifest):

| size | len | A* nodes | A* mean/med/p95/max µs | A* peak KiB | BFS nodes | BFS mean/med/p95/max µs | BFS peak KiB |
|---|---|---|---|---|---|---|---|
| 128 | 15 | 15 | 56.706/46.812/91.681/103.192 | 7.938 | 56 | 111.55/103.213/132.236/176.199 | 5.656 |
| 128 | 45 | 45 | 158.198/132.883/274.371/324.795 | 17.234 | 176 | 343.822/320.227/442.926/472.471 | 22.875 |
| 128 | 91 | 91 | 308.863/286.409/373.807/522.604 | 34.641 | 360 | 776.03/751.921/1009.091/1129.816 | 52.258 |
| 512 | 63 | 63 | 210.772/196.02/260.575/394.826 | 24.008 | 248 | 471.723/454.242/582.976/618.312 | 22.875 |
| 512 | 189 | 189 | 675.865/652.035/831.941/870.569 | 144.797 | 752 | 1758.811/1755.898/2249.111/2351.326 | 202.406 |
| 512 | 379 | 379 | 1553.385/1449.977/1927.802/2605.856 | 389.812 | 1512 | 4134.498/3607.744/5031.657/12593.285 | 419.086 |
| 1024 | 127 | 127 | 498.106/452.218/702.399/725.362 | 63.219 | 504 | 1085.457/1038.561/1390.792/1594.996 | 100.031 |
| 1024 | 381 | 381 | 1611.642/1570.191/1934.816/2144.376 | 350.828 | 1520 | 4938.156/3529.077/4755.152/30247.272 | 432.633 |
| 1024 | 763 | 763 | 3610.429/3532.699/4494.636/4859.356 | 861.672 | 3048 | 7563.441/7275.524/8755.312/10269.889 | 905.273 |
| 4096 | 511 | 511 | 2510.184/2413.748/3375.029/3412.569 | 538.477 | 2040 | 5208.106/5162.962/5937.275/6215.253 | 544.008 |
| 4096 | 1533 | 1533 | 8985.842/8418.741/10735.437/20136.006 | 1782.367 | 6128 | 17280.207/16941.612/20164.853/29271.212 | 1854.883 |
| 4096 | 3067 | 3067 | 19338.383/18006.382/29012.903/31214.282 | 3619.844 | 12264 | 36328.704/35678.802/45115.835/46720.325 | 3750.195 |

`branching` (maximum free degree; shared cap):

| size | branching | A* nodes | A* mean/med/p95/max µs | A* peak KiB | BFS nodes | BFS mean/med/p95/max µs | BFS peak KiB |
|---|---|---|---|---|---|---|---|
| 128 | 2 | 61 | 195.852/185.055/228.135/236.42 | 24.008 | 240 | 474.878/442.314/663.356/702.118 | 22.875 |
| 128 | 3 | 61 | 205.093/185.817/254.464/313.955 | 24.008 | 373 | 850.066/798.849/1125.157/1210.786 | 54.773 |
| 128 | 4 | 61 | 237.504/213.668/306.461/471.899 | 24.008 | 506 | 1227.538/1197.972/1458.107/2193.087 | 97.617 |
| 512 | 2 | 253 | 938.124/821.822/1286.277/1460.155 | 251.375 | 1008 | 2090.373/2012.51/2543.34/2594.044 | 242.602 |
| 512 | 3 | 253 | 913.098/862.842/1165.943/1426.948 | 215.797 | 1604 | 3778.773/3642.548/4432.624/4546.583 | 412.984 |
| 512 | 4 | 253 | 1005.412/975.643/1255.831/1355.413 | 215.797 | 2200 | 5343.852/5266.787/6415.68/6633.813 | 511.383 |
| 1024 | 2 | 509 | 2604.386/2184.682/2529.434/10381.697 | 605.258 | 2032 | 4820.675/4682.2/5543.795/5547.989 | 542.305 |
| 1024 | 3 | 509 | 2486.057/2261.855/3950.492/4331.662 | 536.227 | 3243 | 8369.503/7894.372/10098.807/15338.895 | 918.75 |
| 1024 | 4 | 509 | 2393.698/2265.847/3112.4/3538.278 | 605.203 | 4454 | 11204.152/10705.592/12465.25/19104.715 | 1151.039 |
| 4096 | 2 | 2045 | 12484.276/11194.112/21728.393/27576.178 | 2586.57 | 8176 | 23652.342/23187.132/27369.295/34501.738 | 2296.258 |
| 4096 | 3 | 2045 | 12779.196/11612.066/22672.233/23914.848 | 2586.57 | 13072 | 37279.919/34965.022/46737.605/51196.961 | 3881.914 |
| 4096 | 4 | 2045 | 11901.037/11144.79/15548.156/21848.256 | 2586.57 | 17968 | 52639.78/49566.424/65611.974/69664.294 | 4891.305 |

`pending plans` (interleaved `step(16)` quanta, shared read-only map; planner state only; cells are expanded/calls/total µs; mean/med/p95/max µs; peak KiB):

| pending | 128 | 512 | 1024 | 4096 |
|---|---|---|---|---|
| 1 | 122/8/453.174; 53.742/51.085/69.559/69.559; 63.914 | 506/32/2413.207; 73.238/60.828/173.363/221.041; 406.039 | 1018/64/5185.734; 78.963/62.361/138.679/324.064; 1014.156 | 4090/256/24699.731; 94.365/70.05/154.728/1670.433; 4973.625 |
| 4 | 482/32/2676.825; 81.456/74.394/135.723/206.445; 400.18 | 2018/128/10926.532; 83.708/66.624/177.481/499.641; 2147.422 | 4066/256/25102.314; 96.384/67.802/216.814/1680.312; 4774.305 | 16354/1024/113749.705; 109.283/72.926/168.494/7729.615; 20542.484 |
| 16 | 1832/123/8444.978; 67.255/54.191/112.219/296.683; 1526.391 | 7976/507/59926.286; 116.447/71.664/209.38/9471.751; 8964.828 | 16168/1019/117281.016; 113.411/75.661/159.447/14958.574; 19723.359 | 65320/4091/560205.729; 134.97/90.498/208.809/31245.98; 82730.891 |
| 64 | 5975/408/31962.225; 77.008/57.773/128.65/1207.49; 5157.703 | 30368/1932/213438.189; 108.884/82.033/177.27/14636.748; 34275.047 | 63136/3980/541962.087; 134.594/85.935/221.974/28599.008; 78088.391 | 259744/16268/3588104.131; 218.848/105.346/241.079/110086.792; 330112.016 |

Stale-plan replay (all sizes): old plan reaches the target before the block (lengths 123/507/1019/4091); blocking its midpoint makes old-plan replay bump (`old_plan_bumped=true`, `old_plan_failed=true`); replanning from the bump pose and executing reaches the target via a detour (193/769/1537/6145 actions, `detoured=true`). Search cancel -> `cancelled`, resume -> `found` (122/506/1018/4090 nodes and plan length 122/506/1018/4090).

Planning overhead is only planner search/state plus private map (see bytes in the table above), separate from a full-world estimate: observations, world updates and other components are not included. The last pending row (64 plans on size 4096 maps) peaks at 330112.016 KiB (~322 MiB) of planner state; the map is shared in the pending test.
<!-- /generated -->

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

- Supports only parity/cost and the measured node-budget scaling on `val` from the clean manifest: A* reaches full success at lower budget than bounded BFS on the tested map sizes; budget exhaustion and real stale-plan invalidation/replan were executed on all sizes. E3 is saturated for rung 6 and references, so the result is about planning cost, not an architecture choice.
- Limits: E3 is saturated and controls weak (no capability or architecture comparison; implication withdrawn); synthetic corridor maps share one template; the tables are rendered from the clean idle manifest, single-machine timing; full-world cost not measured.
- Unresolved risks in #34: stronger limited-memory control, hierarchical planner, dynamic obstacles, process RSS separation; next discriminating test is those controls on `val`.
