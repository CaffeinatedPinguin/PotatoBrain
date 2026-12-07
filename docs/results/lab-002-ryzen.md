# LAB-002: inferencja GRU 64 na Ryzen 3700X

Pomiar z 2026-12-07, commit `376322e` (czyste drzewo), [runbook](../runbooks/lab-002-gru-benchmark.md).

## Środowisko

Ryzen 7 3700X, kontener widzi 16 wątków sprzętowych i ok. 31 GiB RAM, bez limitu CPU; Docker na WSL2;
flagi: sse4_2, avx, avx2, fma, f16c; Python 3.13.18; NumPy 2.5.5 (scipy-openblas 0.3.34); PyTorch
2.15.0+cpu. Obraz runtime 278 MB, treningowy 1,51 GB.

GRU 64, 101 wejść, 6 wyjść, float32, identyczne wagi, wejścia i stan początkowy. Zgodność wyników
NumPy i PyTorch sprawdzona w każdej parze biegów (tolerancja 1e-4).

## Wnioski z pomiaru

- NumPy z 1 wątkiem jest szybszy dla 1 agenta (28 wobec 72 µs), wsadu 20 (61 wobec 102 µs) i 20
  agentów z osobnymi wagami (0,53 wobec 1,47 ms). Przy wsadzie 256 oba są na tym samym poziomie
  (381 i 383 µs).
- Pamięć procesu: NumPy ok. 35–43 MiB, PyTorch ok. 233–241 MiB (przy 20 agentach).
- Więcej wątków nie pomaga przy małych obciążeniach. Przy wsadzie 256 skraca czas najwyżej o
  ok. 18 % (NumPy) i 34 % (PyTorch), a zużycie CPU rośnie wielokrotnie.
- Wszystkie biegi 10 i 20 Hz zmieściły się w czasie (0 spóźnionych ticków); inferencja zajmuje
  najwyżej kilka procent jednego rdzenia.
- Osobne wagi na agenta są w tej implementacji (pętla w Pythonie) ok. 9 razy droższe niż wsad w
  NumPy. To koszt tej implementacji, nie dowód o najlepszej możliwej.

## Czego ten pomiar nie pokazuje

- Nic o treningu ani o Dell Wyse 5070 (inny procesor, bez AVX według niepotwierdzonych źródeł).
- Nic o całej symulacji: tylko przejście w przód.
- Dwa przebiegi macierzy różniły się o ponad 15 % w 4 z 32 komórek (maksymalnie ok. 50 %); małe
  różnice między wariantami to szum. Pierwszy przebieg miał brudne drzewo i nie jest wynikiem.
- Wybór runtime należy do LAB-003.

## Tabele (mediana z 3 powtórzeń)

### Unpaced

| runtime | agents | weights | threads | wall p50 us | wall p95 us | cpu us/tick | ticks/s | peak RSS KiB | RSS before work KiB |
|---|---|---|---|---|---|---|---|---|---|
| numpy | 1 | shared | 1 | 28.31 | 35.68 | 28.73 | 33526.45 | 35840.00 | 34816.00 |
| numpy | 1 | shared | 2 | 28.76 | 38.01 | 29.33 | 32929.28 | 35768.00 | 34744.00 |
| numpy | 1 | shared | 4 | 28.96 | 36.08 | 29.08 | 33089.44 | 35916.00 | 34896.00 |
| numpy | 1 | shared | 8 | 28.50 | 35.86 | 28.94 | 33302.63 | 35692.00 | 34668.00 |
| numpy | 20 | individual | 1 | 532.47 | 632.97 | 542.88 | 1835.37 | 43344.00 | 43344.00 |
| numpy | 20 | individual | 2 | 519.41 | 585.40 | 527.52 | 1889.07 | 43324.00 | 43324.00 |
| numpy | 20 | individual | 4 | 528.37 | 639.02 | 540.00 | 1844.97 | 43336.00 | 43336.00 |
| numpy | 20 | individual | 8 | 560.90 | 776.23 | 589.07 | 1689.10 | 43352.00 | 43352.00 |
| numpy | 20 | shared | 1 | 61.47 | 85.67 | 63.56 | 15418.58 | 40504.00 | 40504.00 |
| numpy | 20 | shared | 2 | 61.27 | 85.77 | 63.14 | 15515.65 | 40372.00 | 40372.00 |
| numpy | 20 | shared | 4 | 61.61 | 84.74 | 63.04 | 15544.71 | 40532.00 | 40532.00 |
| numpy | 20 | shared | 8 | 61.94 | 86.94 | 63.80 | 15359.32 | 40676.00 | 40676.00 |
| numpy | 256 | shared | 1 | 381.30 | 614.27 | 422.00 | 2359.29 | 112164.00 | 112164.00 |
| numpy | 256 | shared | 2 | 323.43 | 550.90 | 745.50 | 2669.65 | 112088.00 | 112088.00 |
| numpy | 256 | shared | 4 | 312.25 | 563.11 | 1435.75 | 2776.53 | 112056.00 | 112056.00 |
| numpy | 256 | shared | 8 | 440.97 | 761.59 | 3884.71 | 2050.01 | 112092.00 | 112092.00 |
| torch | 1 | shared | 1 | 72.28 | 120.07 | 78.35 | 12449.29 | 238196.00 | 229492.00 |
| torch | 1 | shared | 2 | 73.54 | 118.85 | 79.67 | 12249.46 | 238292.00 | 229460.00 |
| torch | 1 | shared | 4 | 136.80 | 371.97 | 207.67 | 4705.39 | 238096.00 | 229520.00 |
| torch | 1 | shared | 8 | 70.62 | 118.77 | 78.68 | 12333.16 | 238280.00 | 229704.00 |
| torch | 20 | individual | 1 | 1474.65 | 1969.54 | 1514.56 | 658.30 | 246996.00 | 233900.00 |
| torch | 20 | individual | 2 | 1379.36 | 1880.52 | 1442.10 | 691.57 | 247188.00 | 234004.00 |
| torch | 20 | individual | 4 | 1289.33 | 1710.44 | 1345.86 | 741.32 | 247112.00 | 234056.00 |
| torch | 20 | individual | 8 | 1297.81 | 1685.90 | 1352.33 | 737.50 | 247232.00 | 233920.00 |
| torch | 20 | shared | 1 | 101.80 | 156.33 | 109.85 | 8928.52 | 242544.00 | 231536.00 |
| torch | 20 | shared | 2 | 106.37 | 163.29 | 230.73 | 8506.02 | 242432.00 | 231424.00 |
| torch | 20 | shared | 4 | 117.31 | 185.39 | 499.32 | 7859.81 | 242572.00 | 231564.00 |
| torch | 20 | shared | 8 | 124.84 | 208.02 | 1092.35 | 7270.75 | 242488.00 | 231428.00 |
| torch | 256 | shared | 1 | 383.34 | 531.48 | 397.02 | 2503.35 | 290756.00 | 255044.00 |
| torch | 256 | shared | 2 | 311.99 | 733.89 | 1022.46 | 1944.44 | 290364.00 | 254780.00 |
| torch | 256 | shared | 4 | 253.49 | 371.81 | 1071.36 | 3705.86 | 290652.00 | 254940.00 |
| torch | 256 | shared | 8 | 285.23 | 466.64 | 2436.17 | 3270.99 | 290520.00 | 254860.00 |

### Paced

| runtime | agents | weights | hz | ticks/expected | missed | lateness p95 us | cpu fraction |
|---|---|---|---|---|---|---|---|
| numpy | 1 | shared | 10.00 | 100/100 | 0 | 337.76 | 0.00 |
| numpy | 1 | shared | 20.00 | 200/200 | 0 | 366.94 | 0.00 |
| numpy | 20 | individual | 10.00 | 100/100 | 0 | 1034.69 | 0.01 |
| numpy | 20 | individual | 20.00 | 200/200 | 0 | 1052.92 | 0.02 |
| numpy | 20 | shared | 10.00 | 100/100 | 0 | 351.64 | 0.00 |
| numpy | 20 | shared | 20.00 | 200/200 | 0 | 357.11 | 0.00 |
| torch | 1 | shared | 10.00 | 100/100 | 0 | 530.46 | 0.00 |
| torch | 1 | shared | 20.00 | 200/200 | 0 | 537.31 | 0.01 |
| torch | 20 | individual | 10.00 | 100/100 | 0 | 2442.24 | 0.02 |
| torch | 20 | individual | 20.00 | 200/200 | 0 | 2119.92 | 0.04 |
| torch | 20 | shared | 10.00 | 100/100 | 0 | 775.62 | 0.00 |
| torch | 20 | shared | 20.00 | 200/200 | 0 | 642.35 | 0.01 |
