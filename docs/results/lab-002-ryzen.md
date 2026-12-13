# LAB-002: inferencja GRU 64 na Ryzen 3700X

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

Pomiar z 2026-12-07, commit `fcfb90e` (czyste drzewo), [runbook](../runbooks/lab-002-gru-benchmark.md).
Surowe manifesty (108) i podsumowanie: [20261207T145853Z.tar.xz](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-002/20261207T145853Z.tar.xz).

## Środowisko

Ryzen 7 3700X, kontener widzi 16 wątków sprzętowych i ok. 31 GiB RAM, bez limitu CPU; Docker na WSL2;
flagi: sse4_2, avx, avx2, fma, f16c; Python 3.13.18; NumPy 2.5.5 (scipy-openblas 0.3.34); PyTorch
2.15.0+cpu. Obraz runtime 278 MB, treningowy 1,51 GB.

GRU 64, 101 wejść, 6 wyjść, float32, identyczne wagi, wejścia i stan początkowy. Zgodność wyników
NumPy i PyTorch sprawdzona dla wszystkich mieszkańców we wszystkich biegach (tolerancja 1e-4).

## Wnioski z pomiaru

- NumPy z 1 wątkiem jest szybszy dla 1 agenta (29 wobec 70 µs), wsadu 20 (61 wobec 100 µs) i 20
  agentów z osobnymi wagami (0,52 wobec 1,37 ms). Przy wsadzie 256 oba są na tym samym poziomie
  (384 i 378 µs).
- Pamięć procesu przy 1–20 agentach: NumPy ok. 35–42 MiB, PyTorch ok. 232–241 MiB.
- Więcej wątków nie pomaga przy małych obciążeniach. Przy wsadzie 256 skraca czas najwyżej o
  ok. 10 % (NumPy) i 30 % (PyTorch), a zużycie CPU rośnie wielokrotnie.
- Wszystkie biegi 10 i 20 Hz zmieściły się w czasie (0 spóźnionych ticków); inferencja zajmuje
  najwyżej kilka procent jednego rdzenia.
- Osobne wagi na agenta są w tej implementacji (pętla w Pythonie) ok. 9 razy droższe niż wsad w
  NumPy. To koszt tej implementacji, nie dowód o najlepszej możliwej.

## Czego ten pomiar nie pokazuje

- Nic o treningu ani o Dell Wyse 5070 (inny procesor, bez AVX według niepotwierdzonych źródeł).
- Nic o całej symulacji: tylko przejście w przód.
- Wobec poprzedniego przebiegu (commit `376322e`) mediana p50 różni się o ponad 15 % w 1 z 32
  komórek (PyTorch, 1 agent, 4 wątki: poprzednio 137 µs, teraz 71 µs); małe różnice między wariantami to szum.
- Biegi paced wykonano po razie, więc nie mówią nic o rozrzucie.
- Wybór runtime należy do LAB-003.

## Tabele

### Unpaced (mediana z 3 powtórzeń)

| runtime | agents | weights | threads | wall p50 us | wall p95 us | cpu us/tick | ticks/s | peak RSS KiB | RSS before work KiB | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| numpy | 1 | shared | 1 | 28.54 | 36.48 | 29.03 | 33251.81 | 35916.00 | 34892.00 | 3 |
| numpy | 1 | shared | 2 | 28.46 | 35.49 | 28.80 | 33449.10 | 35704.00 | 34788.00 | 3 |
| numpy | 1 | shared | 4 | 29.49 | 44.84 | 30.69 | 31442.82 | 35944.00 | 34792.00 | 3 |
| numpy | 1 | shared | 8 | 29.18 | 41.09 | 29.76 | 32337.88 | 35840.00 | 34816.00 | 3 |
| numpy | 20 | individual | 1 | 521.31 | 585.98 | 527.41 | 1889.44 | 43212.00 | 43212.00 | 3 |
| numpy | 20 | individual | 2 | 530.70 | 667.16 | 545.75 | 1824.91 | 43320.00 | 43320.00 | 3 |
| numpy | 20 | individual | 4 | 537.29 | 750.89 | 558.81 | 1782.66 | 43364.00 | 43364.00 | 3 |
| numpy | 20 | individual | 8 | 538.11 | 733.31 | 558.53 | 1782.85 | 43264.00 | 43264.00 | 3 |
| numpy | 20 | shared | 1 | 60.95 | 84.99 | 62.86 | 15603.56 | 40524.00 | 40524.00 | 3 |
| numpy | 20 | shared | 2 | 62.36 | 90.00 | 65.39 | 14996.72 | 40664.00 | 40664.00 | 3 |
| numpy | 20 | shared | 4 | 62.35 | 88.91 | 64.50 | 15194.78 | 40680.00 | 40680.00 | 3 |
| numpy | 20 | shared | 8 | 62.82 | 93.01 | 67.23 | 14578.00 | 40576.00 | 40576.00 | 3 |
| numpy | 256 | shared | 1 | 383.71 | 602.23 | 421.16 | 2364.32 | 112112.00 | 112112.00 | 3 |
| numpy | 256 | shared | 2 | 345.51 | 647.07 | 792.75 | 2512.73 | 112092.00 | 112092.00 | 3 |
| numpy | 256 | shared | 4 | 343.52 | 647.52 | 1566.22 | 2548.66 | 112240.00 | 112240.00 | 3 |
| numpy | 256 | shared | 8 | 386.78 | 670.86 | 3473.47 | 2297.41 | 112260.00 | 112260.00 | 3 |
| torch | 1 | shared | 1 | 70.27 | 104.74 | 74.32 | 13151.64 | 237988.00 | 229412.00 | 3 |
| torch | 1 | shared | 2 | 70.92 | 110.28 | 76.19 | 12797.09 | 238084.00 | 229508.00 | 3 |
| torch | 1 | shared | 4 | 71.39 | 123.44 | 79.62 | 12243.39 | 238252.00 | 229676.00 | 3 |
| torch | 1 | shared | 8 | 72.02 | 119.09 | 78.12 | 12472.22 | 238420.00 | 229716.00 | 3 |
| torch | 20 | individual | 1 | 1365.82 | 1913.60 | 1445.99 | 689.97 | 247032.00 | 233720.00 | 3 |
| torch | 20 | individual | 2 | 1401.39 | 2036.52 | 1491.11 | 668.85 | 247252.00 | 234068.00 | 3 |
| torch | 20 | individual | 4 | 1353.25 | 1917.75 | 1437.78 | 693.77 | 247184.00 | 234000.00 | 3 |
| torch | 20 | individual | 8 | 1344.74 | 1920.77 | 1434.61 | 695.07 | 247128.00 | 233944.00 | 3 |
| torch | 20 | shared | 1 | 100.13 | 139.82 | 105.68 | 9295.19 | 242440.00 | 231560.00 | 3 |
| torch | 20 | shared | 2 | 103.42 | 160.93 | 227.90 | 8721.58 | 242576.00 | 231444.00 | 3 |
| torch | 20 | shared | 4 | 105.83 | 185.78 | 475.23 | 8349.71 | 242552.00 | 231416.00 | 3 |
| torch | 20 | shared | 8 | 124.25 | 231.20 | 1091.00 | 7306.13 | 242604.00 | 231564.00 | 3 |
| torch | 256 | shared | 1 | 378.00 | 569.24 | 403.78 | 2462.62 | 290312.00 | 254804.00 | 3 |
| torch | 256 | shared | 2 | 283.68 | 434.29 | 614.55 | 3211.41 | 290768.00 | 255184.00 | 3 |
| torch | 256 | shared | 4 | 265.50 | 429.03 | 1138.45 | 3490.39 | 290828.00 | 255240.00 | 3 |
| torch | 256 | shared | 8 | 278.61 | 473.79 | 2397.66 | 3326.39 | 290296.00 | 254712.00 | 3 |

### Paced (pojedynczy bieg)

| runtime | agents | weights | hz | ticks/expected | missed | lateness p95 us | cpu fraction | runs |
|---|---|---|---|---|---|---|---|---|
| numpy | 1 | shared | 10.00 | 100/100 | 0 | 305.78 | 0.00 | 1 |
| numpy | 1 | shared | 20.00 | 200/200 | 0 | 364.21 | 0.00 | 1 |
| numpy | 20 | individual | 10.00 | 100/100 | 0 | 1271.97 | 0.01 | 1 |
| numpy | 20 | individual | 20.00 | 200/200 | 0 | 1211.67 | 0.02 | 1 |
| numpy | 20 | shared | 10.00 | 100/100 | 0 | 376.29 | 0.00 | 1 |
| numpy | 20 | shared | 20.00 | 200/200 | 0 | 395.82 | 0.00 | 1 |
| torch | 1 | shared | 10.00 | 100/100 | 0 | 564.47 | 0.00 | 1 |
| torch | 1 | shared | 20.00 | 200/200 | 0 | 592.54 | 0.01 | 1 |
| torch | 20 | individual | 10.00 | 100/100 | 0 | 2232.44 | 0.02 | 1 |
| torch | 20 | individual | 20.00 | 200/200 | 0 | 2255.06 | 0.04 | 1 |
| torch | 20 | shared | 10.00 | 100/100 | 0 | 577.21 | 0.00 | 1 |
| torch | 20 | shared | 20.00 | 200/200 | 0 | 603.51 | 0.01 | 1 |
