# LAB-003: trening na CPU i granica trening / inferencja

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

Pomiar z 2026-12-07, commit `159922e` (czyste drzewo), Ryzen 3700X, Docker na WSL2,
[runbook](../runbooks/lab-003-training.md). Surowe manifesty, parity, podsumowanie i checkpointy
seeda 0: [20261207T162837Z.tar.xz](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-003/20261207T162837Z.tar.xz).

## Co porównano

GRU 64 z głową 4 akcji, nadzorowane E1 (strata na ticku pytania), batch 64, Adam lr 0,01. PyTorch
2.15.0+cpu oraz referencja z ręcznym BPTT w NumPy 2.5.5: te same wagi startowe, sekwencje,
arytmetyka optymalizatora i liczby aktualizacji. Tylko seedy `train` i `val`. Bez strojenia.

## Wyniki

Przepustowość (opóźnienie 20, 200 aktualizacji, mediana z 3, 1 wątek):

| wejścia | NumPy aktualizacji/s | PyTorch aktualizacji/s | pamięć szczytowa NumPy / PyTorch |
|---|---|---|---|
| 6 | 210 | 133 | 66 / 326 MiB |
| 101 | 174 | 117 | 72 / 331 MiB |

- Więcej wątków nie daje istotnego zysku (najwyżej ok. 13 %), a zużycie CPU rośnie wielokrotnie.
- Czas do 0,99 trafności na `val` (1 wątek, po jednym biegu, sam czas aktualizacji):

| opóźnienie | seed | aktualizacje (oba) | NumPy | PyTorch |
|---|---|---|---|---|
| 5 | 0 / 1 / 2 | 50 / 50 / 50 | 0,08 / 0,10 / 0,09 s | 0,18 / 0,19 / 0,17 s |
| 20 | 0 / 1 / 2 | 500 / 600 / 350 | 2,8 / 3,2 / 1,9 s | 3,9 / 8,0 / 5,0 s |

- Oba warianty osiągają cel po tej samej liczbie aktualizacji (co 50) i mają niemal identyczne krzywe;
  różni się jeden punkt (opóźnienie 20, seed 2, aktualizacja 300: 0,647 i 0,631). Przy opóźnieniu 20
  trafność długo zostaje na poziomie losowym (ok. 0,25), potem szybko rośnie.
- Generowanie epizodów w `lab.env` trwa przy opóźnieniu 20 od 1,6 do 4,1 s na bieg, czyli tyle samo
  rzędu co same aktualizacje.

## Eksport i zgodność

- Checkpoint `ala-gru` v1: `.npz` bez pickle, wersja, kształty, dtype, kolejność bramek r, z, n, reset
  do zer; złe pliki są odrzucane.
- Wszystkie 12 wytrenowanych checkpointów: PyTorch i runtime NumPy zgodne co do wyjść i stanu
  ukrytego przez 200 ticków, 20 agentów, losowe wejścia i resety. Największa różnica 7,8e-5 przy
  tolerancji 1e-4: zapas jest mały i trzeba go sprawdzać po każdym treningu.
- Runtime NumPy daje na `val` tę samą trafność co trener (sprawdzone ręcznie dla 12 checkpointów).

## Ograniczenia

- To próba inżynierska, nie wynik H1: 3 seedy, `val`, jedno zadanie, opóźnienia 5 i 20.
- Czasy PyTorch w biegach do celu przy opóźnieniu 20 wahają się (7,7–14,3 ms na aktualizację wobec
  7,5 ms w teście przepustowości). Przyczyny nie badano; nie wykluczono innego obciążenia komputera.
- Mierzony krok PyTorch liczy głowę wyjściową na wszystkich tickach, NumPy tylko na ostatnim, i nie ma
  rozgrzewki. Oba działają na niekorzyść PyTorch; wielkości efektu nie zmierzono.
- `training.summarize` nie sprawdza liczby wątków, maszyny ani obrazu i rozpoznaje biegi do celu po
  nazwie; dla tego pomiaru sprawdzono to ręcznie. Powiązanie parity z hashem checkpointu i kontrolę liczb
  dodano po pomiarze; zapisane wyniki przechodzą nową walidację.
- Przepływ nie zapisuje stanu optymalizatora, więc treningu nie da się wznowić z checkpointu.
- Nic o GPU, Wyse, RL ani uczeniu w trakcie życia agenta.
