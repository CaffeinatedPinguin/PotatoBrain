# LAB-007: siatki E3a i E3b, kontrole i test końcowy

2026-12-07, Ryzen 3700X, `python:3.13.18-slim`. Wpis eksperymentu:
[EXP-004](../experiments/EXP-004-grid-controls.md), commit testu `ea501b0` (czyste drzewo).
Manifesty: [test](lab-007/exp004-test-20261207.tar.xz), [walidacja](lab-007/grid-val-20261207.tar.xz).

## Wynik testu (1000 epizodów na komórkę)

| środowisko | rozmiar | referencja: sukces / SPL | kontrola: sukces / SPL | kontrola znormalizowana | werdykt |
|---|---|---|---|---|---|
| E3a | 5 | 1,000 / 1,000 | 0,352 / 0,321 | 0,319 | przeszło |
| E3a | 9 | 1,000 / 1,000 | 0,035 / 0,032 | 0,032 | przeszło |
| E3a | 15 | 1,000 / 1,000 | 0,000 / 0,000 | 0,000 | przeszło |
| E3b | 5 | 1,000 / 1,000 | 0,071 / 0,071 | 0,070 | przeszło |
| E3b | 9 | 1,000 / 1,000 | 0,030 / 0,030 | 0,030 | przeszło |
| E3b | 15 | 1,000 / 1,000 | 0,007 / 0,007 | 0,007 | przeszło |

Referencja to agent z prywatną mapą (E3a) i planer (E3b); kontrola to agent bez pamięci mapy i agent zachłanny.
Losowy (mediana 10 seedów) ma SPL najwyżej 0,003.

## Koszt (czas CPU na decyzję, pamięć szczytowa procesu)

| rozmiar | E3a pamięć / bez pamięci, µs | E3b planer / zachłanny, µs |
|---|---|---|
| 5 | 21 / 2 | 90 / 9 |
| 9 | 19 / 2 | 187 / 11 |
| 15 | 23 / 2 | 476 / 25 |

Około 25 MiB na proces. Czasy pochodzą z testu, w którym biegły 4 procesy naraz obok innych zadań: to rząd
wielkości, nie benchmark. W E3a liczone są tylko kroki z decyzją, bez wymuszonego zwiedzania.

## Błąd znaleziony przed testem

Niezależne review wykryło, że w E3a ściana na wprost nie zasłaniała pola po skosie, więc ukryty cel mógł trafić
do obserwacji, a test przecieku tego nie widział. Poprawiono i dodano test niezależny od funkcji widzenia.
Testu na seedach `test` przed poprawką nie uruchamiano.

## Ograniczenia

- Tylko agenci skryptowi: nic o agentach uczących się.
- Kontrole są słabe w większych rozmiarach (bliskie zeru). Silniejsza kontrola bez planowania, np. idąca wzdłuż
  ściany, nie była sprawdzona, więc nie wiadomo, ile z trudności E3b wymaga rzeczywiście planowania.
- Koszt planowania w funkcji długości i liczby planów (A10) należy do LAB-009.
