# LAB-007: siatki E3a i E3b, kontrole i test końcowy

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

2026-12-07, Ryzen 3700X, `python:3.13.18-slim`. Aktualny wynik:
[EXP-005](../experiments/EXP-005-grid-controls-corner-view.md), commit testu `e4fcbd5` (czyste drzewo),
epizody `test` 1000–1999. Manifesty: [test](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-007/exp005-test-20261207.tar.xz),
[walidacja](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-007/grid-val-corner-20261207.tar.xz). Wcześniejszy
[EXP-004](../experiments/EXP-004-grid-controls.md) (niepełna reguła zasłaniania) jest zachowany niżej.

## EXP-005: poprawiona reguła widzenia (1000 epizodów na komórkę)

| środowisko | rozmiar | referencja: sukces / SPL | kontrola: sukces / SPL | kontrola znormalizowana | werdykt |
|---|---|---|---|---|---|
| E3a | 5 | 1,000 / 1,000 | 0,336 / 0,308 | 0,306 | przeszło |
| E3a | 9 | 1,000 / 1,000 | 0,038 / 0,035 | 0,035 | przeszło |
| E3a | 15 | 1,000 / 1,000 | 0,000 / 0,000 | 0,000 | przeszło |
| E3b | 5 | 1,000 / 1,000 | 0,069 / 0,069 | 0,067 | przeszło |
| E3b | 9 | 1,000 / 1,000 | 0,024 / 0,024 | 0,024 | przeszło |
| E3b | 15 | 1,000 / 1,000 | 0,009 / 0,009 | 0,009 | przeszło |

Losowy: mediana 10 seedów SPL najwyżej 0,003 (pojedynczy seed najwyżej 0,005).

| rozmiar | E3a pamięć / bez pamięci, µs | E3b planer / zachłanny, µs |
|---|---|---|
| 5 | 20 / 2 | 60 / 5 |
| 9 | 39 / 3 | 555 / 18 |
| 15 | 20 / 2 | 456 / 22 |

Około 25 MiB na proces. Czasy mierzone, gdy na maszynie działały też inne zadania (planer przy 9 wyszedł
drożej niż przy 15), więc to rząd wielkości, nie benchmark.

## Reguła widzenia i dwie poprawki

Pole jest widoczne, gdy wolne są wszystkie pola, których domknięty kwadrat przecina odcinek między środkami
pól, także samym narożnikiem. Przed EXP-004 poprawiono zasłanianie ścianą na wprost, ale **poprawka była
niepełna**: pola dotykające odcinka narożnikiem, w tym boczne przy polu bezpośrednio po skosie, nadal nie
zasłaniały. Znalazł to właściciel. Testy geometrii mają teraz ręcznie wypisane wymagane pola.

## Przegląd zasadności (#34)

1. **Twierdzenie:** na tych rozmiarach E3a i E3b odróżniają agenta z mapą lub planerem od wskazanej kontroli.
   Nie mówi nic o agentach uczących się ani o samodzielnej eksploracji.
2. **Skróty:** w E3a zwiedzanie jest wymuszone, w E3b cała mapa jest widoczna. Przecieki sprawdzają testy
   niezależne od funkcji widzenia.
3. **Kontrole:** słabe. `greedy` i agent bez mapy są blisko zera w większych rozmiarach. Dalsze ulepszenie:
   silniejsza kontrola bez planera (podążanie wzdłuż ściany) i automat stanowy.
4. **Trudność:** referencje są w suficie z założenia; nie porównują architektur.
5. **Uczciwość:** ta sama obserwacja i akcje dla referencji i kontroli; bez strojenia.
6. **Generalizacja:** tylko nowe seedy tego samego generatora.
7. **Wyniki:** agenci skryptowi są deterministyczni; losowy ma 10 seedów. Porażki to wyczerpany limit kroków.
8. **Mieszkańcy i koszt:** BFS na małej mapie nie mówi o skalowaniu; to LAB-009.
9. **Następny test:** kontrola idąca wzdłuż ściany na E3b.

## EXP-004 (zastąpiony: niepełna reguła widzenia, commit `ea501b0`, epizody 0–999)

Manifesty: [test](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-007/exp004-test-20261207.tar.xz), [walidacja](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-007/grid-val-20261207.tar.xz).

### Wynik testu (1000 epizodów na komórkę)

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

### Koszt (czas CPU na decyzję, pamięć szczytowa procesu)

| rozmiar | E3a pamięć / bez pamięci, µs | E3b planer / zachłanny, µs |
|---|---|---|
| 5 | 21 / 2 | 90 / 9 |
| 9 | 19 / 2 | 187 / 11 |
| 15 | 23 / 2 | 476 / 25 |

Około 25 MiB na proces. Czasy pochodzą z testu, w którym biegły 4 procesy naraz obok innych zadań: to rząd
wielkości, nie benchmark. W E3a liczone są tylko kroki z decyzją, bez wymuszonego zwiedzania.

## Ograniczenia

- Tylko agenci skryptowi: nic o agentach uczących się.
- Kontrole są słabe w większych rozmiarach (bliskie zeru). Silniejsza kontrola bez planowania, np. idąca wzdłuż
  ściany, nie była sprawdzona, więc nie wiadomo, ile z trudności E3b wymaga rzeczywiście planowania.
- Koszt planowania w funkcji długości i liczby planów (A10) należy do LAB-009.
