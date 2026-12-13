# LAB-005: RL od losowych wag na E1 (EXP-002)

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

2026-12-07, Ryzen 3700X, CPU. Wpis: [EXP-002](../experiments/EXP-002-rl-from-scratch.md). Commit testu
`bb55de7` (czyste drzewo; hash sprzed squash merge), ten sam co w [EXP-001](lab-004-supervised-memory.md). Ta sama
sieć GRU 64, 10 seedów (100–109), 4000 aktualizacji po 64 epizody, 2000 epizodów `test`. Trener RL dostaje
tylko nagrodę na końcu epizodu. Manifesty i wspólne podsumowanie:
[exp002-test.tar.xz](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/exp002-test-20261207.tar.xz).

## Wynik

| opóźnienie | RL: mediana, przedział 95 % | nadzorowane (EXP-001) |
|---|---|---|
| 5 | 1,000 (1,000–1,000) | 1,000 |
| 20 | 1,000 (1,000–1,000) | 1,000 |
| 60 | 1,000 (1,000–1,000) | 1,000 |

**H2 odrzucona:** przewidywała wynik RL poniżej 0,5 przy opóźnieniu 20, a cały przedział leży na 1,000.
Hipoteza i próg zostały bez zmian; odrzucenia oczekiwano po przesiewie na `val` i zapisano to przed testem.

Opóźnienia niewidziane (modele trenowane na 20): 10: 1,000; 40: 1,000; 90: 1,000 (przedział 0,832–1,000).

## Szybkość uczenia

Mediana pierwszej aktualizacji z trafnością `val` ≥ 0,95; wszystkie seedy próg osiągnęły.

| opóźnienie | RL: aktualizacje / epizody | nadzorowane: aktualizacje / epizody |
|---|---|---|
| 5 | 100 / 6 400 | 50 / 3 200 |
| 20 | 450 / 28 800 | 550 / 35 200 |
| 60 | 650 / 41 600 | 1 825 / 116 800 |

Przy 20 i 60 RL doszedł do progu po mniejszej liczbie epizodów, mimo że dostaje mniej informacji (nagrodę zamiast
poprawnej odpowiedzi). **Przyczyny nie znamy** i nie jest to ranking metod: obie użyły tych samych
hiperparametrów bez strojenia, a straty różnią się (RL ma m.in. premię za entropię i uczoną linię bazową).

## E2: opóźniona nagroda (raportowane osobno)

Z [pilota RL](lab-005-rl-pilot.md) (3 seedy, `val`): opóźnienie 0 uczy się w 50 aktualizacji, 5 w 50, 20 w 100,
60 w 100–150. Kontrola ze znanym przypisaniem ma 1,0, losowa około 0,25; po przetasowaniu nagród wynik spada
do losowego. E2 nie wchodzi do H2. [Pilot E2b](lab-005-e2b-pilot.md) jest osobnym pomiarem.

## Eksport (ADR 0008)

Zero niezgodnych decyzji; największa różnica 1,03e-5, więc nic nie przekracza progu 1e-4. Przy nadzorowanym
treningu na opóźnieniu 60 były przekroczenia; różnicy między metodami nie badaliśmy.

Przy opóźnieniach niewidzianych (10, 40, 90) porównanie wykonano po teście na tych samych checkpointach,
epizodach i commicie ([raporty](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/exp002-unseen-parity-20261207.tar.xz)): zero niezgodnych decyzji,
największa różnica 2,2e-5.

## Koszt (orientacyjnie)

| opóźnienie | trening na seed, s (RL / nadz.) | szczytowy RSS, MiB (RL / nadz.) | decyzja GRU, µs (RL / nadz.) |
|---|---|---|---|
| 5 | 64 / 49 | 317 / 315 | 97 / 86 |
| 20 | 160 / 114 | 328 / 326 | 84 / 86 |
| 60 | 358 / 249 | 361 / 358 | 74 / 71 |

To czas pełnego budżetu 4000 aktualizacji przy 8 równoległych przebiegach i innych zadaniach na maszynie. To nie
benchmark. Pomiar w spokojnym oknie pozostaje do zrobienia.

## Przegląd zasadności (#34)

1. **Twierdzenie:** RL od zera uczy się E1 przy opóźnieniach do 60. Nie mówi o przypisaniu nagrody wielu
   zależnym decyzjom, o skutkach wcześniejszych działań ani o uczeniu w trakcie życia.
2. **Skróty:** jedna decyzja na stałym ticku, wskazówka na ticku 0, zerowy stan początkowy.
3. **Kontrole:** skryptowa pamięć i agent losowy; w pilocie wyzerowanie wskazówki i przetasowanie nagród.
4. **Trudność: sufit.** E1 nie rozróżnia metod po wyniku końcowym; zostaje tylko szybkość uczenia.
5. **Uczciwość:** te same epizody i aktualizacje, różna informacja, brak strojenia którejkolwiek metody.
6. **Generalizacja:** tylko inne opóźnienia tej samej rodziny.
7. **Wyniki:** per seed i krzywe w archiwum.
8. **Mieszkańcy i koszt:** BPTT po całym epizodzie i batch 64 równoległych żyć nie są dostępne mieszkańcowi,
   który żyje raz i bez resetu. Wynik nie przenosi się na uczenie online.
9. **Następny test:** środowisko, w którym wcześniejsze działania zmieniają późniejsze stany (kierunek
   zaakceptowany przez właściciela); osobno szybkość uczenia na trudniejszych szczeblach G-1.
