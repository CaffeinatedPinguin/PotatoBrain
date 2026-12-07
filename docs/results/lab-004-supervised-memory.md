# LAB-004: nadzorowana GRU 64 na E1 (EXP-001)

2026-12-07, Ryzen 3700X, CPU. Wpis: [EXP-001](../experiments/EXP-001-supervised-cue-memory.md). Commit testu
`bb55de7` (czyste drzewo; hash sprzed squash merge). 10 seedów modelu (100–109), 4000 aktualizacji po 64
epizody, 2000 epizodów `test`. Manifesty, raporty i podsumowanie:
[exp001-test.tar.xz](lab-004/exp001-test-20261207.tar.xz).

## Wynik

| opóźnienie | mediana (znormalizowana) | przedział 95 % | próg | werdykt |
|---|---|---|---|---|
| 5 | 1,000 | 1,000–1,000 | – | – |
| 20 | 1,000 | 1,000–1,000 | 0,9 | potwierdzony |
| 60 | 1,000 | 1,000–1,000 | 0,5 | potwierdzony |

**H1 potwierdzona.**

Opóźnienia niewidziane w treningu (modele trenowane na 20), opisowo:

| opóźnienie | mediana | przedział 95 % |
|---|---|---|
| 10 | 1,000 | 0,975–1,000 |
| 40 | 1,000 | 0,808–1,000 |
| 90 | 0,831 | 0,664–1,000 |

## Szybkość uczenia

Pierwsza aktualizacja z trafnością `val` ≥ 0,95 (mediana 10 seedów, wszystkie próg osiągnęły): opóźnienie 5:
50, 20: 550, 60: około 1825. Przed skokiem krzywa leży długo na poziomie losowym. Budżet 2000 byłby przy 60 na
granicy; pełne krzywe są w manifestach.

## Sonda liniowa

| opóźnienie | sonda na wytrenowanej sieci | akcja | sonda na sieci niewytrenowanej |
|---|---|---|---|
| 5 | 1,000 | 1,000 | 0,481 |
| 20 | 1,000 | 1,000 | 0,248 |
| 60 | 1,000 | 1,000 | 0,220 |

Przy opóźnieniu 5 już losowa sieć rekurencyjna przenosi część informacji o wskazówce.

## Eksport PyTorch → NumPy (ADR 0008)

Niezgodnych decyzji: zero we wszystkich przebiegach. Przy opóźnieniach 5 i 20 różnice są poniżej 1,3e-5. Przy 60
sześć z dziesięciu przebiegów przekracza 1e-4:

| seed | różnica logitów | różnica stanu | NumPy32 wobec float64 | PyTorch32 wobec float64 |
|---|---|---|---|---|
| 100 | 3,2e-3 | 2,3e-3 | 2,9e-3 | 3,8e-3 |
| 103 | 3,9e-3 | 8,3e-3 | 1,5e-2 | 2,3e-2 |
| 104 | 4,9e-4 | 4,3e-4 | 5,5e-4 | 5,7e-4 |
| 105 | 5,1e-4 | 6,5e-4 | 4,8e-4 | 1,8e-4 |
| 106 | 2,1e-4 | 2,3e-4 | 1,6e-3 | 1,8e-3 |
| 107 | 8,4e-4 | 1,1e-3 | 6,7e-4 | 4,5e-4 |

**Wyjaśnienie (hipoteza, niezweryfikowana):** obie implementacje float32 odchodzą od referencji float64 o ten
sam rząd wielkości, co pasuje do narastania zaokrągleń w rekurencji wytrenowanej na długim opóźnieniu, a nie do
błędu eksportu. Nie rozdzieliliśmy jednak zgodności pojedynczego kroku od narastania różnic w czasie. Zrobiłby to
proponowany test stabilności z [planu eksperymentów granicznych](../specs/limit-experiments.md). Wpływu na
skuteczność nie ma: wszystkie decyzje są zgodne.

**Opóźnienia niewidziane.** Oficjalny skrypt porównywał decyzje tylko na opóźnieniu treningowym. Brakujące
porównanie dla 10, 40 i 90 wykonano po teście, na tych samych checkpointach, epizodach i commicie, bez treningu
([raporty](lab-004/exp001-unseen-parity-20261207.tar.xz)): zero niezgodnych decyzji. Różnice powyżej 1e-4 ma dwa
przebiegi przy 40 (seedy 101, 105; najwyżej 3,8e-4) i pięć przy 90 (100, 101, 103, 105, 108; najwyżej 4,6e-3),
przy podobnym odejściu obu runtime’ów float32 od float64. Spadek wyniku przy 90 nie pochodzi więc z eksportu.

## Koszt (orientacyjnie)

| opóźnienie | trening: czas ścienny / CPU samych aktualizacji, s | szczytowy RSS treningu, MiB |
|---|---|---|
| 5 | 49 / 28 | 315 |
| 20 | 114 / 76 | 326 |
| 60 | 249 / 177 | 358 |

| opóźnienie | decyzja, µs: GRU | losowy | reaktywny | skryptowa pamięć |
|---|---|---|---|---|
| 5 | 86 | 2,4 | 3,0 | 1,9 |
| 20 | 86 | 2,2 | 2,7 | 1,6 |
| 60 | 71 | 1,9 | 2,2 | 1,4 |

Mediany 10 seedów. Czas CPU obejmuje aktualizacje, bez generowania danych. Pamięć inferencji (32–33 MiB) to szczyt
całego procesu ewaluacji, wspólnego dla wszystkich agentów, więc osobnej pamięci na agenta nie znamy (A9 spełnione
częściowo). Pomiar przy 8 równoległych przebiegach i innych zadaniach na maszynie to nie benchmark; czas decyzji z
LAB-002 (29 µs) mierzono w izolacji i inną pętlą. Pomiar w spokojnym oknie pozostaje do zrobienia.

