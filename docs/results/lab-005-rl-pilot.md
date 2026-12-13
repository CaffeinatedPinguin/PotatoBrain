# LAB-005: pilot kosztu treningu RL

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

Pomiar z 2026-12-07, commit `c32187f` (czyste drzewo), Ryzen 3700X, Docker na WSL2, PyTorch 2.15.0+cpu,
1 wątek na trening, tylko seedy `train` i `val`. Skrypt: `training/rl_pilot.sh`. Manifesty obu przebiegów:
[rl-pilot-20261207.tar.xz](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/rl-pilot-20261207.tar.xz).

To pilot kosztu i uczalności, nie wynik EXP-002: 3 seedy, `val`, hiperparametry domyślne (lr 0,01,
gamma 0,99, entropia 0,01, wartość 0,5, batch 64), bez strojenia.

## Uczalność i czas na seed (jeden trening naraz)

| zadanie | opóźnienie | aktualizacje do 0,95 | epizody | czas treningu |
|---|---|---|---|---|
| E2 | 0 | 50 | 3 200 | ok. 0,2 s |
| E2 | 5 | 50 | 3 200 | ok. 0,4 s |
| E2 | 20 | 100 | 6 400 | ok. 1,5 s |
| E2 | 60 | 100–150 | 6 400–9 600 | 3,8–5,3 s |
| E1 | 5 | 100–150 | 6 400–9 600 | 0,6–1,1 s |
| E1 | 20 | 400–500 | 25 600–32 000 | 6,3–7,7 s |

- Czas treningu to generowanie epizodów, zbieranie doświadczeń i aktualizacje, bez ewaluacji i startu
  procesu. Liczba aktualizacji ma rozdzielczość 50.
- Przy opóźnieniu 20 podział to ok. 25 % generowanie epizodów (Python), 25 % zbieranie doświadczeń
  (GRU tick po ticku), 50 % aktualizacja. Pamięć szczytowa ok. 320–360 MiB na trening.

## Równoległe treningi (E2, opóźnienie 20, 2000 aktualizacji każdy)

| treningi naraz | łącznie kroków/s | kroków/s na trening |
|---|---|---|
| 1 | 85 000 | 97 000 |
| 4 | 289 000 | 84 000 |
| 8 | 449 000 | 66 000 |
| 12 | 518 000 | 51 000 |
| 16 | 543 000 | 44 000 |

Łączna przepustowość obejmuje start kontenerów i ewaluację (ok. 1,7 % czasu procesu w tych biegach);
kolumna „na trening” obejmuje tylko pętlę treningową. 8 rdzeni daje ok. 5,3 raza więcej niż jeden trening,
16 treningów ok. 6,4 raza.

### Rozbieżność między dwoma przebiegami

Surowe wyniki obu przebiegów (manifesty, `scaling.txt`, `summary.md`) są w archiwum:
`rl-20261207T172935Z` (skalowanie po 300 aktualizacji) i `rl-20261207T173338Z` (po 2000, tabela wyżej).

| treningi naraz | przebieg 1: łącznie / na trening | przebieg 2: łącznie / na trening |
|---|---|---|
| 1 | 24 000 / 52 000 | 85 000 / 97 000 |
| 4 | 173 000 / 90 000 | 289 000 / 84 000 |
| 8 | 256 000 / 64 000 | 449 000 / 66 000 |
| 12 | 312 000 / 51 000 | 518 000 / 51 000 |
| 16 | 310 000 / 42 000 | 543 000 / 44 000 |

Wynika z definicji: przepustowość łączna obejmuje start kontenerów, więc przy biegach kilkusekundowych
jest zaniżona. Liczby „na trening” przy 4–16 są w obu przebiegach zbliżone.

Niewyjaśnione: pojedyncze wolne biegi w przebiegu 1 (skalowanie z jednym treningiem 52 000; także
`e1-d20-s2`, `e2-d0-s1`, `e2-d0-s2` i `e2-d5-s0` w części o uczalności). Hipotezy, żadna nie sprawdzona:
chwilowe obciążenie hosta przez inne procesy; planowanie maszyny WSL2 lub taktowanie CPU; zimny start.
Każdy punkt zmierzono raz na przebieg, więc rozrzutu nie znamy.

Decyzja właściciela (2026-12-07): bez wynajmu i bez CUDA; robocza konfiguracja dla podobnych
eksperymentów to 8 treningów naraz.

## E1 z opóźnieniem 60 (pilot ograniczony)

Commit `08711a5` (czyste drzewo), budżet ustalony przed startem: 5000 aktualizacji, 3 seedy,
`val`, zatrzymanie przy 0,95, te same hiperparametry. Manifesty z pełnymi krzywymi:
[rl-e1d60-20261207.tar.xz](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/rl-e1d60-20261207.tar.xz).

| aktualizacje | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 0 | 0,23 | 0,23 | 0,28 |
| 100 | 0,27 | 0,23 | 0,27 |
| 200 | 0,24 | 0,24 | 0,28 |
| 300 | 0,29 | 0,26 | 0,26 |
| 350 | 0,28 | 0,30 | 0,26 |
| 400 | 0,51 | 0,49 | 0,49 |
| 450 | 0,74 | 0,49 | 0,49 |
| 500 | 0,77 | 0,49 | 1,00 |
| 550 | 1,00 | 1,00 | – |

Próg osiągnięty po 550, 550, 500 aktualizacjach (35200, 35200, 32000 epizodów). Krzywa to długie
plateau na poziomie losowym i potem stromy skok. Czas treningu 27, 28, 25 s na seed; trzy biegły naraz,
równolegle z innymi zadaniami, więc to nie jest benchmark. Kontrola: po wyzerowaniu wskazówki na ticku 0
wytrenowane sieci spadają do 0,26 / 0,23 / 0,23, więc wskazówka nie przecieka późniejszymi obserwacjami.

## E2 po usunięciu flagi pierwszego ticku

Niezależne review wskazało, że flaga `is_first` w obserwacji E2 oznacza akurat istotny tick, a zadaniu nie
jest potrzebna. Od commitu `809d8b4` obserwacja E2 jest taka sama na każdym ticku. Wszystkie pomiary E2
wyżej powstały jeszcze z flagą. Powtórka uczalności (3 seedy, `val`, te same hiperparametry,
[manifesty](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/rl-e2-no-flag-20261207.tar.xz)):

| opóźnienie | aktualizacje do 0,95 | z flagą |
|---|---|---|
| 0 | 50 / 50 / 50 | 50 |
| 5 | 50 / 50 / 50 | 50 |
| 20 | 100 / 100 / 100 | 100 |
| 60 | 150 / 150 / 100 | 100–150 |

Czasów tej powtórki nie porównujemy, bo w tle działały inne zadania. Kontrole referencyjne przez
`python -m lab.run --env e2`: agent ze znanym przypisaniem ma 1,0, losowy około 0,25.

## Co to znaczy dla sprzętu

Dla GRU 64 na E1 i E2 wynajem sprzętu nie jest potrzebny: treningi z tej tabeli trwają sekundy.
E1 z opóźnieniem 60 też mieści się w dziesiątkach sekund na seed (sekcja wyżej).

Nie wynika z tego nic o większych modelach, środowiskach z pętlą i droższą symulacją, świecie z wieloma
uczącymi się mieszkańcami ani o GPU.

## Jak przypisywana jest nagroda w czasie

Metoda to REINFORCE ze zwrotem Monte Carlo i wyuczoną linią bazową (actor-critic bez bootstrapu):

- Epizod jest zbierany w całości, potem jedna aktualizacja na batchu 64 epizodów (BPTT przez cały epizod).
- Nagroda `r` (0 albo 1) przychodzi na ostatnim ticku. Każdy tick dostaje zwrot `G_t = gamma^(T-1-t) * r`.
- Strata polityki: `-log pi(a_t) * (G_t - V_t)`, średnia po wszystkich tickach i epizodach; do tego błąd
  wartości `(V_t - G_t)^2` i premia za entropię.
- Nie ma śladów kwalifikowalności, uczenia TD, modelowania nagrody ani wag zależnych od ticku.

### Czy trening dostaje informację, która akcja się liczyła

Algorytm nie. `update` przyjmuje obserwacje, wykonane akcje i jedną nagrodę na epizod; numer istotnego
ticku zna tylko funkcja oceniająca w `training/rl_env.py`, która zwraca samą nagrodę.

W chwili pilota obserwacja E2 oznaczała pierwszy tick flagą `is_first` (usunięta później, sekcja niżej;
zerowy stan ukryty i tak wyróżnia ten tick). Kontrole
na E2 z opóźnieniem 20, 300 aktualizacji, 3 seedy, `val` (jednorazowy skrypt, poza repozytorium):

| wariant | wynik `val` | 0,95 od aktualizacji |
|---|---|---|
| bez zmian | 1,000 / 1,000 / 1,000 | 100 |
| nagrody przetasowane między epizodami | 0,252 / 0,250 / 0,252 | nigdy |
| `is_first` wyzerowane | 1,000 / 1,000 / 1,000 | 100 |

Przetasowanie sprowadza wynik do losowego, więc sygnał płynie tylko przez nagrodę. Usunięcie flagi niczego
nie zmienia. Po treningu akcje na dalszych tickach zgadzają się z symbolem tylko w 16–47 %: sieć nauczyła
się akurat pierwszej akcji, a nie „zawsze wskazuj symbol”.

### Dlaczego E2 jest łatwe

Nagroda zależy od jednej akcji, a pozostałe akcje nie wpływają ani na nagrodę, ani na obserwacje. Zwrot
Monte Carlo przenosi więc nagrodę do pierwszego ticku bez dodatkowego szumu od innych decyzji; opóźnienie
zmienia głównie mnożnik `gamma^delay` (0,55 przy 60). E2 zostaje jako punkt odniesienia.

## Propozycja E2b (do zatwierdzenia, nie zaimplementowane)

**Wariant A (zalecany): ukryty istotny tick.** Na każdym z `D` ticków widać nowy losowy symbol. Na końcu
epizodu nagroda 1, jeśli akcja na jednym, losowym i niewidocznym ticku `tau` równała się tamtejszemu
symbolowi. Każda akcja jest potencjalnie istotna, a sygnał dla pojedynczej słabnie jak `1/D`. Oracle: 1,0;
losowy: 0,25. Trudność reguluje samo `D`, eksploracja pozostaje łatwa.

**Wariant B: koniunkcja.** Nagroda 1 tylko wtedy, gdy poprawne były wszystkie `K` akcje na tickach
oznaczonych w obserwacji. Trudniejsze, ale miesza przypisanie nagrody z eksploracją (losowy: `4^-K`).

## Obserwacje do EXP-002

- RL od losowych wag nauczył się E1 przy opóźnieniu 20 na 3 z 3 seedów. H2 przewiduje wynik poniżej 0,5,
  więc może zostać odrzucona; rozstrzyga dopiero zarejestrowany test na 10 seedach.
- H2 pozostaje bez zmian. Jej ewentualne odrzucenie jest wynikiem.
- E2 uczy się szybko także przy opóźnieniu 60 (przyczyna wyżej).
- E1 z opóźnieniem 60 również został nauczony na 3 z 3 seedów.
