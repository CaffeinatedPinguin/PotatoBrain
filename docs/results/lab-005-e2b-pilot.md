# LAB-005: pilot E2b (ukryty istotny tick)

Pomiar z 2026-12-07, commit `d96273d` (czyste drzewo), seedy `train` i `val`, 3 seedy modelu, te same
hiperparametry co w [pilocie RL](lab-005-rl-pilot.md). Budżet ustalony przed startem: 5000 aktualizacji po 64
epizody, zatrzymanie przy nagrodzie 0,95, ewaluacja co 50. Manifesty z krzywymi:
[e2b-pilot-20261207.tar.xz](lab-005/e2b-pilot-20261207.tar.xz). To przesiew, nie wynik eksperymentu.

## Zadanie

Na każdym z `L` ticków widać nowy, niezależnie losowany symbol. Nagroda przychodzi na końcu i zależy od akcji
na jednym ukrytym ticku `tau`. Trener dostaje obserwacje, akcje i nagrodę, nigdy `tau`.

- **wiele decyzji:** `tau` losowane z wszystkich `L` ticków (opóźnienie od 0 do `L-1`);
- **jedna decyzja:** `tau = 0`, ten sam rozkład obserwacji, opóźnienie zawsze największe (`L-1`).

Jeśli wersja z wieloma decyzjami jest trudniejsza mimo krótszego średniego opóźnienia, przyczyną jest liczba
decyzji, nie opóźnienie.

## Wyniki (seedy 0 / 1 / 2)

| L | wariant | aktualizacje do 0,95 | końcowa nagroda | trafność na wszystkich tickach |
|---|---|---|---|---|
| 5 | wiele | 50 / 50 / 50 | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 |
| 5 | jedna | 50 / 50 / 50 | 1,00 / 1,00 / 1,00 | 0,58 / 0,90 / 0,86 |
| 20 | wiele | 100 / 100 / 100 | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 |
| 20 | jedna | 50 / 100 / 100 | 1,00 / 1,00 / 1,00 | 0,86 / 0,73 / 0,83 |
| 60 | wiele | 200 / 150 / 250 | 1,00 / 1,00 / 0,98 | 1,00 / 1,00 / 0,97 |
| 60 | jedna | 100 / 50 / 100 | 1,00 / 1,00 / 1,00 | 0,89 / 0,53 / 0,79 |

Trafność na wszystkich tickach jest tylko obserwacyjna: nie wpływa na trening ani na zatrzymanie. Nagroda i
trafność pochodzą z chwili zatrzymania, więc budżet po osiągnięciu progu nie był wykorzystany.

## Co z tego wynika

- Przy `L = 60` wiele decyzji wymaga około 2–2,5 raza więcej aktualizacji niż sama jedna decyzja przy takim samym
  lub dłuższym opóźnieniu. Przy 5 i 20 różnicy nie widać przy rozdzielczości 50 aktualizacji.
- E2b nadal jest łatwe. Prawdopodobna przyczyna (hipoteza): sieć dzieli wagi w czasie, a poprawne zachowanie to
  to samo odwzorowanie symbol → akcja na każdym ticku, więc sygnał z dowolnego ticku uczy wszystkich.

## Ograniczenia i dalej

Trzy seedy, `val`, jeden zestaw hiperparametrów. Wariant B (nagroda tylko za komplet poprawnych akcji na
oznaczonych tickach) zostaje jako pomysł na późniejszy eksperyment; nie jest zaimplementowany.
