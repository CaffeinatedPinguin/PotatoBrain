# LAB-005: pilot E2b (ukryty istotny tick)

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

Pomiar z 2026-12-07, czyste drzewo, seedy `train` i `val`, 3 seedy przebiegu (inicjalizacja, dane i losowanie
akcji), te same hiperparametry co w [pilocie RL](lab-005-rl-pilot.md). Budżet ustalony przed startem: 5000
aktualizacji po 64 epizody, zatrzymanie przy nagrodzie 0,95, ewaluacja co 50. Manifesty z krzywymi:
[warianty „wiele” i „tick 0”](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/e2b-pilot-20261207.tar.xz) (manifesty zapisują commit `d96273d`, po rebase
ten sam kod to `dd36774`), [kontrola środkowego ticku](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-005/e2b-mid-20261207.tar.xz) (commit `3f0d7f0`).
Hashe sprzed squash merge nie trafią do `main`. To przesiew, nie wynik eksperymentu.

## Zadanie

Na każdym z `L` ticków widać nowy, niezależnie losowany symbol. Nagroda przychodzi na końcu i zależy od akcji
na jednym ukrytym ticku `tau`. Trener dostaje obserwacje, akcje i nagrodę, nigdy `tau`.

Agent wybiera akcję na każdym ticku. Warianty różnią się tym, które ticki mogą być nagradzane:

- **wiele:** `tau` losowane z wszystkich `L` ticków (opóźnienie od 0 do `L-1`);
- **tick 0:** zawsze `tau = 0` (opóźnienie `L-1`);
- **środek:** zawsze `tau = (L-1)//2`, czyli 2, 9 i 29. Kontrola dodana po review: tick 0 ma zerowy stan ukryty,
  więc sieć może go odróżnić od pozostałych, a to zmienia więcej niż samą liczbę nagradzanych ticków.

## Wyniki (seedy 0 / 1 / 2)

| L | wariant | aktualizacje do 0,95 | końcowa nagroda | trafność na wszystkich tickach |
|---|---|---|---|---|
| 5 | wiele | 50 / 50 / 50 | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 |
| 5 | tick 0 | 50 / 50 / 50 | 1,00 / 1,00 / 1,00 | 0,58 / 0,90 / 0,86 |
| 5 | środek | 50 / 50 / 50 | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 |
| 20 | wiele | 100 / 100 / 100 | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 |
| 20 | tick 0 | 50 / 100 / 100 | 1,00 / 1,00 / 1,00 | 0,86 / 0,73 / 0,83 |
| 20 | środek | 100 / 100 / 100 | 1,00 / 1,00 / 1,00 | 1,00 / 1,00 / 1,00 |
| 60 | wiele | 200 / 150 / 250 | 1,00 / 1,00 / 0,98 | 1,00 / 1,00 / 0,97 |
| 60 | tick 0 | 100 / 50 / 100 | 1,00 / 1,00 / 1,00 | 0,89 / 0,53 / 0,79 |
| 60 | środek | 200 / 250 / 100 | 0,97 / 0,97 / 0,99 | 0,98 / 0,99 / 0,98 |

Trafność na wszystkich tickach jest tylko obserwacyjna: nie wpływa na trening ani na zatrzymanie. Nagroda i
trafność pochodzą z chwili zatrzymania.

## Co z tego wynika

- Nie widać, żeby sama liczba potencjalnie istotnych decyzji utrudniała zadanie: pojedynczy stały tick w środku
  wymaga podobnej liczby aktualizacji co losowy `tau` (przy 60: 100–250 wobec 150–250).
- Wcześniejszy wniosek, że „wiele” jest trudniejsze od „jednej decyzji”, był błędny: porównywał z tickiem 0.
- Tick 0 uczy się przy 60 szybciej mimo najdłuższego opóźnienia. Hipoteza: zerowy stan ukryty wyróżnia ten tick.
  To też tłumaczyłoby niższą trafność na pozostałych tickach w tym wariancie.
- E2b nadal jest łatwe i nie rozdziela dobrze przypisania zasługi od opóźnienia. Hipoteza: wagi są dzielone w
  czasie, a poprawne zachowanie to to samo odwzorowanie symbol → akcja na każdym ticku.

## Ograniczenia i dalej

Trzy seedy, `val`, jeden zestaw hiperparametrów, rozdzielczość 50 aktualizacji. Wariant „środek” ma krótsze
opóźnienie niż „tick 0”, więc nie rozdziela położenia od opóźnienia. Wariant B (nagroda tylko za komplet poprawnych akcji na
oznaczonych tickach) zostaje jako pomysł na późniejszy eksperyment; nie jest zaimplementowany.
