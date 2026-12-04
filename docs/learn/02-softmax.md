# Lekcja 2 — Softmax

## Pojęcie

Wyniki z `forward` mogą być dowolne, także ujemne. Żeby rzucić kostką, potrzebujemy **szans**:
liczb dodatnich, które razem dają 1 (100%). Softmax robi to w dwóch krokach:

1. Każdy wynik zamienia na `e^wynik` (`math.exp`). To zawsze jest liczba dodatnia, a większy wynik daje większą liczbę.
2. Dzieli każdą z nich przez ich sumę. Teraz razem dają 1.

![Softmax](img/softmax.svg)

## Przykład na liczbach

Wyniki Bartka: PRACUJ −0.4, ODPOCZYWAJ 0.24, JEDZ 0.34.

| | wynik | e^wynik | ÷ 3.35 = szansa |
|---|---|---|---|
| 🌾 PRACUJ | −0.40 | 0.67 | **20%** |
| 🏠 ODPOCZYWAJ | 0.24 | 1.27 | **38%** |
| 🥣 JEDZ | 0.34 | 1.40 | **42%** |

Bartek najpewniej zje, ale w co piątej takiej sytuacji pójdzie pracować. Ta niepewność to
**eksploracja**: bez niej ludek nigdy by nie sprawdził, czy coś innego nie jest lepsze.

## Pułapka: za duże liczby

`math.exp(1000)` jest za duże dla komputera i program się wywróci. Trik: **przed `exp` odejmij od
każdego wyniku największy wynik.** Wyniki `[1000, 1000, 999]` stają się `[0, 0, −1]`. Szanse wychodzą
dokładnie te same, bo softmax patrzy tylko na **różnice** między wynikami. Sprawdź na kartce, dlaczego:
`e^(a−m) / (e^(b−m) + …)` to to samo co `e^a / (e^b + …)`, bo `e^(−m)` skraca się w liczniku i mianowniku.

## Zadanie

1. Softmax z `[0, 0, 0]` = ?
2. Softmax z `[1, 0, 0]` = ? (e ≈ 2.718)
3. Do wszystkich wyników dodajesz 5. Co się dzieje z szansami?

<details><summary>Odpowiedzi</summary>

1. Po 1/3, czyli 33% każda: równe wyniki dają równe szanse.
2. 2.718 / 4.718 ≈ **58%**, a pozostałe po ≈ **21%**.
3. Nic się nie zmienia, bo liczą się tylko różnice. Dlatego trik z odejmowaniem maksimum działa.

</details>

## Twój kod

Napisz `softmax(scores)` w `sim/brain.py`, z trikiem na duże liczby.

```powershell
docker compose run --rm potato python -m unittest tests.test_brain.Lekcja2Softmax -v
```

## Co zobaczysz w aplikacji

Słupki szans przy każdym ludku i w laboratorium: gdy przesuniesz suwak wejścia, wyniki i słupki
szans zmienią się na żywo.

Dalej: [Lekcja 3 — Nagroda i uczenie](03-nagroda-i-uczenie.md).
