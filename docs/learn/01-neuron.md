# Lekcja 1 — Neuron

## Pojęcie

Neuron to bardzo prosta rzecz: **mnoży każde wejście przez jego wagę, dodaje wszystko i dodaje bias.**
Wynik to jedna liczba. Im większa, tym bardziej neuron „chce” swojej akcji.

![Neuron PRACUJ](img/neuron-pracuj.svg)

- **Waga** mówi, jak ważne jest dane wejście i w którą stronę popycha. Dodatnia (zielona) popycha
  do akcji, ujemna (czerwona) odpycha, a zero znaczy „nie obchodzi mnie to”.
- **Bias** to „nastawienie”: ile neuron chce swojej akcji, nawet gdy wszystkie wejścia są zerami.
- Gdy wejście jest zerem, jego waga nic nie wnosi. Strach Bartka jest 0, więc waga strachu nie
  ma teraz znaczenia.

Ludek ma trzy takie neurony, po jednym na akcję. Funkcja `forward` liczy wszystkie trzy.

## Przykład na liczbach

Bartek: głód 0.6, zmęczenie 0.2, strach 0.0, burza 1.0.

| | 🍞 głód | 💤 zmęczenie | 😨 strach | ⛈️ burza | bias |
|---|---|---|---|---|---|
| 🌾 PRACUJ | 0.1 | −0.3 | −0.2 | −0.8 | 0.4 |
| 🏠 ODPOCZYWAJ | −0.1 | 0.5 | 0.3 | 0.2 | 0.0 |
| 🥣 JEDZ | 0.9 | 0.0 | −0.1 | 0.0 | −0.2 |

Wynik PRACUJ = 0.6·0.1 + 0.2·(−0.3) + 0.0·(−0.2) + 1.0·(−0.8) + 0.4 = **−0.4**

Burza zepchnęła pracę mocno w dół, a bias trochę ją podniósł.

## Zadanie (ołówek i kartka)

1. Policz wynik ODPOCZYWAJ i JEDZ dla Bartka.
2. Burza minęła (burza = 0). Policz wszystkie trzy wyniki jeszcze raz. Co się zmieniło i dlaczego?

<details><summary>Odpowiedzi</summary>

1. ODPOCZYWAJ = −0.06 + 0.1 + 0 + 0.2 + 0 = **0.24**; JEDZ = 0.54 + 0 + 0 + 0 − 0.2 = **0.34**.
2. PRACUJ = **0.4**, ODPOCZYWAJ = **0.04**, JEDZ = **0.34**. Bez burzy praca staje się
   najsilniejsza, bo zniknęło −0.8. Odpoczynek osłabł, bo burza wcześniej dodawała mu +0.2.

</details>

## Twój kod

Napisz `forward(weights, biases, inputs)` w `sim/brain.py`. `weights[a][i]` to waga od wejścia `i`
do akcji `a`. Zwróć listę 3 wyników.

```powershell
docker compose run --rm potato python -m unittest tests.test_brain.Lekcja1Forward -v
```

## Co zobaczysz w aplikacji

W widoku mózgu klik w neuron akcji pokaże właśnie ten rachunek, na liczbach wybranego ludka, ze
słupkami, które sumują się w wynik.

Dalej: [Lekcja 2 — Softmax](02-softmax.md).
