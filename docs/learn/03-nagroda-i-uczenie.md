# Lekcja 3 — Nagroda i uczenie

## Pojęcie

Po każdej akcji świat oddaje **nagrodę**: o ile zmieniło się zadowolenie ludka. Uczenie przesuwa
wagi tak, żeby:

- po **nagrodzie** wybrana akcja była w tej samej sytuacji **bardziej** prawdopodobna,
- po **karze** **mniej** prawdopodobna, a pozostałe akcje bardziej.

Wzór, dla każdej akcji `a`:

```
sygnał[a] = lr × nagroda × (1 jeśli a była wybrana, inaczej 0  −  szansa[a])
waga[a][i] += sygnał[a] × wejście[i]
bias[a]    += sygnał[a]
```

Co znaczy każdy kawałek:

| Kawałek | Znaczenie |
|---|---|
| `nagroda` | znak mówi „w górę” albo „w dół”, a wielkość mówi, jak mocno |
| `(1 − szansa)` dla wybranej akcji | **zaskoczenie**: akcja pewna (95%) zmienia się mało, a rzadka (20%) dużo |
| `(0 − szansa)` dla pozostałych | pozostałe dostają odwrotny, mniejszy sygnał |
| `× wejście` | uczy się tylko to, co było aktywne: przy strachu 0 waga strachu się nie zmienia |
| `lr` (learning rate) | wielkość kroku: duży uczy szybko, ale nerwowo; mały spokojnie, ale wolno |

## Przykład na liczbach

Bartek wylosował PRACUJ (szansa 20%) w burzy. Trafił go piorun, zadowolenie spadło: **kara −0.28**, lr = 1.

![Uczenie](img/uczenie.svg)

- Sygnał PRACUJ = 1 × (−0.28) × (1 − 0.20) = **−0.224**, więc waga burza→PRACUJ: −0.80 → **−1.02**.
- Sygnał ODPOCZYWAJ = 1 × (−0.28) × (0 − 0.38) = **+0.106**, więc burza→ODPOCZYWAJ: 0.20 → **0.31**.
- Sygnał JEDZ = 1 × (−0.28) × (0 − 0.42) = **+0.118**, więc burza→JEDZ: 0.00 → **0.12**.
- Strach był 0, więc wagi strachu **się nie zmieniły**.
- Szansa na PRACUJ w tej samej sytuacji: **20% → 10%**.

Uwaga, ciekawostka: waga głód→PRACUJ też spadła (0.1 → −0.03), bo Bartek był głodny w chwili kary.
Mózg nie wie, *które* wejście było winne, więc obwinia wszystkie aktywne. Z czasem przypadkowe
winy się znoszą, a prawdziwa przyczyna (burza) zostaje. To się nazywa **problem przypisania zasługi**.

## Zadanie

Ania jest bardzo głodna (głód 0.8, reszta 0, bez burzy). Wylosowała JEDZ (szansa 50%) i dostała
nagrodę +0.2. lr = 1.

1. Czy waga głód→JEDZ wzrośnie, czy spadnie? O ile?
2. Co z wagą głód→PRACUJ, jeśli szansa PRACUJ była 30%?
3. Co z wagą zmęczenie→JEDZ?

<details><summary>Odpowiedzi</summary>

1. Wzrośnie o 1 × 0.2 × (1 − 0.5) × 0.8 = **+0.08**.
2. Spadnie o 1 × 0.2 × (0 − 0.3) × 0.8 = **−0.048**.
3. Bez zmian, bo zmęczenie było 0.

</details>

## Twój kod

Napisz `learn(weights, biases, inputs, probs, action, reward, lr)`. Zmieniaj listy w miejscu.

```powershell
docker compose run --rm potato python -m unittest tests.test_brain -v
```

Gdy wszystkie testy przejdą, uruchom osadę: Twój mózg zacznie żyć w 12 ludkach.

## Co zobaczysz w aplikacji

Film uczenia: po każdej nagrodzie krawędzie grubieją albo chudną, obok jest ten wzór z
podstawionymi liczbami i słupki szans „przed” i „po”. W kronice pojawią się zdania w stylu
„Bartek pracował w burzy ⚡ → kara −0.28 → burza→PRACUJ −0.80 → −1.02 → szansa 20% → 10%”.
