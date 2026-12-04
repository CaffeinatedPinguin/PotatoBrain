# Słownik pojęć

Każde pojęcie: krótko, przykład z ludkiem i etap, w którym pojawia się w Twojej osadzie.
✔ = już jest w etapie 1, a ⏳ N = zobaczysz w etapie N ([plan etapów](../specs/roadmap.md)).

## Budowa sieci

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| 🔵 **Wejście** | liczba, którą sieć dostaje z zewnątrz | głód 0.6 | ✔ [L1](01-neuron.md) |
| 🟠 **Wyjście** | liczba, którą sieć oddaje; u nas jedna na akcję | wynik PRACUJ −0.4 | ✔ [L1](01-neuron.md) |
| ⚪ **Neuron** | mnoży wejścia przez wagi, dodaje je i dodaje bias | neuron 🌾 PRACUJ | ✔ [L1](01-neuron.md) |
| 〰️ **Waga** | siła i kierunek połączenia; zielona popycha, czerwona odpycha | burza→PRACUJ = −0.8 | ✔ [L1](01-neuron.md) |
| ⚖️ **Bias** | nastawienie neuronu, gdy wszystkie wejścia są zerami | PRACUJ +0.4: „lubię pracę” | ✔ [L1](01-neuron.md) |
| ▦ **Warstwa** | grupa neuronów liczonych razem; wejściowa → (ukryte) → wyjściowa | u nas: 4 wejścia → 3 akcje | ✔ [L0](00-mapa-pojec.md) |
| 🫥 **Warstwa ukryta** | neurony pomiędzy wejściami a wyjściami; łączą wejścia w nowe „pojęcia”, np. „głodny I burza” | w etapie 1 jej nie ma | ⏳ 2 |
| 🫥 **Wagi ukryte** | wagi prowadzące do warstwy ukrytej i z niej; nie mają już prostego, ludzkiego znaczenia | w etapie 1 każda waga ma znaczenie | ⏳ 2 |
| 📈 **Aktywacja** | funkcja nakładana na wynik neuronu, np. tanh ścina go do zakresu −1..1; bez niej kilka warstw działa jak jedna | w etapie 1 jej nie ma, wynik idzie prosto do softmax | ⏳ 2 |
| 🧮 **Parametry** | wszystkie wagi i biasy razem | 12 wag + 3 biasy = 15 | ✔ [L0](00-mapa-pojec.md) |

## Liczenie decyzji

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| ➡️ **Forward** | przejście od wejść do wyników przez całą sieć | wejścia Bartka → [−0.4, 0.24, 0.34] | ✔ [L1](01-neuron.md) |
| 📊 **Softmax** | zamienia wyniki na szanse, które razem dają 100% | → 20%, 38%, 42% | ✔ [L2](02-softmax.md) |
| 🎲 **Prawdopodobieństwo (szansa)** | jak często akcja zostanie wybrana w tej sytuacji | JEDZ 42% | ✔ [L2](02-softmax.md) |
| 🧭 **Eksploracja** | czasem wybiera mniej prawdopodobną akcję, żeby sprawdzić, czy nie jest lepsza | Bartek idzie pracować mimo 20% | ✔ [L2](02-softmax.md) |
| 🌡️ **Temperatura** | pokrętło softmax: wysoka wyrównuje szanse (więcej eksploracji), niska wyostrza | na razie stała, 1 | ⏳ 1b |

## Uczenie

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| 🟢 **Nagroda** / 🔴 **kara** | liczba od świata po akcji: o ile zmieniło się zadowolenie | piorun: −0.28 | ✔ [L3](03-nagroda-i-uczenie.md) |
| 🎓 **Uczenie** | zmiana wag na podstawie nagrody | burza→PRACUJ −0.80 → −1.02 | ✔ [L3](03-nagroda-i-uczenie.md) |
| 👣 **Learning rate (lr)** | wielkość kroku uczenia | lr = 1: duże kroki | ✔ [L3](03-nagroda-i-uczenie.md) |
| 🔁 **Uczenie ze wzmocnieniem** | uczenie tylko z nagród, bez nauczyciela z poprawnymi odpowiedziami | cała osada | ✔ [L0](00-mapa-pojec.md) |
| 🕵️ **Przypisanie zasługi** | mózg nie wie, które wejście było winne, więc obwinia wszystkie aktywne | głód→PRACUJ też spadła po piorunie | ✔ [L3](03-nagroda-i-uczenie.md) |
| ⛰️ **Gradient** | kierunek, w którym trzeba przesunąć każdą wagę, żeby było lepiej; nasz wzór `learn` to właśnie gradient | sygnał −0.224 dla PRACUJ | ✔ [L3](03-nagroda-i-uczenie.md), dokładniej ⏳ 2 |
| 🔙 **Backpropagation** | sposób liczenia gradientu dla wag ukrytych: błąd „płynie” od wyjścia wstecz przez warstwy | potrzebny dopiero, gdy jest warstwa ukryta | ⏳ 2 |
| 🎯 **Przeuczenie** | sieć zapamiętuje przypadki zamiast ogólnej zasady i gubi się w nowych sytuacjach | ludek, który po jednym piorunie nigdy już nie pracuje | ⏳ 1b (obserwacja) |
| 👶 **Potomkowie** | dzieci ludków, które dostają wagi po rodzicach | w etapie 1 ich nie ma | ⏳ 5 |
| 🎲 **Mutacja** | przypadkowa zmiana wag przy przekazywaniu ich dzieciom | w etapie 1 jej nie ma | ⏳ 5 |
| 🧬 **Ewolucja (neuroewolucja)** | wagi zmieniają się między pokoleniami (dziedziczenie + mutacje), a nie w trakcie życia | dzieci ludków | ⏳ 5 |

## Osada i egzamin

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| 📝 **Egzamin** | pięć stałych sytuacji, w których mózg zdaje sprawdzian; tylko mierzy, nie uczy i nie zmienia świata | wynik 0–100 punktów | ✔ [L4](04-egzamin.md) |
| 🎲 **Losowy mózg** (linia odniesienia) | umowny mózg bez nauki: nie faworyzuje żadnej akcji, więc każda ma 1/3 szansy | 40 punktów, nie zero | ✔ [L4](04-egzamin.md) |
| 🌱 **Rozwój** | zmiana przez uczenie w trakcie życia, bez potomków i mutacji | wagi ludka po nagrodzie | ✔ [L4](04-egzamin.md) |

## Czas i pamięć

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| ⏱️ **Tick** | jeden krok symulacji = jedna godzina w osadzie | co godzinę decyzja + nauka | ✔ |
| 🔄 **Epoka** | w klasycznym uczeniu: jedno przejście przez cały zbiór danych; u nas nie ma zbioru, jest życie, więc liczymy ticki | — | ✔ (dla porównania) |
| 🍞💤😨 **Stan** | jak ludek czuje się teraz; to wejścia sieci | głód 0.6 | ✔ [pamięć](05-pamiec-ludka.md) |
| 🧠 **Pamięć** | u nas: wagi to pamięć długotrwała; krótkotrwałej jeszcze nie ma | „burza boli” zapisane w wadze | ✔ [pamięć](05-pamiec-ludka.md) |
| ⏪ **Kontekst** | to, co było przed chwilą, podane sieci jako dodatkowe wejście | „godzinę temu był piorun” | ⏳ 2b |
| 📜 **Historia** | zapis wszystkich godzin w bazie, dla Ciebie, a nie dla ludka | wykres wagi w czasie | ✔ zapis, ⏳ 1b widok |
| 🔁 **Sieć rekurencyjna** | sieć, która dostaje swój własny stan z poprzedniego kroku | ludek z kontekstem | ⏳ 2b |
