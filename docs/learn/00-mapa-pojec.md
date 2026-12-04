# Lekcja 0 — Mapa pojęć

Najpierw obraz całości. Każda godzina w osadzie wygląda dla każdego ludka tak samo:

![Mapa pojęć](img/mapa-pojec.svg)

1. **Wejścia**: ludek „czuje” głód, zmęczenie i strach i widzi, czy jest burza. To 4 liczby od 0 do 1.
2. **Wagi i bias**: 15 liczb w jego mózgu. Mówią, jak bardzo każde wejście popycha go do każdej akcji.
3. **Forward**: dla każdej akcji liczy wynik, czyli sumę `wejście × waga` plus bias.
4. **Softmax**: zamienia trzy wyniki na trzy szanse, które dają razem 100%.
5. **Losowanie**: rzut kostką według szans. Czasem wypadnie mało prawdopodobna akcja, i dobrze, bo tak ludek próbuje nowych rzeczy.
6. **Świat**: akcja coś zmienia: zboże przybywa, głód spada albo w burzy trafia piorun.
7. **Nagroda**: o ile zmieniło się zadowolenie. Dodatnia to nagroda, ujemna to kara.
8. **Learn**: nagroda przesuwa wagi tak, żeby dobra akcja była w tej sytuacji bardziej prawdopodobna, a zła mniej.

I od nowa, co godzinę. Nikt ludka nie uczy: nie ma nauczyciela z poprawnymi odpowiedziami, jest tylko
nagroda. To się nazywa **uczenie ze wzmocnieniem** (reinforcement learning).

## Cała sieć na jednym obrazku

![Mózg Bartka](img/siec-4x3.svg)

To jest cały mózg w etapie 1. Nie ma warstwy ukrytej: wejścia łączą się prosto z akcjami. Dzięki
temu każda waga ma ludzkie znaczenie: czerwona gruba linia od ⛈️ do 🌾 znaczy „w burzy nie chcę
pracować”.

Dalej: [Lekcja 1 — Neuron](01-neuron.md). Gdy mózg już działa, [Lekcja 4 — Egzamin](04-egzamin.md)
pokaże, jak sprawdzić, czy ludki się uczą.
