# Lekcja 4 — Egzamin

## Po co egzamin

Mieszkańcy mają potrzeby, ale sami muszą odkryć, jak je spełnić — egzamin nigdy nie trafia do
nagrody. Nikt nie pokazuje im poprawnych odpowiedzi, a wysoki wynik nie daje zboża ani
zadowolenia. Egzamin to tylko miarka: pięć sytuacji, w których sprawdzamy, czy mózg wybiera
sensowną akcję.

![Egzamin](img/egzamin.svg)

## Pięć zadań

| Zadanie | Wejścia: 🍞 głód, 💤 zmęczenie, 😨 strach, ⛈️ burza | Czego oczekujemy |
|---|---|---|
| 🍞 głodny → je | 0.9, 0.1, 0.0, 0.0 | 🥣 JEDZ |
| 💤 zmęczony → odpoczywa | 0.1, 0.9, 0.0, 0.0 | 🏠 ODPOCZYWAJ |
| 😨 przestraszony w burzy → odpoczywa | 0.2, 0.2, 0.8, 1.0 | 🏠 ODPOCZYWAJ |
| ⛈️ burza → nie idzie w pole | 0.2, 0.2, 0.0, 1.0 | żeby **NIE** wybrał 🌾 PRACUJ |
| 🌾 nic nie dolega → pracuje | 0.1, 0.1, 0.0, 0.0 | 🌾 PRACUJ |

Cztery zadania pytają: „jaka jest szansa tej jednej akcji?”. Piąte pyta odwrotnie: „jaka jest
szansa, że ludek **nie** pójdzie pracować w burzy?”. Dlatego jego wynik to `100 − szansa PRACUJ`.

Każde zadanie daje od 0 do 100 punktów. Wynik ludka to średnia z pięciu zadań, a wynik osady to
średnia jej dwunastu mieszkańców. Każdą kolumnę liczymy też osobno, więc widzisz, które zadanie
idzie dobrze, a które stoi.

## Przykład na kartce

Weźmy pierwsze zadanie: **głodny → je**, wejścia `0.9, 0.1, 0.0, 0.0`. Prawdziwy mózg ma 12 wag i
3 biasy; tutaj patrzymy tylko na kilka, żeby rachunek był krótki. Bias wynosi 0.

1. Wynik akcji = suma `wejście × waga`, czyli:
   - PRACUJ = 0.1 × 0.9 + 0.2 × 0.1 = **0.11**
   - ODPOCZYWAJ = 0.0 × 0.9 + 0.4 × 0.1 = **0.04**
   - JEDZ = 1.2 × 0.9 = **1.08**
2. Softmax zamienia wyniki na szanse. Na kartce wystarczą zaokrąglenia: `e^0.11 ≈ 1.12`,
   `e^0.04 ≈ 1.04`, `e^1.08 ≈ 2.94`, suma ≈ **5.10**.
3. Szanse: PRACUJ 22%, ODPOCZYWAJ 20%, JEDZ **58%**.
4. Zadanie chce JEDZ, więc wynik to **58 punktów**.

W aplikacji te same rachunki robią się same. Ty patrzysz na wynik i na to, co się działo w osadzie.

## Losowy mózg = 40 punktów

**Losowy mózg** to umowna linia odniesienia: mózg bez nauki, który nie faworyzuje żadnej akcji,
więc każda ma szansę `1/3`. Od tej linii porównujemy ludków.

- Cztery zadania chcą jednej akcji: `100 × 1/3 = 33.3` punktu każde.
- Piąte zadanie („nie idzie w pole”) chce uniknięcia akcji: `100 × (1 − 1/3) = 66.7` punktu.
- Średnia: `(33.3 + 33.3 + 33.3 + 66.7 + 33.3) / 5 = 200 / 5 = 40.0`.

Czyli mózg, który nic nie umie, ma **40 punktów**, a nie zero. Powyżej 40 widać naukę, a 100
miałby mózg, który w każdej sytuacji zawsze wybiera dokładnie to, czego chce zadanie. Aplikacja
liczy te 40 z `1/3`; nigdzie nie ma wpisanej gotowej liczby.

## Kolory w dzienniku ocen

Każda komórka porównuje wynik zadania z **losem tego zadania**: 33% dla zwykłego zadania albo 67%
dla „nie idź w pole”.

| Kolor | Znaczenie | Przykład dla losu 33 |
|---|---|---|
| 🟢 zielony ▲ | co najmniej `los + 20` | 53 i więcej |
| 🟡 żółty • | między `los − 10` a `los + 20` | 24–52 |
| 🔴 czerwony ▼ | co najwyżej `los − 10` | 23 i mniej |

Dla zadania z burzą (los 67) granice to 87 i 57. Kolor nigdy nie jest jedynym oznaczeniem: obok
stoi ▲, • albo ▼ i sama liczba. Wynik całej osady ma tę samą linię odniesienia 40, więc 60 punktów
to „20 powyżej losu”.

## Co znaczy, że jakieś zadanie stoi w miejscu

Kolumna, która przez wiele godzin pokazuje tę samą liczbę, nie znaczy, że egzamin się zepsuł.
Egzamin tylko mierzy; uczy wyłącznie nagroda z życia. Płaska kolumna może znaczyć jedno z trzech:

- ludek już stabilnie odpowiada w tej sytuacji (szansa blisko 0% albo 100%) i nie ma czego
  poprawiać;
- ta sytuacja rzadko się zdarza, więc rzadko pojawia się nagroda, która przesuwa związane z nią
  wagi;
- nagroda jest tylko natychmiastowa: jeśli skutek akcji przychodzi dopiero po kilku godzinach, mała
  sieć może go nie połączyć z akcją, która go spowodowała.

Zamiast zgadywać, zajrzyj do kroniki i na wykres uczenia: kiedy ostatnio była burza? czy spichlerz
był pusty? Porównaj też inne kolumny — może jedno zadanie stoi, a reszta rośnie.

## Czego egzamin nie robi

- Nie zmienia wag, nie losuje akcji i nie dotyka spichlerza.
- Nie jest nagrodą: nagroda to zmiana zadowolenia plus mała wypłata za pracę, a nie punkty z
  egzaminu.
- Nie podpowiada, która akcja jest dobra. Ludek musi sam odkryć, że po jedzeniu głód spada, a praca
  w burzy boli.

Dlatego nie da się „uczyć pod egzamin”. Można tylko patrzeć, czy życie nauczyło ludki czegoś, co
egzamin potrafi zauważyć.

## Co zobaczysz w aplikacji

Na głównym ekranie, na zakładce **🗺️ OSADA**, pod mapą stoi panel **Dziennik ocen**. Jego wiersze to
mieszkańcy, „cała osada” i „losowy mózg”, a kolumny to pięć zadań. Ostatnia kolumna to średni wynik.
Kliknięcie nagłówka kolumny pokazuje wejścia zadania i jego oczekiwaną akcję, a kliknięcie mieszkańca
zaznacza go na mapie. Obok wyniku pojawia się zmiana względem pierwszej próbki, czyli o ile ludek lub
osada poprawili się od początku.
