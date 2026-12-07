# Minimalne laboratorium inteligencji (M1)

Cel: dla każdej zdolności osobno wiedzieć, co potrafi który agent i ile to kosztuje. Lab nie
jest światem: nie ma w nim populacji, fizjologii ani kultury.

## Kontrakt

- **Środowisko**: z seeda powstaje epizod; na tick daje obserwację (wektor liczb) i przyjmuje
  akcję (liczba całkowita). Ta sama para seed i akcje daje identyczny przebieg.
- **Agent**: `reset`, `act(obserwacja)`, `observe(nagroda, koniec)`. Widzi wyłącznie to.
  Stan środowiska, seed epizodu i podział danych są dla niego niedostępne.
- **Runner**: łączy je, liczy metryki, zapisuje manifest (commit, czystość drzewa, konfiguracja,
  seedy, obraz, urządzenie, wyniki).

## Środowiska

| ID | Zadanie | Co izoluje | Kontrola, że izoluje | Trudność |
|---|---|---|---|---|
| E1 | wskazówka, dystraktory, pytanie | pamięć roboczą | agent bez pamięci = losowy | opóźnienie 5 / 20 / 60 |
| E2 | symbol widoczny przez cały czas, liczy się pierwsza akcja, nagroda później | credit assignment bez potrzeby pamięci | przy opóźnieniu 0 agent uczący się rozwiązuje | opóźnienie 0 / 5 / 20 / 60 |
| E3a | mała siatka, stożek widzenia: wróć do widzianego obiektu | pamięć przestrzenną | agent bez pamięci mapy: wynik najwyżej 0,5 | rozmiar 5 / 9 / 15 |
| E3b | cała mapa widoczna; labirynty ze ślepymi zaułkami | planowanie bez pamięci | agent zachłanny (krok w stronę celu): wynik najwyżej 0,5 | rozmiar, przeszkody |
| E4 | reguła zmienia się bez sygnału i wraca | adaptację | agent zamrożony po zmianie: wynik najwyżej 0,2 | częstość zmian |

## Protokoły na tych środowiskach

| Zdolność | Pomiar |
|---|---|
| Pamięć a jej użycie | E1 nadzorowane: odczyt wskazówki (sonda) osobno od wyboru akcji |
| Generalizacja | opóźnienia, rozmiary i układy nieobecne w treningu |
| Nowe umiejętności | liczba epizodów do progu po wcześniejszym treningu na innym zadaniu |
| Zachowanie wiedzy | wynik na starym zadaniu przed i po nauce nowego |
| Koszt | czas CPU na `act` i na krok uczenia, pamięć szczytowa; w M1 na Ryzen 3700X |
| Koszt planowania | czas i pamięć w funkcji długości planu, rozgałęzienia i liczby niedokończonych planów; na Ryzenie, przed wyborem architektury |

## Drabina agentów

Szczebel uczący się powstaje po zapisanym wyniku prostszego szczebla na tym samym zadaniu; różne
zadania mogą iść równolegle.

1. Losowy.
2. Skryptowy z jawną pamięcią i planerem (czyta tylko obserwacje).
3. Zamrożona GRU 64 po pretreningu nadzorowanym.
4. GRU 64 z uczeniem (RL).
5. GRU 64 z jawną pamięcią, w dwóch osobnych wariantach:
   - 5a: wskazówkę zapisuje automatycznie stała reguła; mierzy odczyt i użycie pamięci;
   - 5b: agent sam uczy się, co i kiedy zapisać; flaga wskazówki jest dla niego zwykłym wejściem.
6. Pamięć i planer.
7. Model decyzyjny i inne architektury: tylko z uzasadnieniem w rejestrze.

## Pomiar

- Wynik znormalizowany: `(agent − losowy) / (najlepszy z obserwacji − losowy)`.
- „Najlepszy z obserwacji” to agent skryptowy z drabiny. Gdy jego przewaga nad losowym jest mniejsza
  niż 0,2, środowisko jest nieważne.
- Podziały `train`, `val`, `test` to rozłączne przestrzenie seedów. `test` uruchamia tylko
  zarejestrowany eksperyment.
- Przesiew: 3 seedy modelu, tylko na `val`; służy do odrzucania i wyboru kandydatów, nie do wniosków.
- Finał: finaliści i ich punkt odniesienia, co najmniej 10 seedów na `test`; raport: mediana i
  przedział bootstrap 95 %. Tylko to potwierdza lub odrzuca hipotezę.
- Próg hipotezy zapisuje się przed uruchomieniem testu.

## Po M1: kreatywne użycie przedmiotów

Pamięć i planowanie nie wystarczą do oceny inteligencji, której oczekujemy od mieszkańców. Następne
środowisko (E5) daje nieznany przedmiot o właściwościach, bez przeznaczenia, i problem, który można
rozwiązać, wykorzystując te właściwości. Mierzy sukces na przedmiotach i zastosowaniach nieobecnych
w treningu. Projekt powstaje po M1.

## Poza M1

Walidacja na Wyse, limit CPU docelowej symulacji,
świat z fizjologią, elektrorecepcja, sen, społeczność, destylacja, epoki, rozmnażanie, archipelag,
viewer.
