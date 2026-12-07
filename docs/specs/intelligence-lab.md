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
| E2 | wybór z widocznego symbolu, nagroda później | credit assignment bez potrzeby pamięci | przy opóźnieniu 0 agent uczący się rozwiązuje | opóźnienie 0 / 5 / 20 / 60 |
| E3a | mała siatka, stożek widzenia: wróć do widzianego obiektu | pamięć przestrzenną | agent bez pamięci mapy wyraźnie gorszy | rozmiar 5 / 9 / 15 |
| E3b | ta sama siatka, cała mapa widoczna | planowanie bez pamięci | agent reaktywny gorszy od planera | rozmiar, przeszkody |
| E4 | reguła zmienia się bez sygnału i wraca | adaptację | agent zamrożony nie odzyskuje wyniku | częstość zmian |

## Protokoły na tych środowiskach

| Zdolność | Pomiar |
|---|---|
| Pamięć a jej użycie | E1 nadzorowane: odczyt wskazówki (sonda) osobno od wyboru akcji |
| Generalizacja | opóźnienia, rozmiary i układy nieobecne w treningu |
| Nowe umiejętności | liczba epizodów do progu po wcześniejszym treningu na innym zadaniu |
| Zachowanie wiedzy | wynik na starym zadaniu przed i po nauce nowego |
| Koszt | czas CPU na `act` i na krok uczenia, pamięć szczytowa; docelowo na Wyse |

## Drabina agentów

Kolejny szczebel powstaje po zapisanym wyniku poprzedniego.

1. Losowy.
2. Skryptowy z jawną pamięcią i planerem (czyta tylko obserwacje).
3. Zamrożona GRU 64 po pretreningu nadzorowanym.
4. GRU 64 z uczeniem (RL).
5. GRU 64 z jawną pamięcią.
6. Pamięć i planer.
7. Model decyzyjny i inne architektury: tylko z uzasadnieniem w rejestrze.

## Pomiar

- Wynik znormalizowany: `(agent − losowy) / (najlepszy z obserwacji − losowy)`.
- Podziały `train`, `val`, `test` to rozłączne przestrzenie seedów. `test` uruchamia tylko
  zarejestrowany eksperyment.
- Wniosek wymaga co najmniej 10 seedów inicjalizacji modelu; raport: mediana i przedział
  bootstrap 95 %.
- Próg hipotezy zapisuje się przed uruchomieniem testu.

## Poza M1

Świat z fizjologią, elektrorecepcja, sen, społeczność, destylacja, epoki, rozmnażanie, archipelag,
viewer.
