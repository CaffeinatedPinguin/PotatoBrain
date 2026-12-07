# Pilot: uczenie z niewielu doświadczeń (one-shot / few-shot)

Status: **propozycja**, czeka na akceptację właściciela. Przesiew na `val`, bez wpisu `EXP`, wyników nie cytujemy.
Łączy drabinę G-1–G-4 z protokołami LAB-008 ([#11](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/11));
nie zastępuje ich kryteriów. Bez świata.

## Pytanie

Czy po jednym doświadczeniu z nieznanym obiektem mieszkaniec podejmie później dobrą decyzję i nie straci przy tym
tego, co wiedział wcześniej, bez resetu stanu?

## Zadanie

Strumień bez resetu: obiekt → konsekwencja (która z 4 akcji jest dla niego dobra), potem dystraktory i pytania.

- Obiekt to losowy kod binarny (16 bitów), a nie jeden z 32 stałych kluczy. Kody `train` i `val` są rozłączne.
- Dobra akcja jest losowana dla każdego strumienia, więc nie wynika z żadnej reguły o obiekcie.
- Każdy wariant dostaje te same obserwacje i konsekwencje, w tej samej kolejności.

| Co rozdzielamy | Pomiar |
|---|---|
| ogólny mechanizm zapamiętywania | trening na `train`, potem sprawdzian na nieznanych kodach |
| zapamiętanie po jednym doświadczeniu | pytanie zaraz po jedynej ekspozycji |
| użycie w decyzji | po przerwie wybór: który z dwóch obiektów daje wskazany skutek (losowo 0,5) |
| trwała aktualizacja | zmiana skutku jednego obiektu: nowa odpowiedź i stare obiekty bez zmian |

Dwie krzywe, każda dla 1, 2, 4, 8, 16, 32, 64: (a) **powtórzenia** tego samego nowego obiektu, (b) **obciążenie**,
czyli liczba różnych obiektów od początku strumienia (osobno: ostatni, losowy, pierwszy).

## Warianty

| Wariant | Co się uczy w trakcie życia | Uwagi |
|---|---|---|
| Z: GRU 64 zamrożona | tylko stan | ten sam punkt startowy co O |
| O: GRU 64 online | wagi, po jednym kroku gradientu na doświadczenie, bez bufora powtórek | krok uczenia: 3 wartości, wybór na `val` |
| M: pamięć jawna | nic; zapis po konsekwencji, odczyt najbliższego kodu, `K` = 16 | bez sieci; na czystych kodach do `K` dobra z konstrukcji |
| H: hybryda | wagi online + pamięć `K` = 16, powtórki tylko z własnej pamięci | czy wagi utrwalają to, co pamięć wyrzuca |

Kontrole: losowy (0,25), pełny magazyn (1,0), pytanie o obiekt nigdy niepokazany i strumień z przetasowanymi
konsekwencjami (oba muszą dać poziom losowy).

## Zakres i koszt

- Nowy kod: generator strumienia z wieloma pytaniami (`lab/`, wzorem G-1), pamięć adresowana podobieństwem i
  ocena z aktualizacją online (`training/`, na bazie trenera drabiny). Szacunek: ok. 500 linii, 3 zadania workerów.
  Tablica indeksowana kluczem z drabiny się tu nie nadaje: to gotowa reguła o znanych obiektach.
- Obliczenia (szacunek, do potwierdzenia pilotem kosztu): 6 treningów (Z i H, 3 seedy) po 15–25 min, ocena online
  ok. 20 min; razem poniżej 2 godzin zegarowych na Ryzenie. Limit: 3 godziny.
- Najpierw pilot kosztu: jeden proces, najkrótszy i najdłuższy strumień.

## Kryteria akceptacji (zapisane przed uruchomieniem)

Wynik znormalizowany `(skuteczność − losowy) / (1 − losowy)`, 3 seedy, `val`.

1. **Poprawność:** obie kontrole bez informacji w granicach ±0,1 od 0; pełny magazyn 1,0.
2. **Mechanizm:** wariant z wynikiem < 0,8 po jednym doświadczeniu przy jednym obiekcie (po treningu) ma „nie
   nauczył się mechanizmu w budżecie”; dalszych wniosków o nim nie wyciągamy (nie dotyczy O: patrz punkt 3).
3. **One-shot / few-shot:** najmniejsza liczba powtórzeń z wynikiem ≥ 0,8; brak = „> 64”.
4. **Decyzja:** ≥ 0,8 w pytaniu o wybór.
5. **Aktualizacja:** nowy skutek ≥ 0,8 **i** spadek na niezmienionych obiektach ≤ 0,1.
6. **Rozstrzygalność:** pilot jest użyteczny, gdy warianty różnią się o ≥ 0,2 w co najmniej dwóch punktach. Wszystkie
   w suficie albo na podłodze: zmieniamy jeden czynnik (przekłamane bity w pytaniu albo więcej obiektów), bez
   dużej macierzy.

## Przegląd metodologiczny (przed)

- Pokaże: uczenie skojarzeń z nowymi obiektami z jednej rodziny. Nie pokaże uczenia nowych umiejętności ani życia
  przez długi czas.
- Konsekwencja wprost podaje dobrą akcję. Uczenie z samej nagrody 0/1 (trzeba próbować) to następny krok, w LAB-008.
- M ma przewagę z konstrukcji; wyznacza koszt i sufit, nie „inteligencję”.
- H wykonuje więcej obliczeń na doświadczenie; raportujemy CPU, pamięć i µs na decyzję obok skuteczności.
- Budżet strojenia: po 3 próby dla O i H. Z i M nie są strojone.
