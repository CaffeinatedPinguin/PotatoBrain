# Granica możliwości a granica użyteczności

Status: **zaakceptowane przez właściciela 2026-12-08** (z jego zmianami, które są tu wpisane). Liczby to cele i budżety
początkowe, nie pomiary. Zarejestrowanych eksperymentów i ich progów ten dokument nie zmienia.

## Dwie granice

- **Teoretyczna:** co architektura mogłaby osiągnąć przy dowolnym treningu. Eksperymentami jej nie wyznaczamy.
- **Praktyczna:** co mieszkaniec osiąga przy rozsądnej liczbie doświadczeń, CPU i czasie symulacji. Ta służy do
  porównania i wyboru.

Limity doświadczeń to **cele użyteczności i kryteria porównania architektur**, nie sztywne ograniczenia biologiczne
mieszkańców: nikogo nie „odcinamy” po n-tym doświadczeniu.

Każdy wynik dostaje ocenę: **w celu** (próg w limicie), **powyżej celu** (próg osiągnięty później; raport mówi, ile
później i czy to nadal ma sens) albo **nieosiągnięte w zmierzonym budżecie** (bez wniosku o granicy teoretycznej).
Budżetu nie podnosimy, aż „wyjdzie 100 %”. Przekroczenie wymaga zapisanego przed przebiegiem pytania, na które
odpowiada.

## Próg

Wynik ≥ 0,8 liczony jako `(agent − losowy) / (najlepszy z tą samą historią − losowy)`. „Najlepszy” widzi dokładnie te
obserwacje i nagrody, co agent, bez limitu pamięci; nigdy nie zna ukrytej odpowiedzi. Gdy `najlepszy − losowy` jest
poniżej 0,2, punkt **nie daje rozstrzygającego wyniku** (jak w [eksperymentach granicznych](limit-experiments.md)).

## Trzy rodzaje uczenia, raportowane osobno

| Rodzaj | Kiedy | Czym liczymy |
|---|---|---|
| zdolności wrodzone | trening offline przed życiem | aktualizacje, epizody, CPU-minuty; nie są doświadczeniami mieszkańca |
| zapamiętywanie | w życiu | rzeczywiste doświadczenia na jedną informację |
| umiejętności | w życiu | rzeczywiste doświadczenia do progu i do powrotu po zmianie reguły |

W życiu zawsze osobno: **rzeczywiste doświadczenia**, **powtórki wspomnień**, **aktualizacje wag** i **koszt
obliczeniowy**. Rzeczywiste doświadczenie to nowa obserwacja skutku; powtórka nim nie jest.

## Cele w życiu

| Zdolność | Cel (rzeczywiste doświadczenia) |
|---|---|
| zapamiętanie jednej informacji | 1–2 |
| powiązanie działania ze skutkiem (4 możliwości) | do 4 |
| zmiana prostej reguły | do 8 do powrotu |
| nowa umiejętność wieloetapowa | 100 prób |

- Pierwsze trzy cele dotyczą przypadków **jednoznacznych**. Przy skutkach niepewnych lub losowych liczy się ilość
  informacji w historii: porównujemy z najlepszym agentem z tą samą historią i podajemy, ile doświadczeń potrzebuje on.
- Więcej niż 1000 prób przy umiejętności wieloetapowej **nie oznacza automatycznie** nieprzydatności: zależy od jej
  złożoności i od tego, jak często mieszkaniec ma okazję ćwiczyć. Raport podaje oba.

## Zapominanie i retencja

- Utrata wiedzy **nadal aktualnej**: najwyżej 0,1. Prawidłowe zastąpienie nieaktualnej wiedzy nie jest zapominaniem.
- Retencję badamy stopniowo: 1000, 10 000, 100 000 ticków, później dłużej.
- Trzy osobne czynniki, zmieniane po jednym: **upływ czasu**, **liczba nowych doświadczeń**, **interferencja**
  (nowe doświadczenia podobne do starych).

## CPU

- Budżet początkowy na Ryzenie: **średnio ≤ 0,4 ms CPU na tick i mieszkańca** na decyzję i uczenie w życiu.
- Powtórki: budżet początkowy **32 na rzeczywiste doświadczenie**.
- Myślenie może być asynchroniczne i chwilowo droższe, o ile średnia mieści się w budżecie i symulacja nie czeka.
- Pracujemy na Ryzenie. Wydajności Wyse **nie znamy**: żaden przelicznik nie jest potwierdzonym pomiarem, a
  [budżet z wymagań](requirements.md) dla Wyse pozostaje do sprawdzenia na urządzeniu.

## Trening wrodzony

Domyślnie ≤ 30 **CPU-minut** na seed i wariant; więcej tylko po uzasadnieniu. Czas CPU podajemy osobno od czasu
ściennego (ten zależy od równoległości); przesiew porównawczy ma też własny limit czasu ściennego, zwykle 3 godziny.

## Wybór architektury

1. Mieści się w budżecie CPU i pamięci na mieszkańca.
2. Zbliża się do celów doświadczeń.
3. Nie traci aktualnej wiedzy ponad 0,1.
4. Wśród spełniających: mniej doświadczeń, potem mniej CPU w życiu, potem tańszy trening wrodzony.

## Jak to czytać dla dotychczasowych wyników

Drabina G-4 (4000 i 16 000 aktualizacji) mierzy **trening wrodzony**: wytrenowana sieć dostaje każdą parę raz. Nie mówi,
ile doświadczeń potrzebuje mieszkaniec, tylko ile kosztuje przygotowanie go do życia.
