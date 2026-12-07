# Granica możliwości a granica użyteczności

Rozróżnienie: **obowiązuje** (właściciel, 2026-12-08). Liczby: **propozycja**, czekają na akceptację; są punktem
wyjścia, nie pomiarem.

## Dwie granice

- **Teoretyczna:** co architektura mogłaby osiągnąć przy dowolnym treningu. Eksperymentami jej nie wyznaczamy.
- **Praktyczna:** co mieszkaniec osiąga w limicie doświadczeń, CPU i czasu symulacji. Tylko ta służy do wyboru.

Każdy wynik dostaje jedną z trzech ocen: **użyteczne** (próg w limitach), **możliwe, ale niepraktyczne** (próg dopiero
powyżej limitu), **nieosiągnięte w zmierzonym budżecie** (bez wniosku o granicy teoretycznej).
Budżetu nie podnosimy, aż „wyjdzie 100 %”. Przekroczenie limitu wymaga zapisanego przed przebiegiem pytania, na które
odpowiada.

## Trzy rodzaje uczenia, raportowane osobno

| Rodzaj | Kiedy | Czym liczymy |
|---|---|---|
| zdolności wrodzone | trening offline przed życiem | aktualizacje, epizody, CPU-minuty; nie są doświadczeniami mieszkańca |
| zapamiętywanie | w życiu | rzeczywiste doświadczenia na jedną informację |
| umiejętności | w życiu | rzeczywiste doświadczenia do progu i do powrotu po zmianie reguły |

W życiu osobno liczymy: **rzeczywiste doświadczenia**, **powtórki wspomnień**, **aktualizacje wag**, CPU i ticki.
Rzeczywiste doświadczenie to nowa obserwacja skutku (własnego działania albo zdarzenia); powtórka nim nie jest.

## Proponowane limity

Próg to wynik ≥ 0,8 względem najlepszej decyzji możliwej z dostępnej historii. Czas przy 10 tickach/s
(3600 ticków = 6 minut).

| Zdolność | Rzeczywiste doświadczenia | Trwałość i pojemność | Czas symulacji |
|---|---|---|---|
| zapamiętanie jednej informacji | 1 (dopuszczalnie 2) | po 16 kolejnych (cel: 64) i 1000 tickach (cel: 36 000) | natychmiast |
| prosty związek działanie → skutek (4 możliwości) | ≤ 4 na przypadek (optimum: 3) | spadek starej wiedzy ≤ 0,1 | ≤ 600 ticków |
| zmiana znanej reguły | ≤ 8 do powrotu | inne reguły: spadek ≤ 0,1 | ≤ 600 ticków |
| nowa umiejętność wieloetapowa | ≤ 100 prób (powyżej 1000: nieprzydatne) | po 36 000 tickach bez ćwiczenia | ≤ 36 000 ticków |

Powtórki: najwyżej 32 na rzeczywiste doświadczenie, raportowane osobno; mogą dziać się we śnie, bez wstrzymywania
symulacji.

## CPU

Z [wymagań](requirements.md): na mieszkańca 3–4 ms CPU na tick przy 20 tickach/s (Wyse, przy założeniu 4 rdzeni),
na wszystko razem; decyzja i uczenie najwyżej połowa. Proponowany limit w laboratorium na Ryzenie: **średnio
≤ 0,4 ms na tick i mieszkańca** na decyzję i uczenie w życiu (z powtórkami). Przelicznik Ryzen → Wyse (przyjęte ok. 4×)
jest **założeniem**, nie pomiarem.

Trening wrodzony: ≤ 30 CPU-minut na seed i wariant; przesiew porównawczy ≤ 3 godzin zegarowych. To limit kosztu
badań, nie życia mieszkańca; większy trening offline jest dozwolony z uzasadnieniem.

## Wybór architektury

1. Mieści się w CPU i pamięci na mieszkańca.
2. Osiąga próg w limicie rzeczywistych doświadczeń.
3. Nie traci starej wiedzy ponad limit.
4. Wśród spełniających: mniej doświadczeń, potem mniej CPU w życiu, potem tańszy trening wrodzony.

## Jak to czytać dla dotychczasowych wyników

Drabina G-4 (4000 i 16 000 aktualizacji) mierzy **trening wrodzony**: wytrenowana sieć dostaje każdą parę raz. Nie mówi,
ile doświadczeń potrzebuje mieszkaniec, tylko ile kosztuje przygotowanie go do życia. Zarejestrowanych eksperymentów i
ich progów ten dokument nie zmienia.
