# Pilot: uczenie z niewielu doświadczeń (one-shot / few-shot)

Status: **zaakceptowany przez właściciela 2026-12-07** (z poprawkami, które są tu wpisane); rusza po krzywej
pojemności G-4. Przesiew na `val` (3 seedy), bez wpisu `EXP`; to nie jest dowód. Limit 3 godzin zegarowych.
Wykorzystuje G-1–G-4 i jest pierwszym kawałkiem LAB-008
([#11](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/11)); nie zastępuje jego kryteriów.

## Pytanie

Czy po niewielu doświadczeniach z nieznanym obiektem mieszkaniec podejmie później dobrą decyzję i nie straci
wcześniejszej wiedzy, bez resetu stanu? Co daje do tego pamięć jawna, aktualizacja wag i powtórki?

## Zadanie

Strumień bez resetu: obiekt → doświadczenie → dystraktory → następne obiekty. Obiekt to losowy kod 16-bitowy,
nie stały klucz; kody `train`, `val`, `test` są rozłączne. Dobra akcja (1 z 4) jest losowana dla strumienia.

Dwa tryby, ten sam generator:
- **pokazana odpowiedź** (test pamięci): doświadczenie podaje dobrą akcję;
- **tylko konsekwencje:** mieszkaniec sam wybiera akcję i dostaje nagrodę 0/1 za tę jedną. Sieć przewiduje nagrodę
  akcji; trening i uczenie online używają wyłącznie nagrody za wybraną akcję. Mały zakres: 1 i 4 obiekty.

### Pytania nie uczą

Każde pytanie jest zadawane **kopii** mieszkańca (stan, wagi, optymalizator, pamięć), którą potem wyrzucamy: bez
nagrody, gradientu i zapisu. Test: strumień z pytaniami i bez nich kończy się bit w bit tym samym stanem.

## Wyniki, osobno (bez łączenia w jedną liczbę)

| Wynik | Pomiar |
|---|---|
| zapamiętanie | pytanie o akcję dla obiektu zaraz po jego ostatnim doświadczeniu |
| wykorzystanie | wybór z dwóch obiektów (niżej), po przerwie |
| aktualizacja | jeden obiekt zmienia dobrą akcję: pytanie o nową |
| zapominanie | te same stare obiekty: wynik przed i po późniejszych doświadczeniach (oraz przed i po aktualizacji) |

**Wybór z dwóch:** pytanie podaje akcję `v`, potem kolejno dwa **widziane** obiekty; trzeba wskazać pierwszy albo
drugi. Dokładnie jeden ma dobrą akcję `v`. Obiekty i `v` losowane, poprawna pozycja po równo. Poziom losowy 0,5;
kontrola „wskaż nowszy” też musi dać 0,5. Wymaga co najmniej dwóch obiektów o różnych akcjach, więc od 4 obiektów;
tylko w trybie z pokazaną odpowiedzią. Trening sieci zawiera takie pytania na kodach `train`.

## Dwa koszty, nigdy sumowane

| Koszt | Co liczymy | Kto go płaci |
|---|---|---|
| nauczenie mechanizmu | strumienie i aktualizacje treningu offline, CPU-sekundy | raz, wspólny dla wszystkich mieszkańców |
| zdobycie nowej wiedzy | doświadczenia pojedynczego mieszkańca do progu 0,8 (na obiekt i łącznie), CPU i µs na doświadczenie | każdy mieszkaniec w życiu |

O i H startują z wytrenowanych wag, więc ich liczby doświadczeń obowiązują **po** tym treningu. M nie ma kosztu
mechanizmu, bo zaprojektował go człowiek.

## Warianty

| Wariant | W trakcie życia | Co izoluje |
|---|---|---|
| Z: GRU 64 zamrożona | stan | punkt odniesienia |
| ZM: GRU zamrożona + pamięć 16 | stan, pamięć | ZM − Z: sama pamięć |
| O: GRU online | stan, wagi (jeden krok na doświadczenie, bez powtórek) | O − Z: same aktualizacje wag |
| H: online + pamięć 16 + powtórki z własnej pamięci | wszystko | H − ZM: wagi z powtórkami |
| M: sama pamięć 16, reguła | pamięć | silna kontrola; na czystych kodach dobra z konstrukcji |

W ZM i H reguła zapisu jest dana (na konsekwencji, to samo miejsce dla identycznego kodu); uczone są adresowanie
przy odczycie i użycie odczytu. Pilot nie mówi więc nic o uczeniu się, **co** zapisać.

Ablacja w ramach limitu: **HW** = H bez powtórek. ZM → HW pokazuje aktualizacje wag, HW → H powtórki.

**Pojemność a mechanizm (pamięć 16):** do 16 obiektów porażka nie wynika z pojemności. Przy 64 wynik jest podany
osobno dla obiektów obecnych w pamięci i wyrzuconych, a ta sama wytrenowana sieć jest oceniona także z pamięcią 64
(bez treningu). Poprawa przy 64 miejscach = ograniczenie pojemności; brak = ograniczenie mechanizmu.

## Skoki

Najpierw 1, 4, 16, 64 dla dwóch osi: liczba różnych obiektów oraz liczba powtórzeń przy 4 obiektach (przy jednym
obiekcie wystarczy stałe przesunięcie wyjścia, więc nic by to nie mówiło). 2, 8, 32 tylko tam, gdzie warianty różnią
się o co najmniej 0,2. Trening na 1–16 obiektach; 64 to wyjście poza trening i tak jest opisane.

## Punkt odniesienia

Zawsze najlepsza decyzja możliwa przy **faktycznie dostępnej historii** obserwacji i nagród (bez limitu pamięci), nigdy
agent znający ukrytą odpowiedź. W trybie z pokazaną odpowiedzią to ostatnia pokazana akcja obiektu, a dla obiektu
niewidzianego poziom losowy; stąd wzory:

- Pokazana odpowiedź: `(skuteczność − 0,25) / 0,75`; dla wyboru `(skuteczność − 0,5) / 0,5`.
- Tylko konsekwencje: najlepszy agent **z tą samą historią** (zna dobrą akcję, jeśli ją nagrodzono, inaczej wybiera
  spośród niewypróbowanych). Wynik: `(skuteczność − 0,25) / (granica z historii − 0,25)`. Osobno podajemy jakość
  eksploracji: granicę z własnej historii wobec optymalnej (po 1, 2, 3 próbach: 0,5, 0,75, 1,0).

Kontrole: losowy, pełny magazyn, ostatnia konsekwencja, pytanie o obiekt nigdy niepokazany i przetasowane
konsekwencje (dwie ostatnie muszą dać poziom losowy).

## Progi

- Poprawność: kontrole bez informacji w ±0,1 od zera; pytania nie zmieniają mieszkańca.
- Zdolność jest, gdy dany wynik ≥ 0,8 w 3 z 3 seedów; zapominanie: spadek ≤ 0,1.
- Z albo ZM poniżej 0,8 już przy najłatwiejszym punkcie: „nie nauczył się w budżecie”, bez dalszych wniosków.
- Przesiew rozstrzyga, gdy warianty różnią się o ≥ 0,2 w co najmniej dwóch punktach; inaczej zmieniamy jeden czynnik.

Próg i cele według ustaleń właściciela z 2026-12-08 (`docs/specs/practical-limits.md`, osobna gałąź): wynik liczony
względem losowego i najlepszego z tą samą historią; różnica poniżej 0,2 = punkt nierozstrzygający; zapominanie dotyczy
tylko wiedzy nadal aktualnej. Pilot ma krótkie przerwy, więc nie mierzy retencji w tickach.

## Koszt i cięcia

Budżet treningu mechanizmu, ustalony przed przebiegiem: 4000 aktualizacji po 32 strumienie, lr 0,01, ocena co 500 na 200
strumieniach `val`; limit 30 CPU-minut na seed i wariant.

Sieci: Z i ZM, dwa tryby, 3 seedy = 12 treningów; O i H startują z ich wag. Szacunek poniżej 2 godzin, najpierw pilot
kosztu. Krok uczenia online: 3 wartości na osobnym bloku `val`, wynik mierzony na innym.
Przy przekroczeniu tniemy w kolejności: punkty zagęszczające, HW, H w trybie konsekwencji. Seedów,
kontroli i izolacji pytań nie tniemy.

## Ocena, ustalone przed przebiegiem

Krok uczenia online z {0,003; 0,03; 0,3} osobno dla O, HW, H i trybu: seed 0, blok `tune`, 20 strumieni; wybór po
średniej znormalizowanej retencji (pokazana odpowiedź: o4r1, o16r1, o4r16; nagroda: o4r4, o4r16). Pomiar: blok
`measure`, 50 strumieni, 3 seedy; H z 4 powtórkami na doświadczenie; 64 miejsca bez treningu dla ZM i M przy 64 obiektach.

## Przegląd metodologiczny (przed)

- Pokaże: uczenie skojarzeń z nowymi obiektami z jednej rodziny. Nie pokaże uczenia nowych umiejętności ani
  trwałości przez długie życie.
- M i pełny magazyn mają przewagę z konstrukcji; wyznaczają koszt i granicę.
- H liczy więcej na doświadczenie; CPU, pamięć i µs na decyzję raportujemy obok skuteczności.
