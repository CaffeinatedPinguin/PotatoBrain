# Priorytety badań

Stan 2026-12-15. Wizja i ogólny plan bez zmian. To **propozycja** dla eksperymentów, które nie są zarejestrowane;
zarejestrowanych protokołów (H1–H3) i obowiązkowych kryteriów M1 nie zmienia. Reguły: `AGENTS.md`
(„Information value first”, „Keep research code small”). Badania mają kończyć się decyzją architektoniczną.

Decyzja właściciela (2026-12-15): M2-0 nie jest jeszcze zaakceptowane do rozpoczęcia; następny etap to M1.5
(rozwój zintegrowanej inteligencji w laboratorium). M1 można formalnie zakończyć po spełnieniu kryteriów
akceptacji i udokumentowaniu rzeczywistych N/A oraz odroczeń; zakończenie M1 nie oznacza końca badań laboratoryjnych.

## Co wiemy po przesiewach (do [#66](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/66))

Wszystko to przesiewy `val` (nie dowody) w światach z prostymi regułami. Kierunek przyjęty przez właściciela 2026-12-14.
Przesiew nie zamyka żadnego LAB.

| Przesiew | Wynik | Co dalej (decyzja właściciela) |
|---|---|---|
| zależne umiejętności ([#61](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/61)) | zła kolejność to problem planowania; nauka reguł to osobne wąskie gardło. Kontrola ma własne stany początkowe | 8 bitów nie rozstrzyga o hierarchii: P3 w większym świecie |
| ponowne użycie planu ([#62](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/62), otwarty) | ta sama skuteczność, 2–3,5× mniej węzłów; aktywny plan jest unieważniany przy obserwacji | przenoszenie między zadaniami nadal niesprawdzone (U1) |
| transfer ([#63](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/63)) | wspólne reguły pomagają; nieaktualne ograniczają albo szkodzą | rozpoznawanie nieaktualnej wiedzy, kontekst, sprzeczne doświadczenia (W1, W2), nie tylko więcej próbek |
| analogia ([#64](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/64)) | działa, gdy przemianowanie jest jednoznaczne; szukanie ok. 1,9 s CPU | ilość wiedzy źródłowej i częściowe analogie (U2); szukania na razie nie optymalizujemy |
| P1 ([#65](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/65), otwarty) | wznawialne przeszukiwanie rozwiązuje zadania przy 4 węzłach na tick | P1b i P1c niżej; do tego czasu wynik nie oddziela czekania od eksploracji |
| P2 ([#66](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/66), otwarty) | wstecz opłaca się przy celu częściowym i dystraktorach, inaczej w przód | P2b; obie metody to kandydaci |

## Trzy ścieżki równoległe

Każdy krok: jeden nowy mechanizm, wersja bez niego przy tym samym budżecie i doświadczeniu oraz, gdzie to ma sens,
kontrola z prawdziwymi regułami lub podcelami (tylko do oceny, niedostępna mieszkańcowi).

### Wiedza (LAB-008 [#11](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/11), [#20](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/20), [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22), [#23](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/23))

| Krok | Pytanie | Porównanie | Decyzja |
|---|---|---|---|
| W1 | **A → B → A bez resetu**: czy agent rozpoznaje, że wiedza przestała być aktualna, ile kosztuje powrót do A i co zostaje z A po B? | nadpisywanie jednego modelu, pełna historia, konteksty wykryte z błędów przewidywania (bez etykiety kontekstu) vs nauka od zera | czy wiedza musi być kontekstowa |
| E4 | obowiązkowe M1: reguła zmienia się bez sygnału i wraca | protokół W1 na środowisku E4, A2 i A4 | kryterium E4 |
| W2 | ile sprzecznych obserwacji zmienia przekonanie, gdy świat bywa zawodny? | ostatnia obserwacja, liczniki, liczniki z wykrywaniem zmiany | reguła aktualizacji |
| W3 | retencja i konsolidacja: czas, liczba nowych doświadczeń, interferencja (po jednym) | bez powtórek vs ≤ 32 powtórki | pomiar retencji dla LAB-008; konsolidacja tylko przy wykazanej utracie |

LAB-008 zamyka się dopiero po E4, protokole nowych umiejętności i pomiarze retencji.

### Myślenie (P1–P5, [#24](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/24), [#30](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/30))

| Krok | Pytanie | Porównanie | Decyzja |
|---|---|---|---|
| P1b | co daje samo wznawianie? | wznawialne vs jednorazowe wyszukiwanie z **tym samym** wykonywaniem zapamiętanego planu; osobno czekanie i eksploracja | czy wznawianie jest potrzebne |
| P1c | myślenie w trakcie wykonywania innych czynności | czekanie vs działanie, które nie unieważnia rozpoczętego przeszukiwania | jak łączyć myślenie z działaniem |
| P2b | wpływ dystraktorów i wielkości celu przy **tym samym** podstawowym łańcuchu reguł | w przód i wstecz, obie jako kandydaci | kiedy który kierunek |
| P3 | czy podcele **odkryte z własnych doświadczeń** dają coś na długim horyzoncie? | płaskie i wsteczne przy tym samym budżecie węzłów, przy którym zawodzą; prawdziwe podcele tylko do oceny | czy potrzebna jest hierarchia |
| N1 | wybór między dwiema słabnącymi potrzebami | stały priorytet, najpilniejsza zachłannie vs plan po poznanych skutkach | jak wybierać cel |
| P4 | czego uczy nieudany plan? | rewizja reguł i pamięć ślepych dróg vs brak | czy przechowywać porażki |
| P5 | plan przy niepewności i akcje zdobywające informację potrzebną do celu | samo przeplanowanie vs wybór akcji informacyjnej | czy potrzebny mechanizm niepewności |

P6 (cele z terminami) zostaje dopiero dla świata, który je ma.

### Umiejętności ([#25](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/25), [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22), [#30](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/30))

| Krok | Pytanie | Porównanie | Decyzja |
|---|---|---|---|
| U1 | czy utrwalona, samodzielnie odkryta umiejętność skraca następne zadania, które naprawdę dzielą stany? | plan od zera vs pamięć fragmentów planów | co utrwalać |
| U2a | analogia: ile wiedzy źródłowej trzeba i co przy analogii częściowej? | nauka od zera, surowy transfer | czy osobny mechanizm analogii jest wart kosztu |
| U2b | kompozycja umiejętności w nowych warunkach | to samo bez wcześniejszych umiejętności | czy kompozycja wymaga osobnego mechanizmu |
| U3 | metauczenie: czy trening przed życiem na wielu światach skraca naukę w życiu? | brak treningu przed życiem | budżet treningu wrodzonego |

U1 korzysta z podcelów z P3, ale jest osobnym pytaniem. W P3 i U1–U3 nie dostarczamy makr, receptur ani podziału
zadania: mieszkaniec dostaje obserwacje, operacje i cel.

## Priorytety po przesiewach (decyzja właściciela, 2026-12-14)

1. W1/W2: pamięć kontekstowa z oceną wiarygodności obserwacji — akumulowanie dowodów przed zmianą kontekstu wobec
   większości, nadpisywania i W1; A → B → A przy zawodnych działaniach, potem nowe pary. Miary: fałszywe konteksty,
   odzyskanie wiedzy, koszt, retencja wiedzy nadal aktualnej.
2. N1: najpierw osiągalne optimum wyboru potrzeb, osobno błędy kolejności celów i błędy modelu; dopiero potem trudność.
3. P3/U1: czy samodzielnie odkryte fragmenty planów można utrwalić i użyć na innych zadaniach; bez gotowego podziału.
4. LAB-006: prześledzić obie implementacje na dwóch rozbieżnych epizodach `val`; bez treningu i zmiany werdyktu.
5. LAB-008: E4 to kontrola; porównania tam, gdzie różni się adaptacja i retencja.
6. Minimalne I0 teraz, z najprostszych dostępnych mechanizmów.

Odłożone, do konkretnego problemu: pamięć porażek (P4), dalsza częściowa analogia (U2a). Przesiewy nie zamykają LAB-ów.

## Zintegrowane laboratorium ([#32](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/32), [#34](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/34))

Cel: sprawdzić, czy połączenie ogólnych mechanizmów pozwala rozwiązywać coraz trudniejsze, wcześniej nieznane problemy.

**I0**: jeden agent, jeden strumień bez resetu: poznany model skutków, pamięć jawna, wznawialne planowanie, wybór
potrzeby. Fazy: nauka → nowe zadania → zmiana reguł (A → B → A) → problem innego rodzaju. Rusza teraz, z tego, co jest, bez czekania
na W1, N1, P3–P5 i pozostałe pomysły M1.5; kolejne mechanizmy dochodzą pojedynczo i zostają tylko, gdy I0 bez nich wypada gorzej.

## Miary (wszystkie przy każdym przesiewie, którego dotyczą)

| Miara | Jak |
|---|---|
| doświadczenia na kolejne nowe zadania | krzywa; próg i cele z [granic praktycznych](practical-limits.md) |
| zachowanie wiedzy nadal aktualnej | wynik na starych zadaniach przed i po nowych |
| zdolność dalszego uczenia | doświadczenia na zadanie k po długim życiu vs świeży agent |
| generalizacja | rodziny zadań jakościowo inne niż praktyka, nie tylko nowe seedy |
| koszt | CPU na tick (średnio i maks.), pamięć na mieszkańca, ticki od celu do pierwszej udanej akcji |

## Reszta M1

| Zadanie | Zakres |
|---|---|
| LAB-006 [#9](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/9): eksport | 2 z 2000 decyzji NumPy i PyTorch różne (seed 100, 5b). Eksport wag jest zgodny ([#74](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/74)). Krok: prześledzić obie implementacje na dwóch rozbieżnych epizodach `val`. Progi i werdykt H3 bez zmian. |
| LAB-008 [#11](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/11): E4 | jak w krokach W1/E4; po jednym czynniku |
| LAB-009 [#12](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/12): E3 / A10 | szczebel 6 (pamięć i planer) na E3; koszt dla rosnącej długości i liczby planów. Agenci deterministyczni: bez macierzy seedów |
| LAB-010 [#13](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/13) | ADR; komórki w suficie „nie dotyczy”, bez powtórek EXP-001–003 |

Nowych architektur GRU, RL i Jev/Laya ([#19](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/19),
[#31](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/31)) nie rozwijamy bez nazwanego problemu, którego
prostszy mechanizm nie rozwiązuje. W M1.5 rozwijamy własne mechanizmy z konkretnych rozwiązań z literatury
(oryginalne publikacje i kod referencyjny, bez wdrażania całych frameworków), porównując je z obecnymi rozwiązaniami.
[#21](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/21) tylko, jeśli pomiar dalszego uczenia pokaże
utratę plastyczności; [#26](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/26),
[#27](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/27) odłożone.

Drabina G-1–G-4 ([#38](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/38)–[#41](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/41))
pozostaje w mocy zgodnie z [decyzją L2](limit-experiments.md); ten dokument jej nie zmienia. Retencję i zakłócenia z jej
pierwszej fali mierzymy w W1 i W3 tam, gdzie to ten sam pomiar.

## Kolejność (do 4 zadań naraz; kolejne wchodzą, gdy zwolni się miejsce)

| Fala | Zadania | Warunek |
|---|---|---|
| 1 | W1, P3, P1b, P2b | [#65](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/65) i [#66](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/66) jako podstawa P1b, P2b i świata dla P3 |
| 2 | N1, eksport LAB-006, U2a, E4 | — |
| 3 | I0, W2, P1c, P4, E3/A10 | I0 od razu |
| 4 | P5, U1, U2b | wyniki P3 i I0 |
| 5 | W3, U3 | W3 po W1 i W2; zasila LAB-008, więc nie czeka na M1 |
| 6 | LAB-010 | LAB-006, LAB-008 (z retencją z W3) i LAB-009 zakończone; to ono kończy M1 |
| 7 | M1.5: #18 (mały pilot uczenia online), #20, #23 | M1 formalnie zakończone (kryteria akceptacji, udokumentowane N/A i odroczenia) |
| 8 | M1.5: #22, #25, #21 (tylko gdy pomiary uzasadnią) | po pilocie #18; adaptowane metody porównane z obecnymi rozwiązaniami |
| 9 | przegląd M2-0 | M1 kompletne; M2-0 nie zaakceptowane do rozpoczęcia |

Przesiew kończy się decyzją. Jeśli wszystkie warianty są w suficie albo na podłodze, trudność zmieniamy raz, potem
zapisujemy „nie rozstrzyga” i idziemy dalej.

## M1.5: zintegrowana inteligencja w laboratorium (decyzja właściciela, 2026-12-15)

Cel: mieszkaniec, którego obserwowanie ma rzeczywistą wartość badawczą; rozwijamy zintegrowaną inteligencję
w laboratorium, nie budując jeszcze właściwego świata.

Zakres: dalsze badania z własnymi mechanizmami i konkretnymi rozwiązaniami z literatury (oryginalne publikacje
i kod referencyjny, bez wdrażania całych frameworków); adaptowane metody porównujemy z naszymi aktualnymi
rozwiązaniami. Linie i ich warunki:

- [#18](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/18) Stream-X: najpierw mały pilot uczenia online.
- [#20](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/20) wnioskowanie o ukrytych przyczynach,
  wiarygodność i aktualność przekonań.
- [#23](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/23) selektywna konsolidacja zamiast prostego powtarzania.
- [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22) Successor Features i transfer między potrzebami.
- [#25](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/25) E5a: mniej dostarczonych strategii, samodzielne
  zdobywanie wiedzy.
- [#21](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/21) mechanizmy zachowania plastyczności, tylko jeśli
  pomiary uzasadnią.

Co **nie** wchodzi do M1.5: właściwy świat (to M2) oraz powtarzanie nasyconych eksperymentów. Dotychczasowe
kryteria naukowe pozostają w mocy.

Obserwacja: kontynuujemy [#88](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/88); zamiast własnego
AI Scientist w [#89](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/89) przygotowujemy eksport raportów
badawczych, metryk, dowodów i fragmentów historii do analizy przez człowieka lub zewnętrzne AI;
[#91](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/91) pozostaje odłożone (bez lokalnego LLM,
integracji API i autonomicznego wykonywania eksperymentów).

## Kryteria wejścia do M2-0 (nie zaakceptowane do rozpoczęcia; kryteria wejścia pozostają propozycją)

M2-0 **nie jest zaakceptowane do rozpoczęcia** (decyzja właściciela 2026-12-15); kryteria wejścia pozostają
propozycją. M2-0 to pierwszy świat badawczy, który może być resetowany; teraz go nie budujemy. Wejście, gdy:

1. **M1 zakończone** wg [kryteriów akceptacji](acceptance.md): A1–A10, R1–R3, agenci 1–6 z zarejestrowanymi wynikami
   na E1–E4 (z jawnym „nie dotyczy”), koszt na Ryzenie, ADR LAB-010; eksport LAB-006 rozstrzygnięty.
2. **Przegląd architektury przez właściciela:** ADR architektury pierwszego mieszkańca — co zostaje, co odpada,
   co odkładamy i dlaczego.

Eksport do analizy zewnętrznej ([#89](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/89)), Gateway
i mechanizmy społeczne **nie blokują** wejścia do M2-0. Nie wymaga się doskonałej inteligencji ani spełnienia
kryteriów trwałej linii poniżej.

## Kryteria trwałej linii mieszkańców (propozycja do akceptacji właściciela)

Trwała linia mieszkańców (bez resetów) ma osobne kryteria: tożsamość, wiedza i ciągłość. Wymagany jest jeden
zintegrowany agent w zarejestrowanym teście bez resetu, ≥ 10 seedów, na trzech odłożonych rodzinach światów
(przemianowane reguły, cele częściowe nieobecne w praktyce, nowa struktura zależności). Liczby dla doświadczeń
i transferu to **cele praktyczne**: raportujemy je i uzasadniamy odstępstwa.

| Obszar | Kryterium | Proponowany próg |
|---|---|---|
| wiedza | nowe zadania (cel praktyczny) | mediana znormalizowanego wyniku ≥ 0,8 przy doświadczeniach z [celów](practical-limits.md); „powyżej celu” raportujemy z liczbą |
| wiedza | retencja | po A → B → A i 10 000 tickach utrata wiedzy nadal aktualnej ≤ 0,1 |
| wiedza | transfer (cel praktyczny) | przy wspólnej strukturze ≥ 20 % mniej doświadczeń niż od zera (95 % przedział różnicy powyżej 0); przy niepowiązanej ≤ 1,25× |
| ciągłość | dalsze uczenie | po 10 000 tickach nowe zadanie ≤ 1,25× doświadczeń świeżego agenta |
| ciągłość | potrzeby | wynik wystarczający względem osiągalnego optimum (próg po N1); prosta strategia, która go spełnia, wystarcza — złożony mechanizm nie musi jej pokonać |
| ciągłość | koszt | średnio ≤ 0,4 ms CPU na tick i mieszkańca, symulacja nie czeka; limit pamięci ustalony z pomiaru I0 |
| tożsamość | stan | zapis i odtworzenie dają identyczny dalszy przebieg |
| tożsamość | uczciwość | testy przecieku: bez ukrytego stanu, makr i receptur |

Progi zamrażamy we wpisie eksperymentu przed uruchomieniem na `test`.
