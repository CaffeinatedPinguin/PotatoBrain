# Priorytety badań

Stan 2026-12-15. Wizja i ogólny plan bez zmian. To **propozycja** dla eksperymentów, które nie są zarejestrowane;
zarejestrowanych protokołów (H1–H3) i obowiązkowych kryteriów M1 nie zmienia. Reguły: `AGENTS.md`
(„Information value first”, „Keep research code small”). Badania mają kończyć się decyzją architektoniczną.

Decyzja właściciela (2026-12-15): M2-0 nie jest jeszcze zaakceptowane do rozpoczęcia; następny etap to M1.5
(rozwój zintegrowanej inteligencji w laboratorium). M1 można formalnie zakończyć po spełnieniu kryteriów
akceptacji i udokumentowaniu rzeczywistych N/A oraz odroczeń; zakończenie M1 nie oznacza końca badań laboratoryjnych
ani nie wystarcza do wejścia do M2 (wymagane są kryteria ukończenia M1.5 poniżej).

## Co wiemy po przesiewach (do [#66](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/66))

Wszystko to przesiewy `val` (nie dowody) w światach z prostymi regułami. Kierunek przyjęty przez właściciela 2026-12-14.
Przesiew nie zamyka żadnego LAB.

| Przesiew | Wynik | Co dalej (decyzja właściciela) |
|---|---|---|
| zależne umiejętności ([#61](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/61)) | zła kolejność to problem planowania; nauka reguł to osobne wąskie gardło. Kontrola ma własne stany początkowe | 8 bitów nie rozstrzyga o hierarchii: P3 w większym świecie |
| ponowne użycie planu ([#62](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/62)) | ta sama skuteczność, 2–3,5× mniej węzłów; aktywny plan jest unieważniany przy obserwacji | przenoszenie między zadaniami nadal niesprawdzone (U1) |
| transfer ([#63](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/63)) | wspólne reguły pomagają; nieaktualne ograniczają albo szkodzą | rozpoznawanie nieaktualnej wiedzy, kontekst, sprzeczne doświadczenia (W1, W2), nie tylko więcej próbek |
| analogia ([#64](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/64)) | działa, gdy przemianowanie jest jednoznaczne; szukanie ok. 1,9 s CPU | ilość wiedzy źródłowej i częściowe analogie (U2); szukania na razie nie optymalizujemy |
| P1 ([#65](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/65)) | wznawialne przeszukiwanie rozwiązuje zadania przy 4 węzłach na tick | P1b i P1c niżej; do tego czasu wynik nie oddziela czekania od eksploracji |
| P2 ([#66](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/66)) | wstecz opłaca się przy celu częściowym i dystraktorach, inaczej w przód | P2b; obie metody to kandydaci |

## Zmergowane PR-y M1, M1.5 i obserwacji (stan `main`, 2026-12-15)

Wyniki poniżej są `val`/syntetyczne (nie dowody) albo deterministycznymi testami; szczegóły i odpowiedzi na
[przegląd zasadności](../experiments/research-validity.md) są w dokumentach:

| PR | Dokument | Wynik i następny krok |
|---|---|---|
| [#77](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/77) | [screening-u1-fragments.md](../experiments/screening-u1-fragments.md) | fragmenty własnych planów 0,497 vs od zera 0,461 vs losowe 0,486 (poniżej 0,2, nierozstrzygające); U1 bez wsparcia na tym budżecie |
| [#81](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/81) | [screening-i0.md](../experiments/screening-i0.md) | I0: pierwsze wąskie gardło to model na nowych zadaniach (0,25/0,50 pkt kontrolnych); retencja A po B 0,25 (kontekst) / 0,50 (nadpisywanie); potrzeby 0,508 = sufit rotacji, nie miara modelu |
| [#94](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/94) | [screening-save1.md](../experiments/screening-save1.md) | zapis/odtworzenie w trakcie planowania: 10000/10000 ticków identyczne (akcja + hash stanu), fallback `.prev`, migracja schematu czujnika; tożsamość mieszkańca wsparta deterministycznie |
| [#98](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/98) | [observation-contract.md](../architecture/observation-contract.md) | kontrakt śladu v1 (JSON Lines): `view` resident/evaluator, jawne `unavailable`; parytet I0/E3a z i bez śledzenia, narzut 2,4–3,4× na krótkich biegach |
| [#99](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/99) | [screening-i0r.md](../experiments/screening-i0r.md) | I0-R: kontekst traci dostęp (0,25) przy zachowanej wiedzy (stary kontekst 0,75/0,885), overwrite traci wąsko; dalsza nauka nierozstrzygnięta pod sufitem; następny test poniżej sufitu |
| [#102](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/102) | [lab-009-planning.md](../results/lab-009-planning.md) | LAB-009 rung 6: E3 w suficie (parytet i koszt), A10 koszt i limit węzłów do 4096; brak wniosku architektonicznego |
| [#103](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/103) | [screening-obs003.md](../experiments/screening-obs003.md) | przeglądarka read-only: oddziela resident/evaluator, jawne `unavailable`, tylko GET; krótkie ślady, gęste mapy i długie biegi niemierzone |
| [#105](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/105) | [screening-obs002.md](../experiments/screening-obs002.md) | rejestrator: ograniczony bufor, jawne luki i `complete=false`, restart i gzip; 1 Hz snapshoty; bez zmiany kontraktu |
| [#107](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/107) | [screening-successor-features.md](../experiments/screening-successor-features.md) | SF: `sf_gpi` = oracle na wagach; `mix` +0,139 vs `plan` (nierozstrzygające), `even` podłoga; test dynamiki przez permutację nie izoluje nieaktualnych tabel; następny test: prawdziwa zmiana struktury konsekwencji |
| [#108](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/108) | [screening-obs005.md](../experiments/screening-obs005.md) | analityk zmian bez AI: 16 scenariuszy syntetycznych, 0 fałszywych alarmów, 7/7 wykryć vs 6/7 kontroli licznik/okno; realne fixture `val` mają <10 próbek (wszystko `unavailable`); potrzebne dłuższe ślady i kalibracja |
| [#109](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/109) | [screening-consolidation.md](../experiments/screening-consolidation.md) | selektywna konsolidacja W3: równe budżety bez odzysku (różnica 0); pojemność 96 < 160 wpisów żywych usuwała 64 wpisy; następny test: pojemność >= 160 |
| [#110](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/110) | [screening-belief-currency.md](../experiments/screening-belief-currency.md) | przekonania: `steady` w suficie; `change` remis z `window` (adopcja 0,817, retencja 0,967, fałszywe spadki 1), brak zysku >= 0,2; następny test poza sufitem (np. niewidziane pary i rzadsza zmiana) |
| [#111](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/111) | [screening-e5a3.md](../experiments/screening-e5a3.md) | E5a3: brak zysku >= 0,2 nad obecnym `learner` (0,620 vs 0,550; transfer 0,840 vs 0,760) i brak korzyści z przenoszenia między epizodami; następny test: trudniejsza geometria lub bogatsze akcje informacyjne |
| [#112](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/112) | [screening-stream-x.md](../experiments/screening-stream-x.md) | Stream-X online (feedforward) na E2 delay 15: mediana 0,264 vs `ours_rl` 1,000 i tabular 1,000; wynik negatywny wobec naszego GRU w tym pilocie, nie dla ogólnej metody |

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
| LAB-006 [#9](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/9): eksport | 2 z 2000 decyzji NumPy i PyTorch różne (seed 100, 5b). Eksport wag jest zgodny ([#74](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/74)); po [#79](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/79) ([lab-006-export-check.md](../results/lab-006-export-check.md), [lab-006-trace.md](../results/lab-006-trace.md)) wagi są identyczne, a 2/2000 decyzji nadal różne — eksport pozostaje niezaliczony. Progi i werdykt H3 bez zmian. |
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
| 7 | M1.5: #20, #23 | M1 formalnie zakończone (kryteria akceptacji, udokumentowane N/A i odroczenia) |
| 8 | M1.5: #22, #25, #21 (tylko gdy pomiary uzasadnią); ewentualny nowy test online GRU/POMDP dla #18 tylko warunkowo | adaptowane metody porównane z obecnymi rozwiązaniami; nowy test #18 wymaga zarejestrowanego pytania i progu |
| 9 | przegląd M2-0 | M1 i M1.5 zakończone wg kryteriów; M2-0 nie zaakceptowane do rozpoczęcia |

Przesiew kończy się decyzją. Jeśli wszystkie warianty są w suficie albo na podłodze, trudność zmieniamy raz, potem
zapisujemy „nie rozstrzyga” i idziemy dalej.

## M1.5: zintegrowana inteligencja w laboratorium (decyzja właściciela, 2026-12-15)

Cel: mieszkaniec, którego obserwowanie ma rzeczywistą wartość badawczą; rozwijamy zintegrowaną inteligencję
w laboratorium, nie budując jeszcze właściwego świata.

Zakres: dalsze badania z własnymi mechanizmami i konkretnymi rozwiązaniami z literatury (oryginalne publikacje
i kod referencyjny, bez wdrażania całych frameworków); adaptowane metody porównujemy z naszymi aktualnymi
rozwiązaniami. Linie i ich warunki:

- [#18](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/18) Stream-X: mały pilot uczenia online —
  feedforward Stream-X wypadł negatywnie wobec naszego GRU ([#112](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/112));
  linia zamknięta z decyzją; ewentualny nowy test online GRU/POMDP tylko warunkowo, po zarejestrowaniu pytania i progu.
- [#20](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/20) wnioskowanie o ukrytych przyczynach,
  pewność i wiek przekonań, uogólnienie na niewidziane pary i powrót reguł; obecny pilot remisuje z `window`
  ([#110](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/110)), więc następny test musi wyjść poza sufit.
- [#23](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/23) selektywna konsolidacja zamiast prostego powtarzania,
  z pojemnością >= 160 wpisów, żeby nadpisane pary przetrwały do porównania
  ([#109](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/109)).
- [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22) Successor Features i transfer między potrzebami
  jako kandydat; test prawdziwej zmiany struktury konsekwencji, nie tylko permutacji etykiet
  ([#107](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/107)).
- [#25](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/25) E5a: mniej dostarczonych strategii, ogólny wybór
  działań informacyjnych, użyteczność informacji i jej koszt; obecny E5a3 nie osiąga progu 0,2 nad obecnym
  rozwiązaniem ([#111](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/111)).
- [#21](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/21) mechanizmy zachowania plastyczności, tylko jeśli
  pomiary dalszego uczenia pokażą utratę.

Co **nie** wchodzi do M1.5: właściwy świat (to M2) oraz powtarzanie nasyconych eksperymentów. Dotychczasowe
kryteria naukowe pozostają w mocy.

Obserwacja: kontynuujemy [#88](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/88) — analityk zmian
zachowania, dłuższe ślady, kalibracja niepewności (obecny pilot [#108](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/108)
działa tylko na scenariuszach syntetycznych i krótkich fixture, gdzie sygnały są `unavailable`); zamiast własnego
AI Scientist w [#89](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/89) przygotowujemy eksport raportów
badawczych, metryk, dowodów i fragmentów historii do analizy przez człowieka lub zewnętrzne AI (kontrakt
[#98](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/98), przeglądarka
[#103](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/103), rejestrator
[#105](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/105)); [#91](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/91)
pozostaje odłożone (bez lokalnego LLM, integracji API i autonomicznego wykonywania eksperymentów).

## Dowód samodzielnego zdobywania i komponowania wiedzy (decyzja właściciela, 2026-12-15)

M1.5 wymaga nie tylko uczenia się na dostarczonych parach doświadczeń, ale **samodzielnego zdobywania wiedzy**
(wybór własnych działań informacyjnych i odkrywanie konsekwencji) oraz **komponowania jej** (łączenie poznanych
konsekwencji i umiejętności w nowe plany). Oba dowody są warunkami ukończenia M1.5 (wiersze tabeli poniżej).
Wspólne liczniki raportowane osobno, z obserwowalnego śladu mieszkańca (`view=resident`) i bez prawdy ewaluatora:
`delivered_exp` (obserwacje/pary dostarczone przez środowisko lub skrypt), `own_info_actions` (własne akcje
informacyjne mieszkańca, np. `MANIPULATE`/sondy przed i po potrzebie), `own_exp` (obserwacje skutków własnych
akcji), `replays`, `updates`, CPU, pamięć i ticki. Braki danych są `unavailable`, nie zerem ani domysłem.

### Samodzielne zdobywanie wiedzy

- **Co mierzymy:** czy mieszkaniec bez dostarczonej historii sam wybiera akcje informacyjne (zanim staną się
  potrzebne lub gdy mają wartość), odkrywa z nich konsekwencje własnych działań, zachowuje je i używa bez prób
  (`out`) w nowej potrzebie lub na odłożonej geometrii; osobno doświadczenia do celu i koszt.
- **Dostarczone vs zdobyte:** ramię dowodowe ma `delivered_exp = 0` i `own_info_actions > 0` (np. E5a
  `delivered=False` z licznikami `pre`/`post` i decyzjami per bucket niepewności); kontrola „uczenie na
  dostarczonych parach” dostaje skryptowaną historię sond albo pary konsekwencji (E5a `delivered=True`:
  jedna sonda na wygląd) przy tym samym planerze, pamięci, akcjach i budżecie. Raportujemy osobno, ile
  informacji było dostarczone, a ile zdobyte i przez jakie akcje.
- **Kontrole:** uczenie na dostarczonych parach (E5a `delivered=True`, `feature_planner`, #96), skrypt
  (`probe_reference`, `scripted`), oznaczony sufit (`privileged` oracle), proste bazy (`retry_planner` prób i
  błędów, `cheap_automaton`, `random`, `learner_reset`/`acquire_reset`), nazwana ablacja bez zdolności
  (mieszkaniec bez własnych akcji informacyjnych albo ignorujący ich skutki) oraz kontrola przyczynowa
  (reakcje niezależne od późniejszej użyteczności przy tych samych marginalnych). Obecne rozwiązania darmowego
  zdobywania (`delivered=False`): `learner` (`LearnedProbeAgent`, E5a2) i `acquire` (E5a3); nie są kontrolą
  dostarczonej historii.
- **Próg:** dla #25 E5a/E5a3 jak w wierszu #25: ≥ 0,2 ponad obecny `learner` i kontrole na skuteczności lub
  `out`, koszt w budżecie z [practical-limits.md](practical-limits.md); dla bogatszej geometrii/akcji **próg do
  zarejestrowania przed uruchomieniem** (proponuje planista, zatwierdza właściciel). Dowód własnego zdobywania
  wymaga przy `delivered_exp = 0`: `out` ≥ 0,2 ponad nazwaną kontrolę/ablację bez zdolności oraz niezerowych
  własnych akcji informacyjnych przed potrzebą; sama skuteczność bez progu na `out` nie wystarcza. Kontrola
  przyczynowa musi obniżyć `out` albo skuteczność o ≥ 0,2, albo odsetek akcji informacyjnych przed potrzebą o
  ≥ 0,2 (ta sama para światów i seedów); różnica < 0,2 jest nierozstrzygająca, a sufit/podłoga nie liczą się.
- **Stan w repo:** E5a ([#96](../experiments/screening-e5a.md)) ma dostarczoną historię w suficie 0,970;
  E5a2 ([#104](../experiments/screening-e5a2.md)) daje darmowe zdobywanie (`learner` 0,55/`out` 0,22 vs
  reset 0,48/0,14, skrypt 0,65/0,34), sparowaną różnicę wskaźnika sond w transferze (+0,367) i spadek tego
  wskaźnika w kontroli przyczynowej (sparowana różnica -0,047), przy spadku skuteczności o 0,220 (≥ 0,2) i
  `out` o 0,170 (< 0,2), ale bez ≥ 0,2 nad resetem na wyniku; E5a3
  ([#111](../experiments/screening-e5a3.md)) ma `acquire` 0,620 vs `learner` 0,550 (sparowana różnica +0,070)
  i `acquire_reset` 0,620, transfer 0,840 vs 0,760 (różnica median 0,080; sparowana per-world +0,067),
  bez korzyści z przenoszenia między epizodami; P5 ([#70](../experiments/screening-p5-uncertainty.md))
  weryfikuje mechanizm akcji informacyjnej na skonstruowanej rodzinie, nie dowodzi samodzielnego zdobywania.
  **Dowód w zintegrowanym mieszkańcu i ≥ 0,2 nad kontrolami: do uzyskania.**

### Komponowanie wiedzy

- **Co mierzymy:** czy mieszkaniec łączy poznane wcześniej z własnych obserwacji/akcji konsekwencje lub
  umiejętności (reguły, podcele, fragmenty planów, tabele następstw) w nowy plan dla zadania, którego nie ma
  w praktyce i którego części są znane osobno; wynik na zamrożonym mieszkańcu bez nowych doświadczeń,
  doświadczenia do progu oraz węzły/CPU/pamięć.
- **Dostarczone vs zdobyte:** liczniki `delivered_exp` (pary praktyki lub dostarczona lista umiejętności) vs
  `own_exp`/`own_info_actions` w życiu; nowe zadanie i kombinacja nie występują w praktyce, a mieszkaniec nie
  dostaje makr, receptur ani podziału zadania. Osobno raportujemy `practice_steps`/`experienced_steps`,
  planowane vs doświadczone kroki, pamięć doświadczeń vs pamięć fragmentów (`experience_memory` vs
  `memory_fragments`/`planned_steps`) oraz `experiences`/`total_interactions` vs `updates`/`shared_updates`.
- **Kontrole:** ta sama wersja bez wcześniejszych umiejętności przy tym samym doświadczeniu, informacji,
  akcjach i budżecie (`scratch`/`from_scratch`/płaski planer), aktualne proste rozwiązanie (`plan`, `greedy`,
  `random`, `retry`), losowe fragmenty o tym samym rozmiarze, skrypt oraz oznaczony sufit `oracle` (prawdziwe
  reguły/podcele tylko do oceny).
- **Próg:** dla #22 SF: ≥ 0,2 ponad obecny `plan` na odłożonej wadze (lub inny próg do zarejestrowania przed
  uruchomieniem) i kara za nieaktualne tabele ≥ 0,2 przy prawdziwej zmianie struktury konsekwencji; dla
  umiejętności próg z [practical-limits.md](practical-limits.md) (nowa umiejętność wieloetapowa 100 prób) i
  ≥ 0,2 ponad mieszkaniec bez wcześniejszych składników na nowym zadaniu; dla nowej rodziny/kompozycji z
  interakcją **próg do zarejestrowania przed uruchomieniem** (proponuje planista, zatwierdza właściciel).
  Wynik w suficie/podłodze i różnica < 0,2 są nierozstrzygające.
- **Stan w repo:** SF ([#107](../experiments/screening-successor-features.md)): `sf_gpi` = oznaczony oracle na
  wszystkich wagach, `mix` +0,139 vs `plan` (poniżej 0,2, nierozstrzygające), `even` podłoga, permutacja nie
  izoluje nieaktualnych tabel — **integracja/transfer na odłożonych wagach z ≥ 0,2 ponad `plan` i test
  prawdziwej zmiany konsekwencji: do uzyskania**. Umiejętności i kompozycja: S3
  ([#58](../experiments/screening-s3-composition.md)) daje dwie niezależne reguły łańcuchowe (przy 128 praktyki
  sufit, poniżej za mało reguł), S5 ([#61](../experiments/screening-s5-dependencies.md)) pokazuje, że przy
  współdzielonym zasobie kolejność to koszt planowania, a nauka reguł osobne wąskie gardło; S6
  ([#63](../experiments/screening-s6-transfer.md)): wspólne reguły pomagają, nieaktualne szkodzą; S8/U2a
  ([#64](../experiments/screening-s8-analogy.md), [#69](../experiments/screening-u2a-analogy.md)): analogia
  działa przy jednoznacznym przemianowaniu, częściowa jest negatywna; U1/P3
  ([#77](../experiments/screening-u1-fragments.md), [#73](../experiments/screening-p3-hierarchy.md)): fragmenty
  własnych planów i odkryte podcele nie mają ≥ 0,2 (0,497 vs 0,461 vs losowe 0,486; 35,4 % vs 32,1 % przy
  podziale celu, nierozstrzygające); I0 ([#81](../experiments/screening-i0.md)) składa mechanizmy w jeden
  strumień, ale nie ma jeszcze dowodu komponowania nowych planów z wcześniejszych umiejętności.
  **Dowód komponowania nowych planów z własnych zdobytych konsekwencji/umiejętności: do uzyskania.**

Samo formalne zakończenie M1 **nie wystarcza** do wejścia do M2-0; M2-0 pozostaje **niezaakceptowane do
rozpoczęcia**, a oba powyższe dowody są wymagane do ukończenia M1.5.

## Kryteria ukończenia M1.5 (mierzalne)

M1.5 kończy się, gdy **każda linia ma zapisaną decyzję** (wsparta, negatywna albo odłożona z issue i powodem),
**zintegrowany mieszkaniec** spełnia progi poniżej, a **twierdzenia z obserwacji** spełniają warunki wartości
badawczej poniżej. Eksport do analizy zewnętrznej ([#89](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/89))
jest osobnym deliverable śledzonym w #89 i **nie blokuje** ukończenia M1.5 ani wejścia do M2-0.
Wynik negatywny też zamyka linię; nierozstrzygnięcie (różnica < 0,2) nie jest wsparciem. Progi już
zarejestrowane zostają; nowy próg **do zarejestrowania przed uruchomieniem** proponuje planista we wpisie
eksperymentu (R1), a zatwierdza właściciel. Twierdzenia o architekturze wymagają zarejestrowanego testu na `test`,
≥ 10 seedów, z rozdzieleniem `val`/`test` i bez strojenia na `test`; agenci deterministyczni wymagają identycznych
powtórzeń.

| Obszar / linia | Co mierzymy | Próg lub sposób oceny | Dowód w repo / do uzyskania |
|---|---|---|---|
| bramka naukowa (każda linia) | twierdzenie, granice, kontrole, krzywe, porażki, koszt | R1–R3 i checklista [research-validity](../experiments/research-validity.md); wynik znormalizowany `(agent − losowy) / (najlepszy − losowy)`, cel ≥ 0,8; `najlepszy − losowy < 0,2` lub różnica < 0,2 = nierozstrzygające; silne kontrole: automat stanowy, jawna pamięć, podążanie wzdłuż ściany/zachłanny, przeszukiwanie z limitem, najlepszy z tą samą historią i losowy; koszty (doświadczenia, powtórki, aktualizacje, CPU, pamięć) osobno | [acceptance.md](acceptance.md), [limit-experiments.md](limit-experiments.md), [practical-limits.md](practical-limits.md); dla każdej linii do uzyskania |
| mieszkaniec zintegrowany (I0) | jeden strumień bez resetu: nauka → nowe zadania → A → B → A → inny rodzaj problemu; ablacja: wersja bez każdego mechanizmu przy tym samym budżecie i doświadczeniu; wynik per faza, doświadczenia do celu, retencja, dalsza nauka, koszt, potrzeby względem osiągalnego optimum | mechanizm zostaje tylko, gdy wersja bez niego wypada gorzej o ≥ 0,2 lub nie spełnia progu, a z nim próg jest spełniony; inaczej odrzucony/odłożony; progi z [practical-limits.md](practical-limits.md): nowe zadanie ≥ 0,8, strata wiedzy nadal aktualnej ≤ 0,1 po A → B → A (etap pomiaru z practical-limits.md), zmiana prostej reguły ≤ 8 doświadczeń do powrotu, średnio ≤ 0,4 ms CPU/tick i ≤ 32 powtórki na doświadczenie; dalsza nauka i potrzeby: **próg do zarejestrowania przed uruchomieniem** (proponuje planista, zatwierdza właściciel), prosta strategia spełniająca próg potrzeb wystarcza | [#81](../experiments/screening-i0.md), [#99](../experiments/screening-i0r.md), [#94](../experiments/screening-save1.md), [practical-limits.md](practical-limits.md); dla I0 na progu **do uzyskania** |
| tożsamość i uczciwość | zapis/odtworzenie w środku planowania, brak ukrytego stanu, makr i receptur | identyczny dalszy przebieg po zapisie/odtworzeniu (10000/10000 ticków w [#94](../experiments/screening-save1.md)); testy przecieku bez prawdy ewaluatora i pól uprzywilejowanych | [#94](../experiments/screening-save1.md), [#98](../architecture/observation-contract.md); dla zintegrowanego mieszkańca **do uzyskania** |
| dowód: samodzielne zdobywanie wiedzy | w ramieniu z `delivered_exp = 0`: własne akcje informacyjne przed/po potrzebie (`own_info_actions`), odkryte konsekwencje (`own_exp`), użycie bez prób (`out`), doświadczenia do celu i koszt; osobno liczniki dostarczone vs zdobyte, `replays`, `updates`, CPU, pamięć | `out` ≥ 0,2 ponad nazwaną ablację bez zdolności (bez własnych akcji informacyjnych lub ignorującą ich skutki) i kontrole z wiersza #25, przy `own_info_actions > 0` przed potrzebą; sama skuteczność nie wystarcza; kontrola przyczynowa musi obniżyć `out`/skuteczność o ≥ 0,2 albo odsetek akcji informacyjnych przed potrzebą o ≥ 0,2; koszt w [practical-limits.md](practical-limits.md); bogatsza geometria/akcje: **próg do zarejestrowania przed uruchomieniem** (planista proponuje, właściciel zatwierdza); < 0,2 nierozstrzygające | [#96](../experiments/screening-e5a.md), [#104](../experiments/screening-e5a2.md), [#111](../experiments/screening-e5a3.md), [#70](../experiments/screening-p5-uncertainty.md); dowód w zintegrowanym mieszkańcu **do uzyskania** (sekcja „Dowód samodzielnego zdobywania i komponowania wiedzy”) |
| dowód: komponowanie wiedzy | nowe zadanie (nie w praktyce), które łączy wcześniej poznane konsekwencje/umiejętności z własnych obserwacji; wynik na zamrożonym mieszkańcu bez nowych doświadczeń, doświadczenia do progu, węzły/CPU/pamięć; `delivered_exp` vs `own_exp`/`own_info_actions`, kroki planowane vs doświadczone, pamięć doświadczeń vs fragmentów, `updates`/`shared_updates` | ≥ 0,2 ponad tę samą wersję bez wcześniejszych składników przy tym samym budżecie/informacji i kontrole proste (płaski planer, `plan`/aktualne rozwiązanie, `greedy`, `random`, losowe fragmenty, skrypt, oznaczony sufit `oracle`); #22: ≥ 0,2 ponad `plan` na odłożonej wadze i kara za nieaktualne tabele ≥ 0,2 przy prawdziwej zmianie konsekwencji; nowa rodzina/kompozycja z interakcją: **próg do zarejestrowania przed uruchomieniem**; < 0,2 nierozstrzygające | [#107](../experiments/screening-successor-features.md), [#58](../experiments/screening-s3-composition.md), [#61](../experiments/screening-s5-dependencies.md), [#63](../experiments/screening-s6-transfer.md), [#77](../experiments/screening-u1-fragments.md), [#73](../experiments/screening-p3-hierarchy.md), [#64](../experiments/screening-s8-analogy.md), [#69](../experiments/screening-u2a-analogy.md), [#81](../experiments/screening-i0.md); dowód komponowania **do uzyskania** |
| [#18](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/18) Stream-X | uczenie online: końcowy wynik, stabilność między seedami, koszt na aktualizację, doświadczenia | pilot feedforward zamknięty negatywnie (0,264 vs 1,000, [#112](../experiments/screening-stream-x.md)); dalsza praca tylko po zapisaniu nowego pytania i progu; online GRU/POMDP wymaga osobnego testu z progiem (planista proponuje, właściciel zatwierdza) | [#112](../experiments/screening-stream-x.md); ewentualny następny test **do uzyskania** |
| [#20](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/20) przekonania | fałszywe zmiany, retencja wiedzy nadal aktualnej, czas i odsetek wykrycia zmiany, adopcja nowej reguły, powrót reguł, uogólnienie na niewidziane pary, koszt; znany konflikt miar z [#110](../experiments/screening-belief-currency.md): mniej fałszywych zmian niż `overwrite`, ale późniejsze wykrycie i remis z `window` | główną miarę/endpoint (jedną lub zestaw, które muszą spełnić próg) zapisuje się **przed uruchomieniem**; pozostałe miary raportuje się osobno, bez wyboru po wynikach; dla zapisanej głównej miary różnica ≥ 0,2 od najsilniejszej prostej kontroli (`overwrite`, `context`, `evidence`, `window`); równolegle raportować fałszywe zmiany, wykrycie i retencję; progi [practical-limits.md](practical-limits.md): strata wiedzy nadal aktualnej ≤ 0,1, powrót prostej reguły ≤ 8 doświadczeń; dla uogólnienia na niewidziane pary i rzadszej zmiany **próg do zarejestrowania przed uruchomieniem** (proponuje planista, zatwierdza właściciel) | [#110](../experiments/screening-belief-currency.md); nowy test poza sufitem **do uzyskania** |
| [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22) Successor Features | wynik na wagach odłożonych bez pasującej polityki bazowej, kara za nieaktualne tabele przy prawdziwej zmianie struktury konsekwencji, koszt rozwiązań i pamięci | ≥ 0,2 ponad obecny `plan` na odłożonej wadze (lub inny próg do zarejestrowania przed uruchomieniem, proponuje planista, zatwierdza właściciel); test zmiany struktury konsekwencji musi pokazać karę za nieaktualne tabele ≥ 0,2 albo linię uznaje się za nieudowodnioną; wyniki w suficie/podłodze nie liczą się | [#107](../experiments/screening-successor-features.md); test prawdziwej zmiany konsekwencji **do uzyskania** |
| [#23](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/23) selektywna konsolidacja | utrata i odzysk wiedzy starej po nowych doświadczeniach i interferencji, przy równym budżecie powtórek i pojemności >= 160 wpisów | strata wiedzy nadal aktualnej ≤ 0,1 lub odzysk ≥ 0,2 ponad `uniform`/`none` przy tym samym budżecie (≤ 32 powtórki na doświadczenie), z kontrolą scratch ≥ 0,8; jeśli odzysk nadal zerowy, następny test: większa interferencja lub realny proces zanikania, próg do zarejestrowania (proponuje planista, zatwierdza właściciel) | [#109](../experiments/screening-consolidation.md), [practical-limits.md](practical-limits.md); pojemność >= 160 **do uzyskania** |
| [#25](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/25) E5a | skuteczność, użycie bez prób (`out`), liczba i jakość akcji informacyjnych przed/po potrzebie, użyteczność i koszt informacji (tick/doświadczenia, CPU, pamięć, aktualizacje, powtórki), transfer na odłożoną geometrię | ≥ 0,2 ponad obecny `learner` i kontrole (`retry`, `cheap_automaton`, `random`) na skuteczności lub `out`; koszt raportowany osobno i nie przekracza budżetu z [practical-limits.md](practical-limits.md); dla bogatszej geometrii/akcji **próg do zarejestrowania przed uruchomieniem** (proponuje planista, zatwierdza właściciel) | [#111](../experiments/screening-e5a3.md); trudniejsza geometria/akcje **do uzyskania** |
| [#21](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/21) plastyczność | doświadczenia na nowe zadanie po długim życiu vs świeży agent, utrata wiedzy | linia wchodzi tylko, gdy pomiar dalszego uczenia pokaże stratę: **próg do zarejestrowania przed uruchomieniem** (proponuje planista, zatwierdza właściciel; kierunek: więcej doświadczeń na nowe zadanie po długim życiu niż świeży agent) lub ≥ 0,2 straty poniżej sufitu; w przeciwnym razie zostaje odłożona | [#99](../experiments/screening-i0r.md) (brak straty pod sufitem, nierozstrzygnięte); pomiar poniżej sufitu **do uzyskania** |
| obserwacja (#88; #89 osobno) | warunki z sekcji poniżej: dłuższe realne ślady, kalibracja, kontrola licznik/okno, jawny typ zdarzenia uczenia | dla twierdzeń obserwacyjnych spełnione warunki wartości badawczej z sekcji poniżej; eksport [#89](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/89) to osobny deliverable śledzony w issue, **nie blokuje M1.5 ani M2-0**; #91 pozostaje odłożone | [#108](../experiments/screening-obs005.md), [#98](../architecture/observation-contract.md), [#103](../experiments/screening-obs003.md), [#105](../experiments/screening-obs002.md); realne długie ślady i kalibracja **do uzyskania**; brakujący typ zdarzenia uczenia w kontrakcie v1 **do uzyskania** |

## Warunki wartości badawczej obserwowania mieszkańca

Obserwowanie mieszkańca ma wartość badawczą tylko, gdy wszystkie poniższe warunki są spełnione i zapisane
przed uruchomieniem; obserwacja bez pytania badawczego, na zadaniu w suficie/podłodze albo na samych
krótkich fixture jest tylko instrumentacją, nie wynikiem. Eksport do analizy zewnętrznej
([#89](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/89)) jest osobnym deliverable śledzonym w issue —
nie jest warunkiem wartości badawczej poniżej i nie blokuje M1.5 ani M2-0.

| Warunek | Co musi być spełnione | Dowód / stan |
|---|---|---|
| pytanie przed biegiem | zapisane: co nowego powie obserwacja, czego nie pokaże, silne kontrole, zakres trudności; bez powtarzania nasyconych przesiewów | R1/R2 [research-validity](../experiments/research-validity.md); dla każdego biegu **do uzyskania** |
| obserwowalne zachowanie | tylko zdarzenia mieszkańca (`view=resident`): obserwacje, predykcje/plany, akcje, wyniki, jawne zdarzenia uczenia jeśli kontrakt je definiuje (braki jako `unavailable`, nie domysł); prawda ewaluatora osobno (`view=evaluator`) i nigdy nie trafia do mieszkańca; brak danych to `unavailable`/luka, nie „bez zmian”; korelacja nie jest dowodem intencji ani przyczyny | [#98](../architecture/observation-contract.md), [#103](../experiments/screening-obs003.md), [#108](../experiments/screening-obs005.md); dłuższe realne ślady **do uzyskania**; brakujący jawny typ zdarzenia uczenia w kontrakcie v1 (`learning` to na razie nazwane przyszłe pole; [#103] pokazuje „Learning changes” jako `unavailable`) **do uzyskania** przez osobne zadanie/PR rozszerzające kontrakt z testem regresyjnym |
| ślad | wersjonowany kontrakt, rejestrator z jawnymi lukami i `complete`, restart z tożsamością, zapis/odtworzenie mieszkańca bez różnicy; surowe dane poza Git, manifest i mały tekst w repo | [#98](../architecture/observation-contract.md), [#105](../experiments/screening-obs002.md), [#103](../experiments/screening-obs003.md), [#94](../experiments/screening-save1.md); długie biegi **do uzyskania** |
| kontrola względem prostych bazowych | te same dowody, okna, próg i wytrwałość dla obserwatora i kontroli licznik/okno; silne proste kontrole: automat stanowy, jawna pamięć, reaktywna/podążanie wzdłuż ściany, przeszukiwanie z limitem, najlepszy z tą samą historią i losowy; różnica ≥ 0,2, sufit/podłoga = nierozstrzygające | [limit-experiments.md](limit-experiments.md), [#108](../experiments/screening-obs005.md); realne ślady **do uzyskania** |
| kalibracja | zgłaszane pewność/niepewność ma zmierzone pokrycie empiryczne (próg pokrycia do zarejestrowania przed uruchomieniem; proponuje planista, zatwierdza właściciel), osobno fałszywe alarmy, pominięte zmiany i opóźnienie wykrycia na scenariuszach syntetycznych (w tym szum, rzadkie zdarzenia, zmiany wielokategoriowe) i dłuższych realnych śladach `val` I0/E3 ze znaną zmianą | [#108](../experiments/screening-obs005.md) (0 fałszywych alarmów, 7/7 wykryć vs 6/7 kontroli, opóźnienie 19 ticków, realne fixture `unavailable`); kalibracja i dłuższe ślady **do uzyskania** |
| powtarzalność i rozkład | ≥ 10 seedów na `test` na odłożonych rodzinach albo identyczne powtórzenia deterministyczne; wiersze per seed, krzywe, porażki i timeouty; brak strojenia na `test`; koszt w budżecie ≤ 0,4 ms CPU średnio na tick i osobno pamięć | [acceptance.md](acceptance.md), [limit-experiments.md](limit-experiments.md), [practical-limits.md](practical-limits.md); dla obserwacji **do uzyskania** |

## Kryteria wejścia do M2-0 (nie zaakceptowane do rozpoczęcia; kryteria wejścia pozostają propozycją)

M2-0 **nie jest zaakceptowane do rozpoczęcia** (decyzja właściciela 2026-12-15); kryteria wejścia pozostają
propozycją. Samo formalne zakończenie M1 **nie wystarcza** do wejścia do M2-0. M2-0 to pierwszy świat
badawczy, który może być resetowany; teraz go nie budujemy. Wejście, gdy:

1. **M1 zakończone** wg [kryteriów akceptacji](acceptance.md): A1–A10, R1–R3, agenci 1–6 z zarejestrowanymi wynikami
   na E1–E4 (z jawnym „nie dotyczy”), koszt na Ryzenie, ADR LAB-010; eksport LAB-006 rozstrzygnięty.
2. **M1.5 zakończone** wg sekcji „Kryteria ukończenia M1.5 (mierzalne)” i „Warunki wartości badawczej
   obserwowania mieszkańca”: każda linia ma zapisaną decyzję, zintegrowany mieszkaniec spełnia progi,
   obserwacja ma wartość badawczą; wynik negatywny też zamyka linię.
3. **Przegląd architektury przez właściciela:** ADR architektury pierwszego mieszkańca — co zostaje, co odpada,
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
