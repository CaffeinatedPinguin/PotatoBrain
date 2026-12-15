# Propozycja domknięcia M1 (do decyzji właściciela)

Data: 2026-12-15. Status: **propozycja**, bez uruchamiania eksperymentów i bez nowych bloków `test`.
Dotyczy LAB-010 (issue #13), przeglądu zasadności (issue #34) i ustaleń z issue #41: M1 tylko na
Ryzenie, nowe wyniki z przesiewów `val` (nie `test`), bez wybierania architektury z nasyconych zadań.
Decyzja właściciela z 2026-12-15: M2-0 nie jest zaakceptowane do rozpoczęcia, a następny etap to
M1.5 (zintegrowana inteligencja w laboratorium). ADR „co dalej”:
[0009](../decisions/0009-after-m1.md).

## Wniosek

Zgodnie z decyzją właściciela M1 formalnie zamykamy po spełnieniu kryteriów akceptacji z
`docs/specs/acceptance.md` i udokumentowaniu rzeczywistych N/A oraz odroczeń (poniższa tabela i ADR
0009); zamknięcie M1 **nie kończy badań laboratoryjnych**. M2-0 nie jest jeszcze zaakceptowane do
rozpoczęcia: następnym etapem jest M1.5 — rozwój zintegrowanej inteligencji w laboratorium, z celem
mieszkańca, którego obserwowanie ma rzeczywistą wartość badawczą, bez powtarzania nasyconych
eksperymentów i bez budowania jeszcze właściwego świata.

M1 domykamy bez powtarzania nasyconych komórek. Z 25 komórek uczonych drabiny (5 poziomów × 5 zadań:
E1, E2, E3a, E3b, E4) cztery komórki E1 są już zrobione (EXP-001–003), a spośród pozostałych
**21 otwartych** proponujemy uruchomić tylko dwa przesiewy `val` na E3a (poziom 3, potem 4), resztę
uznać za uzasadnione N/A albo odroczyć. Uwaga do liczenia: spec podaje „20 komórek”, ale według
`docs/specs/intelligence-lab.md` E3a i E3b to osobne środowiska, więc na E2–E4 jest 4 × 5 = 20
komórek, plus poziom 6 na E1 daje 21 otwartych (4 zrobione + 21 = 25 w tabeli).

## Tabela komórek drabiny × zadań

Status: `zrobione` / `do uruchomienia` / `uzasadnione N/A`. Rekomendacja: `uruchomić` / `N/A` /
`odroczyć`. Dowód to plik wyniku w tym drzewie albo `brak`.

| Poziom | Zadanie | Status | Rekomendacja | Dowód | Uzasadnienie wartości informacji |
|---|---|---|---|---|---|
| 3 | E1 | zrobione | N/A (nie powtarzać) | `docs/results/lab-004-supervised-memory.md` | H1 potwierdzona: mediana 1,000 przy 5/20/60; sufit nie porównuje architektur. |
| 4 | E1 | zrobione | N/A (nie powtarzać) | `docs/results/lab-005-rl-exp002.md` | H2 odrzucona: RL ma 1,000 przy 5/20/60; sufit, wynik znany. |
| 5a | E1 | zrobione | N/A (nie powtarzać) | `docs/experiments/EXP-003-explicit-memory.md` | 10/10 seedów ma 1,000; H3 jest N/A przez sufit GRU. |
| 5b | E1 | zrobione | N/A (nie powtarzać) | `docs/experiments/EXP-003-explicit-memory.md` | Mediana 1,000, 9/10 seedów; seed 100 ma 0,629 i nie przechodzi eksportu; LAB-006 zamknięte. |
| 6 | E1 | uzasadnione N/A | N/A | `brak` | E1 nie ma planowania ani mapy; pamięć pokrywają poziomy 2 i 5a/5b, bieg powtórzyłby sufit. |
| 3 | E2 | uzasadnione N/A | N/A | `brak` | Brak wyniku szczebla 3; cytowany pilot E2 (`docs/results/lab-005-rl-pilot.md`) to dowód kontrolny: szybkie dojście do progu i kontrole 1,0/losowy ok. 0,25, więc nadzór nie doda rozdzielenia. |
| 4 | E2 | uzasadnione N/A | N/A | `docs/results/lab-005-rl-pilot.md`; `docs/results/lab-005-e2b-pilot.md` | RL dochodzi do 0,95 w 50–150 aktualizacjach; E2b nadal nie rozdziela przypisania od opóźnienia. |
| 5a | E2 | uzasadnione N/A | N/A | `brak` | E2 nie ma wskazówki ani potrzeby pamięci; stała reguła zapisu nie ma czego izolować. |
| 5b | E2 | uzasadnione N/A | N/A | `brak` | E2 nie wymaga pamięci; wyuczony zapis nie odpowiada na pytanie o credit assignment. |
| 6 | E2 | uzasadnione N/A | N/A | `brak` | E2 nie ma planowania ani pamięci; E2b też nie rozdziela przypisania zasługi. |
| 3 | E3a | do uruchomienia | uruchomić (przesiew `val`, 3 seedy) | `brak` | Kontrole EXP-005 (`docs/results/lab-007-grid-controls.md`) dają referencję 1,000 i kontrolę bez mapy 0,306/0,035/0,000; brak uczonego GRU — to jedyny nie-nasycony test pamięci przestrzennej. |
| 4 | E3a | do uruchomienia | uruchomić po wyniku poziomu 3 (`val`, 3 seedy) | `brak` | Następny szczebel po zapisanym wyniku 3 na tym samym zadaniu; odpowie, czy uczenie wag daje przewagę nad zamrożonym stanem. |
| 5a | E3a | uzasadnione N/A | N/A | `brak` | E3a nie ma flagi wskazówki; 5a z daną regułą zapisu czyta pamięć wskazówki, nie buduje mapy przestrzennej. |
| 5b | E3a | uzasadnione N/A | odroczyć (M1.5) | `brak` | Wyuczony zapis do mapy wymaga nowego mechanizmu pamięci poza M1; najpierw drabina G-1 pokaże, czy pamięć jawna bije GRU. |
| 6 | E3a | uzasadnione N/A | N/A | `brak` | Brak wyniku w tym drzewie; E3 jest nasycone dla referencji skryptowej 1,000 (`docs/results/lab-007-grid-controls.md`), a LAB-009 to unmerged PR #102, not yet repository results; nie powtarzać. |
| 3 | E3b | uzasadnione N/A | N/A | `brak` | E3b izoluje planowanie bez pamięci; GRU bez zdefiniowanego wejścia siatki i bez planera nie odpowiada na to pytanie (`docs/specs/limit-experiments.md`). |
| 4 | E3b | uzasadnione N/A | N/A | `brak` | RL GRU bez planera nie testuje planowania; referencja skryptowa ma 1,000, a kontrole 0,067/0,024/0,009 (`docs/results/lab-007-grid-controls.md`). |
| 5a | E3b | uzasadnione N/A | N/A | `brak` | Planowanie nie należy do 5a/5b (`docs/specs/limit-experiments.md`); w zadaniu nie ma pamięci do zapisania. |
| 5b | E3b | uzasadnione N/A | N/A | `brak` | Pamięć wskazówki nie jest planerem; E3b nie ma czego pamiętać, a E3 jest nasycone. |
| 6 | E3b | uzasadnione N/A | N/A | `brak` | Brak wyniku w tym drzewie; E3 jest nasycone dla referencji skryptowej 1,000 i kontroli bliskich zeru (`docs/results/lab-007-grid-controls.md`), a LAB-009 to unmerged PR #102, not yet repository results; nie wybiera architektury. |
| 3 | E4 | uzasadnione N/A | N/A | `brak` | Brak wyniku uczonego GRU na E4 (`docs/experiments/screening-lab008.md`); 0,1691 (`docs/results/lab-008/e4-val-manifest.txt`) i 0,5986 (`docs/experiments/screening-lab008.md`) to dwa różne protokoły skryptowego zatrzasku (latch), nie szczebel 3. |
| 4 | E4 | uzasadnione N/A | odroczyć (po decyzji o trudniejszym E4) | `brak` | Brak wyniku uczonego GRU na E4; proste skryptowe/action-value arms learning/reference/from_scratch mają 0,9932/0,9954/0,9956 na `val`, różnice <0,01 są nierozstrzygające (`docs/experiments/screening-lab008.md`); GRU czeka na wariant z kontekstem lub zawodną nagrodą (`docs/experiments/e4-environment.md`). |
| 5a | E4 | uzasadnione N/A | N/A | `brak` | Obserwacja E4 jest stała `(0,)`; nie ma treści wskazówki do zapisania stałą regułą. |
| 5b | E4 | uzasadnione N/A | odroczyć (po trudniejszym E4) | `brak` | Adaptacja z pamięcią ma sens, ale obecne E4 jest nasycone prostymi kontrolami i ma odroczone decyzje projektowe. |
| 6 | E4 | uzasadnione N/A | N/A | `brak` | E4 nie ma planowania ani mapy; planer nie ma roli przy stałej obserwacji. |

Poza tabelą: E5a i E5a2 to przesiewy `val` (nie citable) — E5a (`docs/experiments/screening-e5a.md`)
daje out 0,970 vs 0,460 dla pamięci właściwości, a E5a2
(`docs/experiments/screening-e5a2.md`, `docs/results/e5a2-val-manifest.txt`) daje learner 0,550
vs learner_reset 0,480 (różnica <0,2, nierozstrzygająca) i skrypt 0,650 — bez wykazanego zysku
samodzielnego zbierania doświadczenia. LAB-009 (koszt A10, nasycenie E3) jest unmerged PR #102,
not yet repository results, a I0-R (realna utrata wiedzy) to unmerged PR #99, not yet repository
results; nie są to rozstrzygające dowody repozytorium.

## Co to znaczy dla domknięcia M1

M1 zamykamy formalnie po spełnieniu kryteriów akceptacji oraz udokumentowaniu rzeczywistych N/A i
odroczeń; to zamknięcie nie kończy badań laboratoryjnych. Poniższe punkty opisują rozstrzygnięcia
komórek i nie są zgodą na rozpoczęcie M2-0.

1. E1 zamyka się bez powtórek na podstawie EXP-001–003 (poziomy 3, 4, 5a, 5b) i jawnego N/A dla
   poziomu 6 (brak planowania w E1).
2. E2 zamyka się jako N/A: piloty `val` pokazują sufit RL i to, że E2/E2b nie rozdzielają
   przypisania zasługi od opóźnienia; pełna macierz powtórzyłaby znany wynik.
3. E3a: proponujemy jeden tani przesiew `val` (3 seedy modelu) dla poziomu 3, a po jego zapisanym
   wyniku poziomu 4; bez bloku `test`. Jeśli wyniki będą w suficie albo różnice <0,2, zamykamy
   komórki jako N/A „sufit” i nie rozszerzamy macierzy.
4. E3b zamyka się jako N/A dla poziomów 3–5 (brak planera, E3 nasycone) i N/A dla poziomu 6:
   wynik LAB-009 jest tylko w unmerged PR #102, not yet repository results, a E3 nie wybiera
   architektury; nie powtarzamy.
5. E4 zamyka się teraz jako N/A dla poziomów 3, 5a i 6; poziomy 4 i 5b odkładamy, bo obecny E4
   jest nasycony prostymi skryptowymi kontrolami, a wyniki uczonego GRU na E4 brakują
   (`docs/experiments/screening-lab008.md`); decyzje projektowe (reguły zależne od kontekstu,
   zawodna nagroda) należą do właściciela (`docs/experiments/e4-environment.md`).
6. Koszt A9 na Ryzenie jest w `docs/results/lab-004-supervised-memory.md` i
   `docs/results/lab-007-grid-controls.md`; A10 (LAB-009) jest tylko w unmerged PR #102, not yet
   repository results i wymaga włączenia manifestu, bez ponownego uruchamiania.

## Następny etap: M1.5 (zakres do akceptacji)

M2-0 nie jest zaakceptowane do rozpoczęcia i nie jest następnym krokiem; nie budujemy jeszcze
właściwego świata. Następny etap to M1.5: rozwój zintegrowanej inteligencji w laboratorium, tak aby
obserwowanie mieszkańca miało rzeczywistą wartość badawczą. M1.5 nie powtarza nasyconych
eksperymentów; adaptowane metody rozwinięte w literaturze (oryginalne publikacje i kod referencyjny,
bez wdrażania całych frameworków) porównujemy z naszymi aktualnymi rozwiązaniami. Zakres do
akceptacji właściciela:

- **Linie badań:** #18 Stream-X (najpierw mały pilot uczenia online), #20 wnioskowanie o ukrytych
  przyczynach, wiarygodność i aktualność przekonań, #23 selektywna konsolidacja zamiast prostego
  powtarzania, #22 Successor Features i transfer między potrzebami, #25 E5a (mniej dostarczonych
  strategii, samodzielne zdobywanie wiedzy), #21 mechanizmy zachowania plastyczności tylko jeśli
  pomiary to uzasadnią.
- **Obserwacja:** kontynuować #88; zamiast własnego AI Scientist w #89 przygotować eksport raportów
  badawczych, metryk, dowodów i fragmentów historii do analizy przez człowieka lub zewnętrzne AI;
  #91 pozostaje odłożone (bez lokalnego LLM, integracji API i autonomicznego wykonywania
  eksperymentów).
- **Nienaruszone:** istniejące kryteria naukowe, tabela komórek, dowody oraz rekomendacje N/A i
  odroczeń z tego dokumentu i ADR 0009.

## Research validity (przed)

| # | Odpowiedź |
|---|---|
| 0 | Wartość: zamyka M1 bez płacenia za pełną macierz o znanym suficie i wskazuje zakres M1.5 zamiast powtarzania nasyconych badań; koszt to tylko dokument, bez nowych treningów. |
| 1 | Wnosi tylko mapowanie komórek, rekomendacje i propozycję zakresu M1.5; nie jest wynikiem empirycznym, rankingiem architektur ani dowodem dla `test` i nie akceptuje M2-0. |
| 2 | Brak przecieku: żadnych nowych biegów; cytujemy istniejące wyniki i odrzucamy architekturę wybieraną na nasyconych zabawkach; przyszłe biegi muszą zachować interfejs tylko-obserwacyjny. |
| 3 | Kontrole są w źródłach (losowy, skryptowy, zamrożony, ściana, jawna pamięć); N/A sufitu jest jawne, nie udaje wyniku negatywnego. |
| 4 | Sufit E1/E2/E4 i słabe kontrole E3 są nazwane; różnice <0,2 są nierozstrzygające; nowy przesiew tylko tam, gdzie brak wyniku uczonego szczebla. |
| 5 | Przegląd rozdziela wyniki oficjalne od przesiewów `val` i braków; przyszłe porównania muszą mieć te same obserwacje, seedy, budżety i osobno raportowany koszt. |
| 6 | Istniejące wyniki dotyczą tylko tych rodzin zadań i nowych seedów; propozycja nie rozciąga ich na nowe rodziny ani na Wyse. |
| 7 | Cytujemy per-seed/mediany tylko tam, gdzie są w plikach; braki i niepewności są w tabeli jako `brak`/odroczenie; nie ma wymyślonych liczb. |
| 8 | Brak mieszkańca ciągłego w M1; M1.5 utrzymuje budżet 0,4 ms CPU/tick na Ryzenie i osobne liczenie doświadczeń, powtórek i aktualizacji (`docs/specs/practical-limits.md`), a M2-0 pozostaje niezaakceptowane. |
| 9 | Najmniejszy test: przesiew E3a poziom 3, potem 4; jeśli nierozstrzygający, stop i N/A zamiast większej macierzy. |

## Research validity (po)

| # | Odpowiedź |
|---|---|
| 0 | Nadal brak nowego wyniku; wartością jest decyzja o zakresie M1 i M1.5; dalszy wysiłek tylko po akceptacji właściciela, więc nie marnujemy obliczeń na sufit. |
| 1 | Dokument wspiera wyłącznie „tak wygląda domknięcie M1 i proponowany zakres M1.5”; nie wspiera wniosków o architekturze, inteligencji ani `test` i nie akceptuje M2-0. |
| 2 | Brak nowych danych i przecieków; każda ścieżka w tabeli istnieje w tym drzewie, a wyniki spoza drzewa (unmerged PR) są jawnie oznaczone jako niebędące wynikami repozytorium. |
| 3 | Kontrole pozostają tymi z istniejących wpisów; nie tworzymy wyników zastępczych dla komórek N/A. |
| 4 | Wszystkie nasycenia i słabe kontrole są opisane; nie zamieniamy nierozstrzygającego wyniku na negatywny ani na wybór architektury. |
| 5 | Tabela jawnie rozdziela `zrobione`, brak dowodu i odroczenie; koszt na Ryzenie i warunki fair comparison są wskazane w źródłach. |
| 6 | Brak nowych roszczeń o generalizacji; E5a (#25) i M1.5 pozostają propozycją dla nowych rodzin zadań. |
| 7 | Liczby pochodzą z istniejących plików; niepewności z przesiewów (3 seedy `val`) są oznaczone jako przesiew, nie potwierdzenie. |
| 8 | M1 nie ma ciągłego mieszkańca; M1.5 przenosi budżet CPU, pamięć, retencję i rozdzielne liczenie doświadczeń do zintegrowanego mieszkańca w laboratorium, a M2-0 wymaga osobnej akceptacji później. |
| 9 | Następny krok: decyzja właściciela o tabeli, zakresie M1.5 i ADR 0009; potem (jeśli zgoda) E3a poziom 3/4 na `val` w ramach M1.5, bez startu M2-0. |
