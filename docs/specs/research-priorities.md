# Priorytety badań: przegląd backlogu pod kątem wartości informacyjnej

Stan 2026-12-07. Reguły: `AGENTS.md`, sekcja „Information value first”. To **propozycja** dla eksperymentów, które nie
są zarejestrowane; zarejestrowanych protokołów (H1–H3) i obowiązkowych kryteriów M1 nie zmienia.

## Kolejność

1. Pierwsza krzywa od sukcesu do porażki: pojemność na G-1 (GRU 64), od razu z pamięcią jawną w tym samym zakresie.
2. Retencja (duże skoki: 60, 500, 2000) i nadpisywanie.
3. **Przyspieszanie nabywania złożonych umiejętności** ([opis](skill-acquisition.md)); właściciel 2026-12-08:
   przed rozpoczęciem właściwego świata. LAB-008 od razu w trudnych wariantach; LAB-009 (koszt planowania, A10).
4. Reszta M1 i decyzja LAB-010; M1.5 tam, gdzie jest zmierzony powód (skuteczność, koszt, szybkość, generalizacja, ciągłość).

## G-1 – G-4

| Zadanie | Propozycja |
|---|---|
| G-1 | Wystarcza obecny zakres (pary, opóźnienie, nadpisanie). Szum i drugie zadanie w przerwie dopiero, gdy te osie nie rozdzielą architektur. |
| G-2 | Rozmiary 32/128/256 tylko na odcinku, na którym 64 spada. |
| G-3 | Najpierw minimum: trener, manifesty, krzywa. Automatyka reguł stopu i raportów później. |
| G-4 | Pierwsze przejście skokami co ×4 (pary 1, 4, 16, 32), potem punkty pomiędzy. Test (10 seedów) tylko na 3–4 szczeblach rozdzielających. |

Jeśli GRU 64 rozwiąże 32 pary (wszystkie klucze), drabinę przedłużamy większym alfabetem kluczy albo przechodzimy do
trudności jakościowej: pytanie relacyjne, kolejność, kilka pytań.

## M1

| Zadanie | Problem z wartością | Propozycja |
|---|---|---|
| LAB-006 / EXP-003 | H3 jest już „nie dotyczy” (GRU 1,000 przy 60); pełna macierz to 60 treningów o znanym z góry werdykcie | **Decyzja właściciela (2026-12-07): wariant A** — tylko opóźnienie 60, 5a i 5b, 10 seedów (20 treningów), bez zmiany H3, o ile pełna macierz nie była wcześniej zarejestrowana. |
| LAB-008 (E4) | Dwie reguły z czystą nagrodą GRU z pamięcią stanu prawdopodobnie opanuje od razu | Trudne od początku, ale **po jednym czynniku naraz**: osobno liczba reguł (2 → 8), osobno zawodna nagroda, osobno reguły zależne od kontekstu; łączenie dopiero po zmierzeniu każdego. Kontrola „zostań po nagrodzie, zmień po porażce”. |
| LAB-009 | Przeszukiwanie rozwiązuje małe mapy zawsze | Mierzyć koszt (A10) i skuteczność przy limicie węzłów na dużych mapach; bez wieloseedowych macierzy dla agentów deterministycznych. |
| LAB-010 | Pełna drabina na E1–E4 powtórzyłaby wyniki w suficie | Komórki E1 bierzemy z EXP-001–003 bez powtórek; nowe 10-seedowe testy tylko tam, gdzie walidacja pokazała różnice; reszta z jawnym „nie dotyczy: sufit”. |

## M1.5 (#32)

Pilot potrzebuje zmierzonego powodu na zamrożonym szczeblu. Powodem może być porażka punktu odniesienia, ale także
jego koszt, szybkość uczenia, generalizacja albo ograniczenia uczenia ciągłego.

| Priorytet | Issues | Powód |
|---|---|---|
| najpierw | #19, #20 (pamięć) | po krzywej pojemności i interferencji mają gdzie pokazać różnicę |
| potem, **przed światem** | #25, #22, #24, #30, #23 (kolejność S0–S6 w [opisie](skill-acquisition.md)) | czy ogólne mechanizmy skracają naukę złożonych umiejętności |
| potem | #18 (uczenie online), #21 (plastyczność) | najbliżej mieszkańca żyjącego bez resetu; po LAB-008 |
| odłożyć | #26, #27, #31 | wrócić, gdy któryś z powyższych powodów wskaże konkretny mechanizm |

Test stabilności numerycznej pozostaje propozycją po powyższych.

## Planowanie (decyzja właściciela 2026-12-13)

Planowanie to jeden z podstawowych mechanizmów inteligencji mieszkańców i ma wysoki priorytet. **0,4 ms na tick to
średni budżet CPU, nie limit jednego rozumowania** ([ograniczenia](practical-limits.md)): myślenie może trwać wiele
ticków, równolegle z działaniem. Dostarczamy ogólne mechanizmy, nie gotowe rozwiązania; mieszkaniec sam odkrywa ich
zastosowania.

| Krok | Pytanie | Porównanie |
|---|---|---|
| P1 | Czy myślenie rozłożone na wiele ticków działa? | wznawialne przeszukiwanie w trakcie działania vs limit na jedną decyzję, przy tej samej średniej |
| P2 | Kiedy opłaca się planować wstecz? | w przód vs od celu, na tych samych poznanych regułach, w większym świecie z dystraktorami |
| P3 | Czy hierarchia daje coś na długim horyzoncie? | podcele i makra odkryte z własnych planów vs płaskie i wsteczne |
| P4 | Czego uczy nieudana próba? | poprawianie reguł i pamięć ślepych dróg vs ich brak |
| P5 | Jak planować przy niepewności? | plan warunkowy i alternatywny vs samo przeplanowanie; akcje zbierające informację |
| P6 | Cele długoterminowe z terminami i zasobami | dopiero w świecie, który je ma |

Po jednym nowym mechanizmie naraz. Trudność taka, żeby prostszy wariant zawodził, z kontrolą idealnych reguł, która
oddziela błąd uczenia od błędu planowania. Bez powtarzania nasyconych komórek i bez infrastruktury ponad większy świat.
