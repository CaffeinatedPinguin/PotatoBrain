# Priorytety badań: przegląd backlogu pod kątem wartości informacyjnej

Stan 2026-12-07. Reguły: `AGENTS.md`, sekcja „Information value first”. To **propozycja** dla eksperymentów, które nie
są zarejestrowane; zarejestrowanych protokołów (H1–H3) i obowiązkowych kryteriów M1 nie zmienia.

## Kolejność

1. Pierwsza krzywa od sukcesu do porażki: pojemność na G-1 (GRU 64), od razu z pamięcią jawną w tym samym zakresie.
2. Retencja (duże skoki: 60, 500, 2000) i nadpisywanie.
3. LAB-008 od razu w trudnych wariantach; LAB-009 (koszt planowania, A10).
4. Reszta M1 i decyzja LAB-010; M1.5 tylko tam, gdzie zmierzono słabość.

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
| LAB-006 / EXP-003 | H3 jest już „nie dotyczy” (GRU 1,000 przy 60); pełna macierz to 60 treningów o znanym z góry werdykcie | **Decyzja właściciela.** A (zalecane): tylko opóźnienie 60, 5a i 5b, 10 seedów (20 treningów), co spełnia kryterium LAB-006. B: odłożyć do wspólnej oceny LAB-010. |
| LAB-008 (E4) | Dwie reguły z czystą nagrodą GRU z pamięcią stanu prawdopodobnie opanuje od razu | Zacząć od 8 reguł, nagrody błędnej z pewnym prawdopodobieństwem i reguł zależnych od kontekstu; kontrola „zostań po nagrodzie, zmień po porażce”. Dwie reguły tylko jako test poprawności. |
| LAB-009 | Przeszukiwanie rozwiązuje małe mapy zawsze | Mierzyć koszt (A10) i skuteczność przy limicie węzłów na dużych mapach; bez wieloseedowych macierzy dla agentów deterministycznych. |
| LAB-010 | Pełna drabina na E1–E4 powtórzyłaby wyniki w suficie | Komórki E1 bierzemy z EXP-001–003 bez powtórek; nowe 10-seedowe testy tylko tam, gdzie walidacja pokazała różnice; reszta z jawnym „nie dotyczy: sufit”. |

## M1.5 (#32)

Pilot startuje dopiero, gdy istnieje zamrożony szczebel, na którym punkt odniesienia zawodzi.

| Priorytet | Issues | Powód |
|---|---|---|
| najpierw | #19, #20 (pamięć) | po krzywej pojemności i interferencji mają gdzie pokazać różnicę |
| potem | #18 (uczenie online), #21 (plastyczność) | najbliżej mieszkańca żyjącego bez resetu; po LAB-008 |
| odłożyć | #22–#27, #30, #31 | wrócić, gdy zmierzona słabość wskaże konkretny mechanizm |

Test stabilności numerycznej pozostaje propozycją po powyższych.
