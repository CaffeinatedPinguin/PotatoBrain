# Wymagania, decyzje, hipotezy, fakty

Interpretacja [wizji](vision.md). Cztery klasy są rozdzielne: **W** to wymaganie właściciela,
**D** to decyzja architektoniczna (obowiązuje według statusu ADR), **H** to hipoteza do zbadania,
**F** to fakt z dowodem. Hipoteza staje się faktem tylko przez wpis w
[rejestrze eksperymentów](../experiments/registry.md) albo pomiar na urządzeniu.

## Wymagania właściciela

| ID | Wymaganie | Wizja |
|---|---|---|
| W1 | Długotrwała, autonomiczna symulacja; możliwości są dane, sposoby użycia nie są narzucane | §1 |
| W2 | Platforma docelowa: CPU-only Dell Wyse 5070; cała symulacja średnio 30–40 % CPU, maksymalnie 50 %; praca 24/7 | §2 |
| W3 | Brak GPU i zewnętrznych usług AI w czasie życia świata; trening offline dozwolony | §2 |
| W4 | Lokalne obserwacje, stożek widzenia, zasłanianie; rozróżnienie puste / nieznane / zapamiętane | §3 |
| W5 | Dotyk i pasywna elektrorecepcja, bez węchu i bez ujawniania ukrytych informacji | §3 |
| W6 | Brak zawodów, przepisów, drzew technologicznych i zaprogramowanych zachowań społecznych | §3, §6 |
| W7 | Modularna architektura poznawcza, niezależna od konkretnego modelu AI | §4 |
| W8 | Osobno pamięć robocza, przestrzenna, epizodyczna, semantyczna, proceduralna i prospektywna; indywidualna, z przekonaniami, które mogą być błędne; obserwacje, wspomnienia, przewidywania i hipotezy rozróżnione; brak globalnej pamięci i gotowych cech osobowości | §5 |
| W9 | Symulacja nie czeka na inferencję; planowanie można przerwać, wznowić i odrzucić, ma ograniczony budżet i sprawiedliwy harmonogram; sen ma niższy priorytet, a jego eksperymenty nie widzą stanu świata ani ukrytych praw | §7, §8 |
| W10 | Brak nagród za eksplorację, wynalazki, handel, współpracę i kulturę | §9 |
| W11 | Nowa epoka nie resetuje pamięci ani umiejętności; wersjonowanie i migracje | §11 |
| W12 | Od początku osobno genotyp, fenotyp, stan fizjologiczny i poznawczy | §12 |
| W13 | Mieszkańcy nie uruchamiają dowolnego kodu; umiejętności przez bezpieczny interpreter | §13 |
| W14 | Awaria UI lub analityki nie zatrzymuje symulacji; bez zmyślonych monologów | §14 |
| W15 | Najpierw laboratorium inteligencji; rozdzielne seedy treningu, walidacji i testu | §16 |
| W16 | Bez push i merge bez zgody właściciela | §17 |
| W17 | Naśladowanie, sygnały bez narzuconego znaczenia, umiejętności wieloetapowe, trwałe oznaczenia, przekazywanie i utrata wiedzy, odizolowane populacje | §13 |
| W18 | Obserwator: podgląd na żywo, biografie, kronika, decyzje i użyte wspomnienia, sny, muzeum odkryć, odtwarzanie, kopie świata | §14 |
| W19 | Dopuszczone heurystyki poznawcze: nawigacja, motoryka, analogia, dekompozycja, kompozycja działań, priorytetyzacja, przywoływanie doświadczeń, odrzucanie niemożliwego | §6 |
| W20 | Cały M1 (trening, inferencja, testy, benchmarki) działa lokalnie na Ryzen 3700X; nic na Wyse i bez wymogu dostępu do niego; walidacja Wyse to osobny, późniejszy etap | właściciel, 2026-12-07 |
| W21 | Limit 50 % CPU dotyczy docelowej symulacji, nie eksperymentów treningowych | właściciel, 2026-12-07 |

## Decyzje

Lista i statusy: [rekordy decyzji](../decisions/README.md). Projekt powstaje od zera: bez kodu i decyzji
PotatoBrain ([ADR 0003](../decisions/0003-start-from-scratch.md)).

## Hipotezy

| ID | Hipoteza | Jak sprawdzić |
|---|---|---|
| H1 | GRU 64 uczona nadzorowanie utrzymuje wskazówkę przez 20 i 60 ticków | EXP-001 |
| H2 | W nowym labie ta sama GRU 64 nauczona nadzorowanie utrzymuje wskazówkę, a z samym RL od zera nie | EXP-002 (po EXP-001) |
| H3 | Jawna pamięć daje zysk, którego sama GRU nie daje: (a) przy automatycznym zapisie, (b) gdy agent sam uczy się, co zapisać | EXP-003 |
| H4 | 20 mieszkańców przy 10–20 tickach/s mieści się w budżecie CPU | benchmark na Wyse po M1; w M1 niezweryfikowana |
| H5 | Modele do 1 mln parametrów wystarczą; duży model nie jest potrzebny (GRU 64 ma ich dużo mniej niż 100 tys.) | większy szczebel dopiero, gdy GRU 64 zawiedzie |
| H6 | Homeostaza bez innych nagród nie prowadzi do całkowitej stagnacji | dopiero w świecie, nie w M1 |
| H7 | Destylacja jest potrzebna | tylko gdy GRU bez niej nie przechodzi zadań |

Budżet wynikający z H4, przy założeniu 4 rdzeni (do potwierdzenia): twardy limit 2 rdzenie,
średnio 1,2–1,6 rdzenia. Na jednego z 20 mieszkańców daje to średnio 6–8 ms CPU na tick przy
10 tickach/s i 3–4 ms przy 20. W tym mieszczą się też świat, uczenie, planowanie i sen.

## Fakty

| ID | Fakt | Dowód | Ograniczenie |
|---|---|---|---|
| F1 | Maszyna deweloperska: Ryzen 7 3700X, 16 wątków, 64 GB RAM i GTX 1660 Super 6 GB (od właściciela), kontener widzi ok. 31 GiB w WSL2, AVX2 i FMA | [LAB-002](../results/lab-002-ryzen.md) | widok z kontenera |
| F2 | GRU 64, 1 wątek: NumPy 29 µs (1 agent), 61 µs (wsad 20); PyTorch 70 i 100 µs; wyniki zgodne do 1e-4 | [LAB-002](../results/lab-002-ryzen.md) | tylko inferencja, tylko Ryzen |
| F3 | Trening E1, 1 wątek, 6 wejść: NumPy 210, PyTorch 133 aktualizacji/s; cel 0,99 na `val` przy opóźnieniu 20 po 350–600 aktualizacjach | [LAB-003](../results/lab-003-training.md) | próba na 3 seedach, tylko Ryzen |

Liczby z §15 wizji to relacja właściciela o poprzednim projekcie: motywują hipotezy, ale nie są
punktem odniesienia.

## Założenia sprzętowe i zewnętrzne (sprawdzone 2026-12-07, tylko w sieci)

Sprawdzenie na Wyse jest odłożone poza M1. Pomiary z Ryzena nie są dowodem dla Wyse.

| Założenie | Stan |
|---|---|
| J5005 ma SSE4.2 i nie ma AVX | źródła wskazują na tak, ale są niespójne; potwierdzić `lscpu` na urządzeniu |
| Konkretny Wyse ma J5005 | niepotwierdzone (model bywa z innym procesorem); `lscpu`, `free -h` |
| NumPy / PyTorch działają na tym CPU | niepotwierdzone; import i mikrobenchmark na urządzeniu |
| Laya INT8 nadaje się do użycia | publiczne opisy mówią o ok. 400 mln parametrów i ok. 80–200 ms na decyzję na szybszych CPU, i o zmianach decyzji po kwantyzacji; na J5005 niezmierzone |
| Eon jako inspiracja | publiczny opis: sieci NEAT od losowych, rdzeń Rust; kod nieprzeglądany |

Źródła: [laya-cpp](https://github.com/samiul000/laya-cpp),
[laya](https://github.com/NandhaKishorM/laya),
[WikiChip Goldmont Plus](https://en.wikichip.org/wiki/intel/microarchitectures/goldmont_plus).
