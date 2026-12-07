# Sprzeczności, ryzyka i decyzje właściciela

## Napięcia w wymaganiach

| # | Napięcie | Propozycja |
|---|---|---|
| S1 | Brak nagród za eksplorację (W10) a ryzyko stagnacji | mierzyć stagnację; powód do nowości ma dawać świat, nie nagroda |
| S2 | „Zamrożona GRU 64” wymaga źródła wag, a nie było decyzji o destylacji (§10) | w labie: pretrening nadzorowany z danych agenta skryptowego na seedach treningowych; to nie jest destylacja z dużego modelu |
| S3 | Wrodzone zdolności a brak gotowej wiedzy o świecie | pretrening tylko na zadaniach i układach innych niż świat życia |
| S4 | Asynchroniczne myślenie (W9) a powtarzalność i odtwarzanie historii | wynik planera wchodzi do świata jako zapisane zdarzenie z numerem ticka; powtórka czyta zapis, nie liczy od nowa |
| S5 | „Pokaż wykorzystane wspomnienia” (§14) a nieprzejrzysty stan GRU | pokazywać tylko jawnie odczytane wpisy pamięci; o stanie GRU nic nie twierdzić |
| S6 | Epoki bez resetu a sieć o stałym wejściu | wersjonowany schemat obserwacji i akcji oraz test regresji przy każdej migracji |
| S7 | Wspólne modele a indywidualność (W8) | wspólne wagi dozwolone, stan i pamięć zawsze osobne; test izolacji między agentami |
| S8 | Heurystyczny planer jako baseline a zakaz narzucania strategii | planer skryptowy jest linijką w labie; w świecie dopuszczone są heurystyki z §6, w tym analogia, dekompozycja i kompozycja działań; bez heurystyk społecznych, technologicznych i strategii życia |
| S9 | Duży model decyzyjny (Laya) a budżet CPU i kierunek małych modeli | nie w M1; najpierw sam benchmark kompatybilności, gdy drabina pokaże lukę |

## Ryzyka

| Ryzyko | Skutek | Ograniczenie |
|---|---|---|
| Zadanie da się rozwiązać bez badanej zdolności | fałszywy wniosek | kontrola: agent bez tej zdolności ma wynik losowy |
| Strojenie na seedach testowych | zawyżone wyniki | test tylko z wpisem w rejestrze; użyty do strojenia blok jest wycofany |
| Mało powtórzeń | szum brany za efekt | przesiew tylko do wyboru kandydatów; wniosek wymaga co najmniej 10 seedów i przedziału 95 % |
| Pamięć i planowanie wzięte za całą inteligencję | zły wybór architektury | po M1 test kreatywnego użycia nieznanego przedmiotu |
| Porażka RL przypisana architekturze | odrzucenie dobrego modelu | najpierw test nadzorowany |
| Efekt sufitu | nie widać różnic | siatka trudności aż do porażki najlepszego agenta |
| Reward hacking, zapominanie | pozorny postęp | metryki zadania niezależne od nagrody; protokół retencji |
| Wyniki z Ryzena nie przenoszą się na Wyse | przekroczony budżet | koszt mierzony na urządzeniu przed decyzją o populacji |
| Lab rośnie w framework | brak wyników | jedno środowisko na raz; bez abstrakcji bez drugiego użycia |

## Decyzje dla właściciela

Każda ma rekomendację (A) i alternatywę (B). Nie blokują LAB-001.

| # | Pytanie | A (rekomendacja) | B |
|---|---|---|---|
| O1 | Trening i inferencja GRU (przed LAB-004) | trening offline w PyTorch na Ryzenie, na Wyse tani runtime wybrany pomiarem | własny trening i inferencja w NumPy, jeśli pomiar pokaże, że to prostsze |
| O2 | Twardy limit CPU (50 % całej maszyny) | limit kontenera na 2 z 4 rdzeni | niższy limit, np. 1,6 rdzenia, z zapasem |
| O3 | Wagi sieci w świecie | osobne na mieszkańca | wspólny rdzeń i osobna mała głowa |
| O4 | Dostęp do Wyse, potrzebny przed LAB-003 | właściciel uruchamia podane komendy | agent dostaje dostęp SSH |
| O5 | Warunki świata (np. pogoda) | generowane lokalnie | z zewnętrznego źródła, z lokalnym zapasem |
