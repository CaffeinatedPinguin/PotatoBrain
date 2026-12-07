# Backlog M1

Backlogiem są GitHub Issues #4–#13; ta tabela je streszcza. Cały M1 działa na Ryzen 3700X
([ADR 0005](../decisions/0005-m1-on-the-development-machine.md)).

Jedno zadanie to jeden mały diff z testami, wykonywany przez agenta implementującego. Zadanie badawcze
linkuje [przegląd zasadności](../experiments/research-validity.md) i w definicji ukończenia podaje swoje
ryzyka, silne kontrole, zakres trudności i granice wniosków ([kryteria R1–R3](acceptance.md)).

| ID | Zadanie | Zależy od | Gotowe, gdy |
|---|---|---|---|
| LAB-001 | Szkielet labu, E1, agenty kontrolne, seedy, manifest | – | [specyfikacja](../tasks/lab-001.md) |
| LAB-002 | Dane Ryzena i benchmark inferencji GRU 64 | zgoda na zależność | fakty sprzętowe i pomiary w wymaganiach |
| LAB-003 | Próba: trening offline w PyTorch i lekki runtime inferencji kontra NumPy, na Ryzenie; ADR | 002, zgoda na zależność | zgodność wyjść i stanu ukrytego, koszt na Ryzenie, ADR |
| LAB-004 | Wpis EXP-001, potem GRU 64 nadzorowana na E1 (sonda i akcja) | 001, 003 | A9 i wynik H1 |
| LAB-005 | Wpis EXP-002, E2 i GRU 64 z RL od losowych wag | 004 | wynik H2, kontrola przy opóźnieniu 0 |
| LAB-006 | Wpis EXP-003, jawna pamięć: 5a automatyczny zapis, potem 5b wyuczony | 004 | wyniki H3 dla obu wariantów |
| LAB-007 | E3a i E3b, agent skryptowy z planerem | 001 | A2, A4, A5 dla E3 |
| LAB-008 | E4 oraz protokoły nowych umiejętności i retencji | 004, 005 | A2, A4 dla E4, oba pomiary |
| LAB-009 | Pamięć i planer (szczebel 6), koszt złożonych planów na Ryzenie | 002, 006, 007 | wynik na E3 i A10 |
| LAB-010 | Drabina na seedach testowych, koszt na Ryzenie, ADR „co dalej” | 002, 005–009 | zakończenie M1 |

LAB-007 może iść równolegle z LAB-004 i LAB-005.

Po M1: środowisko E5 (kreatywne użycie nieznanego przedmiotu) oraz walidacja na Wyse jako osobny etap.
