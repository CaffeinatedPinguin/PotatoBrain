# Backlog M1

Jedno zadanie to jeden mały diff z testami, wykonywany przez agenta implementującego.

| ID | Zadanie | Zależy od | Gotowe, gdy |
|---|---|---|---|
| LAB-001 | Szkielet labu, E1, agenty kontrolne, seedy, manifest | – | [specyfikacja](../tasks/lab-001.md) |
| LAB-002 | Dane Wyse (`lscpu`, `free -h`) i mikrobenchmark inferencji GRU 64 | właściciel, O4 | wpis faktów w wymaganiach |
| LAB-003 | Próba: trening offline w PyTorch i tani runtime inferencji, porównane z NumPy; ADR | 002, zgoda na zależność | zgodność wyjść runtime z treningiem, koszt na Wyse, ADR |
| LAB-004 | Wpis EXP-001, potem GRU 64 nadzorowana na E1 (sonda i akcja) | 001, 003 | A9 i wynik H1 |
| LAB-005 | Wpis EXP-002, E2 i GRU 64 z RL od losowych wag | 004 | wynik H2, kontrola przy opóźnieniu 0 |
| LAB-006 | Wpis EXP-003, jawna pamięć: 5a automatyczny zapis, potem 5b wyuczony | 004 | wyniki H3 dla obu wariantów |
| LAB-007 | E3a i E3b, agent skryptowy z planerem | 001 | A2, A4, A5 dla E3 |
| LAB-008 | E4 oraz protokoły nowych umiejętności i retencji | 004, 005 | A2, A4 dla E4, oba pomiary |
| LAB-009 | Pamięć i planer (szczebel 6), koszt złożonych planów | 002, 006, 007 | wynik na E3 i A10 |
| LAB-010 | Drabina na seedach testowych, koszt na Wyse, ADR „co dalej” | 002, 005–009 | zakończenie M1 |

LAB-007 może iść równolegle z LAB-004 i LAB-005.

Po M1: środowisko E5, kreatywne użycie nieznanego przedmiotu.
