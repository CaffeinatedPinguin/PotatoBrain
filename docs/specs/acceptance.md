# Kryteria akceptacji M1

## Laboratorium (muszą przejść)

| ID | Kryterium |
|---|---|
| A1 | Dwa uruchomienia z tą samą konfiguracją dają identyczny skrót przebiegu i wyniki (poza czasami) |
| A2 | Agent skryptowy ma na E1 wynik 1,0; na pozostałych zadaniach co najmniej 0,95 optimum (E2: znane przypisanie; E3: najkrótsza droga; E4: reguła po jej ujawnieniu przez nagrodę) |
| A3 | Agent losowy mieści się w 3 odchyleniach standardowych od poziomu analitycznego |
| A4 | Agent bez badanej zdolności ma wynik kontrolny z tabeli środowisk |
| A5 | Test przecieku: ukryta zmienna nie zmienia obserwacji, dopóki nie została pokazana |
| A6 | Seedy `train`, `val`, `test` są rozłączne; `test` bez identyfikatora eksperymentu jest odrzucany |
| A7 | Każdy wynik ma manifest pozwalający go powtórzyć |
| A8 | Testy i bieg próbny trwają poniżej 5 minut na Ryzenie |
| A9 | Każdy agent ma zmierzony czas na decyzję i pamięć szczytową |
| A10 | Koszt planowania zmierzono na Ryzenie dla rosnącej długości planu i liczby planów, zanim wybrano architekturę |

## Przegląd zasadności badań (warunek akceptacji PR)

| ID | Kryterium |
|---|---|
| R1 | Zadanie badawcze ma przed startem zapisane: twierdzenie i jego granice, ryzyka skrótów, silne kontrole i zakres trudności |
| R2 | Wpis lub raport odpowiada na punkty [przeglądu zasadności](../experiments/research-validity.md), a recenzent inny niż autor podważył projekt eksperymentu, nie tylko kod |
| R3 | Nierozwiązane ryzyko ma zapisaną decyzję: dalszy eksperyment, „nie dotyczy” z uzasadnieniem albo odroczenie z issue |

R1–R3 wymagają udokumentowanego przeglądu, nie wykonania wszystkich propozycji. Nie zmieniają progów H1–H3 ani
zarejestrowanych protokołów; trwające eksperymenty przechodzą przegląd przy najbliższym raporcie.

## Zakończenie milestone'u

M1 jest zakończony, gdy agenty 1–6 mają zarejestrowane wyniki na E1–E4 (z jawnym „nie dotyczy”,
gdzie szczebel nie ma sensu), koszt zmierzono na Ryzenie i powstał ADR: co budujemy dalej i czego nie.
Wynik negatywny też zamyka milestone. Przeżywalność nie jest miarą inteligencji. Zgodność i wydajność na Wyse nie są warunkiem M1.

## Progi hipotez (propozycja, zamrażana we wpisie eksperymentu)

| Hipoteza | Próg na `test`, wynik znormalizowany |
|---|---|
| H1 | GRU 64 nadzorowana na E1: co najmniej 0,9 przy opóźnieniu 20 i 0,5 przy 60 |
| H2 | H1 spełnione, a ta sama sieć z RL od losowych wag poniżej 0,5 przy opóźnieniu 20 |
| H3 | pamięć jawna zamyka na E1 przy 60 co najmniej połowę luki `1 − wynik GRU`, osobno dla 5a i 5b; nie dotyczy, gdy GRU ma co najmniej 0,9 |
| H4 | poza M1 (walidacja na Wyse): 20 agentów przy 10 i 20 tickach/s, decyzja i uczenie najwyżej połowa średniego budżetu |
