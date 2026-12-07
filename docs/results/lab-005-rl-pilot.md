# LAB-005: pilot kosztu treningu RL

Pomiar z 2026-12-07, commit `c32187f` (czyste drzewo), Ryzen 3700X, Docker na WSL2, PyTorch 2.15.0+cpu,
1 wątek na trening, tylko seedy `train` i `val`. Skrypt: `training/rl_pilot.sh`. Manifesty obu przebiegów:
[rl-pilot-20261207.tar.xz](lab-005/rl-pilot-20261207.tar.xz).

To pilot kosztu i uczalności, nie wynik EXP-002: 3 seedy, `val`, hiperparametry domyślne (lr 0,01,
gamma 0,99, entropia 0,01, wartość 0,5, batch 64), bez strojenia.

## Uczalność i czas na seed (jeden trening naraz)

| zadanie | opóźnienie | aktualizacje do 0,95 | epizody | czas treningu |
|---|---|---|---|---|
| E2 | 0 | 50 | 3 200 | ok. 0,2 s |
| E2 | 5 | 50 | 3 200 | ok. 0,4 s |
| E2 | 20 | 100 | 6 400 | ok. 1,5 s |
| E2 | 60 | 100–150 | 6 400–9 600 | 3,8–5,3 s |
| E1 | 5 | 100–150 | 6 400–9 600 | 0,6–1,1 s |
| E1 | 20 | 400–500 | 25 600–32 000 | 6,3–7,7 s |

- Czas treningu to generowanie epizodów, zbieranie doświadczeń i aktualizacje, bez ewaluacji i startu
  procesu. Liczba aktualizacji ma rozdzielczość 50.
- Przy opóźnieniu 20 podział to ok. 25 % generowanie epizodów (Python), 25 % zbieranie doświadczeń
  (GRU tick po ticku), 50 % aktualizacja. Pamięć szczytowa ok. 320–360 MiB na trening.

## Równoległe treningi (E2, opóźnienie 20, 2000 aktualizacji każdy)

| treningi naraz | łącznie kroków/s | kroków/s na trening |
|---|---|---|
| 1 | 85 000 | 97 000 |
| 4 | 289 000 | 84 000 |
| 8 | 449 000 | 66 000 |
| 12 | 518 000 | 51 000 |
| 16 | 543 000 | 44 000 |

Łączna przepustowość obejmuje start kontenerów. 8 rdzeni daje ok. 5,3 raza więcej niż jeden trening,
16 treningów ok. 6,4 raza.

Pierwszy przebieg miał biegi skalowania po 300 aktualizacji (kilka sekund) i dał niespójny punkt dla
jednego treningu (52 000 wobec 90 000 kroków/s). Dlatego powtórzono całość z dłuższymi biegami; oba są
w archiwum. Liczby aktualizacji do celu były w obu przebiegach identyczne.

## Co to znaczy dla sprzętu

Dla GRU 64 na E1 i E2 wynajem sprzętu nie jest potrzebny: treningi z tej tabeli trwają sekundy.
Ekstrapolacja (niezmierzona): E1 z opóźnieniem 60, gdyby wymagał 20 000 aktualizacji, to ok. 15–20 minut na
seed i poniżej godziny dla 10 seedów przy 8 treningach naraz.

Nie wynika z tego nic o większych modelach, środowiskach z pętlą i droższą symulacją, świecie z wieloma
uczącymi się mieszkańcami ani o GPU.

## Obserwacje do EXP-002

- RL od losowych wag nauczył się E1 przy opóźnieniu 20 na 3 z 3 seedów. H2 przewiduje wynik poniżej 0,5,
  więc może zostać odrzucona; rozstrzyga dopiero zarejestrowany test na 10 seedach.
- E2 uczy się bardzo szybko także przy opóźnieniu 60. Obserwacja jest prawie taka sama na każdym ticku, a
  sieć dzieli wagi w czasie, więc E2 może słabo izolować przypisanie nagrody. Warto to rozstrzygnąć przed
  rejestracją EXP-002.
- E1 z opóźnieniem 60 nie był mierzony.
