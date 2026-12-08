# Przyspieszanie nabywania złożonych umiejętności

Kierunek właściciela z 2026-12-08: obowiązuje. Eksperymenty poniżej to **propozycja**; żaden nie jest zarejestrowany
ani uruchomiony. Cele i budżety: [granice użyteczności](practical-limits.md). Bez budowy świata.

## Pytanie

Nie tylko „czy mieszkaniec nauczy się trudnego zadania po tysiącach prób”, ale „czy ogólne mechanizmy poznawcze
**znacząco skracają** tę naukę i ile to kosztuje”.

## Zasady

- Żadnych receptur, rozwiązań, podcelów ani nagród pośrednich specyficznych dla zadania. Nagroda tylko za cel.
- Mechanizm ogólny (pamięć, przewidywanie, przeszukiwanie, powtórki, metauczenie) wolno dać; jego zastosowanie
  mieszkaniec odkrywa sam. Raport wymienia, co dał projektant, a co zostało nauczone.
- Jeden mechanizm naraz, zawsze z wersją bez niego.

## Zadanie (jedno, rodzina o rosnącej złożoności)

Przedmioty opisane cechami (np. 8 bitów) i kilka prostych operacji. Każda operacja ma **ukryty warunek i skutek
zależne od cech**, losowane dla danego świata. Celem jest uzyskanie przedmiotu o wskazanych cechach; skutki widać,
reguł nie. Złożoność to liczba zależnych kroków: **2, 4, 8**.

1. **Faza podstawowa:** mieszkaniec swobodnie ćwiczy pojedyncze operacje na części przedmiotów.
2. **Sprawdzian:** nieznane kombinacje (nowe łańcuchy i nowe przedmioty), bez podpowiedzi.

Warunki zależne od cech są po to, żeby tabela „przedmiot → skutek” nie wystarczała: wiedzę trzeba przenieść na nowy
przedmiot.

## Porównania

| Pytanie | Z | Bez |
|---|---|---|
| czy pomaga wcześniejsze doświadczenie | mieszkaniec po fazie podstawowej | świeży, ten sam mechanizm |
| czy mechanizm przenosi wiedzę | model skutków oparty na cechach | tabela per przedmiot |
| przewidywanie i planowanie | model skutków + ograniczone przeszukiwanie | sam wybór akcji z nagrody |

Punkty odniesienia: losowy i **najlepszy agent z tą samą historią** (rozważa wszystkie reguły zgodne z tym, co
widział; rodzina reguł jest mała, więc da się to policzyć). Różnica poniżej 0,2: punkt nierozstrzygający.

## Koszty, zawsze osobno

Trening wrodzony (CPU-minuty) · doświadczenia z fazy podstawowej · nowe doświadczenia do progu na sprawdzianie ·
powtórki · aktualizacje wag · węzły przeszukiwania i µs na decyzję. Osobno: po ilu nowych zadaniach koszt fazy
podstawowej się zwraca.

## Kolejność i istniejący backlog (bez nowych issues)

| Krok | Mechanizm | Issue | Co rozstrzyga |
|---|---|---|---|
| S0 | poprawność: losowy, tabela, najlepszy z historią; głębokość 2, 4, 8 | [#25](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/25) | czy zadanie w ogóle rozdziela; bez sieci, minuty obliczeń |
| S1 | transfer i kompozycja: model skutków na cechach vs tabela, z fazą podstawową i bez | #25, [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22) | ile prób oszczędza przeniesiona wiedza |
| S2 | przewidywanie i planowanie z budżetem węzłów vs wybór bez modelu | [#24](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/24), [#12](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/12) | zysk z myślenia zamiast prób i jego koszt |
| S3 | rozkładanie na podproblemy (np. szukanie od celu wstecz) vs szukanie w przód, ten sam budżet | [#30](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/30) | głębokość 8 w tym samym CPU |
| S4 | analogia: ta sama struktura reguł, inne cechy | #30 | transfer struktury, nie przedmiotów |
| S5 | konsolidacja: powtórki między zadaniami | [#23](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/23) | szybsze i trwalsze umiejętności przy ≤ 32 powtórkach |
| S6 | metauczenie: trening wrodzony na wielu światach vs brak | [#22](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/22) | czy przygotowanie przed życiem skraca naukę w życiu |

Zakres pierwszego kroku (S0 + S1): standardowa biblioteka w `lab/`, bez nowych zależności, ok. 2 zadania workerów,
obliczenia w minutach (szacunek). S2 i dalej dopiero, gdy S0 pokaże rozdzielający zakres.

## Czego to nie pokaże

Symboliczne, deterministyczne reguły są dużo prostsze niż świat. Wynik powie, które mechanizmy **mogą** skracać naukę,
a nie, że będą to robić przy szumie, częściowej widoczności i innych mieszkańcach.
