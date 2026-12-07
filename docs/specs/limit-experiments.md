# Eksperymenty graniczne

Status: zaakceptowany przez właściciela 2026-12-07 (decyzje na końcu). Nie jest warunkiem zamknięcia M1.
Dotyczy [#34](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/34) i może być użyty w M1.5
([#32](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/32)).

## Po co

Przesiewy na `val` pokazały efekt sufitu: GRU 64 dochodzi do 1,000 na E1 z opóźnieniem 60 (także z samym
RL), a E2 i E2b ([PR #35](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/35)) uczą się w kilkaset aktualizacji. Takie zadania mówią, że zdolność istnieje, ale nie gdzie
się kończy ani która architektura ma zapas.

E1–E4 zostają **podstawowymi testami zdolności**. H1–H3, zarejestrowane protokoły i dotychczasowe wyniki
się nie zmieniają. Eksperymenty graniczne to osobne wpisy w rejestrze; numery `EXP` dostają przy rejestracji.

## Wspólne zasady

**Jedna oś naraz.** Zmienia się jeden czynnik, reszta jest przypięta. Łączenie osi dopiero po zmierzeniu
każdej z nich. Każdy wariant „trudniejszy” poniżej to osobne zadanie z nazwanym czynnikiem, własną drabiną
i kontrolą; nie wchodzi do granicy drabiny podstawowej.

**Punkt odniesienia na każdym szczeblu.** Agent losowy, silne proste kontrole i najlepszy agent z obserwacji.
Silne proste kontrole to co najmniej: ręcznie napisany **automat stanowy** o małej, zadeklarowanej liczbie
stanów i **jawna pamięć** (zapis stałą regułą, ograniczona liczba miejsc). Obie widzą tylko obserwacje.
Jeśli któraś rozwiązuje szczebel, sam sukces sieci na nim nie świadczy o niczym więcej.
Wynik: `(agent − losowy) / (najlepszy − losowy)`. Gdy zadanie zawiera szum, „najlepszy” to idealny
obserwator, nie 100 %.
Dla każdego nowego zadania taki agent powstaje razem z nim (np. pełny magazyn klucz–wartość). Obok wyniku
znormalizowanego raportujemy surową skuteczność. Szczebel z przewagą najlepszego nad losowym poniżej 0,2 jest nieważny.

**Co znaczy granica.** Dla każdej architektury i osi:
- `D80`: najwyższy szczebel, do którego włącznie wszystkie mediany są co najmniej 0,8;
- `D50`: pierwszy z dwóch kolejnych szczebli z medianą poniżej 0,5;
- odsetek seedów powyżej 0,8 na każdym szczeblu (częściowe porażki nie giną w medianie).

Zawsze pokazujemy całą krzywą. Wynik niemonotoniczny (spadek i powrót) jest oznaczany i wyjaśniany, a nie
wygładzany.

**Budżet czy architektura.** Spadek sam nie dowodzi granicy modelu. Przed kalibracją zapisujemy regułę:
×4 oznacza cztery razy więcej aktualizacji i epizodów treningowych (te same jednostki dla RL i nadzoru), a
dostają ją pierwszy szczebel za `D80` oraz `D50`. Gdy takiego szczebla nie ma (`D80` na szczycie albo brak
`D50`), zastępuje go najwyższy kalibrowany. Konkretne, wspólne dla architektur szczeble wynikają z reguły po
kalibracji i są wpisane do rejestracji przed testem; po wynikach testu nic się nie dokłada. Dla RL na tych
samych szczeblach działa też trening nadzorowany tej samej sieci. Wniosek: „nie nauczył się w budżecie”, „nie
umie się nauczyć tą metodą” albo „nie osiągnięto w żadnym wariancie”. Żaden z nich nie jest dowodem, że
architektura tego nie potrafi w zasadzie.

**Uczciwe porównanie.** Te same obserwacje, przestrzeń akcji, liczba epizodów i aktualizacji. Tyle samo prób
strojenia dla każdej architektury (np. trzy wartości kroku uczenia, wybór na `val`). Uczenie nadzorowane i RL
nie dostają tej samej informacji, więc etykiety są raportowane osobno, podobnie jak parametry, bajty stanu i
pamięci jawnej oraz czas CPU.

**Bez skrótów.** W nowych zadaniach pozycja wskazówki i pytania jest losowa, a długość epizodu nie zdradza
odpowiedzi. Testy interwencyjne: usunięcie wskazówki i reset pamięci w środku epizodu sprowadzają wynik do
losowego, a po podmianie wskazówki agent odpowiada nową. Runner nie ma dziś takiego punktu wejścia; trzeba go
dodać. Nowe zadania to osobna, wersjonowana rodzina: E1 się nie zmienia.

## Jak ustala się drabinę

1. Przed kalibracją zapisujemy listę szczebli (rosnąco, zwykle co ×2) wraz z łatwiejszymi szczeblami
   zapasowymi, budżet treningu, mnożnik, próg i limit czasu całej macierzy.
2. **Pilot wydajności** przed macierzą: GRU 64, najłatwiejszy i najtrudniejszy planowany szczebel, jeden
   proces, czas CPU i szczytowy RSS. Z niego powstaje zapisany szacunek kosztu. Macierz, która nie mieści się
   w limicie, nie rusza bez decyzji właściciela.
   Przed uruchomieniem każdego następnego rozmiaru i ramienia (32, 128, 256, RL, ×4) oraz każdego szczebla
   trudniejszego niż pilotowany robimy taki sam pomiar i uzupełniamy szacunek. Pomiary czasu mają własne okno,
   w którym nic innego nie liczy, także LAB-006.
3. Kalibracja: tylko `train` i `val`, 3 seedy, najpierw GRU 64. Idziemy w górę do dwóch kolejnych
   szczebli poniżej 0,5. Pozostałe rozmiary (32, 128, 256) dostają potem tylko interesujący odcinek trudności,
   rozszerzany o szczebel, gdy któryś nie ma w nim swojego `D80` lub `D50`.
4. Przypadki bez granicy. To decyzje z przesiewu (3 seedy, `val`): sterują doborem szczebli i w raporcie są
   oznaczone jako **niepotwierdzone**. Twierdzenie o architekturze wymaga testu z co najmniej 10 seedami.

   | Co wyszło | Co robimy |
   |---|---|
   | sufit: najtrudniejszy szczebel nadal ≥ 0,8 | dokładamy trudniejsze aż do limitu; potem `D80` ≥ ostatni szczebel, `D50` „nie osiągnięto” |
   | wynik utknął między 0,5 a 0,8 | `D80` bierzemy z niższych szczebli (może go nie być); idziemy w górę szukać `D50`, do limitu |
   | najłatwiejszy planowany szczebel < 0,8 | schodzimy po łatwiejszych zapasowych, aż pojawi się ≥ 0,8 albo skończą się; w górę idziemy niezależnie od tego, aż do `D50` |
   | podłoga: także najłatwiejszy zapasowy < 0,5 | stop; sprawdzamy kontrole i potok treningiem nadzorowanym; granicy tej architektury nie wyznaczamy |
   | wszystkie porównywane architektury w suficie albo na podłodze | nie rejestrujemy testu porównawczego; wynik opisujemy jako niepotwierdzony i proponujemy jakościowo inne zadanie |

5. Szczeble testowe wynikają z reguły, nie z wyboru po obejrzeniu wyników: ciągły odcinek od dolnego do
   górnego końca plus łatwy punkt kontrolny, ten sam dla porównywanych architektur. Dolny koniec to najniższy
   `D80` wśród nich, a gdy któraś go nie ma, najłatwiejszy kalibrowany szczebel. Górny koniec to drugi
   szczebel pary wyznaczającej najwyższe `D50`, a gdy któraś go nie ma, najwyższy kalibrowany szczebel. Gdy
   odcinek nie mieści się w limicie czasu, bierzemy co drugi szczebel, zachowując oba końce.
6. Rejestracja: pytanie, próg, pełna drabina z kalibracji, szczeble testowe, ramię ×4, świeży blok `test`,
   co najmniej 10 seedów, mediana i przedział bootstrap 95 %. Dopiero potem test. Kalibracja nie jest cytowana
   jako wynik.

## Kontrole według osi

Rozmiary (liczba stanów, `K` miejsc, budżet węzłów) są wpisane przed kalibracją.

| Oś | Automat stanowy | Jawna pamięć | Gdzie ma się łamać | Zadanie |
|---|---|---|---|---|
| pojemność | pamięta jedną ostatnią parę | `K` miejsc, `K` = 4 | powyżej `K` par | G-1 |
| retencja | zatrzask na wskazówce | jedno miejsce | nie łamie się z samym opóźnieniem: pokazuje, że długość nie wymaga pojemności; łamie się przy drugim zadaniu w przerwie | G-1 |
| zakłócenia | zatrzask na pierwszej fladze | `K` miejsc, zapis na fladze | fałszywa flaga i przekłamania | G-1 |
| planowanie | podążanie wzdłuż ściany | mapa i przeszukiwanie z limitem węzłów | zależności i limit węzłów | przy LAB-009 |
| adaptacja | „zostań po nagrodzie, zmień po porażce” | okno ostatnich `K` prób | nagroda losowo błędna, reguły z kontekstem | przy LAB-008 |

Generalizacja używa kontroli osi, z której pochodzi model.

## Sześć osi

W każdej osi pierwsza drabina jest ilościowa, a druga jakościowo trudniejsza. Zakresy to punkt startowy
kalibracji, nie obietnica, gdzie leży granica.

### 1. Pojemność pamięci

Zadanie: pary klucz–wartość, dystraktory, pytanie o jeden klucz. E1 przechowuje tylko 2 bity.

- Liczba par: 1, 2, 4, 8, 16, 32.
- Trudniejsze: (a) wiązanie przy losowej kolejności kluczy; (b) nadpisanie — ważna jest najnowsza wartość;
  (c) odtworzenie całej sekwencji w kolejności; (d) pytanie relacyjne: co było po X.
- Kontrole: agent reaktywny (losowo); jawna pamięć o K miejscach (ma się łamać powyżej K); automat stanowy.

### 2. Długość retencji

- Opóźnienie: 60, 200, 500, 1000, 2000; osobno trening na jednym opóźnieniu i na mieszance.
- Trudniejsze: (a) nieznany moment pytania; (b) kilka pytań o tę samą wskazówkę (odczyt nie może jej
  kasować); (c) w przerwie drugie, niezależne zadanie wymagające odpowiedzi.
- RL: przy dyskoncie 0,99 nagroda sprzed 500 ticków waży 0,0066. Ramiona 0,99 i 1,0 są rejestrowane
  osobno, żeby nie pomylić słabnącego sygnału uczenia z brakiem pamięci.
- Obecny trening używa pełnego BPTT; jego koszt i pamięć rosną z długością i są częścią wyniku.

### 3. Odporność na zakłócenia

- Prawdopodobieństwo przekłamania obserwacji: 0, 0,05, 0,1, 0,2, 0,4; gubienie obserwacji; liczba
  dystraktorów podobnych do wskazówki.
- Trudniejsze: (a) dystraktor różni się od wskazówki tylko kontekstem; (b) fałszywy sygnał „to wskazówka”;
  (c) interferencja z poprzednich prób bez resetu stanu; (d) szum rozkładu nieobecnego w treningu.

### 4. Złożoność planowania

Miary trudności: długość optymalnego rozwiązania, liczba zależnych podcelów, odsetek ślepych dróg.

- Rozmiar labiryntu: 9, 15, 25, 41.
- Trudniejsze: (a) klucz i drzwi; (b) łańcuch zależności o głębokości 2, 4, 8; (c) wybór kolejności kilku
  celów przy limicie kroków; (d) ruchy nieodwracalne (przepychanie skrzyń); (e) przeszkody zmieniające
  się w trakcie, więc plan trzeba porzucić; (f) planowanie przy częściowej widoczności.
- Kontrole: losowy, zachłanny, podążający wzdłuż ściany (silniejsza kontrola bez planera), przeszukiwanie
  z limitem węzłów. Planer porównujemy po skuteczności względem budżetu węzłów, bo BFS bez limitu
  rozwiązuje małe mapy zawsze.
- Skalowanie map 128–4096 i prywatne mapy należą do LAB-009
  ([#12](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/12)); tu się ich nie powtarza.

### 5. Generalizacja

Odległość od danych treningowych, raportowana osobno (bez łączenia w jedną liczbę):

| Poziom | Co jest nowe |
|---|---|
| G0 | tylko seedy |
| G1 | parametr między wartościami treningowymi |
| G2 | parametr poza zakresem (dłużej, więcej par, większa mapa) |
| G3 | niewidziane kombinacje znanych elementów |
| G4 | nowa rodzina zadań lub generator o innej strukturze |

Generalizacja to nie osobny trening: mierzy się ją na modelach z pozostałych osi.

### 6. Adaptacja

Rozszerza E4 i protokoły LAB-008 ([#11](https://github.com/CaffeinatedPinguin/PotatoBrain/issues/11)).

- Liczba reguł: 2, 4, 8; częstość zmian; nagroda losowo błędna (poprawna z p = 1,0, 0,9, 0,75, 0,6).
- Trudniejsze: (a) zmienia się tylko część reguły; (b) reguła zależy od kontekstu; (c) ciąg zadań A→B→C
  bez resetu i powrót do A; (d) sieć doświadczona kontra świeża na naprawdę nowym zadaniu.
- Osobne ramiona: zamrożone wagi z pamięcią stanu, reset stanu, uczenie wag. Inaczej nie wiadomo, co się
  adaptuje.
- Miary: próby do odzyskania progu, suma utraconych nagród, retencja starej reguły.

### Poza sześcioma osiami: przypisanie zasługi

Właściciel 2026-12-07: E2b nie rozwijamy przez samo wydłużanie epizodów. Następny krok to środowisko z
**rzeczywistymi konsekwencjami wcześniejszych działań**: mała pętla zamknięta, w której część decyzji zmienia
dalsze stany i możliwości, a część nie, a dobra akcja zależy od obserwowanego kontekstu. Opóźnienie, liczba
istotnych decyzji i szum nagrody zmieniane niezależnie; nagroda wynika z zadania, nie z pożądanego
zachowania. Zakres wymaga osobnej akceptacji.

## Które architektury

| Architektura | Pojemność, retencja, zakłócenia | Planowanie | Adaptacja |
|---|---|---|---|
| MLP / reaktywna (kontrola) | tak | tak | tak |
| automat stanowy i jawna pamięć (kontrole) | tak | tak | tak |
| GRU 64, potem 32, 128, 256, nadzorowana | tak | po zdefiniowaniu wejścia siatki | zamrożone wagi |
| GRU 64 z RL | tak | po zdefiniowaniu wejścia siatki | tak |
| GRU + pamięć 5a i 5b (LAB-006) | tak | – | tak |
| Pamięć + planer (LAB-009) | – | tak | tak |
| Mechanizmy M1.5 (#18–#24, #30, #31) | na zamrożonych szczeblach | na zamrożonych szczeblach | na zamrożonych szczeblach |

## Raport

Dla każdej osi, architektury i szczebla:
- wynik znormalizowany: seedy osobno, mediana, przedział; `D80` i `D50`;
- szybkość uczenia: krzywe z `val`, aktualizacje i interakcje do 0,8; zawsze razem z odsetkiem seedów, które
  próg osiągnęły; brak progu liczy się jako „więcej niż budżet”, nie wypada z mediany;
- koszt: CPU-sekundy do progu i za cały trening, µs na decyzję, szczytowy RSS, bajty stanu i pamięci,
  parametry, rozwinięte węzły planera;
- wykresy wynik / trudność i koszt / trudność;
- przegląd zasadności z #34: co wynik pokazuje, czego nie, jaki jest najmniejszy następny test.

Benchmarki czasu idą pojedynczo, nie równolegle z innymi pomiarami. Nic nie zatrzymuje się na `test`.

## Kolejność

1. **Fala 1:** pojemność, retencja, zakłócenia. To rozszerzenia rodziny E1 i obecnego trenera. Dają zadanie,
   na którym GRU nie jest w suficie — potrzebne, żeby sprawdzić, czy pamięć jawna coś daje. EXP-003 i H3 zostają
   jak są; „nie dotyczy” przy suficie GRU znaczy, że ten test nie rozstrzyga.
2. **Fala 2:** planowanie (po LAB-009) i generalizacja na modelach z fali 1.
3. **Fala 3:** adaptacja (po LAB-008).
4. **M1.5:** zamrożone szczeble są stałą linijką dla nowych mechanizmów. Kto zmienia drabinę, rejestruje
   nową wersję i nie porównuje wyników między wersjami.

Koszt (tylko orientacyjnie): w pilocie RL, biegnącym równolegle z innymi zadaniami, przebieg z opóźnieniem 60 (ok. 500 aktualizacji) trwał 25–28 s. Przy liniowym wzroście
z długością (założenie, nie pomiar) 4000 aktualizacji przy opóźnieniu 2000 to rząd 2 godzin na przebieg.
To nie zastępuje pilota wydajności z punktu 2.

## Zakres implementacji (osobne zadania)

| Krok | Treść |
|---|---|
| G-1 | rodzina zadań pamięci (pary, opóźnienie, nadpisanie, szum), automaty stanowe, jawna pamięć i testy przecieków |
| G-2 | parametryzacja rozmiaru GRU i liczby wejść/wyjść w treningu i eksporcie |
| G-3 | runner drabiny: pilot wydajności, szczeble, reguła stopu i przypadki bez granicy, `D80`/`D50`, koszt |
| G-4 | kalibracja fali 1 na `val`, raport, zamrożenie, wpisy eksperymentów |

## Decyzje właściciela (2026-12-07)

| # | Decyzja |
|---|---|
| L1 | próg zauważalnego spadku 0,8, porażka 0,5 |
| L2 | pierwsza fala rusza teraz, równolegle z LAB-006 |
| L3 | GRU 32, 64, 128 i 256, etapami: najpierw GRU 64 i pomiary kosztu, potem pozostałe w interesujących zakresach |

## Zapisane pytania badawcze (właściciel, 2026-12-07)

To zapis kierunków. Żaden nie zmienia trwających ani zarejestrowanych protokołów, a każdy nowy eksperyment
jest przedstawiany do akceptacji po kalibracji.

### Pamięć jawna na trudnym szczeblu

H3 zostaje bez zmian (przy suficie GRU na E1 wynik to „nie dotyczy”, czyli nierozstrzygnięte). Osobny
eksperyment porównuje GRU z pamięcią jawną na szczeblu G-1, na którym GRU realnie spada. Miary równorzędne:
skuteczność, liczba doświadczeń do progu, czas CPU (treningu i decyzji) i koszt pamięci.

Zerowanie pamięci albo stanu GRU przed pytaniem to diagnostyka, nie samodzielny dowód: sztuczny reset może
wprowadzić sieć w stan spoza rozkładu treningowego. Wniosek o użyciu pamięci wymaga też drugiego,
niezależnego sprawdzenia, np. podmiany zawartości pamięci na inną, poprawną wartość z innego epizodu (agent
powinien pójść za nią) albo porównania z siecią trenowaną z wyłączonym zapisem.

### Szybkość uczenia jako osobna miara

Dwie architektury ze 100 % mogą mieć bardzo różną użyteczność. Aktualizacje i interakcje do progu (z odsetkiem
seedów, które go osiągnęły) są raportowane obok skuteczności i mogą być pytaniem eksperymentu same w sobie.
Mieszkaniec uczy się z ograniczonej liczby przeżytych doświadczeń.

### Generalizacja długości pamięci

Później: opóźnienia dłuższe niż treningowe oraz porównanie treningu na stałym opóźnieniu z treningiem na
zmiennych. Punkt wyjścia z EXP-001 (opisowy): przy opóźnieniu 90 modele trenowane na 20 mają medianę 0,83
(przedział 0,66–1,00).

### Dlaczego RL przy dłuższych opóźnieniach wypadł lepiej (pytanie właściciela)

Obserwacja z EXP-001 i EXP-002 (jeden zestaw hiperparametrów, zadanie w suficie): przy opóźnieniu 60 RL doszedł do
0,95 po medianie 650 aktualizacji wobec około 1825 przy uczeniu nadzorowanym; modele trenowane na 20 miały przy 90
medianę 1,000 wobec 0,831; różnice PyTorch–NumPy były mniejsze (najwyżej 1,0e-5 wobec 3,9e-3 przy 60).

To nie jest ranking metod. Kandydaci na przyczynę, żaden niesprawdzony: dodatkowa funkcja wartości (sygnał na każdym
ticku), premia za entropię (mniejsze wagi, łagodniejsza rekurencja), brak strojenia kroku uczenia, który mógł
szkodzić nadzorowi, oraz dynamika wytrenowanej rekurencji (np. wartości własne i saturacja bramek). Rozstrzygałyby
ablacje: nadzór z premią za entropię albo głową wartości, RL bez nich, kilka kroków uczenia dla obu, pomiar
wzmacniania zaburzeń. Bez osobnego dużego eksperymentu; wracamy do pytania, gdy pojawi się szczebel różnicujący.

### Stabilność numeryczna przy ciągłym działaniu (propozycja testu)

Pytanie: skąd biorą się różnice PyTorch–NumPy i jaki mają wpływ na skuteczność. Nie wymagamy identycznych decyzji
różnych runtime’ów przez całe życie mieszkańca; wymagamy zrozumienia przyczyn rozbieżności i ich skutków.

To propozycja, nie zlecony eksperyment: nie ma pierwszeństwa przed trwającymi zadaniami.

**1. Zgodność parametrów i pojedynczego kroku** (czy eksport jest poprawny):

- parametry po eksporcie porównane tablica po tablicy;
- jeden krok z tego samego stanu i wejścia (stan wstrzykiwany do obu implementacji, bez przenoszenia błędu na
  następny tick), w float32 i float64, dla wielu stanów i wejść;
- różnica na poziomie zaokrągleń danej precyzji oznacza zgodny krok. Większa wskazuje na eksport albo
  implementację i wymaga zbadania.

**2. Narastanie różnic w dynamice** (identyczne wejścia, bez sprzężenia z działaniami):

- 1000, 10 000 i 100 000 ticków bez resetu, z pytaniami w stałych odstępach; NumPy i PyTorch, float32 i float64;
  stany ukryte, logity i decyzje w funkcji liczby ticków;
- samo rozejście się NumPy64 i PyTorch64 nie dowodzi błędu eksportu: układ wzmacniający zaburzenia rozdzieli też
  dwie poprawne implementacje różniące się kolejnością działań. Rozstrzyga punkt 1;
- mikrozaburzenia stanu (rzędu 1e-7, w float64): wiele stanów początkowych, checkpointów i strumieni obserwacji.
  Raportujemy rozkład wzrostu lub zaniku, nie pojedynczy przypadek.

Raport: pierwszy tick z różnicą powyżej 1e-4, pierwsza niezgodna decyzja, wzrost różnicy z czasem oraz skuteczność
odpowiedzi w każdym runtime’ie.

**3. Stabilność behawioralna** (osobne, późniejsze badanie): w środowisku z konsekwencjami działań jedna inna
decyzja zmienia dalsze obserwacje, więc porównuje się rozkłady skuteczności i zachowania wielu żyć, a nie tick po
ticku. Wynik z punktu 2 tego nie zastępuje.

Ograniczenie: sieci trenowane na krótkich epizodach mogą bez resetu wyjść poza rozkład treningowy; to część
wyniku, istotna dla mieszkańców, a nie powód do dodania resetów.
