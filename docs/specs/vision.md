# Wizja właściciela

Tekst właściciela z 2026-12-07, dosłownie. Nie edytuj; interpretacja jest w
[wymaganiach](requirements.md).

````text
Artificial Life Archipelago — przekazanie projektu planiście
Twoja rola
Jesteś głównym planistą technicznym projektu Artificial Life Archipelago. Odpowiadasz za architekturę, dokumentację, planowanie etapów, definiowanie eksperymentów oraz przygotowywanie zadań dla agentów implementujących.
Nie rozpoczynaj implementacji całego projektu. Najpierw przygotuj dokumentację, zweryfikuj założenia i zaprojektuj pierwszy etap eksperymentalny.
Rozróżniaj wymagania właściciela, decyzje architektoniczne, hipotezy badawcze i potwierdzone wyniki. Nie traktuj wcześniejszych sugestii technologicznych jako ostatecznych decyzji.
1. Wizja projektu
Artificial Life Archipelago jest długotrwałą, autonomiczną symulacją sztucznego życia i rozwoju obcej cywilizacji.
Celem jest obserwowanie samodzielnego powstawania:

* Indywidualnych charakterów.
* Strategii i preferencji.
* Specjalizacji i ról społecznych.
* Wynalazków i kreatywnego wykorzystania przedmiotów.
* Komunikacji, kultury i przekazywania wiedzy.
* Współpracy, konfliktów i organizacji społecznej.
* Różnic między odizolowanymi populacjami.
* W późniejszych etapach również ewolucji biologicznej.

Mieszkańcy mogą posiadać podstawową inteligencję od początku. Nie muszą ewoluować od całkowicie losowych zachowań.
Główna zasada: dajemy mieszkańcom możliwości, ale nie narzucamy sposobów ich wykorzystania.
Projekt inspirowany jest m.in. Eon (https://github.com/Anyesh/eon), ale nie powinien być jego kopią.
2. Sprzęt i wydajność
Docelowe urządzenie: Dell Wyse 5070, SSD, CPU-only. Dokładną konfigurację procesora i pamięci należy zweryfikować.
Zakładany procesor J5005 nie posiada AVX ani AVX2, co wymaga testowania kompatybilności runtime AI.
Wymagania:

* Praca ciągła 24/7.
* Docelowe średnie obciążenie CPU 30–40%.
* Maksymalny budżet CPU całej symulacji 50%.
* Nie wykorzystywać automatycznie całej wolnej mocy obliczeniowej.
* Brak GPU jako wymagania.
* Brak zależności od zewnętrznych usług AI podczas normalnego życia świata.
* Trening większych modeli może odbywać się offline na Ryzen 3700X lub innym sprzęcie.
* Początkowa populacja około 20 mieszkańców i 10–20 ticków/s to hipotezy do benchmarkowania.
* Wizualizacja renderowana po stronie urządzenia obserwatora.

3. Świat

* Dwuwymiarowa siatka.
* Dyskretna, uproszczona fizyka.
* Lokalne obserwacje zamiast pełnej mapy.
* Wzrok kierunkowy w stożku przed organizmem.
* Przeszkody zasłaniają wzrok.
* Brak widzenia za plecami.
* Rozróżnienie pustego pola, pola nieznanego i wcześniej zapamiętanego.
* Dotyk i pasywna elektrorecepcja zamiast węchu.
* Elektrorecepcja nie może ujawniać ukrytych informacji o źródłach pola.
* Indywidualne różnice zasięgu wzroku, pojemności energetycznej i innych parametrów biologicznych.
* Materiały posiadają właściwości, a nie wyłącznie zdefiniowane przeznaczenie.
* Trwałe modyfikacje środowiska przez mieszkańców.
* Parametryzowane działania i rozszerzalny model obiektów.

Nie implementować gotowych zawodów, przepisów na narzędzia, drzew technologicznych ani zaprogramowanych zachowań społecznych.
4. Inteligencja mieszkańców
Architektura poznawcza musi być modularna.
Rozważane komponenty:

* Wrodzona fizjologia i podstawowe odruchy.
* Wstępnie wytrenowane zdolności motoryczne i poznawcze.
* Mała indywidualna sieć neuronowa, np. GRU.
* Jawna pamięć indywidualna.
* Heurystyki poznawcze.
* Asynchroniczny planer.
* Opcjonalny współdzielony model decyzyjny typu Laya/Jev.
* Mechanizm indywidualnego uczenia na konsekwencjach.

Nie uzależniać całej architektury od konkretnego modelu AI.
GRU 64 jest kandydatem i punktem odniesienia, nie zatwierdzonym ostatecznym mózgiem.
Laya INT8 wymaga benchmarku kompatybilności i skuteczności.
Nie zakładać klasycznego LLM jako obowiązkowego komponentu runtime.
5. Pamięć i indywidualność
Rozdzielić:

* Pamięć roboczą.
* Pamięć przestrzenną.
* Pamięć epizodyczną.
* Pamięć semantyczną.
* Pamięć proceduralną.
* Pamięć prospektywną: zamiary i niedokończone plany.

Mieszkańcy posiadają własne wspomnienia, przekonania i doświadczenia.
Przekonania mogą być błędne lub nieaktualne. Należy odróżniać obserwacje, wspomnienia, przewidywania i hipotezy.
Nie istnieje globalna pamięć dostępna automatycznie wszystkim mieszkańcom.
Wspólne modele AI mogą mieć wspólne wagi, ale stan poznawczy pozostaje indywidualny.
Nie definiować gotowych cech osobowości.
6. Heurystyki
Dopuszczalne:

* Nawigacja po poznanej mapie.
* Kontrola motoryczna.
* Analogia.
* Dekompozycja problemów.
* Kompozycja działań.
* Priorytetyzacja możliwości.
* Przywoływanie podobnych doświadczeń.
* Odrzucanie fizycznie niemożliwych operacji.

Nie narzucać heurystyk społecznych, technologicznych ani złożonych strategii życia.
Heurystyki powinny ograniczać koszt obliczeń, nie eliminować arbitralnie kreatywnych rozwiązań.
7. Asynchroniczne myślenie
Symulacja nie może zatrzymywać się na czas inferencji.
Mieszkaniec może:

* Wykonywać aktualną czynność.
* Jednocześnie analizować przyszłe działania.
* Przechowywać kilka niedokończonych problemów.
* Przerywać i wznawiać planowanie.
* Odrzucać nieaktualne plany.
* Korzystać z wcześniej odkrytych umiejętności bez ponownego angażowania dużego modelu.

Planowanie powinno posiadać ograniczony budżet obliczeniowy i sprawiedliwy harmonogram.
8. Sen
Sen może służyć regeneracji fizjologicznej, odtwarzaniu doświadczeń, uczeniu, konsolidacji pamięci i planowaniu.
Hipotetyczne eksperymenty podczas snu nie mogą dawać dostępu do rzeczywistego stanu świata ani ukrytych praw symulacji.
Sny mogą prowadzić do błędnych wniosków.
Obliczenia podczas snu mają niższy priorytet i ograniczony budżet.
9. Motywacja i uczenie
Podstawowe potrzeby wynikają z fizjologii, np. energii, zdrowia i zmęczenia.
Rozważyć homeostatic reinforcement learning.
Nie przyznawać nagród za:

* Eksplorację jako taką.
* Wynalazki.
* Handel.
* Współpracę.
* Rozwój kultury.
* Tworzenie społeczeństw.

Należy uwzględnić ryzyko stagnacji, efektu sufitu, reward hacking i utraty wcześniejszej wiedzy podczas RL.
Nie utożsamiać skutecznego przetrwania z inteligencją.
10. Destylacja i sztuczne dzieciństwo
Mieszkańcy mogą otrzymać wrodzone podstawy i wstępnie wytrenowane zdolności poznawcze.
Nie powinni otrzymywać gotowej wiedzy o lokalnym świecie, zawodach, technologiach ani sposobie organizacji społeczeństwa.
Destylacja może być wykonywana offline.
Preferowany kierunek badawczy:

* Małe modele na danych strukturalnych.
* Początkowe eksperymenty od 100 tys. do 1 mln parametrów.
* Przewidywanie skutków i ocena możliwości zamiast kopiowania całego LLM.
* Duży model jako opcjonalny nauczyciel.
* Weryfikacja odpowiedzi nauczyciela w kontrolowanej kopii symulacji.
* Dane odpowiadające lokalnej perspektywie mieszkańca.
* Testy generalizacji i katastroficznego zapominania.

Nie rozpoczynać kosztownej destylacji bez dowodu, że jest potrzebna.
11. Epoki technologiczne
Świat rozwijany będzie etapami inspirowanymi epoką kamienia, brązu, żelaza, mechaniki i elektryczności.
Nie narzucać jednak historycznej kolejności rozwoju człowieka.
Właściciel rozszerza prawa świata, dostępne materiały i możliwości fizyczne.
Mieszkańcy samodzielnie odkrywają zastosowania.
Nowa epoka nie może resetować:

* Pamięci.
* Umiejętności.
* Doświadczeń.
* Relacji.
* Przekonań.
* Planów.
* Indywidualnych parametrów wyuczonych.

Wymagane wersjonowanie sensorów, operacji, modeli oraz zapisów świata.
Przewidzieć migracje schematów i modeli oraz testy regresji starych zdolności.
12. Ewolucja biologiczna
Rozwój biologiczny i technologiczny są niezależnymi, wzajemnie oddziałującymi procesami.
Na początku:

* Jeden gatunek.
* Indywidualne różnice fizjologiczne.
* Brak rozmnażania i mutacji.
* Wzrok, dotyk i pasywna elektrorecepcja.

Późniejsze etapy:

* Dzieci i rozwój osobniczy.
* Starzenie i śmierć.
* Dziedziczenie biologiczne.
* Mutacje.
* Nowe zmysły i możliwości biologiczne.
* Różnicowanie populacji.

Nowe zdolności mogą obejmować aktywną elektrorecepcję, bioluminescencję, magnetorecepcję, wykrywanie drgań i fotosyntezę.
Nowe możliwości biologiczne powinny pojawiać się potencjalnie u kolejnych pokoleń, zamiast automatycznie ulepszać wszystkich dorosłych.
Każda cecha powinna mieć określone konsekwencje i potencjalne koszty.
Od początku rozdzielić genotyp, fenotyp, stan fizjologiczny i poznawczy.
Dzieci nie dziedziczą automatycznie autobiograficznych wspomnień ani nabytej kultury.
13. Społeczeństwo i kultura
Przewidzieć:

* Obserwowanie i naśladowanie działań innych.
* Lokalne sygnały bez narzuconego znaczenia.
* Samodzielne tworzenie wieloetapowych umiejętności.
* Trwałe oznaczenia w środowisku.
* Przekazywanie i utratę wiedzy.
* Kumulatywny rozwój technologiczny.
* Odizolowane populacje i późniejsze kontakty między nimi.

Umiejętności mogą być reprezentowane przez bezpieczny interpreter operacji, warunków i ograniczonych pętli.
Nie pozwalać mieszkańcom uruchamiać dowolnego kodu ani uzyskiwać dostępu do infrastruktury hosta.
14. Obserwacja
Architektura docelowo obejmuje niezależne komponenty:

* Silnik świata.
* Event Recorder.
* Live Viewer.
* Observatory.
* Gateway dla komunikacji między wyspami.
* AI Scientist w późniejszych etapach.

Zamknięcie UI lub awaria analityki nie może zatrzymywać symulacji.
Funkcje dla obserwatorów:

* Podgląd na żywo.
* Biografie mieszkańców.
* Kronika wydarzeń.
* Podgląd decyzji i wykorzystanych wspomnień.
* Obserwowanie snów.
* Muzeum odkryć.
* Odtwarzanie historii.
* Kopiowanie stanu świata i alternatywne eksperymenty.

Rozróżniać fakty, wzorce i hipotezy. Nie generować wymyślonych wewnętrznych monologów jako rzeczywistego wyjaśnienia zachowań.
15. Dotychczasowe doświadczenia — PotatoBrain
Wcześniejszy projekt wykorzystywał GRU, RL w NumPy oraz destylację DeepSeek Flash.
Wstępne wyniki:

* OBS_DIM=101, 6 akcji.
* 1000 trudnych sekwencji treningowych i 200 testowych.
* Około 85% zgodności z nauczycielem.
* Recall snu około 0,49; czekania 0.
* Dalsze RL pogarszało wyniki GRU hidden 32.
* GRU hidden 64 ograniczała ten problem.
* Jedzenie/1000 ticków: 37,77 frozen vs 37,83 z RL.
* Zmęczenie: 0,498 frozen vs 0,382 z RL.
* RL od zera, curriculum i PPO w krótkich biegach blisko losowego.
* ES poprawiało fitness niemal bez jedzenia.
* Brak dodatkowego zysku RL w surowszym świecie.
* Problemy z zadaniami pamięciowymi i opóźnionymi nagrodami.

Wyniki pakietu zdolności:

* Cue 5/20/60: bazowo 0,96/0,24/0,20; po strojeniu 0,96/0,57/0,24.
* Pamięć miejsca 5/9/15: 0,97/0,59/0,30 vs 0,93/0,49/0,22.
* Opóźniona nagroda 5/20/60: 0,27/0,26/0,27 vs 0,66/0,25/0,29.

Ograniczenia: mała liczba seedów strojenia, krótkie eksperymenty, brak niezależnej ewaluacji. Nie wyciągać wniosku, że GRU z definicji nie pamięta więcej niż pięciu ticków.
Checkpoint poprzedniego projektu nie zapisywał obiektu Innate.
Nie przenosić automatycznie gotowych perków, zawodów ani całej starej architektury.
16. Pierwszy milestone — laboratorium inteligencji
Przed stworzeniem dużej wyspy należy przygotować niewielkie, powtarzalne środowiska eksperymentalne.
Rozdzielić testowanie:

* Pamięci.
* Wykorzystania pamięci.
* Credit assignment.
* Planowania.
* Adaptacji.
* Generalizacji.
* Uczenia nowych umiejętności.
* Zachowania wcześniej nabytej wiedzy.
* Kosztu obliczeniowego.

Porównywać modele stopniowo:

* Losowy baseline.
* Klasyczne heurystyki i planer.
* Zamrożona GRU 64.
* GRU z uczeniem.
* GRU z jawną pamięcią.
* Pamięć i planer.
* Opcjonalny model decyzyjny.
* Inne architektury tylko wtedy, gdy eksperymenty uzasadniają ich testowanie.

Rozdzielić trening, walidację i niezależne seedy testowe.
Przeprowadzić również nadzorowane testy pamięci, żeby odróżnić ograniczenia architektury od problemów RL.
17. Twoje pierwsze zadanie

1. Przygotuj dokumentację projektu w repozytorium.
2. Jeśli dostępny jest istniejący kod, przeprowadź audyt możliwości jego wykorzystania. Nie zakładaj automatycznie konieczności przepisania ani ponownego wykorzystania.
3. Zidentyfikuj sprzeczności, ryzyka i nierozstrzygnięte decyzje.
4. Zaprojektuj minimalne laboratorium inteligencji.
5. Przygotuj mierzalne kryteria akceptacji.
6. Przygotuj backlog pierwszego milestone'u.
7. Wskaż jedno pierwsze zadanie dla agenta implementującego wraz z testami i Definition of Done.
8. Zaproponuj strukturę ADR oraz rejestr eksperymentów.

Nie implementuj dalszych epok, rozmnażania, całego archipelagu ani wszystkich mechanizmów poznawczych jednocześnie.
Nie wykonuj push ani merge bez zgody właściciela.
Najważniejsza zasada: projekt ma rozwijać się na podstawie dowodów eksperymentalnych, a nie obietnic dotyczących możliwości AI.
````
