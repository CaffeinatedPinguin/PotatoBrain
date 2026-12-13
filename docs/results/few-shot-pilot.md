# Pilot one-shot / few-shot: wyniki przesiewu

2026-12-08. Przesiew: 3 seedy, `val`, 50 strumieni na punkt, bez wpisu `EXP`. **To nie jest dowód.** **Liczby poprawione 2026-12-13**, patrz [Korekta](#korekta-2026-12-13). Plan:
[opis pilota](../specs/few-shot-pilot.md). Surowe wyniki i wagi: [archiwum](few-shot/pilot-20261208.tar.xz).

Wynik: 0 = losowo, 1 = najlepsza decyzja możliwa z tej samej historii; mediana z 3 seedów. Próg 0,8.

Warianty: **Z** GRU zamrożona · **ZM** zamrożona + pamięć 16 · **O** GRU online · **HW** online + pamięć ·
**H** HW + 4 powtórki na doświadczenie · **M** sama pamięć 16, bez sieci.

## Pokazana odpowiedź

| Pomiar | Z | O | ZM | HW | H | M |
|---|---|---|---|---|---|---|
| zaraz po doświadczeniu (wszystkie obciążenia) | 1,00 | ≥0,99 | 1,00 | 1,00 | 1,00 | 1,00 |
| później, 4 obiekty, 1 doświadczenie | 0,71 | 0,72 | 1,00 | 1,00 | 1,00 | 1,00 |
| później, 4 obiekty, 4 powtórzenia | 0,71 | 0,84 | 1,00 | 1,00 | 1,00 | 1,00 |
| później, 4 obiekty, 16 powtórzeń | 0,74 | 0,97 | 1,00 | 1,00 | 1,00 | 1,00 |
| później, 16 obiektów, 1 doświadczenie | 0,23 | 0,26 | 1,00 | 1,00 | 1,00 | 1,00 |
| później, 64 obiekty, 1 doświadczenie | 0,07 | 0,08 | 0,24 | 0,25 | 0,27 | 0,26 |
| wybór z dwóch, 16 obiektów | 0,12 | 0,20 | 1,00 | 1,00 | 1,00 | 1,00 |
| nowa wartość po aktualizacji (4 obiekty) | 0,39 | 0,79 | 1,00 | 1,00 | 1,00 | 1,00 |
| niezmienione: przed → po aktualizacji | 0,71 → 0,69 | 0,83 → 0,77 | 1,00 → 1,00 | 1,00 → 1,00 | 1,00 → 1,00 | 1,00 → 1,00 |

Pytanie o obiekt nigdy niepokazany daje poziom losowy (0,14–0,36 surowo).

**64 obiekty:** obiekty obecne w pamięci 1,00, wyrzucone ok. 0,25 (losowo). Ta sama sieć z 64 miejscami: 1,00.
To ograniczenie **pojemności**, nie mechanizmu. Aktualizacje wag i powtórki nie uratowały wyrzuconych.

## Tylko konsekwencje (4 obiekty, retencja)

| Prób na obiekt | Z | O | ZM | HW | H | M |
|---|---|---|---|---|---|---|
| 4 | 0,53 | 0,48 | 0,87 | 0,78 | 0,83 | 1,00 |
| 16 | 0,51 | 0,49 | 0,92 | 0,82 | 0,85 | 1,00 |
| 64 | 0,50 | 0,57 | 0,92 | 0,88 | 0,87 | 1,00 |

Jakość eksploracji (najlepsza decyzja z własnej historii; optimum 1,00): Z ok. 0,73, O 0,76–0,84, warianty z pamięcią
0,95–1,00. Przypadki z jedną próbą są **nierozstrzygające**: mała różnica do losowego i mało pytań (wyniki od 0,00 do
1,41).

## Koszty

- Trening wrodzony (CPU-minuty na seed): Z 6–10, ZM 8–17; w limicie 30. M: zaprojektowana ręcznie.
- Rzeczywiste doświadczenia: jak w tabelach. Powtórki: tylko H, 4 na doświadczenie. Aktualizacje wag: O i HW 1, H 5.
- CPU w życiu, **orientacyjnie** (PyTorch, jedna próbka, 6 przebiegów równolegle, bez kosztu pytań), ms na tick:
  M ok. 0,01, Z 0,11, O 0,26–0,36, ZM ok. 0,37, HW 0,68–0,81, H 1,9–2,3. Budżet 0,4: HW i H wyraźnie ponad.
- Czas obliczeń pilota: ok. 26 min treningu i ok. 25 min oceny; w limicie 3 godzin.

## Co z tego wynika

- Różnicę ≥ 0,2 daje **pamięć jawna**: jedno doświadczenie wystarcza do 16 obiektów (cel 1–2 spełniony).
- Uczenie wag bez pamięci potrzebuje ok. 16 powtórzeń; to poza celem.
- Przy samej nagrodzie ZM osiąga próg przy 4 próbach na obiekt; bez pamięci próg nie jest osiągnięty do 64.
- ZM, HW i H: różnice poniżej 0,2, więc o aktualizacjach i powtórkach **nie ma wniosku**.

## Ograniczenia

- Sama pamięć bez sieci (M) wygrywa prawie wszędzie: to zadanie nie wymaga uczonej sieci. Reguła zapisu i dopasowanie
  identycznego kodu są dane; kody są czyste.
- Krok uczenia dla HW i H dobierano na przypadkach mieszczących się w pamięci, więc dobór nie mógł nagrodzić
  utrwalania. Dodatkowe sprawdzenie po wynikach (64 obiekty, kroki 0,03 i 0,3) też nie uratowało wyrzuconych, a 0,3
  psuło korzystanie z pamięci.
- Krótkie przerwy: nic o retencji w tickach. 3 seedy.

## Błędy znalezione przy przeglądzie

Przed treningiem: brak seeda inicjalizacji, różna skala kluczy pamięci, nadpisywany bufor odczytu. Przed oceną:
powtórki ze stanu po doświadczeniu. Po pierwszej ocenie: granica w trybie nagrody 4 razy za mała przy 4 obiektach;
tryb nagrody policzono od nowa, razem z doborem kroku. Wyniki sprzed poprawki są w archiwum w osobnym katalogu.

## Korekta 2026-12-13

Przegląd kodu znalazł błędy. Całość przeliczono tymi samymi wagami, na `val`, razem z doborem kroku
([surowe wyniki i skrypty](few-shot/pilot-20261213-fixed.tar.xz), bez wag: są w archiwum z 2026-12-08).

- Krok uczenia HW i H czytał **pustą** pamięć, a powtórki H używały stanu innego doświadczenia.
- Koszt życia zawierał koszt pytań ewaluacji; granica dla obiektu nigdy niepokazanego była za wysoka.
- Dobrany krok w trybie nagrody: HW 0,03 (było 0,3), H 0,003 (było 0,3).

Zmiana wniosku: przy samej nagrodzie HW i H **nie** są lepsze od ZM (0,88 i 0,87 wobec 0,92 przy 64 próbach; różnica
poniżej 0,2, więc bez wniosku). Wniosek o pamięci jawnej się nie zmienił. Poprzednie liczby: historia tego pliku.
