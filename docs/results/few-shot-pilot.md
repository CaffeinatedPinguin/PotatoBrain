# Pilot one-shot / few-shot: wyniki przesiewu

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

2026-12-08. Przesiew: 3 seedy, `val`, 50 strumieni na punkt, bez wpisu `EXP`. **To nie jest dowód.** **Liczby poprawione 2026-12-13**, patrz [Korekta](#korekta-2026-12-13). Plan:
[opis pilota](../specs/few-shot-pilot.md). Surowe wyniki i wagi: [archiwum](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/few-shot/pilot-20261208.tar.xz).

Wynik: 0 = losowo, 1 = najlepsza decyzja możliwa z tej samej historii; mediana z 3 seedów, a przy wnioskach
obok niej wartości per seed i kryterium 3/3. Tabele są w tej skali; surowo tylko tam, gdzie zaznaczono. Próg 0,8.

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

Pytanie o obiekt nigdy niepokazany: surowo 0,14–0,38 przy poziomie losowym 0,25; tolerancja ±0,1 po
normalizacji odpowiada 0,175–0,325 surowo, a poza nią jest 43 z 240 przebiegów (0,14 m.in. M o4r4, HW/H o1r1;
0,38 m.in. HW o64r1). To zaszumiona kontrola, nie „silna”. Per seed (s0/s1/s2), surowo:

- 16 obiektów: Z 0,18/0,32/0,26 · O 0,28/0,24/0,22 · ZM 0,26/0,26/0,22 · HW 0,24/0,20/0,22 · H 0,28/0,22/0,20 · M 0,22.
- 64 obiekty: Z 0,24/0,36/0,34 · O 0,16/0,22/0,16 · ZM 0,24/0,30/0,26 · HW 0,38/0,34/0,32 · H 0,26/0,24/0,28 · M 0,18.
- nagroda, 4 obiekty, 4 / 64 próby: Z 0,34/0,38/0,20 i 0,34/0,36/0,18; ZM 0,32/0,34/0,32 i 0,28/0,32/0,32;
  HW 0,32/0,32/0,32 i 0,24/0,24/0,28; H 0,30/0,34/0,26 i 0,28/0,24/0,26; O 0,36/0,30/0,22 i 0,34/0,36/0,30;
  M 0,20 i 0,24.

Per seed (s0/s1/s2) i kryterium 3/3 dla punktów, na których opierają się wnioski:

- 16 obiektów, 1 doświadczenie: Z 0,29/0,23/0,22 (0/3), O 0,29/0,26/0,26 (0/3), ZM 1,00/1,00/1,00 (3/3).
- 4 obiekty, O: 1 doświadczenie 0,78/0,72/0,70 (0/3); 4 powtórzenia 0,95/0,84/0,77 (2/3);
  16 powtórzeń 0,99/0,97/0,94 (3/3).
- tylko konsekwencje: ZM po 4 próbach 0,87/0,89/0,84 (3/3), Z po 64 0,51/0,50/0,49 (0/3); po 64 próbach
  ZM 0,95/0,92/0,90, HW 0,86/0,90/0,88, H 0,86/0,91/0,87 (wszystkie 3/3).

**64 obiekty:** obiekty obecne w pamięci 1,00; wyrzucone 0,25 **surowo** = 0,00 w skali wyniku (losowo); całość
0,24 w skali wyniku (surowo 0,43) [ZM; HW/H/M podobnie]. Ta sama sieć z 64 miejscami: 1,00.
To ograniczenie **pojemności**, nie mechanizmu. Aktualizacje wag nie uratowały wyrzuconych, a powtórki widzą
tylko miejsca obecne w pamięci, więc nie mogły.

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

- Różnicę ≥ 0,2 daje **pamięć jawna**: jedno doświadczenie wystarcza do 16 obiektów (ZM 3/3, Z i O 0/3).
- Uczenie wag bez pamięci (O): mediana 0,84 już przy 4 powtórzeniach, ale zarejestrowane kryterium 3/3 dopiero
  przy 16 (4: 2/3, 16: 3/3); to poza celem.
- Przy samej nagrodzie ZM osiąga próg przy 4 próbach (mediana 0,87, 3/3); jego wagi też powstały z treningu
  z terminem `expected`, a 4 próby to także poza budżetem 1–2. Bez pamięci (Z) próg nie jest osiągnięty do 64 (0/3).
- ZM, HW i H: różnice poniżej 0,2, więc o aktualizacjach i powtórkach **nie ma wniosku**.

## Ograniczenia

- Sama pamięć bez sieci (M) wygrywa prawie wszędzie: to zadanie nie wymaga uczonej sieci. Reguła zapisu i dopasowanie
  identycznego kodu są dane; kody są czyste.
- Krok uczenia dla HW i H dobierano na przypadkach mieszczących się w pamięci, więc dobór nie mógł nagrodzić
  utrwalania. Dodatkowe sprawdzenie po wynikach (64 obiekty, kroki 0,03 i 0,3) też nie uratowało wyrzuconych, a 0,3
  psuło korzystanie z pamięci.
- Kontrole z planu są niepełne i to luka, nie wyjątek: `RandomAgent`, `FullStore` i `LastConsequence` są w kodzie,
  ale w archiwum nie ma ich wyników; policzono tylko M i obiekt niepokazany. Dla `shuffled` granica 1,0 psuje
  normalizację, lecz kontrola ma dać 0,25 **surowo**, więc da się ją zmierzyć bez normalizacji. Właściciel
  zaakceptował ten brak (2026-12-13) wyłącznie jako ograniczenie niepełnego przesiewu; przesiew nie jest
  kompletny i nie będzie powtarzany.
- Normalizacja używa średniej trafności i średniej granicy, a nie średniej `(trafienie − 0,25)/(granica − 0,25)`
  po pytaniach; wynik może się różnić (przykład: 0,33 vs −0,20), więc liczby znormalizowane są przybliżeniem,
  a próg 0,8 bez zmian.
- Archiwum 2026-12-13 zawiera skrypty (`all.sh`, `ev.sh`), `lr.txt`, JSON-y per seed (`measure`, `slots64`, `tune`)
  i `report.js`; pozwala sprawdzić procedurę i wyniki (dobór na `tune`, 20 strumieni; pomiar na `measure`,
  50 strumieni, 3 seedy). Wag w nim nie ma (są w archiwum 2026-12-08), więc pełne odtworzenie wymaga obu archiwów.
- W trybie „tylko konsekwencje” **offline'owy trening Z i ZM** dostaje dodatkowo po jednym terminie 0/1 za
  losową akcję w każdym pytaniu poza `unseen`; to sygnał bandytowy spoza doświadczeń strumienia, a nie nagroda
  za wybraną akcję. O/HW/H startują z tych wag, a ich aktualizacje online używają tylko doświadczeń. To
  odstępstwo od planu (spec: wyłącznie nagroda za wybraną akcję), zaakceptowane przez
  właściciela (2026-12-13) wyłącznie jako ograniczenie niepełnego przesiewu, bez poprawek i powtórek.
- Krótkie przerwy: nic o retencji w tickach. 3 seedy.

## Błędy znalezione przy przeglądzie

Przed treningiem: brak seeda inicjalizacji, różna skala kluczy pamięci, nadpisywany bufor odczytu. Przed oceną:
powtórki ze stanu po doświadczeniu. Po pierwszej ocenie: granica w trybie nagrody 4 razy za mała przy 4 obiektach;
tryb nagrody policzono od nowa, razem z doborem kroku. Wyniki sprzed poprawki są w archiwum w osobnym katalogu.

## Korekta 2026-12-13

Przegląd kodu znalazł błędy. Całość przeliczono tymi samymi wagami, na `val`, razem z doborem kroku
([surowe wyniki i skrypty](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/few-shot/pilot-20261213-fixed.tar.xz), bez wag: są w archiwum z 2026-12-08).

- Krok uczenia HW i H czytał **pustą** pamięć, a powtórki H używały stanu innego doświadczenia.
- Koszt życia zawierał koszt pytań ewaluacji; granica dla obiektu nigdy niepokazanego była za wysoka.
- Dobrany krok w trybie nagrody: HW 0,03 (było 0,3), H 0,003 (było 0,3).

Zmiana wniosku: przy samej nagrodzie HW i H **nie** są lepsze od ZM (0,88 i 0,87 wobec 0,92 przy 64 próbach; różnica
poniżej 0,2, więc bez wniosku). Wniosek o pamięci jawnej się nie zmienił. Poprzednie liczby: historia tego pliku.

## Replay and consolidation

- Partly fixed before the 2026-12-13 run ([Korekta](#korekta-2026-12-13)): the HW/H update now reads the memory
  (`fs_online.play` passes it to `_update`), and H replays with the state of the stored place (`snapshots[stored]`),
  not another experience's. The earlier "replays from the state after the experience" fix was not enough: H used
  another place's state until this run.
- Still open: the memory view is not historical. `Memory.view` copies the current codes/values and filters by the
  current tick (`fs_data.py`), and `write` overwrites the oldest slot; after the 17th code a replay loses what that
  place saw, and the overwriting update loses the replaced entry (`write` runs before `_update`). H and HW rows at
  64 objects with 16 slots stay affected; 4/16 objects have no eviction.
- Invalidated: every HW and H row from the 2026-12-08 archive. Z, ZM and M do not update weights online; O updates
  without a memory and does not replay, so the other rows stand.
- Still open (`fs_online.play`): the draw is with replacement and includes the place just written, so H's four
  replays may hit one place; only H replays, so HW → H does not isolate replay of older memories.
- Still open: replays run only at a write tick, inside the online loop; no idle or offline phase, so nothing here
  tests sleep-like consolidation.
- Still open: `replay_rng` (`fs_eval.py`) is seeded from `val` and the stream index, not the run seed, so all three
  seeds replay the same slot order.
- Missing controls (see [Ograniczenia](#ograniczenia)): no `RandomAgent`, `FullStore`, `LastConsequence` or
  `shuffled` results; `unseen` is noisy. Replay does not substitute for them.
- **Consolidation: unresolved.** At 64 objects capacity confounds the comparison; with-replacement sampling
  affects H alone; at 4/16 objects ZM, HW and H stay within 0.2. Needs a registered run, not this PR.

## Research validity (after)

- **0. Wartość informacji.** Przesiew pokazuje, że pamięć jawna daje ≥ 0,2 przy 16 obiektach, a same wagi nie
  mieszczą się w budżecie 1–2 doświadczeń; to kierunek, nie dowód.
- **1. Twierdzenie i granice.** Wynik wspiera skojarzenie nowego obiektu z akcją w jednej rodzinie; nie mówi
  o nowych umiejętnościach, długim życiu ani o mechanizmie poza 16 obiektami.
- **2. Skróty i przeciek.** Kody są czyste i losowe, bez stałych pozycji; w trybie nagrody offline'owy trening
  Z i ZM dostaje jednak sygnał z `expected` (wyżej), więc „tylko konsekwencje” nie jest czystą nagrodą, a ZM
  też jest nim dotknięty.
- **3. Kontrole.** M jest silna; `unseen` jest zaszumiony (0,14–0,38 surowo, 43/240 poza ±0,1). Brak losowego,
  pełnego magazynu, ostatniej i przetasowanej konsekwencji; to osłabia wnioski o mechanizmie.
- **4. Trudność.** 1–16 obiektów to sufit dla ZM/HW/H; 16 różnicuje ZM od Z/O, a 64 różnicuje pojemność.
  Różnice ZM/HW/H pozostają < 0,2 i są nierozstrzygające.
- **5. Uczciwość porównania.** Te same strumienie i seedy; nadzór różni się trybem; O/HW/H dobierano na `tune`,
  M jest ręczna; koszty podane osobno.
- **6. Generalizacja.** Tylko nowe seedy/strumienie i dwa rozmiary, nie nowe rodziny zadań.
- **7. Niepewność.** Per seed tylko dla punktów wnioskowych; krzywe uczenia są w `manifest.json` treningu
  (`curve`), których nie ma w archiwum poprawionym. Timeouty nie dotyczą: wszystkie przebiegi zmieściły się
  w limicie (ok. 26 + 25 min).
- **8. Długie życie i koszt.** Krótkie przerwy, brak retencji w tickach; koszty CPU w sekcji Koszty.
- **9. Następny test.** Tego przesiewu nie powtarzamy (decyzja właściciela 2026-12-13); konsolidacja pozostaje
  nierozstrzygnięta i wymaga osobnego eksperymentu.
