# Architektura

Tylko laboratorium jest teraz budowane ([projekt](../specs/intelligence-lab.md)). Reszta to
granice, których lab nie może zamknąć. Technologie komponentów docelowych są nierozstrzygnięte.

## Komponenty docelowe

| Komponent | Odpowiada za | Gdy padnie |
|---|---|---|
| Silnik świata | ticki, prawa, mieszkańcy, zapis stanu | nic nie żyje; wraca z ostatniego zapisu |
| Event Recorder | trwała historia zdarzeń i stanów | silnik działa dalej i buforuje z limitem |
| Live Viewer | podgląd, renderowany u obserwatora | bez wpływu |
| Observatory | biografie, kronika, muzeum, kopie światów | bez wpływu |
| Gateway | kontakt wysp (później) | wyspy żyją osobno |
| AI Scientist | analiza i hipotezy (dużo później) | bez wpływu |

## Moduły poznawcze mieszkańca

Fizjologia i odruchy → percepcja lokalna → pamięci (osobne rodzaje) → polityka (np. GRU) ⇄
asynchroniczny planer → działanie. Uczenie i sen zmieniają tylko stan tego mieszkańca. Każdy moduł
poza fizjologią i percepcją można wyłączyć albo zastąpić; lab sprawdza, czy zasłużył na miejsce.

## Niezmienniki

- Silnik nie czeka na inferencję; spóźniony plan można odrzucić.
- Wynik pracy asynchronicznej jest zdarzeniem z numerem ticka, więc historię da się odtworzyć.
- Obserwacja mieszkańca nie zawiera niczego, czego nie mógł postrzec.
- Genotyp, fenotyp, fizjologia i stan poznawczy to osobne dane.
- Schematy sensorów, operacji, modeli i zapisów mają wersje; migracja ma test regresji.
- Zapis jest atomowy i obejmuje cały stan potrzebny do wznowienia, także części „wrodzone”.
- Umiejętność to dane dla ograniczonego interpretera, nigdy kod hosta.
