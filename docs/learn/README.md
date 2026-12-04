# Nauka — od czego zacząć

Ten folder to krótka, czytana wersja lekcji. Pełna wersja z animacjami i suwakami będzie w
aplikacji (zakładka „Nauka”). Kolory i ikony są wszędzie takie same: [legenda](../specs/visual-language.md).

![Mapa pojęć](img/mapa-pojec.svg)

## Kolejność

| Krok | Lekcja | Co robisz |
|---|---|---|
| 0 | [Mapa pojęć](00-mapa-pojec.md) | patrzysz na obrazek całości, nic nie piszesz |
| 1 | [Neuron](01-neuron.md) | piszesz `forward` w `sim/brain.py` |
| 2 | [Softmax](02-softmax.md) | piszesz `softmax` |
| 3 | [Nagroda i uczenie](03-nagroda-i-uczenie.md) | piszesz `learn` i osada ożywa |
| — | [Co ludek pamięta](05-pamiec-ludka.md) | czytasz w dowolnej chwili: wagi, stan, historia, kontekst |
| — | [Słownik](slownik.md) | zaglądasz, gdy trafisz na nowe słowo |

Lekcja 4 („Obserwacja i eksperymenty”) pojawi się, gdy aplikacja będzie gotowa.

## Jak uruchamiać testy

```powershell
docker compose run --rm potato python -m unittest tests.test_brain -v
```

Każdy test ma polską nazwę i mówi, czego oczekuje. Testy lekcji 2 i 3 korzystają z `forward`, więc
idź po kolei. Utknąłeś? Zapytaj Claude o podpowiedź: dostaniesz wskazówkę, nie gotowy kod.
