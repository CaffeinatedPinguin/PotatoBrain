# Co ludek pamięta, a czego nie

To częste źródło nieporozumień, więc osobna strona. W sieciach neuronowych „pamięć” znaczy kilka
różnych rzeczy:

![Pamięć ludka](img/pamiec.svg)

| | Co to | Gdzie jest | Jak szybko się zmienia |
|---|---|---|---|
| 🧠 **Wagi** | czego się nauczył, np. „w burzy praca boli” | w mózgu (15 liczb) | powoli, po każdej nagrodzie |
| 🍞💤😨 **Stan** | jak się czuje teraz | wejścia sieci | co godzinę |
| 📜 **Historia** | zapis wszystkich godzin, decyzji i zmian wag | w bazie danych, **dla Ciebie** | rośnie co godzinę |
| ⏪ **Kontekst** | „co było przed chwilą”, np. „godzinę temu był piorun” | **w etapie 1 go nie ma** | zobaczysz w etapie 2b |

## Najważniejsze

- Ludek w etapie 1 **nie pamięta poprzedniej godziny**. Za każdym razem patrzy tylko na 4 wejścia
  z tej chwili. Dwie identyczne sytuacje dają identyczne szanse, niezależnie od tego, co było wcześniej.
- Jedyny ślad przeszłości to **wagi** (czego się nauczył) i **stan** (np. strach, który opada
  powoli po piorunie). Strach to wejście, a nie pamięć w mózgu.
- **Historia nie jest pamięcią ludka.** To Twój pamiętnik obserwatora: dzięki niej widzisz, jak
  wagi zmieniały się w czasie. Ludek nigdy jej nie czyta.
- **Kontekst** dojdzie w etapie 2b: ludek dostanie dodatkowe wejścia z poprzedniej godziny (sieć
  rekurencyjna). Wtedy porównasz ludka z kontekstem i bez niego.

Jak to wiąże się z modelami językowymi (np. czatem): ich „wagi” to wiedza z treningu, a „kontekst”
to rozmowa, którą widzą teraz. Po zakończeniu rozmowy kontekst znika, a wagi zostają. Twój ludek ma
na razie tylko wagi.
