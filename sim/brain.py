"""Mózg ludka — TWÓJ kod.

Ten plik piszesz Ty. Reszta projektu (świat, serwer, wizualizacja) woła te trzy funkcje,
więc gdy testy przejdą, osada ożyje z Twoim mózgiem w środku.

Jak pracować:
  1. Przeczytaj lekcję (docs/learn/01-neuron.md, 02-softmax.md, 03-nagroda-i-uczenie.md).
  2. Uruchom testy:  docker compose run --rm potato python -m unittest tests.test_brain
  3. Pisz funkcję, aż jej testy przejdą. Utknąłeś? Zapytaj Claude o podpowiedź.

Zasady tego pliku (żeby kod działał później na ESP32 w MicroPythonie):
  - tylko zwykłe listy i liczby, bez numpy,
  - wolno używać `import math` (np. math.exp).

Kształt danych (zawsze ta sama kolejność):
  inputs  = [glod, zmeczenie, strach, burza]          -> 4 liczby
  weights = [[4 wagi PRACUJ],                          -> 3 listy po 4 liczby
             [4 wagi ODPOCZYWAJ],                         weights[akcja][wejscie]
             [4 wagi JEDZ]]
  biases  = [bias PRACUJ, bias ODPOCZYWAJ, bias JEDZ]  -> 3 liczby
  scores  = wynik (suma) każdej akcji                  -> 3 liczby
  probs   = szansa każdej akcji, sumują się do 1       -> 3 liczby
"""

import math  # przyda się w softmax (math.exp)

INPUTS = ["glod", "zmeczenie", "strach", "burza"]
ACTIONS = ["PRACUJ", "ODPOCZYWAJ", "JEDZ"]


def forward(weights, biases, inputs):
    """Lekcja 1: neuron = suma ważona wejść + bias.

    Dla każdej akcji policz jej wynik (score):
        wynik = każde wejście razy jego waga dla tej akcji, wszystko dodane, plus bias akcji.

    Zwróć listę 3 wyników w kolejności ACTIONS.
    Nic nie zmieniaj w weights ani biases.
    """
    raise NotImplementedError("Twoja kolej! Lekcja: docs/learn/01-neuron.md")


def softmax(scores):
    """Lekcja 2: zamień wyniki na szanse.

    Każdy wynik zamień na e do potęgi wyniku (math.exp), a potem podziel przez sumę
    wszystkich takich liczb. Szanse muszą być dodatnie i sumować się do 1.

    Pułapka: math.exp(1000) to za duża liczba. Lekcja 2 pokazuje prosty trik,
    który to naprawia i nie zmienia wyniku (jest na to osobny test).
    """
    raise NotImplementedError("Twoja kolej! Lekcja: docs/learn/02-softmax.md")


def learn(weights, biases, inputs, probs, action, reward, lr):
    """Lekcja 3: nagroda zmienia wagi.

    action - numer wybranej akcji (0, 1 albo 2),
    probs  - szanse, z jakimi ludek wybierał (wynik softmax sprzed decyzji),
    reward - nagroda (dodatnia) albo kara (ujemna),
    lr     - learning rate, czyli jak duże kroki robi nauka.

    Dla każdej akcji a:
        sygnał = lr * reward * (1 jeśli a to wybrana akcja, inaczej 0  minus  probs[a])
        każda waga a: dodaj sygnał razy wejście tej wagi,
        bias a: dodaj sam sygnał.

    Zmieniaj weights i biases w miejscu (na tych samych listach). Nic nie zwracaj.
    """
    raise NotImplementedError("Twoja kolej! Lekcja: docs/learn/03-nagroda-i-uczenie.md")
