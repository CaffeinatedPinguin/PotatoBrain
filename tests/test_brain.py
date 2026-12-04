"""Testy Twojego mózgu (sim/brain.py).

Uruchom:  docker compose run --rm potato python -m unittest tests.test_brain -v

Wszystkie liczby pochodzą z przykładu z lekcji: Bartek jest głodny (0.6), trochę zmęczony (0.2),
nie boi się (0.0) i właśnie jest burza (1.0).
"""

import unittest

from sim.brain import forward, learn, softmax

BARTEK_INPUTS = [0.6, 0.2, 0.0, 1.0]


def bartek_weights():
    return [
        [0.1, -0.3, -0.2, -0.8],  # PRACUJ
        [-0.1, 0.5, 0.3, 0.2],  # ODPOCZYWAJ
        [0.9, 0.0, -0.1, 0.0],  # JEDZ
    ]


def bartek_biases():
    return [0.4, 0.0, -0.2]


class Lekcja1Forward(unittest.TestCase):
    def test_wyniki_bartka_z_lekcji(self):
        scores = forward(bartek_weights(), bartek_biases(), BARTEK_INPUTS)
        for got, want in zip(scores, [-0.4, 0.24, 0.34]):
            self.assertAlmostEqual(got, want, places=6)

    def test_trzy_wyniki_po_jednym_na_akcje(self):
        self.assertEqual(len(forward(bartek_weights(), bartek_biases(), BARTEK_INPUTS)), 3)

    def test_przy_zerowych_wejsciach_zostaje_sam_bias(self):
        scores = forward(bartek_weights(), bartek_biases(), [0.0, 0.0, 0.0, 0.0])
        for got, want in zip(scores, bartek_biases()):
            self.assertAlmostEqual(got, want, places=6)

    def test_forward_nie_zmienia_wag(self):
        weights, biases = bartek_weights(), bartek_biases()
        forward(weights, biases, BARTEK_INPUTS)
        self.assertEqual(weights, bartek_weights())
        self.assertEqual(biases, bartek_biases())


class Lekcja2Softmax(unittest.TestCase):
    def test_szanse_bartka_z_lekcji(self):
        probs = softmax([-0.4, 0.24, 0.34])
        for got, want in zip(probs, [0.2003, 0.3799, 0.4198]):
            self.assertAlmostEqual(got, want, places=4)

    def test_szanse_sumuja_sie_do_jedynki(self):
        self.assertAlmostEqual(sum(softmax([2.0, -1.0, 0.5])), 1.0, places=9)

    def test_rowne_wyniki_daja_rowne_szanse(self):
        for p in softmax([0.7, 0.7, 0.7]):
            self.assertAlmostEqual(p, 1 / 3, places=9)

    def test_wiekszy_wynik_daje_wieksza_szanse(self):
        probs = softmax([0.1, 2.0, -1.0])
        self.assertGreater(probs[1], probs[0])
        self.assertGreater(probs[0], probs[2])

    def test_ogromne_wyniki_nie_psuja_obliczen(self):
        probs = softmax([1000.0, 1000.0, 999.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertAlmostEqual(probs[0], probs[1], places=9)


class Lekcja3Learn(unittest.TestCase):
    def setUp(self):
        self.weights, self.biases = bartek_weights(), bartek_biases()
        self.probs = [0.20030380503557765, 0.37987233630199985, 0.4198238586624224]

    def piorun(self):
        """Bartek wybrał PRACUJ (akcja 0) w burzy i poraził go piorun: kara -0.28."""
        learn(self.weights, self.biases, BARTEK_INPUTS, self.probs, 0, -0.28, 1.0)

    def test_kara_obniza_wage_burza_do_pracuj(self):
        self.piorun()
        self.assertAlmostEqual(self.weights[0][3], -1.02391, places=4)

    def test_kara_podnosi_wage_burza_do_innych_akcji(self):
        self.piorun()
        self.assertAlmostEqual(self.weights[1][3], 0.30636, places=4)
        self.assertAlmostEqual(self.weights[2][3], 0.11755, places=4)

    def test_kara_zmienia_biasy(self):
        self.piorun()
        for got, want in zip(self.biases, [0.17609, 0.10636, -0.08245]):
            self.assertAlmostEqual(got, want, places=4)

    def test_wejscie_rowne_zero_nie_zmienia_swojej_wagi(self):
        self.piorun()
        for action in range(3):
            self.assertEqual(self.weights[action][2], bartek_weights()[action][2])

    def test_zerowa_nagroda_niczego_nie_zmienia(self):
        learn(self.weights, self.biases, BARTEK_INPUTS, self.probs, 0, 0.0, 1.0)
        self.assertEqual(self.weights, bartek_weights())
        self.assertEqual(self.biases, bartek_biases())

    def test_nagroda_podnosi_szanse_wybranej_akcji(self):
        learn(self.weights, self.biases, BARTEK_INPUTS, self.probs, 2, 0.3, 1.0)
        after = softmax(forward(self.weights, self.biases, BARTEK_INPUTS))
        self.assertGreater(after[2], self.probs[2])

    def test_kara_obniza_szanse_wybranej_akcji(self):
        self.piorun()
        after = softmax(forward(self.weights, self.biases, BARTEK_INPUTS))
        self.assertLess(after[0], self.probs[0])


if __name__ == "__main__":
    unittest.main()
