"""ag.py için testler."""
import unittest

import numpy as np

from ag import SinirAgi, capraz_entropi, relu, softmax


class TestIleri(unittest.TestCase):
    def test_relu_negatifleri_sifirlar(self):
        np.testing.assert_array_equal(relu(np.array([-2.0, 0.0, 3.0])), [0.0, 0.0, 3.0])

    def test_softmax_satirlari_bire_toplanir(self):
        p = softmax(np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]))
        np.testing.assert_allclose(p.sum(axis=1), [1.0, 1.0])
        np.testing.assert_allclose(p[1], [1 / 3, 1 / 3, 1 / 3])

    def test_softmax_buyuk_degerlerde_tasmaz(self):
        p = softmax(np.array([[1000.0, 1001.0, 1002.0]]))
        self.assertFalse(np.isnan(p).any())
        np.testing.assert_allclose(p, softmax(np.array([[0.0, 1.0, 2.0]])))

    def test_capraz_entropi_dogru_tahminde_kucuk(self):
        p = np.array([[0.9, 0.1], [0.2, 0.8]])
        self.assertAlmostEqual(
            capraz_entropi(p, np.array([0, 1])), -(np.log(0.9) + np.log(0.8)) / 2
        )

    def test_ileri_cikis_boyutu_ve_olasilik(self):
        ag = SinirAgi(giris=4, gizli=5, cikis=3, tohum=0)
        p = ag.ileri(np.random.default_rng(1).random((6, 4)))
        self.assertEqual(p.shape, (6, 3))
        np.testing.assert_allclose(p.sum(axis=1), np.ones(6))

    def test_ayni_tohum_ayni_agirliklar(self):
        np.testing.assert_array_equal(SinirAgi(tohum=3).W1, SinirAgi(tohum=3).W1)


if __name__ == "__main__":
    unittest.main()
