"""onisleme.py için testler."""
import os
import unittest

import numpy as np

from onisleme import kirp, mnist_bicimine_getir, olcekle
from veri import AGIRLIK_YOLU, DOSYALAR, VERI_KLASORU


def halka(tuval, merkez_satir, merkez_sutun, yaricap, kalinlik):
    """Tuvale bir halka (0 rakamına benzer bir şekil) çizer."""
    satir, sutun = np.mgrid[0:tuval.shape[0], 0:tuval.shape[1]]
    uzaklik = np.hypot(satir - merkez_satir, sutun - merkez_sutun)
    tuval[np.abs(uzaklik - yaricap) < kalinlik] = 1.0
    return tuval


def kutle_merkezi(resim):
    satir, sutun = np.mgrid[0:resim.shape[0], 0:resim.shape[1]]
    toplam = resim.sum()
    return (satir * resim).sum() / toplam, (sutun * resim).sum() / toplam


class TestKirpOlcekle(unittest.TestCase):
    def test_kirp_bos_none(self):
        self.assertIsNone(kirp(np.zeros((280, 280))))

    def test_kirp_sinir_kutusu(self):
        t = np.zeros((280, 280))
        t[50:90, 100:120] = 1.0
        self.assertEqual(kirp(t).shape, (40, 20))

    def test_olcekle_birler_bir_kalir(self):
        c = olcekle(np.ones((40, 20)), 20, 10)
        self.assertEqual(c.shape, (20, 10))
        np.testing.assert_allclose(c, 1.0)

    def test_olcekle_toplam_oranli(self):
        r = np.random.default_rng(0).random((37, 23))
        c = olcekle(r, 20, 12)
        self.assertEqual(c.shape, (20, 12))
        self.assertAlmostEqual(c.sum(), r.sum() * (20 / 37) * (12 / 23))

    def test_olcekle_buyutur(self):
        np.testing.assert_allclose(olcekle(np.ones((1, 1)), 20, 20), np.ones((20, 20)))


class TestMnistBicimi(unittest.TestCase):
    def test_bos_tuval_none(self):
        self.assertIsNone(mnist_bicimine_getir(np.zeros((280, 280))))

    def test_cikti_bicimi(self):
        c = mnist_bicimine_getir(halka(np.zeros((280, 280)), 140, 140, 60, 10))
        self.assertEqual(c.shape, (784,))
        self.assertGreaterEqual(c.min(), 0.0)
        self.assertLessEqual(c.max(), 1.0)

    def test_kutle_merkezi_ortada(self):
        # Ortası dolu olmayan, yamuk bir şekil: sınır kutusunun merkezi ile
        # kütle merkezi farklı olsun ki ortalama gerçekten denensin
        t = np.zeros((280, 280))
        t[40:200, 60:80] = 1.0
        t[40:60, 60:220] = 1.0
        c = mnist_bicimine_getir(t).reshape(28, 28)
        r, s = kutle_merkezi(c)
        self.assertLess(abs(r - 14), 1.0)
        self.assertLess(abs(s - 14), 1.0)

    def test_yer_fark_etmez(self):
        a = mnist_bicimine_getir(halka(np.zeros((280, 280)), 60, 60, 40, 8))
        b = mnist_bicimine_getir(halka(np.zeros((280, 280)), 220, 210, 40, 8))
        np.testing.assert_allclose(a, b)

    def test_boyut_az_fark_eder(self):
        a = mnist_bicimine_getir(halka(np.zeros((280, 280)), 140, 140, 50, 8))
        b = mnist_bicimine_getir(halka(np.zeros((280, 280)), 140, 140, 100, 16))
        self.assertLess(np.abs(a - b).mean(), 0.05)

    def test_ince_cizgi_kaybolmaz(self):
        t = np.zeros((280, 280))
        t[20:260, 138:141] = 1.0  # dikey, ince bir "1"
        c = mnist_bicimine_getir(t)
        self.assertGreater(c.reshape(28, 28).max(), 0.5)

    def test_tek_nokta_hata_vermez(self):
        t = np.zeros((280, 280))
        t[100, 100] = 1.0
        self.assertEqual(mnist_bicimine_getir(t).shape, (784,))

    @unittest.skipUnless(
        os.path.exists(os.path.join(VERI_KLASORU, DOSYALAR["test_resim"]))
        and os.path.exists(AGIRLIK_YOLU),
        "MNIST verisi ya da eğitilmiş ağırlıklar yok",
    )
    def test_gercek_rakamlar_bozulmaz(self):
        """Gerçek MNIST rakamlarını fareyle çizilmiş gibi büyütüp rastgele yere koyarız.

        Ön işleme doğruysa, ağ bunları yine neredeyse orijinal kadar iyi tanır.
        """
        from ag import SinirAgi
        from veri import mnist_yukle

        _, (X_test, y_test) = mnist_yukle()
        ag = SinirAgi.yukle(AGIRLIK_YOLU)
        rng = np.random.default_rng(0)

        girdiler = []
        for resim in X_test[:500]:
            kat = rng.integers(5, 10)  # 5-9 kat büyüt
            buyuk = olcekle(resim.reshape(28, 28), 28 * kat, 28 * kat)
            tuval = np.zeros((280, 280))
            r0 = rng.integers(0, 280 - buyuk.shape[0] + 1)
            s0 = rng.integers(0, 280 - buyuk.shape[1] + 1)
            tuval[r0:r0 + buyuk.shape[0], s0:s0 + buyuk.shape[1]] = buyuk
            girdiler.append(mnist_bicimine_getir(tuval))

        dogruluk = (ag.tahmin(np.array(girdiler)) == y_test[:500]).mean()
        self.assertGreaterEqual(dogruluk, 0.93)


if __name__ == "__main__":
    unittest.main()
