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


def kucuk_ornek():
    """Testler için küçük bir ağ ve küçük bir veri: 7 örnek, 4 özellik, 3 sınıf."""
    rng = np.random.default_rng(42)
    ag = SinirAgi(giris=4, gizli=5, cikis=3, tohum=0)
    X = rng.normal(size=(7, 4))
    y = np.array([0, 1, 2, 0, 1, 2, 1])
    return ag, X, y


class TestGeri(unittest.TestCase):
    def test_gradyan_kontrolu(self):
        """Geri yayılımın türevlerini sayısal türevle karşılaştırır.

        Sayısal türev, türevin tanımından gelir: bir ağırlığı çok az (eps)
        artır ve azalt, kaybın ne kadar değiştiğine bak:
            (kayip(w + eps) - kayip(w - eps)) / (2 * eps)
        Bu yöntem çok yavaştır (her ağırlık için 2 ileri geçiş), ama
        hatasızdır. Geri yayılım hızlı yoldur. İkisi aynı sonucu vermeli.
        """
        ag, X, y = kucuk_ornek()
        ag.ileri(X)
        gradyanlar = ag.geri(y)

        eps = 1e-5
        for ad in ["W1", "b1", "W2", "b2"]:
            parametre = getattr(ag, ad)
            sayisal = np.zeros_like(parametre)
            for i in np.ndindex(parametre.shape):
                eski = parametre[i]
                parametre[i] = eski + eps
                arti = ag.kayip(X, y)
                parametre[i] = eski - eps
                eksi = ag.kayip(X, y)
                parametre[i] = eski
                sayisal[i] = (arti - eksi) / (2 * eps)

            a, b = gradyanlar[ad], sayisal
            bagil_hata = np.abs(a - b) / np.maximum(1e-8, np.abs(a) + np.abs(b))
            with self.subTest(parametre=ad):
                self.assertLess(bagil_hata.max(), 1e-6)

    def test_gradyan_boyutlari(self):
        ag, X, y = kucuk_ornek()
        ag.ileri(X)
        g = ag.geri(y)
        for ad in ["W1", "b1", "W2", "b2"]:
            self.assertEqual(g[ad].shape, getattr(ag, ad).shape)

    def test_guncelleme_kaybi_dusurur(self):
        ag, X, y = kucuk_ornek()
        ilk_kayip = ag.kayip(X, y)
        for _ in range(200):
            ag.ileri(X)
            ag.guncelle(ag.geri(y), 0.1)
        son_kayip = ag.kayip(X, y)
        self.assertLess(son_kayip, ilk_kayip * 0.5)


class TestKaydet(unittest.TestCase):
    def test_kaydet_yukle_ayni_tahmin(self):
        import os
        import tempfile

        ag, X, y = kucuk_ornek()
        for _ in range(20):  # rastgele başlangıçtan farklı olsun diye biraz eğit
            ag.ileri(X)
            ag.guncelle(ag.geri(y), 0.1)
        with tempfile.TemporaryDirectory() as klasor:
            yol = os.path.join(klasor, "agirliklar.npz")
            ag.kaydet(yol)
            ag2 = SinirAgi.yukle(yol)
        np.testing.assert_array_equal(ag2.tahmin(X), ag.tahmin(X))
        np.testing.assert_array_equal(ag2.W2, ag.W2)
        self.assertEqual(ag2.W1.shape, (4, 5))


if __name__ == "__main__":
    unittest.main()
