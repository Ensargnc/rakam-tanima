"""olc.py için testler."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from ag import SinirAgi
from olc import bol, main, olc


def sahte_veri(n, tohum):
    rng = np.random.default_rng(tohum)
    return rng.random((n, 784)), rng.integers(0, 10, size=n)


class TestBol(unittest.TestCase):
    def test_bol_boyut_ve_ayrik(self):
        X = np.arange(50 * 784, dtype=float).reshape(50, 784)  # her satır farklı
        y = np.arange(50) % 10
        Xe, ye, Xt, yt = bol(X, y)
        self.assertEqual((len(ye), len(yt)), (40, 10))
        egitim = {tuple(r[:3]) for r in Xe}
        test = {tuple(r[:3]) for r in Xt}
        self.assertEqual(egitim & test, set())       # kesişmez
        self.assertEqual(len(egitim | test), 50)     # hiçbiri kaybolmaz
        np.testing.assert_array_equal(bol(X, y)[0], Xe)  # aynı tohum, aynı bölme


class TestOlc(unittest.TestCase):
    def setUp(self):
        self._gecici = tempfile.TemporaryDirectory()
        self.ag_yolu = os.path.join(self._gecici.name, "ag.npz")
        SinirAgi(tohum=0).kaydet(self.ag_yolu)
        self.Xk, self.yk = sahte_veri(30, 1)
        self.Xm, self.ym = sahte_veri(200, 2)

    def tearDown(self):
        self._gecici.cleanup()

    def test_olc_test_cizimlerini_egitimde_kullanmaz(self):
        gorulen = []

        def sahte_ince_ayar(ag, X_kisisel, y_kisisel, *argumanlar, **secenekler):
            gorulen.append(X_kisisel.copy())

        with mock.patch("olc.ince_ayar", side_effect=sahte_ince_ayar):
            olc(self.ag_yolu, self.Xk, self.yk, self.Xm, self.ym, self.Xm, self.ym)

        _, _, Xt, _ = bol(self.Xk, self.yk)
        egitimde = {r.tobytes() for r in gorulen[0]}
        self.assertEqual(len(gorulen[0]), 24)
        self.assertFalse(any(r.tobytes() in egitimde for r in Xt))

    def test_olc_sonuc_anahtarlari(self):
        sonuc = olc(self.ag_yolu, self.Xk, self.yk, self.Xm, self.ym, self.Xm, self.ym)
        for anahtar in ["kisisel_once", "kisisel_sonra", "mnist_once", "mnist_sonra"]:
            self.assertGreaterEqual(sonuc[anahtar], 0.0)
            self.assertLessEqual(sonuc[anahtar], 1.0)
        self.assertEqual((sonuc["egitim_sayisi"], sonuc["test_sayisi"]), (24, 6))

    def test_tekrarlanan_cizimler_sizmaz(self):
        # Her çizim iki kez kaydedilmiş (aynı çizimde düğmeye iki kez basılmış gibi)
        X = np.vstack([self.Xk, self.Xk])
        y = np.concatenate([self.yk, self.yk])
        gorulen = []

        def sahte_ince_ayar(ag, X_kisisel, *argumanlar, **secenekler):
            gorulen.append(X_kisisel.copy())

        with mock.patch("olc.ince_ayar", side_effect=sahte_ince_ayar):
            sonuc = olc(self.ag_yolu, X, y, self.Xm, self.ym, self.Xm, self.ym)
        egitimde = {r.tobytes() for r in gorulen[0]}
        self.assertEqual(sonuc["tekrar_sayisi"], 30)
        self.assertEqual((sonuc["egitim_sayisi"], sonuc["test_sayisi"]), (24, 6))
        self.assertEqual(len(egitimde), 24)  # eğitimde de tekrar yok
        # 30 farklı çizimin 24'ü eğitimde, kalan 6'sı testte: kesişme olamaz

    def test_cikti_hangi_agin_olculdugunu_soyler(self):
        from kisisel import ornek_ekle

        kayit = os.path.join(self._gecici.name, "v.npz")
        for x, etiket in zip(self.Xk[:25], self.yk[:25]):
            ornek_ekle(x, etiket, kayit)
        cikti = io.StringIO()
        with mock.patch("olc.KISISEL_VERI_YOLU", kayit), \
                mock.patch("olc.AGIRLIK_YOLU", self.ag_yolu), \
                mock.patch("veri.mnist_yukle", return_value=((self.Xm, self.ym), (self.Xm, self.ym))), \
                redirect_stdout(cikti):
            self.assertEqual(main(), 0)
        self.assertIn("İnce ayarlı kopya", cikti.getvalue())
        self.assertIn("pencerede kullandığın kişisel ağ değil", cikti.getvalue())

    def test_az_cizim_mesaji(self):
        bos = os.path.join(self._gecici.name, "yok.npz")
        cikti = io.StringIO()
        with mock.patch("olc.KISISEL_VERI_YOLU", bos), redirect_stdout(cikti):
            self.assertEqual(main(), 1)
        self.assertIn("En az 20", cikti.getvalue())
        self.assertIn("şu an 0", cikti.getvalue())


if __name__ == "__main__":
    unittest.main()
