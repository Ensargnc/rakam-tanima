"""egit.py için testler (gerçek MNIST yerine küçük yapay veriyle)."""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from ag import SinirAgi
from unittest import mock

from egit import dogruluk, egit, main


def uc_kume(n=301, tohum=0):
    """2 boyutlu düzlemde birbirinden iyi ayrılmış 3 nokta kümesi."""
    rng = np.random.default_rng(tohum)
    merkezler = np.array([[0.0, 3.0], [-3.0, -2.0], [3.0, -2.0]])
    y = rng.integers(0, 3, size=n)
    X = merkezler[y] + rng.normal(scale=0.6, size=(n, 2))
    return X, y


class SahteAg:
    def tahmin(self, X):
        return np.array([0, 1, 1, 2])


class TestEgit(unittest.TestCase):
    def test_dogruluk(self):
        self.assertAlmostEqual(dogruluk(SahteAg(), np.zeros((4, 2)), np.array([0, 1, 2, 2])), 0.75)

    def test_egitim_basit_veriyi_ogrenir(self):
        # 301 örnek, 64'e tam bölünmez: son batch'in eksik kalması da denenmiş olur
        X, y = uc_kume()
        with redirect_stdout(io.StringIO()):
            gecmis = egit(SinirAgi(2, 16, 3, tohum=0), X, y, tur=30, batch=64, ogrenme_hizi=0.1)
        self.assertEqual(len(gecmis), 30)
        self.assertGreater(gecmis[-1]["egitim_dogruluk"], 0.9)
        self.assertLess(gecmis[-1]["kayip"], gecmis[0]["kayip"])
        self.assertIsNone(gecmis[-1]["test_dogruluk"])

    def test_her_ornek_turda_bir_kez_kullanilir(self):
        X, y = uc_kume()
        ag = SinirAgi(2, 16, 3, tohum=0)
        gorulen = []
        asil_geri = ag.geri

        def sayan_geri(etiketler):
            gorulen.append(len(etiketler))
            return asil_geri(etiketler)

        ag.geri = sayan_geri
        with redirect_stdout(io.StringIO()):
            egit(ag, X, y, tur=1, batch=64)
        # 301 = 64 + 64 + 64 + 64 + 45  ->  5 güncelleme, toplam 301 örnek
        self.assertEqual(gorulen, [64, 64, 64, 64, 45])

    def test_test_verisi_verilirse_test_dogrulugu_yazilir(self):
        X, y = uc_kume()
        cikti = io.StringIO()
        with redirect_stdout(cikti):
            gecmis = egit(SinirAgi(2, 16, 3, tohum=0), X, y, tur=2, X_test=X, y_test=y)
        self.assertIsNotNone(gecmis[-1]["test_dogruluk"])
        self.assertIn("Tur  2/2", cikti.getvalue())

    def test_indirme_hatasinda_dokum_degil_mesaj(self):
        cikti = io.StringIO()
        hata = RuntimeError("MNIST indirilemedi: x. İnternet bağlantını kontrol et.")
        with mock.patch("veri.mnist_yukle", side_effect=hata), redirect_stdout(cikti):
            sonuc = main()
        self.assertEqual(sonuc, 1)
        self.assertIn("indirilemedi", cikti.getvalue())


if __name__ == "__main__":
    unittest.main()
