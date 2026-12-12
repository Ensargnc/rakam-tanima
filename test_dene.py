"""dene.py için testler."""
import inspect
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from ag import SinirAgi
from dene import ciz, main
from veri import AGIRLIK_YOLU


class TestDene(unittest.TestCase):
    def test_ciz_boyut(self):
        satirlar = ciz(np.random.default_rng(0).random(784)).split("\n")
        self.assertEqual(len(satirlar), 28)
        self.assertTrue(all(len(s) == 28 for s in satirlar))

    def test_ciz_siyah_ve_beyaz(self):
        self.assertEqual(set(ciz(np.zeros(784)).replace("\n", "")), {" "})
        self.assertEqual(set(ciz(np.ones(784)).replace("\n", "")), {"@"})

    def test_agirlik_yoksa_mesaj_verir(self):
        cikti = io.StringIO()
        with redirect_stdout(cikti):
            sonuc = main(agirlik_yolu="yok.npz")
        self.assertEqual(sonuc, 1)
        self.assertIn("python egit.py", cikti.getvalue())

    def test_varsayilan_agirlik_yolu_proje_icinde(self):
        proje = os.path.dirname(os.path.abspath(__file__))
        self.assertEqual(AGIRLIK_YOLU, os.path.join(proje, "agirliklar.npz"))
        self.assertEqual(inspect.signature(main).parameters["agirlik_yolu"].default, AGIRLIK_YOLU)

    def test_indirme_hatasinda_dokum_degil_mesaj(self):
        with tempfile.TemporaryDirectory() as klasor:
            yol = os.path.join(klasor, "a.npz")
            SinirAgi(4, 5, 3).kaydet(yol)
            cikti = io.StringIO()
            hata = RuntimeError("MNIST indirilemedi: x. İnternet bağlantını kontrol et.")
            with mock.patch("veri.mnist_yukle", side_effect=hata), redirect_stdout(cikti):
                sonuc = main(agirlik_yolu=yol)
        self.assertEqual(sonuc, 1)
        self.assertIn("indirilemedi", cikti.getvalue())


if __name__ == "__main__":
    unittest.main()
