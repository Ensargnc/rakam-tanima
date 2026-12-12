"""dene.py için testler."""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from dene import ciz, main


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


if __name__ == "__main__":
    unittest.main()
