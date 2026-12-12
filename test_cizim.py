"""cizim.py için testler. Pencere açılmaz, sadece hesap kısımları denenir."""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from ag import SinirAgi
from cizim import IPUCU, TUVAL_BOYU, firca, firca_cizgi, main, tahmin_et


def bos_tuval():
    return np.zeros((TUVAL_BOYU, TUVAL_BOYU))


class TestFirca(unittest.TestCase):
    def test_firca_merkez_boyanir_disari_boyanmaz(self):
        t = bos_tuval()
        firca(t, 100, 50, 10)  # x=100 (sütun), y=50 (satır)
        self.assertEqual(t[50, 100], 1.0)
        self.assertEqual(t[50, 115], 0.0)
        self.assertEqual(t[100, 50], 0.0)  # x ve y karıştırılmamalı

    def test_firca_kenarda_hata_vermez(self):
        t = bos_tuval()
        firca(t, 0, 279, 10)
        firca(t, -5, 300, 10)
        self.assertEqual(t[279, 0], 1.0)

    def test_firca_cizgi_bosluk_birakmaz(self):
        t = bos_tuval()
        firca_cizgi(t, 20, 140, 260, 140, 10)
        self.assertTrue((t[140, 20:261] == 1.0).all())


class TestTahmin(unittest.TestCase):
    def test_tahmin_bos_tuvalde_none(self):
        self.assertIsNone(tahmin_et(SinirAgi(tohum=0), bos_tuval()))

    def test_tahmin_bicimi(self):
        t = bos_tuval()
        firca_cizgi(t, 140, 40, 140, 240, 10)
        olasiliklar, onizleme = tahmin_et(SinirAgi(tohum=0), t)
        self.assertEqual(olasiliklar.shape, (10,))
        self.assertAlmostEqual(olasiliklar.sum(), 1.0)
        self.assertEqual(onizleme.shape, (28, 28))

    def test_agirlik_yoksa_mesaj(self):
        cikti = io.StringIO()
        with redirect_stdout(cikti):
            self.assertEqual(main(agirlik_yolu="yok.npz"), 1)
        self.assertIn("python egit.py", cikti.getvalue())


class TestIpucu(unittest.TestCase):
    def test_ipucu_buyuk_cizmeyi_soyler(self):
        # Küçük çizimlerde fırça rakama göre çok kalın kalır ve ağ yanılır
        self.assertIn("büyük", IPUCU)


class TestEtiketle(unittest.TestCase):
    """Gerçek bir tkinter penceresi kurulur ama ekranda gösterilmez."""

    def setUp(self):
        import os
        import tempfile
        import tkinter as tk

        from cizim import CizimPenceresi

        self._gecici = tempfile.TemporaryDirectory()
        self.kayit = os.path.join(self._gecici.name, "kisisel_veri.npz")
        self.agirlik = os.path.join(self._gecici.name, "agirliklar-kisisel.npz")
        rng = np.random.default_rng(1)
        self.kok = tk.Tk()
        self.kok.withdraw()
        self.pencere = CizimPenceresi(
            self.kok, SinirAgi(tohum=0), kisisel_mi=False,
            X_mnist=rng.random((100, 784)), y_mnist=rng.integers(0, 10, 100),
            kayit_yolu=self.kayit, agirlik_yolu=self.agirlik,
        )

    def tearDown(self):
        self.kok.destroy()
        self._gecici.cleanup()

    def test_bos_tuvalde_etiketle(self):
        import os

        self.assertIsNone(self.pencere.etiketle(3))
        self.assertFalse(os.path.exists(self.kayit))

    def test_etiketle_kaydeder_ve_ogrenir(self):
        import os

        from kisisel import ornekleri_yukle

        firca_cizgi(self.pencere.tuval_dizisi, 140, 40, 140, 240, 10)
        metin = self.pencere.etiketle(1)
        self.assertTrue(metin.startswith("1: %"))
        self.assertIn("→", metin)
        X, y = ornekleri_yukle(self.kayit)
        np.testing.assert_array_equal(y, [1])
        self.assertTrue(os.path.exists(self.agirlik))
        self.assertIn("kişisel (1 çizim)", self.pencere.ag_yazisi.cget("text"))

    def test_ayni_cizim_iki_kez_kaydedilmez(self):
        from kisisel import ornekleri_yukle

        firca_cizgi(self.pencere.tuval_dizisi, 140, 40, 140, 240, 10)
        self.pencere.etiketle(1)
        self.assertIsNone(self.pencere.etiketle(1))
        np.testing.assert_array_equal(ornekleri_yukle(self.kayit)[1], [1])
        self.assertIn("zaten", self.pencere.ogrenme_yazisi.cget("text"))

    def test_geri_al_her_seyi_eski_haline_getirir(self):
        import os

        from kisisel import ornekleri_yukle

        W1_once = self.pencere.ag.W1.copy()
        firca_cizgi(self.pencere.tuval_dizisi, 140, 40, 140, 240, 10)
        self.pencere.etiketle(7)  # yanlış düğme!
        self.assertIsNotNone(self.pencere.geri_al())
        np.testing.assert_array_equal(self.pencere.ag.W1, W1_once)
        self.assertEqual(len(ornekleri_yukle(self.kayit)[1]), 0)
        self.assertFalse(os.path.exists(self.agirlik))  # önce kişisel ağ yoktu
        self.assertIn("orijinal", self.pencere.ag_yazisi.cget("text"))
        self.assertIsNone(self.pencere.geri_al())  # geri alınacak bir şey kalmadı
        # Aynı çizim için doğru düğmeye basılabilmeli
        self.assertIsNotNone(self.pencere.etiketle(1))

    def test_orijinal_dosya_degismez(self):
        import os

        from veri import AGIRLIK_YOLU

        if not os.path.exists(AGIRLIK_YOLU):
            self.skipTest("eğitilmiş ağırlıklar yok")
        zaman = os.path.getmtime(AGIRLIK_YOLU)
        firca_cizgi(self.pencere.tuval_dizisi, 140, 40, 140, 240, 10)
        self.pencere.etiketle(1)
        self.assertEqual(os.path.getmtime(AGIRLIK_YOLU), zaman)


if __name__ == "__main__":
    unittest.main()
