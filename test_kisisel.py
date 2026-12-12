"""kisisel.py için testler."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from ag import SinirAgi
import io
from contextlib import redirect_stdout

from kisisel import (ag_yukle, atomik_kaydet, canli_ogren, karisik_batch, ornek_ekle,
                     ornekleri_yukle, son_ornegi_sil)
from veri import AGIRLIK_YOLU, DOSYALAR, VERI_KLASORU


def sahte_mnist(n=100, tohum=1):
    rng = np.random.default_rng(tohum)
    return rng.random((n, 784)), rng.integers(0, 10, size=n)


class TestKayit(unittest.TestCase):
    def setUp(self):
        self._gecici = tempfile.TemporaryDirectory()
        self.yol = os.path.join(self._gecici.name, "kisisel_veri.npz")

    def tearDown(self):
        self._gecici.cleanup()

    def test_dosya_yoksa_bos(self):
        X, y = ornekleri_yukle(self.yol)
        self.assertEqual(X.shape, (0, 784))
        self.assertEqual(y.shape, (0,))

    def test_ekle_ve_yukle(self):
        self.assertEqual(ornek_ekle(np.full(784, 0.5), 3, self.yol), 1)
        self.assertEqual(ornek_ekle(np.zeros(784), 7, self.yol), 2)
        X, y = ornekleri_yukle(self.yol)
        np.testing.assert_array_equal(y, [3, 7])
        self.assertEqual(X.shape, (2, 784))
        self.assertAlmostEqual(X[0, 0], 0.5)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(os.listdir(self._gecici.name), ["kisisel_veri.npz"])  # .tmp kalmamalı


class TestBatch(unittest.TestCase):
    def test_batch_kisisel_yokken(self):
        Xm, ym = sahte_mnist()
        X, y = karisik_batch(np.ones(784), 4, np.zeros((0, 784)), np.zeros(0, dtype=np.int64),
                             Xm, ym, np.random.default_rng(0))
        self.assertEqual(len(y), 1 + 32)
        self.assertEqual(X.shape, (33, 784))
        self.assertEqual(y[0], 4)
        np.testing.assert_array_equal(X[0], np.ones(784))

    def test_batch_kisisel_varken(self):
        Xm, ym = sahte_mnist()
        Xk, yk = sahte_mnist(20, tohum=2)
        X, y = karisik_batch(np.ones(784), 4, Xk, yk, Xm, ym, np.random.default_rng(0))
        self.assertEqual(len(y), 1 + 8 + 32)
        self.assertEqual(X.shape, (41, 784))


class TestCanliOgren(unittest.TestCase):
    def test_canli_ogren_olasiligi_artirir(self):
        ag = SinirAgi(tohum=0)
        Xm, ym = sahte_mnist()
        x = np.random.default_rng(5).random(784)
        beklenen_once = ag.ileri(x.reshape(1, 784))[0, 6]
        once, sonra = canli_ogren(ag, x, 6, np.zeros((0, 784)), np.zeros(0, dtype=np.int64),
                                  Xm, ym, rng=np.random.default_rng(0))
        self.assertAlmostEqual(once, beklenen_once)
        self.assertAlmostEqual(sonra, ag.ileri(x.reshape(1, 784))[0, 6])
        self.assertGreater(sonra, once)

    @unittest.skipUnless(
        os.path.exists(os.path.join(VERI_KLASORU, DOSYALAR["test_resim"]))
        and os.path.exists(AGIRLIK_YOLU),
        "MNIST verisi ya da eğitilmiş ağırlıklar yok",
    )
    def test_unutma_yok(self):
        """Aynı rakamdan art arda 20 düzeltme ağın genel bilgisini bozmamalı."""
        from veri import mnist_yukle

        (Xe, ye), (Xt, yt) = mnist_yukle()
        ag = SinirAgi.yukle(AGIRLIK_YOLU)
        once = (ag.tahmin(Xt[:2000]) == yt[:2000]).mean()

        yediler = Xt[yt == 7][:20]
        Xk, yk = np.zeros((0, 784)), np.zeros(0, dtype=np.int64)
        rng = np.random.default_rng(0)
        for x in yediler:
            canli_ogren(ag, x, 7, Xk, yk, Xe, ye, rng=rng)
            Xk, yk = np.vstack([Xk, x]), np.append(yk, 7)

        sonra = (ag.tahmin(Xt[:2000]) == yt[:2000]).mean()
        self.assertGreaterEqual(sonra, once - 0.02)


class TestAgYukle(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(AGIRLIK_YOLU), "eğitilmiş ağırlıklar yok")
    def test_ag_yukle_kisisel_yoksa_orijinal(self):
        ag, kisisel_mi = ag_yukle(AGIRLIK_YOLU, "olmayan-dosya.npz")
        self.assertFalse(kisisel_mi)
        self.assertEqual(ag.W1.shape, (784, 128))


class TestSaglamlik(unittest.TestCase):
    """Program yarıda kapanırsa ya da dosya bozulursa pencere yine açılabilmeli."""

    def setUp(self):
        self._gecici = tempfile.TemporaryDirectory()
        self.klasor = self._gecici.name

    def tearDown(self):
        self._gecici.cleanup()

    def test_atomik_kaydet_yarida_kalirsa_eski_saglam(self):
        yol = os.path.join(self.klasor, "k.npz")
        atomik_kaydet(SinirAgi(4, 5, 3, tohum=0), yol)
        eski = SinirAgi.yukle(yol).W1.copy()
        with mock.patch("kisisel.os.replace", side_effect=OSError("program kapandı")):
            with self.assertRaises(OSError):
                atomik_kaydet(SinirAgi(4, 5, 3, tohum=1), yol)
        np.testing.assert_array_equal(SinirAgi.yukle(yol).W1, eski)

    def test_ag_yukle_bozuk_kisisel_orijinale_doner(self):
        orijinal = os.path.join(self.klasor, "o.npz")
        bozuk = os.path.join(self.klasor, "k.npz")
        SinirAgi(4, 5, 3, tohum=0).kaydet(orijinal)
        with open(bozuk, "wb") as f:
            f.write(b"bozuk dosya")
        cikti = io.StringIO()
        with redirect_stdout(cikti):
            ag, kisisel_mi = ag_yukle(orijinal, bozuk)
        self.assertFalse(kisisel_mi)
        self.assertEqual(ag.W1.shape, (4, 5))
        self.assertIn("okunamadı", cikti.getvalue())

    def test_bozuk_veri_dosyasi_bos_doner_ve_yedeklenir(self):
        yol = os.path.join(self.klasor, "v.npz")
        with open(yol, "wb") as f:
            f.write(b"bozuk dosya")
        with redirect_stdout(io.StringIO()):
            X, y = ornekleri_yukle(yol)
        self.assertEqual(X.shape, (0, 784))
        self.assertTrue(os.path.exists(yol + ".bozuk"))  # silinmedi, kenara alındı
        self.assertFalse(os.path.exists(yol))

    def test_son_ornegi_sil(self):
        yol = os.path.join(self.klasor, "v.npz")
        ornek_ekle(np.zeros(784), 3, yol)
        ornek_ekle(np.ones(784), 7, yol)
        self.assertEqual(son_ornegi_sil(yol), 1)
        np.testing.assert_array_equal(ornekleri_yukle(yol)[1], [3])
        self.assertEqual(son_ornegi_sil(yol), 0)
        self.assertEqual(son_ornegi_sil(yol), 0)  # boşken hata vermez


if __name__ == "__main__":
    unittest.main()
