"""veri.py için testler.

Gerçek MNIST'i indirmek yerine, geçici bir klasörde küçük sahte IDX
dosyaları üretiriz. Böylece testler internetsiz ve hızlı çalışır.
"""
import gzip
import os
import struct
import tempfile
import unittest
from unittest import mock

import numpy as np

import inspect

from veri import DOSYALAR, KAYNAKLAR, VERI_KLASORU, idx_oku, indir, mnist_yukle


def sahte_idx_yaz(yol, dizi):
    """Bir uint8 diziyi gzip'li IDX dosyası olarak yazar.

    IDX biçimi: 4 baytlık sihirli sayı, her boyut için 4 baytlık tamsayı
    (big-endian), sonra ham baytlar.
    """
    dizi = np.asarray(dizi, dtype=np.uint8)
    sihirli = 0x00000800 + dizi.ndim  # 0x801 etiket (1 boyut), 0x803 resim (3 boyut)
    baslik = struct.pack(">I", sihirli) + b"".join(struct.pack(">I", b) for b in dizi.shape)
    with gzip.open(yol, "wb") as f:
        f.write(baslik + dizi.tobytes())


class TestVeri(unittest.TestCase):
    def setUp(self):
        self._gecici = tempfile.TemporaryDirectory()
        self.klasor = self._gecici.name

    def tearDown(self):
        self._gecici.cleanup()

    def test_resim_dosyasi_okunur(self):
        beklenen = (np.arange(2 * 28 * 28) % 256).astype(np.uint8).reshape(2, 28, 28)
        yol = os.path.join(self.klasor, "resim.gz")
        sahte_idx_yaz(yol, beklenen)
        sonuc = idx_oku(yol)
        self.assertEqual(sonuc.shape, (2, 28, 28))
        np.testing.assert_array_equal(sonuc, beklenen)

    def test_etiket_dosyasi_okunur(self):
        yol = os.path.join(self.klasor, "etiket.gz")
        sahte_idx_yaz(yol, [3, 7, 0])
        np.testing.assert_array_equal(idx_oku(yol), [3, 7, 0])

    def test_indir_var_olan_dosyayi_atlar(self):
        for ad in DOSYALAR.values():
            open(os.path.join(self.klasor, ad), "wb").close()
        with mock.patch("veri.urllib.request.urlretrieve") as sahte_indirici:
            indir(self.klasor)
        sahte_indirici.assert_not_called()

    def test_indirme_hatasi_anlasilir_mesaj_verir_ve_yarim_dosya_birakmaz(self):
        def yarim_indir(adres, hedef):
            # Gerçek bir kesintiyi taklit et: dosyanın bir kısmı yazılmış olsun
            with open(hedef, "wb") as f:
                f.write(b"yarim")
            raise OSError("bağlantı koptu")

        with mock.patch("veri.urllib.request.urlretrieve", side_effect=yarim_indir):
            with self.assertRaises(RuntimeError) as hata:
                indir(self.klasor)
        self.assertIn("indirilemedi", str(hata.exception))
        self.assertEqual(os.listdir(self.klasor), [])  # .tmp de kalmamalı

    def test_ilk_kaynak_calismazsa_digerini_dener(self):
        def ilki_bozuk(adres, hedef):
            if adres.startswith(KAYNAKLAR[0]):
                raise OSError("bu sunucuya ulaşılamıyor")
            with open(hedef, "wb") as f:
                f.write(b"tamam")

        with mock.patch("veri.urllib.request.urlretrieve", side_effect=ilki_bozuk):
            indir(self.klasor)
        self.assertEqual(sorted(os.listdir(self.klasor)), sorted(DOSYALAR.values()))

    def test_varsayilan_veri_klasoru_proje_icinde(self):
        # Program hangi klasörden çalıştırılırsa çalıştırılsın veri proje klasöründe olmalı
        proje = os.path.dirname(os.path.abspath(__file__))
        self.assertEqual(VERI_KLASORU, os.path.join(proje, "veri"))
        self.assertEqual(inspect.signature(indir).parameters["klasor"].default, VERI_KLASORU)
        self.assertEqual(inspect.signature(mnist_yukle).parameters["klasor"].default, VERI_KLASORU)

    def test_mnist_yukle_normalize_eder(self):
        resimler = np.zeros((2, 28, 28), dtype=np.uint8)
        resimler[0, 0, 0] = 255
        resimler[1, 5, 5] = 128
        sahte_idx_yaz(os.path.join(self.klasor, DOSYALAR["egitim_resim"]), resimler)
        sahte_idx_yaz(os.path.join(self.klasor, DOSYALAR["egitim_etiket"]), [4, 9])
        sahte_idx_yaz(os.path.join(self.klasor, DOSYALAR["test_resim"]), resimler[:1])
        sahte_idx_yaz(os.path.join(self.klasor, DOSYALAR["test_etiket"]), [4])

        (Xe, ye), (Xt, yt) = mnist_yukle(self.klasor)
        self.assertEqual(Xe.shape, (2, 784))
        self.assertEqual(Xe.dtype, np.float64)
        self.assertTrue(Xe.min() >= 0.0 and Xe.max() <= 1.0)
        self.assertAlmostEqual(Xe.max(), 1.0)  # 255 piksel 1.0 olmalı
        self.assertEqual(ye.dtype, np.int64)
        np.testing.assert_array_equal(ye, [4, 9])
        self.assertEqual(Xt.shape, (1, 784))


if __name__ == "__main__":
    unittest.main()
