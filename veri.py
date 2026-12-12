"""MNIST veri setini indirir ve okur.

MNIST: elle yazılmış 70.000 rakam resmi (60.000 eğitim, 10.000 test).
Her resim 28x28 pikseldir ve her piksel 0 (siyah) ile 255 (beyaz) arasında
bir sayıdır.
"""
import gzip
import os
import struct
import urllib.request

import numpy as np

# Orijinal LeCun sitesine sık sık erişilemiyor. Bunlar aynı dosyaların
# bilinen yansıları. Sırayla denenir: biri çalışmazsa sonrakine geçilir.
KAYNAKLAR = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",       # PyTorch'un yansısı
    "https://storage.googleapis.com/cvdf-datasets/mnist/",  # Google'ın yansısı
]

# Dosya yollarını bu dosyanın bulunduğu klasöre göre kuruyoruz. "veri" gibi
# göreli bir yol, programın o an hangi klasörden çalıştırıldığına göre
# farklı yerleri gösterirdi. VS Code'da üst klasörden "Run" denirse veri
# yanlış yere tekrar inerdi.
PROJE_KLASORU = os.path.dirname(os.path.abspath(__file__))
VERI_KLASORU = os.path.join(PROJE_KLASORU, "veri")
AGIRLIK_YOLU = os.path.join(PROJE_KLASORU, "agirliklar.npz")
# Kendi el yazınla öğrenme: çizimlerin ve kişisel ağ ayrı dosyalarda durur,
# orijinal ağ (agirliklar.npz) hiç değişmez.
KISISEL_VERI_YOLU = os.path.join(PROJE_KLASORU, "kisisel_veri.npz")
KISISEL_AGIRLIK_YOLU = os.path.join(PROJE_KLASORU, "agirliklar-kisisel.npz")

DOSYALAR = {
    "egitim_resim": "train-images-idx3-ubyte.gz",
    "egitim_etiket": "train-labels-idx1-ubyte.gz",
    "test_resim": "t10k-images-idx3-ubyte.gz",
    "test_etiket": "t10k-labels-idx1-ubyte.gz",
}


def indir(klasor=VERI_KLASORU):
    """Eksik olan MNIST dosyalarını indirir. Var olanlara dokunmaz."""
    os.makedirs(klasor, exist_ok=True)
    for ad in DOSYALAR.values():
        hedef = os.path.join(klasor, ad)
        if os.path.exists(hedef):
            continue  # zaten indirilmiş

        # Önce geçici bir ada indiriyoruz. İndirme yarıda kesilirse asıl
        # dosya adında bozuk bir dosya kalmaz. Sonraki çalıştırmada
        # "zaten var" sanılıp atlanmaz.
        gecici = hedef + ".tmp"
        print(f"İndiriliyor: {ad}")
        son_hata = None
        for kaynak in KAYNAKLAR:
            try:
                urllib.request.urlretrieve(kaynak + ad, gecici)
            except OSError as hata:
                son_hata = hata
                if os.path.exists(gecici):
                    os.remove(gecici)  # yarım kalan parçayı sil
                continue  # sıradaki kaynağı dene
            os.replace(gecici, hedef)  # indirme tamamlandı, asıl adını ver
            break
        else:
            # for döngüsü hiç "break" görmeden bitti: hiçbir kaynak çalışmadı
            raise RuntimeError(
                f"MNIST indirilemedi: {ad}. İnternet bağlantını kontrol et. ({son_hata})"
            ) from son_hata


def idx_oku(yol):
    """Gzip'li bir IDX dosyasını NumPy dizisi olarak okur.

    IDX biçimi:
      - 4 bayt sihirli sayı: son baytı boyut sayısını söyler
        (etiket dosyası 1 boyutlu, resim dosyası 3 boyutlu)
      - her boyut için 4 bayt: o boyutun uzunluğu (ör. 60000, 28, 28)
      - geri kalanı: ham piksel ya da etiket baytları
    ">I" = big-endian (en anlamlı bayt önce) 4 baytlık işaretsiz tamsayı.
    """
    with gzip.open(yol, "rb") as f:
        veri = f.read()
    sihirli = struct.unpack(">I", veri[0:4])[0]
    boyut_sayisi = sihirli & 0xFF
    boyutlar = [struct.unpack(">I", veri[4 + 4 * i: 8 + 4 * i])[0] for i in range(boyut_sayisi)]
    baslangic = 4 + 4 * boyut_sayisi
    return np.frombuffer(veri[baslangic:], dtype=np.uint8).reshape(boyutlar)


def _resimleri_hazirla(resimler):
    # Sinir ağı bir resmi 784 sayılık düz bir liste olarak görür (28*28 = 784).
    # Pikselleri 255'e bölerek 0-1 aralığına getiriyoruz. Küçük sayılarla
    # öğrenme daha kararlı olur.
    return resimler.reshape(len(resimler), 28 * 28).astype(np.float64) / 255.0


def mnist_yukle(klasor=VERI_KLASORU):
    """((X_egitim, y_egitim), (X_test, y_test)) döner.

    X: (N, 784) boyutunda, değerleri 0-1 arasında
    y: (N,) boyutunda, 0-9 arası rakam etiketleri
    """
    indir(klasor)

    def oku(anahtar):
        return idx_oku(os.path.join(klasor, DOSYALAR[anahtar]))

    X_egitim = _resimleri_hazirla(oku("egitim_resim"))
    y_egitim = oku("egitim_etiket").astype(np.int64)
    X_test = _resimleri_hazirla(oku("test_resim"))
    y_test = oku("test_etiket").astype(np.int64)
    return (X_egitim, y_egitim), (X_test, y_test)
