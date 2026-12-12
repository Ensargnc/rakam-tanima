"""Sıfırdan yazılmış küçük bir sinir ağı.

Yapı:  giriş (784) -> gizli katman (128, ReLU) -> çıkış (10, softmax)

NumPy'ı sadece dizi ve matris hesabı için kullanıyoruz. Ağın nasıl tahmin
yaptığı ve nasıl öğrendiği bu dosyada, adım adım yazılı.

Boyut gösterimi: N = aynı anda işlenen örnek (resim) sayısı.
"""
import numpy as np


def relu(z):
    """ReLU: negatifleri 0 yapar, pozitifleri olduğu gibi bırakır.

    Bu "eğrilik" olmasaydı, katmanları üst üste koymak tek bir büyük
    matris çarpımından farksız olurdu ve ağ sadece düz çizgiler
    öğrenebilirdi.
    """
    return np.maximum(0.0, z)


def softmax(z):
    """Her satırdaki puanları, toplamı 1 olan olasılıklara çevirir.

    Büyük puan büyük olasılık demektir. e^puan hesaplanıp satır toplamına
    bölünür.
    """
    # e^1000 bilgisayar için sonsuzdur (taşma). Her satırdan o satırın en
    # büyük değerini çıkarırsak sonuç değişmez (pay ve payda aynı sayıyla
    # çarpılmış olur), ama sayılar küçük kalır.
    kaydirilmis = z - z.max(axis=1, keepdims=True)
    us = np.exp(kaydirilmis)
    return us / us.sum(axis=1, keepdims=True)


def capraz_entropi(olasiliklar, y):
    """Ortalama kayıp: ağın DOĞRU cevaba verdiği olasılığın -log'u.

    Doğru cevaba 1'e yakın olasılık verdiyse kayıp 0'a yakın olur.
    0'a yakın olasılık verdiyse kayıp çok büyür. Ağın amacı bu sayıyı
    küçültmektir.
    """
    N = len(y)
    # Her satırdan, doğru etiketin sütunundaki olasılığı seç
    dogru_olasilik = olasiliklar[np.arange(N), y]
    # log(0) = -sonsuz olmasın diye çok küçük bir alt sınır koyuyoruz
    dogru_olasilik = np.clip(dogru_olasilik, 1e-12, 1.0)
    return float(-np.log(dogru_olasilik).mean())


class SinirAgi:
    def __init__(self, giris=784, gizli=128, cikis=10, tohum=0):
        rng = np.random.default_rng(tohum)

        # Ağırlıklar rastgele başlar. Hepsi aynı olsaydı, gizli katmandaki
        # her nöron aynı hesabı yapar ve aynı şeyi öğrenirdi.
        # Ölçek sqrt(2 / giriş sayısı) ("He başlatması"): ReLU'lu ağlarda
        # sinyalin katmandan katmana ne sönmesini ne de patlamasını sağlar.
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / giris), size=(giris, gizli))
        self.b1 = np.zeros(gizli)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / gizli), size=(gizli, cikis))
        self.b2 = np.zeros(cikis)

    def ileri(self, X):
        """İleri geçiş: resimlerden (N, 784) olasılıklara (N, 10).

        Ara sonuçları saklıyoruz, çünkü geri yayılım (öğrenme) bunlara
        ihtiyaç duyar.
        """
        # 1. Gizli katman: her nöron, 784 pikselin ağırlıklı toplamını alır
        #    (+ kendi bias'ı). X @ W1 bunu tüm nöronlar ve tüm resimler için
        #    tek seferde yapar.  (N, 784) @ (784, 128) -> (N, 128)
        z1 = X @ self.W1 + self.b1
        # 2. ReLU: negatif sonuçları sıfırla
        a1 = relu(z1)
        # 3. Çıkış katmanı: her rakam için bir puan.  (N, 128) @ (128, 10) -> (N, 10)
        z2 = a1 @ self.W2 + self.b2
        # 4. Puanları olasılığa çevir
        olasiliklar = softmax(z2)

        self._ara = {"X": X, "z1": z1, "a1": a1, "olasiliklar": olasiliklar}
        return olasiliklar

    def kayip(self, X, y):
        """X resimleri için ortalama çapraz entropi kaybı."""
        return capraz_entropi(self.ileri(X), y)

    def tahmin(self, X):
        """Her resim için en yüksek olasılıklı rakamı döner."""
        return self.ileri(X).argmax(axis=1)
